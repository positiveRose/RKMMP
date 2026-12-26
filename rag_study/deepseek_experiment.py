"""Prepare, run and resume a frozen DeepSeek/RAGAS comparison."""
import argparse
import asyncio
from contextlib import ExitStack
from dataclasses import asdict, replace
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import re
import sqlite3
from statistics import median, mean
from tempfile import NamedTemporaryFile
from time import perf_counter
from types import SimpleNamespace

from rag_study.deepseek_judge import E5IPCError, MAX_CALLS, VERSION as JUDGE_VERSION, exclusion_reason, local_e5, score
from rag_study.deepseek_resume_runtime import permits_frozen_judge
from rag_study.generation import ROOT, K, oracle, read
from rag_study.retrieval_audit import load_cases
from rag_study.run import read_chunks
from src.rag.answers import (AnswerGenerator, CLOSED_PROMPT_VERSION, GROUNDED_PROMPT_VERSION,
                             GROUNDED_CANDIDATE_SYSTEM, GROUNDED_CANDIDATE_VERSION, GROUNDED_SYSTEM,
                             InvalidAnswer, context_passages, parse_grounded)
from src.rag.deepseek import (DeepSeek, DeepSeekBackend, DeepSeekError, FRAMING_ESTIMATE, GEN_INPUT_BYTES,
                             GEN_OUTPUT, JUDGE_INPUT_BYTES, JUDGE_OUTPUT, MODEL, URL)
from src.rag.documents import Block, assemble
from src.rag.evaluation import evidence, evidence_errors
from src.rag.external_budget import BudgetError, Ledger, Policy
from src.rag.search import BM25, Chunk, ChunkConfig, Hit, split_document

from config import OUTPUTS

ARTIFACT = OUTPUTS / "rag_retrieval"
CASES = Path(__file__).with_name("deepseek_cases.json")
CONDITIONS = ("G1-B", "G1-D", "G1-H", "G2", "G0", "grounded-empty")
ARCHIVE_RANKS = {"G1-B": ("bm25", "C1"), "G1-D": ("dense-c0", "C0"), "G1-H": ("hybrid", "C1")}
CORPUS_IDS = ("q008", "q024", "q029", "q055", "n001", "n002", "n003", "n006")
STOP_CODES = {"missing_key", "bad_key", "http_400", "http_401", "http_402", "http_403",
              "http_404", "http_422", "http_429", "timeout", "connection", "usage", "usage_limit"}
HUMAN_FIELDS = ("answer_completeness", "factual_accuracy", "citation_support", "unsupported_claim_rate")
HUMAN_CAUSES = ("source", "retrieval", "context_assembly", "generator_omission",
                "generator_distortion", "citation", "judge", "reference", "unknown")


def digest(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def write(path, value):
    data = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if key and key in data:
        raise ValueError("Артефакт содержит секрет и заблокирован")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", newline="\n", delete=False) as tmp:
        tmp.write(data + "\n")
    temp = Path(tmp.name)
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def runtime_manifest(prompt_version=GROUNDED_PROMPT_VERSION):
    files = ("src/rag/answers.py", "src/rag/deepseek.py", "src/rag/external_budget.py",
             "rag_study/deepseek_judge.py", "rag_study/deepseek_experiment.py",
             "rag_study/judge_embeddings.py", "rag_study/run_e5.py", "src/rag/embeddings.py")
    return dict(model=MODEL, url=URL, k=K, max_input_bytes=GEN_INPUT_BYTES, max_output=GEN_OUTPUT,
                judge_input_bytes=JUDGE_INPUT_BYTES, judge_output=JUDGE_OUTPUT,
                thinking="disabled", response_format="json_object", stream=False, gen_timeout_s=60,
                judge_timeout_s=90, grounded_prompt=prompt_version,
                closed_prompt=CLOSED_PROMPT_VERSION, judge_prompt=JUDGE_VERSION,
                source_sha256={f: sha256(Path(f).read_bytes()).hexdigest() for f in files})


def runtime_matches(plan, *, judge_only):
    frozen = plan["runtime"]
    current = runtime_manifest(frozen["grounded_prompt"])
    return current == frozen or (judge_only and permits_frozen_judge(plan, current))


def synthetic(case):
    docs = []
    for i, (name, text, *metadata) in enumerate(case["documents"], 1):
        block = {"id": "1"}
        if metadata:
            block.update(speaker=metadata[0], uncertain=metadata[1], start_seconds=i, end_seconds=i + 1,
                         speaker_name=metadata[2] if len(metadata) > 2 else None)
        document_id = f"{case['id']}-doc-{i}"
        if case["id"] == "d06":
            document_id = "d06-regulation"
        docs.append(assemble(name, text.encode(), [(text, block)], document_id))
    chunks = [c for doc in docs for c in split_document(doc, ChunkConfig("C1"))]
    required = []
    for label, index in case["required"]:
        doc = docs[index - 1]
        required.append(dict(fact=label, A=[[dict(document_id=doc.id, version=doc.version,
                                                 start=0, end=len(doc.text), text=doc.text)]]))
    return docs, chunks, required


def plan_row(generator, condition, question, hits, docs, chunks, **extra):
    grounded = condition != "G0"
    ctx = generator.prepare(question["user_input"], hits, grounded=grounded)
    facts = question["facts"]
    before = evidence(facts, [hit.chunk for hit in hits], "A")
    packed = evidence(facts, ctx.chunks, "A")
    if condition == "G2" and packed and packed["fact_recall"] != 1:
        raise ValueError("G2 не вмещает все эталонные доказательства")
    return dict(state="planned", condition=condition, question_id=question["question_id"],
                user_input=question["user_input"], reference=question["reference_answer"],
                reference_review=question["review_status"], expected_status=(
                    "insufficient" if condition == "grounded-empty" else question["expected_status"]),
                required_facts=facts, retrieval=[asdict(hit) for hit in hits],
                ranked_evidence=before, packed_evidence=packed,
                evidence_errors=(evidence_errors(facts, docs, chunks, [hit.chunk for hit in hits],
                                                 ctx.chunks, "A")
                                 if facts and condition not in ("G0", "grounded-empty") else []),
                exclusions=ctx.exclusions, prompt=ctx.prompt, input_bytes=ctx.units,
                context_sha256=digest(ctx.prompt[1]), retrieved_contexts=context_passages(ctx),
                source_map={sid: asdict(chunk) for sid, chunk in ctx.sources.items()}, **extra)


def synthetic_plan(generator, selection, modes, calibration):
    spec = read(CASES)
    cases = {case["id"]: case for case in spec["cases"]}
    if calibration:
        for sample in spec["calibration"]:
            if selection and sample["id"] not in selection:
                continue
            case = cases[sample["case"]]
            docs, chunks, required = synthetic(case)
            question = dict(question_id=sample["id"], user_input=case["question"],
                            reference_answer=case["reference"], facts=required,
                            expected_status=case["status"], review_status="synthetic_verified")
            yield plan_row(generator, "calibration", question, [Hit(c, 1) for c in chunks], docs, chunks,
                           calibration=sample)
        return
    for case in cases.values():
        if selection and case["id"] not in selection:
            continue
        docs, chunks, required = synthetic(case)
        question = dict(question_id=case["id"], user_input=case["question"], reference_answer=case["reference"],
                        facts=required, expected_status=case["status"], review_status="synthetic_verified")
        for condition in modes:
            hits = []
            if condition == "G1-B":
                hits = BM25(chunks).search(case["question"], K)
            elif condition == "G2":
                # Include contextual negative/decoy passages for synthetic refusal or version checks.
                hits = [Hit(c, 1) for c in chunks]
            elif condition in ("G1-D", "G1-H"):
                raise ValueError("Сохранённые Dense и Hybrid доступны для корпусного набора")
            yield plan_row(generator, condition, question, hits, docs, chunks,
                           category=case["category"], forbidden=case["forbidden"])


def corpus_plan(generator, selection, modes):
    docs, _, spec, questions = load_cases(ARTIFACT / "cases.json")
    questions = {q["question_id"]: q for q in questions}
    archive = {}
    for mode in set(modes) & ARCHIVE_RANKS.keys():
        name, branch = ARCHIVE_RANKS[mode]
        chunks = read_chunks(ROOT / branch / "chunks.json")
        for chunk in chunks.values():
            doc = docs[chunk.document_id]
            if (chunk.version != doc.version or chunk.text != doc.text[chunk.start:chunk.end]
                    or any(block not in doc.blocks for block in chunk.blocks)):
                raise ValueError("Сохранённый чанк расходится с оригиналом")
        ranks = {r["question_id"]: r for r in read(ARTIFACT / f"{name}_ranks.json")}
        archive[mode] = ranks, chunks
    for qid in selection or CORPUS_IDS:
        q = dict(questions[qid])
        q["expected_status"] = {
            "n001": "partial", "n003": "partial", "n006": "partial",
        }.get(qid, {"unanswerable": "insufficient", "ambiguous": "needs_review"}.get(q["answerability"], "answered"))
        q["review_status"] = "corpus_preliminary"
        if qid == "q055":
            # The frequency span does not establish a date for the very next meeting.
            first, *others = q["facts"]
            q["facts"] = [{**first, "A": [alt for alt in first["A"] if len(alt) > 1]}, *others]
            if not q["facts"][0]["A"]:
                raise ValueError("Не найден диалог о ближайшей встрече")
        elif qid == "n001":
            q["reference_answer"] = "Решили не публиковать уведомление. Исполнение решения не установлено."
        elif qid == "n003":
            q["reference_answer"] = ("Участник А отвечает за подготовку среды. В другой встрече указан срок до конца недели. Связь между встречами не установлена.")
        q["review_status"] = ("source_spans_reviewed" if qid in ("q024", "q029", "q055", "n001", "n002", "n006")
                              else "corpus_preliminary")
        for mode in modes:
            hits = []
            universe = []
            if mode in archive:
                ranks, chunks = archive[mode]
                if qid not in ranks:
                    yield dict(state="excluded", question_id=qid, condition=mode,
                               reason="В проверенном архиве нет ранга для этого вопроса")
                    continue
                rank = ranks[qid]
                if rank["user_input"] != q["user_input"]:
                    raise ValueError("Формулировка архивного вопроса изменилась")
                raw = rank["hits"][:K]
                if [item["chunk_id"] for item in raw] != rank["retrieved_context_ids"][:K]:
                    raise ValueError("Ранги не согласованы")
                hits = [Hit(chunks[item["chunk_id"]], item["score"]) for item in raw]
                universe = chunks.values()
            elif mode == "G2":
                hits = oracle(q, docs)
                universe = [hit.chunk for hit in hits]
            yield plan_row(generator, mode, q, hits, docs.values(), universe,
                           reference_base_sha256=spec["base_sha256"], category=q["category"])


def experiment_generator(client, scope, prompt_version):
    system = {
        GROUNDED_PROMPT_VERSION: GROUNDED_SYSTEM,
        GROUNDED_CANDIDATE_VERSION: GROUNDED_CANDIDATE_SYSTEM,
    }[prompt_version]
    return AnswerGenerator(DeepSeekBackend(client, scope), GEN_OUTPUT, grounded_system=system)


def prepare(args):
    client = DeepSeek(None)
    prompt_version = getattr(args, "prompt_version", GROUNDED_PROMPT_VERSION)
    generator = experiment_generator(client, "dry-run", prompt_version)
    modes = tuple(args.mode or (("G1-B", "G1-H", "G2") if args.dataset == "corpus" else ("G1-B", "G2")))
    if len(set(modes)) != len(modes) or len(set(args.question)) != len(args.question):
        raise ValueError("Повтор конфигурации или вопроса")
    candidates = list(corpus_plan(generator, args.question, modes) if args.dataset == "corpus" else
                      synthetic_plan(generator, args.question, modes, args.dataset == "calibration"))
    excluded = [row for row in candidates if row["state"] == "excluded"]
    rows = [row for row in candidates if row["state"] == "planned"]
    if not rows or set(args.question) - {row["question_id"] for row in rows}:
        raise ValueError("Неизвестный или пустой набор вопросов")
    if any(not re.fullmatch(r"[a-zA-Z0-9_-]+", row["question_id"]) for row in rows):
        raise ValueError("Некорректный ID вопроса")
    reference = digest([(r["question_id"], r["reference"], r["required_facts"]) for r in rows])
    versions = sorted({(chunk["document_id"], chunk["version"]) for r in rows for chunk in r["source_map"].values()})
    plan = dict(dataset=args.dataset, runtime=runtime_manifest(prompt_version), reference_sha256=reference,
                visible_document_versions=versions, rows=rows, excluded=excluded)
    plan["experiment_id"] = digest(plan)
    if args.plan.exists() and read(args.plan) != json.loads(json.dumps(plan)):
        raise ValueError("Для изменённого плана укажите новый файл")
    write(args.plan, plan)
    attempts = 0 if args.dataset == "calibration" else len(rows) * 2
    bound = sum((r["input_bytes"] + FRAMING_ESTIMATE) * 2 for r in rows) if attempts else 0
    judge_calls = sum(MAX_CALLS.values()) * len(rows)
    if args.dataset == "calibration":
        judge_calls = sum(MAX_CALLS.values()) * sum(r["calibration"]["status"] != "insufficient" for r in rows)
    report = dict(experiment_id=plan["experiment_id"], external_requests=0, planned_rows=len(rows),
                  excluded_rows=len(excluded), generator_attempts_upper=attempts, generator_input_estimate_upper=bound,
                  generator_output_tokens_upper=attempts * GEN_OUTPUT,
                  judge_calls_upper=judge_calls, judge_attempts_upper=judge_calls * 2,
                  judge_input_estimate_upper=judge_calls * 2 * (JUDGE_INPUT_BYTES + FRAMING_ESTIMATE),
                  judge_output_tokens_upper=judge_calls * 2 * JUDGE_OUTPUT)
    if args.policy:
        policy = Policy.from_file(args.policy)
        generation = policy.cost(bound, attempts * GEN_OUTPUT) + attempts
        evaluation = policy.cost(report["judge_input_estimate_upper"],
                                 report["judge_output_tokens_upper"]) + judge_calls * 2
        report.update(generator_upper_usd_estimate=generation / 10**9,
                      judge_upper_usd_estimate=evaluation / 10**9,
                      combined_upper_usd_estimate=(generation + evaluation) / 10**9,
                      policy_attempts=policy.max_attempts, policy_max_usd=str(policy.max_usd))
    write(args.plan.with_suffix(".dry.json"), report)
    return report


def restore(hit):
    data = hit["chunk"].copy()
    blocks = [Block(**(b | {"overlapping_speakers": tuple(b["overlapping_speakers"])})) for b in data.pop("blocks")]
    data["config"] = ChunkConfig(**data["config"])
    return Hit(Chunk(**data, blocks=tuple(blocks)), hit["score"])


def result_path(args, plan, row, stage):
    return args.output / plan["experiment_id"] / stage / f"{row['question_id']}_{row['condition']}.json"


def generate(args, plan, ledger):
    if plan["dataset"] == "calibration":
        raise ValueError("Калибровочные ответы заранее заданы, используйте judge")
    client = DeepSeek(ledger, timeout=60)
    DeepSeek.require_key()
    for row in plan["rows"]:
        path = result_path(args, plan, row, "answers")
        previous = read(path) if path.exists() else {}
        if previous.get("state") == "succeeded" or (previous and not args.retry_errors):
            continue
        scope = f"{plan['experiment_id']}:{row['question_id']}:{row['condition']}"
        prompt_version = plan["runtime"]["grounded_prompt"]
        generator = experiment_generator(client, scope, prompt_version)
        hits = [restore(item) for item in row["retrieval"]]
        question = row["user_input"]
        grounded = row["condition"] != "G0"
        prepared = generator.prepare(question, hits, grounded=grounded)
        if digest(prepared.prompt[1]) != row["context_sha256"] or list(prepared.prompt) != row["prompt"]:
            raise ValueError("Контекст не воспроизводится")
        start = perf_counter()
        try:
            answer, context = generator.generate(question, hits, grounded=grounded, score_empty=True)
        except InvalidAnswer as error:
            cause = error.__cause__
            if isinstance(cause, BudgetError):
                raise cause
            code = getattr(cause, "code", "generation_error")
            write(path, row | dict(state="error", error_code=code, format_valid=False,
                                   latency_ms=(perf_counter() - start) * 1000))
            if code in STOP_CODES or code.startswith("http_"):
                raise RuntimeError(f"Генерация остановлена ({code})") from None
            continue
        usage = {k: v for k, v in context.completion.items() if k != "content"}
        write(path, row | dict(state="succeeded", status=answer.status, format_valid=True, response=answer.text,
                               claims=answer.claims, missing=answer.missing, usage=usage, model=MODEL,
                               experiment_id=plan["experiment_id"], prompt_version=(
                                   prompt_version if grounded else CLOSED_PROMPT_VERSION),
                               reference_sha256=plan["reference_sha256"],
                               latency_ms=(perf_counter() - start) * 1000,
                               citation_ids=[sid for sid, chunk in context.sources.items() if chunk in answer.sources]))


def metric_row(row, name, complete_response):
    if not row.get("claims"):
        return row
    lines = [claim[0] for claim in row["claims"]]
    if name == "FactualCorrectness" and complete_response and row.get("missing"):
        lines.append("В переданном контексте не установлено: " + "; ".join(row["missing"]))
    return row | {"response": "\n".join(lines)}


def checked_checkpoint(path, metadata, evaluated):
    try:
        saved = read(path)
    except (OSError, ValueError):
        raise RuntimeError(f"Повреждён checkpoint {path.name} ({path.parent.parent.name}): чтение JSON") from None
    fields = {key: value for key, value in metadata.items()
              if key != "answer_sha256" or (isinstance(saved, dict) and key in saved)}
    if not isinstance(saved, dict) or any(
        type(saved.get(key)) is not type(value) or saved[key] != value for key, value in fields.items()
    ):
        raise RuntimeError(f"Повреждён checkpoint {path.name} ({metadata['metric']}): привязка к заданию или входу")
    status, value, code = saved.get("status"), saved.get("value"), saved.get("error_code")
    name = metadata["metric"]
    exclusion = exclusion_reason(name, evaluated)
    low = -1 if name == "AnswerRelevancy" else 0
    if ("value" not in saved or "error_code" not in saved
            or status not in ((exclusion,) if exclusion else ("scored", "undefined", "error"))
            or (status == "scored" and (type(value) not in (int, float) or not low <= value <= 1))
            or (status != "scored" and value is not None)
            or (status == "error" and (type(code) is not str or not code.strip()))
            or (status != "error" and code is not None)):
        raise RuntimeError(f"Повреждён checkpoint {path.name} ({name}): статус, значение или код")
    return status


def checked_judge_answer(source, base, plan):
    if not source.exists():
        return None
    try:
        row = read(source)
        if (not isinstance(row, dict) or row.get("state") not in ("error", "succeeded")
                or any(row.get(key) != value for key, value in base.items() if key != "state")):
            raise ValueError("answer metadata")
        if row["state"] == "succeeded":
            if (row.get("experiment_id") != plan["experiment_id"]
                    or row.get("reference_sha256") != plan["reference_sha256"]
                    or row.get("format_valid") is not True):
                raise ValueError("answer binding")
            if row["condition"] != "G0":
                claims = [dict(text=text, source_ids=ids) for text, ids in row["claims"]]
                content = json.dumps(dict(status=row["status"], claims=claims, missing=row["missing"]))
                rendered = parse_grounded(content, SimpleNamespace(sources=row["source_map"]))
                if rendered.text != row["response"]:
                    raise ValueError("answer text")
        return row
    except (OSError, KeyError, TypeError, ValueError):
        raise RuntimeError(f"Повреждён ответ {source.name}: JSON, формат ответа или привязка к плану") from None


def pending_judge_tasks(args, plan):
    names = tuple(args.metric or MAX_CALLS)
    for base in plan["rows"]:
        if plan["dataset"] == "calibration":
            sample = base["calibration"]
            row = base | dict(state="succeeded", status=sample["status"], response=sample["response"])
        else:
            source = result_path(args, plan, base, "answers")
            row = checked_judge_answer(source, base, plan)
        answer_sha = digest(row) if row and row["state"] == "succeeded" else None
        for repeat in range(1, args.repeat + 1):
            for name in names:
                complete = getattr(args, "complete_factual_response", False) and name == "FactualCorrectness"
                segment = f"{name}-complete" if complete else name
                path = result_path(args, plan, base, f"judge/{segment}/{repeat}")
                if row is None or row["state"] != "succeeded":
                    if path.exists():
                        raise RuntimeError(f"Повреждён checkpoint {path.name} ({name}): нет валидного ответа")
                    continue
                evaluated = metric_row(row, name, complete)
                metadata = dict(metric=name, repeat=repeat, question_id=base["question_id"],
                                condition=base["condition"], source_sha256=digest(evaluated),
                                answer_sha256=answer_sha, model=MODEL, version=JUDGE_VERSION,
                                reference_sha256=plan["reference_sha256"], complete_factual_response=complete)
                if path.exists():
                    retry = args.retry_errors or getattr(args, "retry_error_at", None) == [
                        base["question_id"], base["condition"], name]
                    if checked_checkpoint(path, metadata, evaluated) != "error" or not retry:
                        continue
                yield path, metadata, evaluated


async def judge(args, plan, ledger):
    tasks = list(pending_judge_tasks(args, plan))
    if not tasks:
        return
    client = DeepSeek(ledger, max_input=JUDGE_INPUT_BYTES, max_output=JUDGE_OUTPUT, timeout=90, role="judge")
    DeepSeek.require_key()
    with ExitStack() as stack:
        embeddings = None
        for path, metadata, evaluated in tasks:
            name, repeat = metadata["metric"], metadata["repeat"]
            if name == "AnswerRelevancy" and exclusion_reason(name, evaluated) is None and embeddings is None:
                embeddings = stack.enter_context(local_e5())
                await embeddings.aembed_text("Проверка локального E5")
            scope = f"{plan['experiment_id']}:{metadata['source_sha256']}:{name}:{repeat}:{JUDGE_VERSION}"
            result = await score(name, evaluated, client, scope, embeddings)
            write(path, result | metadata)
            code = result["error_code"]
            if code and (code in STOP_CODES or code.startswith("http_")):
                raise RuntimeError(f"Оценивание остановлено ({code})")


def aggregate(args, plan, ledger):
    def metric(values, possible, function=mean):
        return dict(eligible=possible, scored=len(values), excluded=len(group) - possible,
                    unavailable=possible - len(values), value=function(values) if values else None)

    root = args.output / plan["experiment_id"]
    reviews = {}
    if args.review:
        for item in read(args.review):
            key = item["question_id"], item["condition"]
            if key in reviews or item["experiment_id"] != plan["experiment_id"]:
                raise ValueError("Повторная разметка или чужой идентификатор эксперимента")
            for name in HUMAN_FIELDS:
                ratio = item.get(name)
                if ratio is not None and (len(ratio) != 2 or any(type(n) is not int for n in ratio)
                                          or not 0 <= ratio[0] <= ratio[1] or ratio[1] == 0):
                    raise ValueError("Нужны целые числитель и положительный знаменатель ручной оценки")
            if any(reason not in HUMAN_CAUSES for reason in item.get("first_causes", [])):
                raise ValueError("Неизвестная причина ошибки")
            reviews[key] = item
    report = {}
    for condition in sorted({item["condition"] for item in plan["rows"]}):
        group = [r for r in plan["rows"] if r["condition"] == condition]
        answers = [read(path) for r in group if (path := result_path(args, plan, r, "answers")).exists()]
        good = [item for item in answers if item["state"] == "succeeded"]
        reviewed = []
        for answer in good:
            row = reviews.get((answer["question_id"], condition))
            if row:
                if row["answer_sha256"] != digest(answer):
                    raise ValueError("Ручная оценка относится к другой версии ответа")
                reviewed.append(row)
        eligible = [r for r in group if r["packed_evidence"] and condition not in ("G0", "grounded-empty")]
        refusals = [int(r["status"] == "insufficient") for r in good if r["expected_status"] == "insufficient"]
        false_refusals = [int(r["status"] == "insufficient") for r in good
                          if r["packed_evidence"] and r["packed_evidence"]["any_evidence"]
                          and r["expected_status"] in ("answered", "partial", "conflicting")]
        scored = dict(planned=len(group), completed=len(good), results_saved=len(answers),
                      evidence_recall=metric([r["packed_evidence"]["fact_recall"] for r in eligible], len(eligible)),
                      format_valid=metric([int(r["format_valid"]) for r in answers], len(group)),
                      correct_refusal=metric(refusals, sum(r["expected_status"] == "insufficient" for r in group)),
                      false_refusal=metric(false_refusals, sum(
                          bool(r["packed_evidence"] and r["packed_evidence"]["any_evidence"]
                               and r["expected_status"] in ("answered", "partial", "conflicting")) for r in group)),
                      latency_ms=metric([r["latency_ms"] for r in answers], len(group), median))
        cited = [r for r in good if r["citation_ids"]]
        scored["accepted_citation_id_validity"] = metric(
            [int(all(sid in r["source_map"] for sid in r["citation_ids"])) for r in cited], len(cited))
        scored["human_review"] = {
            name: metric([r[name][0] / r[name][1] for r in reviewed if r.get(name)], len(good))
            for name in HUMAN_FIELDS
        }
        for name in MAX_CALLS:
            complete = getattr(args, "complete_factual_response", False) and name == "FactualCorrectness"
            segment = name + "-complete" if complete else name
            files = sorted((root / "judge" / segment).glob(f"*/*_{condition}.json"))
            repeats = {}
            by_question = {}
            for repeat in sorted({file.parent.name for file in files}, key=int):
                judged = [read(file) for file in files if file.parent.name == repeat]
                exclusions = sum(item["status"].startswith("excluded_") or item["status"] in (
                    "missing_input", "unverified_reference") for item in judged)
                repeats[repeat] = metric([r["value"] for r in judged if r["status"] == "scored"],
                                         len(group) - exclusions)
                by_question[repeat] = judged
            scored[name] = dict(repeats=repeats, repeatability=score_repeatability(by_question),
                                calibration=calibration_checks(group, name, by_question)
                                if condition == "calibration" else None)
        report[condition] = scored
    report["complete_factual_response"] = getattr(args, "complete_factual_response", False)
    report["ledger_experiment"] = ledger.summary(plan["experiment_id"]) if ledger and ledger.path.exists() else []
    report["ledger_all_jobs"] = ledger.summary() if ledger and ledger.path.exists() else []
    write(root / "aggregate.json", report)
    return report


def score_repeatability(repeats):
    observed = {}
    for rows in repeats.values():
        for row in rows:
            if row["status"] == "scored" and isfinite(row["value"]):
                observed.setdefault(row["question_id"], []).append(row["value"])
    spreads = [max(values) - min(values) for values in observed.values() if len(values) >= 2]
    return dict(scored_at_least_twice=len(spreads), mean_range=mean(spreads) if spreads else None,
                nearly_equal=sum(delta <= 0.05 for delta in spreads))


def calibration_checks(group, name, repeats):
    expectations = {r["question_id"]: r["calibration"]["expected"].get(name, "") for r in group}
    checks = {}
    for repeat, rows in repeats.items():
        values = {r["question_id"]: r["value"] for r in rows if r["status"] == "scored"}
        checks[repeat] = {}
        for qid, expectation in expectations.items():
            value = values.get(qid)
            if value is None:
                continue
            if expectation in ("высокая", "низкая"):
                checks[repeat][qid] = value >= 0.8 if expectation == "высокая" else value <= 0.4
            elif expectation == "ниже j01" and "j01" in values:
                checks[repeat][qid] = value < values["j01"]
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "generate", "judge", "aggregate"))
    parser.add_argument("--dataset", choices=("synthetic", "corpus", "calibration"), default="synthetic")
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--question", action="append", default=[])
    parser.add_argument("--mode", action="append", choices=CONDITIONS)
    parser.add_argument("--prompt-version", choices=(GROUNDED_PROMPT_VERSION, GROUNDED_CANDIDATE_VERSION),
                        default=GROUNDED_PROMPT_VERSION)
    parser.add_argument("--complete-factual-response", action="store_true")
    parser.add_argument("--metric", action="append", choices=MAX_CALLS)
    parser.add_argument("--repeat", type=int, choices=range(1, 4), default=1)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--ledger", type=Path)
    parser.add_argument("--approve-paid", action="store_true")
    parser.add_argument("--allow-corpus", action="store_true")
    retry = parser.add_mutually_exclusive_group()
    retry.add_argument("--retry-errors", action="store_true")
    retry.add_argument("--retry-error-at", nargs=3, metavar=("QUESTION", "CONDITION", "METRIC"))
    parser.add_argument("--review", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        print(json.dumps(prepare(args), ensure_ascii=False))
        return
    if not args.output or bool(args.policy) != bool(args.ledger):
        parser.error("Нужен --output. Используйте --policy и --ledger вместе.")
    plan = read(args.plan)
    if digest({key: value for key, value in plan.items() if key != "experiment_id"}) != plan["experiment_id"]:
        parser.error("Хеш плана не совпал")
    ledger = Ledger(args.ledger, Policy.from_file(args.policy)) if args.policy else None
    if args.action == "aggregate":
        print(json.dumps(aggregate(args, plan, ledger), ensure_ascii=False))
        return
    if not args.approve_paid or not ledger or (plan["dataset"] == "corpus" and (
            not args.allow_corpus or os.getenv("RKMMP_CORPUS_TRANSFER_APPROVED") != "1")):
        parser.error("Нужны согласованный бюджет, --approve-paid и для корпуса --allow-corpus")
    if args.retry_error_at:
        question, condition, metric = args.retry_error_at
        if (args.action != "judge" or args.repeat != 1 or metric not in (args.metric or MAX_CALLS)
                or not any(row["question_id"] == question and row["condition"] == condition for row in plan["rows"])):
            parser.error("--retry-error-at требует существующее задание judge и метрику первого прохода")
    if not runtime_matches(plan, judge_only=args.action == "judge"):
        parser.error("Изменились версия кода или параметры. Подготовьте новый план")
    if args.action == "generate":
        generate(args, plan, ledger)
    else:
        asyncio.run(judge(args, plan, ledger))


if __name__ == "__main__":
    try:
        main()
    except E5IPCError:
        raise
    except (BudgetError, DeepSeekError, RuntimeError) as error:
        raise SystemExit(str(error)) from None
    except (ValueError, KeyError, OSError, sqlite3.Error) as error:
        raise SystemExit(f"Операция остановлена ({type(error).__name__}). Проверьте конфигурацию и файлы.") from None
