"""Replay frozen retrieval ranks, or smoke test live BM25 and the local model."""
import argparse
import os
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from rag_study.corpus import documents
from rag_study.run import frozen_questions, read_chunks, save
from src.rag.answers import AnswerGenerator, InvalidAnswer, LlamaServer, context_passages
from src.rag.evaluation import answer_rates, evidence
from src.rag.search import BM25, Chunk, ChunkConfig, Hit, split_document

from config import OUTPUTS, project_path

ROOT = project_path(os.getenv("RKMMP_STUDY_ARCHIVE") or OUTPUTS / "study-comparison")
QUESTIONS = OUTPUTS / "rag/evidence_v2/questions.json"
DIAGNOSTIC = ("q001", "q002", "q004", "q008", "q012", "q013", "q020", "q024",
              "q028", "q030", "q032", "q058")
CONDITIONS = ("G0", "G1-B", "G1-D", "G2", "grounded-empty")
REFERENCE_EXCLUSIONS = {
    "q007": "Эталон не отвечает на причинную часть вопроса.",
    "q038": "Связь размеченных фрагментов с предметом вопроса не установлена.",
}
K = 5


def read(path):
    return json.loads(path.read_bytes())


def checkpoint(path, data):
    """Only complete JSON objects become visible after interruption."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def archived_hits(root, branch, method, questions, expected_config):
    path = root / branch
    manifest = read(path / "manifest.json")
    config = ChunkConfig(**manifest["config"])
    if config != expected_config or manifest["corpus"] != "A":
        raise ValueError(f"Несопоставимая конфигурация выдачи: {path}")
    chunks = read_chunks(path / "chunks.json")
    result = {}
    for row in read(path / method / "retrieval.json"):
        qid = row["question_id"]
        if qid in result or questions[qid]["user_input"] != row["user_input"]:
            raise ValueError(f"Вопрос сохранённой выдачи изменился: {qid}")
        ranked = row["candidate_hits"][:K]
        if [item["chunk_id"] for item in ranked] != row["retrieved_context_ids"][:K]:
            raise ValueError(f"Ранги сохранённой выдачи расходятся: {qid}")
        result[qid] = ([Hit(chunks[item["chunk_id"]], item["score"]) for item in ranked], row["comparable"])
    return result


def oracle(question, docs):
    hits = {}
    for fact in question["facts"]:
        for span in fact["A"][0]:
            doc = docs[span["document_id"]]
            start, end = span["start"], span["end"]
            if doc.version != span["version"] or doc.text[start:end] != span["text"]:
                raise ValueError("Эталонный интервал расходится с документом")
            key = f"{doc.id}:{doc.version}:{start}:{end}"
            hits[key] = Hit(Chunk(key, doc.id, doc.version, doc.name, start, end, doc.text[start:end],
                                  tuple(b for b in doc.blocks if b.start < end and b.end > start),
                                  ChunkConfig()), 1)
    return list(hits.values())


def record(generator, condition, question, hits):
    started = perf_counter()
    query = question["user_input"]
    row = dict(condition=condition, question_id=question["question_id"], user_input=query,
               answerability=question["answerability"], reference=question["reference_answer"],
               reference_review=question.get("review_status"), required_facts=question["facts"],
               answer_available=bool(question["facts"]) and condition != "grounded-empty",
               retrieval=[asdict(hit) for hit in hits],
               temperature=0, seed=42, context_limit=generator.backend.context_limit,
               max_answer_tokens=generator.reserve)
    context = None
    try:
        answer, context = generator.generate(query, hits, grounded=condition != "G0", score_empty=True)
        used = {sid: asdict(chunk) for sid, chunk in context.sources.items() if chunk in answer.sources}
        row.update(response=answer.text, status=answer.status, citations=used,
                   format_valid=True, citation_count=len(used), valid_citation_count=len(used))
    except InvalidAnswer as error:
        context = error.context
        row.update(error=str(error), raw_response=error.raw, format_valid=False)
        try:
            data = json.loads(error.raw)
        except (ValueError, TypeError):
            data = None
        if isinstance(data, dict) and isinstance(data.get("source_ids"), list):
            ids = data["source_ids"]
            row.update(citation_count=len(ids), valid_citation_count=sum(
                isinstance(key, str) and key in context.sources for key in ids))
    except (ValueError, RuntimeError) as error:
        row["error"] = f"{type(error).__name__}: {error}"
    row["generation_and_context_ms"] = (perf_counter() - started) * 1000
    row["retrieved_contexts"] = []
    if context is not None:
        completion = context.completion or {}
        row.update(retrieved_contexts=context_passages(context), source_map={
                       key: asdict(chunk) for key, chunk in context.sources.items()},
                   excluded=context.exclusions, prompt=context.prompt, context_tokens=context.units,
                   document_budget_tokens=context.input_budget - context.base_units,
                   base_prompt_tokens=context.base_units,
                   context_evidence=evidence(question["facts"], context.chunks, "A") if question["facts"] else None,
                   stop_reason=completion.get("stop_type"), timing=completion.get("timings"),
                   prompt_tokens=completion.get("tokens_evaluated"), output_tokens=completion.get("tokens_predicted"),
                   raw_response=completion.get("content", row.get("raw_response")))
        if condition == "G2" and row["context_evidence"]:
            row["oracle_fits"] = row["context_evidence"]["fact_recall"] == 1
    return row


def summary(rows):
    results = {}
    for condition in CONDITIONS:
        group = [r for r in rows if r["condition"] == condition]
        if not group:
            continue
        valid = [r for r in group if r.get("format_valid")]
        context = [r["context_evidence"]["fact_recall"] for r in group if r.get("context_evidence")]
        timing = [r["generation_and_context_ms"] for r in valid]
        speed = [r["timing"]["predicted_per_second"] for r in valid
                 if r.get("timing") and "predicted_per_second" in r["timing"]]
        refusals = [r for r in group if r["answerability"] == "unanswerable" or condition == "grounded-empty"]
        results[condition] = dict(total=len(group), valid_format=len(valid),
                                  errors=sum("error" in r for r in group),
                                  context_fact_recall=dict(n=len(context), mean=sum(context) / len(context)
                                                           if context else None),
                                  refusal=dict(n=len(refusals), correct=sum(r.get("status") == "insufficient"
                                                                           for r in refusals)),
                                  latency_ms=dict(n=len(timing), median=median(timing) if timing else None),
                                  generation_tokens_per_second=dict(n=len(speed), median=median(speed) if speed else None),
                                  **answer_rates(group))
    return results


def smoke(output, backend):
    docs = documents()
    bundle, _ = frozen_questions(QUESTIONS, docs)
    questions = {q["question_id"]: q for q in bundle["questions"]}
    index = BM25([chunk for key in ("one", "incident", "product")
                  for chunk in split_document(docs[key], ChunkConfig("C1", 64, 12))])
    generator = AnswerGenerator(backend)
    span = questions["q028"]["facts"][0]["A"][0][0]
    block = next(b for b in docs[span["document_id"]].blocks if b.id == span["utterance_ids"][0])
    questions["timecode-smoke"] = {
        "question_id": "timecode-smoke", "user_input":
            "Кто сказал, что уже видно несколько отмен подписки, и каков таймкод начала его реплики в секундах?",
        "answerability": "answerable", "reference_answer": f"{block.speaker_name}, {block.start_seconds} с по авторскому CSV.",
        "review_status": "codex_preliminary", "facts": questions["q028"]["facts"],
    }
    rows = []
    for qid, condition in (("q001", "G1-B"), ("q012", "G1-B"), ("q012", "grounded-empty"),
                           ("timecode-smoke", "G1-B")):
        q = questions[qid]
        start = perf_counter()
        hits = [] if condition == "grounded-empty" else index.search(q["user_input"], K)
        elapsed = (perf_counter() - start) * 1000
        row = record(generator, condition, q, hits)
        row["retrieval_ms"] = elapsed
        row["request_ms"] = elapsed + row["generation_and_context_ms"]
        rows.append(row)
    save(output, rows)
    if (any("error" in row for row in rows) or rows[0].get("status") != "answered"
            or not rows[0].get("citations")
            or any(row.get("status") != "insufficient" for row in rows[1:3])):
        raise SystemExit("ERROR: проверьте ответы локального RAG в smoke.json")


def experiment(args, backend):
    docs = documents()
    bundle, digest = frozen_questions(QUESTIONS, docs)
    protocol = read(args.archive / "protocol.json")
    if protocol["evidence_sha256"] != digest:
        raise ValueError("Сохранённая серия использовала другую версию эталона")
    questions = {q["question_id"]: q for q in bundle["questions"]}
    for qid, q in questions.items():
        if q["answerability"] == "answerable" and qid not in REFERENCE_EXCLUSIONS:
            q["review_status"] = "source_spans_reviewed"
    baseline = archived_hits(args.archive, "C1", "bm25", questions, ChunkConfig("C1", 64, 12))
    dense = archived_hits(args.archive, "C0", "dense", questions, ChunkConfig("C0", 64, 12))
    baseline.update(archived_hits(args.archive, "regression_baseline", "bm25", questions,
                                  ChunkConfig("C1", 64, 12)))
    dense.update(archived_hits(args.archive, "regression_selected", "dense", questions,
                               ChunkConfig("C0", 64, 12)))
    eligible = [qid for qid in questions if qid not in REFERENCE_EXCLUSIONS]
    subset = DIAGNOSTIC if args.subset == "diagnostic" else eligible
    args.output.mkdir(parents=True, exist_ok=True)
    props = backend.request("/props")
    manifest = dict(question_hash=digest, archive=str(args.archive), question_ids=eligible,
                    diagnostic_ids=list(DIAGNOSTIC), reference_exclusions=REFERENCE_EXCLUSIONS,
                    conditions=list(CONDITIONS), k=K, temperature=0, seed=42, max_answer_tokens=512,
                    context_limit=backend.context_limit, server=backend.base, model=props["model_path"],
                    build_info=props.get("build_info"), template_sha256=sha256(
                        props.get("chat_template", "").encode()).hexdigest(),
                    source_sha256={str(path): sha256(path.read_bytes()).hexdigest() for path in (
                        Path(__file__), Path("src/rag/answers.py"), args.archive / "C1/bm25/retrieval.json",
                        args.archive / "C0/dense/retrieval.json", args.archive / "C0/chunks.json",
                        args.archive / "C1/chunks.json", args.archive / "regression_baseline/bm25/retrieval.json",
                        args.archive / "regression_selected/dense/retrieval.json",
                        args.archive / "regression_baseline/chunks.json",
                        args.archive / "regression_selected/chunks.json")})
    path = args.output / "manifest.json"
    if path.exists():
        if read(path) != manifest:
            raise ValueError("Каталог уже содержит другую конфигурацию")
    else:
        save(path, manifest)
    generator = AnswerGenerator(backend)
    rows = []
    for qid in subset:
        q = questions[qid]
        for condition, hits in zip(CONDITIONS, ([], baseline[qid][0], dense[qid][0], oracle(q, docs), [])):
            path = args.output / f"{qid}_{condition}.json"
            previous = read(path) if path.exists() else {}
            if previous and ("error" not in previous or not args.retry_errors):
                rows.append(previous)
                continue
            row = record(generator, condition, q, hits)
            row["attempt"] = previous.get("attempt", 0) + 1
            if previous:
                row["prior_attempts"] = [*previous.get("prior_attempts", []),
                                         {k: v for k, v in previous.items() if k != "prior_attempts"}]
            checkpoint(path, row)
            rows.append(row)
    checkpoint(args.output / "answers.json", rows)
    checkpoint(args.output / "summary.json", summary(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--smoke", type=Path)
    parser.add_argument("--subset", choices=("diagnostic", "all"), default="diagnostic")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--retry-errors", action="store_true")
    args = parser.parse_args()
    if bool(args.smoke) == bool(args.output):
        parser.error("Укажите один из --smoke и --output")
    backend = LlamaServer(args.port)
    if args.smoke:
        smoke(args.smoke, backend)
    else:
        experiment(args, backend)
