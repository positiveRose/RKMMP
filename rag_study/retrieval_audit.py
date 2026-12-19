"""Replay archived evidence, then measure new queries against the same index."""
from rag_study.judge_embeddings import E5_PATH
import argparse
from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path
import re
import sqlite3
from statistics import mean, median
from time import perf_counter

from rag_study.corpus import documents
from rag_study.generation import QUESTIONS, ROOT, read
from rag_study.run import KS, frozen_questions, read_chunks, save
from src.rag.embeddings import E5, REVISION
from src.rag.evaluation import evidence, evidence_errors, ranking_metrics, reference_ids
from src.rag.search import BM25, Dense, Hit, rrf, tokens

from config import OUTPUTS

METHODS = ("bm25", "dense", "hybrid")
MODEL = E5_PATH
COMPACT = OUTPUTS / "rag_generation/context_regression_v2.json"
INTERROGATIVES = frozenset("кто что где куда откуда когда почему зачем как какой какая какое какие "
                           "какого какой каких каким какую сколько ли".split())


def load_cases(path):
    docs = documents()
    bundle, digest = frozen_questions(QUESTIONS, docs)
    spec = read(path)
    archive = read(ROOT / "protocol.json")
    if digest != spec["base_sha256"] or digest != archive["evidence_sha256"]:
        raise ValueError("Разные версии эталона и архива")
    for key, doc in docs.items():
        old = archive["documents"][key]
        if (doc.version, doc.file_hash, doc.text_hash) != (old["version"], old["file_hash"], old["text_hash"]):
            raise ValueError(f"Изменилась версия документа {key}")
    base = {q["question_id"]: q for q in bundle["questions"]}
    selected = [{**q, "category": q["answerability"], "group": qid}
                for qid, q in base.items() if qid not in spec["excluded"]]
    for i, (qid, category, query) in enumerate(spec["variants"], 1):
        selected.append({**base[qid], "question_id": f"v{i:03}", "group": qid,
                         "split": "variants", "category": category, "user_input": query})
    for qid, category, query, references, answer in spec["challenges"]:
        facts = []
        for ref in references:
            question, index = ref.split(":")
            facts.append(base[question]["facts"][int(index)])
        selected.append(dict(question_id=qid, group=qid, category=category, split="challenge",
                             user_input=query, reference_answer=answer, facts=facts,
                             answerability="partial" if category == "частично_ответимый" else "answerable"))
    return docs, base, spec, selected


def read_index(root, docs):
    chunks = read_chunks(root / "chunks.json")
    with sqlite3.connect((root / "index.sqlite").as_uri() + "?mode=ro&immutable=1", uri=True) as db:
        rows = list(db.execute("SELECT metadata,vectors FROM dense"))
    if len(rows) != 1:
        raise ValueError("Ожидалась одна архивная матрица")
    import json
    import numpy as np
    manifest, blob = rows[0]
    manifest = json.loads(manifest)
    document_versions = sorted([d.id, d.version] for d in docs.values())
    if (manifest["model"], manifest["revision"], manifest["dimension"], manifest["documents"]) != (
            E5.model_id, REVISION, E5.dimension, document_versions):
        raise ValueError("Матрица построена для другого корпуса или модели")
    if set(manifest["chunks"]) != chunks.keys() or len(manifest["chunks"]) != len(chunks):
        raise ValueError("Индекс и чанк-архив расходятся")
    for chunk in chunks.values():
        doc = docs[chunk.document_id]
        if ((chunk.version, chunk.name, chunk.text) !=
                (doc.version, doc.source or doc.name, doc.text[chunk.start:chunk.end])
                or any(block not in doc.blocks for block in chunk.blocks)):
            raise ValueError(f"Не совпала исходная цитата {chunk.id}")
    matrix = np.frombuffer(blob, dtype="<f4").reshape(len(chunks), E5.dimension)
    return chunks, Dense([chunks[key] for key in manifest["chunks"]], E5(MODEL, "cpu"), matrix)


def archive_runs(branch, method, base):
    rows = read(ROOT / branch / method / "retrieval.json")
    result = {}
    for row in rows:
        qid = row["question_id"]
        if qid in result or base[qid]["user_input"] != row["user_input"]:
            raise ValueError("Несовпадение текста вопросов архива")
        results = row["candidate_hits"]
        if [item["chunk_id"] for item in results[:10]] != row["retrieved_context_ids"][:10]:
            raise ValueError("Архив содержит несогласованные ранги")
        result[qid] = results
    return result


def rank_hits(value):
    return [{"chunk_id": hit.chunk.id, "score": hit.score} for hit in value]


def score(q, docs, chunks, output, rank_source, elapsed):
    facts = q["facts"]
    gold = reference_ids(facts, chunks.values(), "A")
    found = [chunks[hit["chunk_id"]] for hit in output]
    by_k = {}
    for k in KS:
        ids = [chunk.id for chunk in found[:k]]
        by_k[str(k)] = dict(ranking=ranking_metrics(ids, gold, k),
                            evidence=evidence(facts, found[:k], "A"),
                            returned=len(ids), unannotated=sum(key not in gold for key in ids))
    failures = []
    if facts:
        reasons = evidence_errors(facts, docs.values(), chunks.values(), found[:5], found[:5], "A")
        for i, detail in enumerate(by_k["5"]["evidence"]["facts"]):
            if detail["state"] == "full":
                continue
            fact = facts[i]
            position = next((rank for rank in range(6, len(found) + 1)
                             if evidence([fact], found[:rank], "A")["full_evidence"]), None)
            failures.append(dict(**detail, proof=fact["A"], first_full_rank=position,
                                 cause="rank_below_k" if position else reasons[i]["reason"]))
    applicable = bool(facts and gold)
    return dict(question_id=q["question_id"], group=q["group"], split=q["split"], category=q["category"],
                answerability=q["answerability"], user_input=q["user_input"], reference=q["reference_answer"],
                comparable=applicable, reference_context_ids=gold,
                retrieved_context_ids=[c.id for c in found[:10]], by_k=by_k, hits=output,
                rank_source=rank_source, search_ms=elapsed, errors_at_5=failures)


def overview(rows):
    tables = {}
    for split in ("diagnostic", "control", "variants", "challenge"):
        subset = [row for row in rows if row["split"] == split]
        tables[split] = {}
        for k in KS:
            usable = [row["by_k"][str(k)] for row in subset if row["comparable"]]
            groups = {}
            for row in subset:
                if row["comparable"]:
                    groups.setdefault(row["group"], []).append(row["by_k"][str(k)])
            if usable:
                def macro(section, key):
                    return mean(mean(m[section][key] for m in group) for group in groups.values())
                tables[split][str(k)] = dict(n=len(usable), groups=len(groups),
                    ranking={key: macro("ranking", key) for key in usable[0]["ranking"]},
                    facts=macro("evidence", "fact_recall"), complete=macro("evidence", "full_evidence"),
                    absolute_facts=sum(f["state"] == "full" for m in usable for f in m["evidence"]["facts"]),
                    complete_questions=sum(m["evidence"]["full_evidence"] for m in usable))
    timings = [row["search_ms"] for row in rows if row["search_ms"] is not None]
    return dict(tables=tables, fresh_latency_n=len(timings),
                fresh_latency_median_ms=median(timings) if timings else None)


def audit_display(chunks_by_branch, base):
    archived = read(COMPACT)
    results = {}
    for label, branch, method in (("B", "C1", "bm25"), ("D", "C0", "dense")):
        for split, control in (("diagnostic", "regression_baseline" if label == "B" else "regression_selected"),
                               ("control", "regression_baseline" if label == "B" else "regression_selected")):
            ranks = archive_runs(branch if split == "diagnostic" else control, method, base)
            chunks = chunks_by_branch[branch]
            items = []
            for row in archived["results"][f"{label}-{split}"]["rows"]:
                qid = row["question_id"]
                all_ids = [hit["chunk_id"] for hit in ranks[qid][:5]]
                if not set(row["kept"]) <= set(all_ids):
                    raise ValueError("Контекст содержит чанк вне выдачи")
                facts = base[qid]["facts"]
                before = evidence(facts, [chunks[key] for key in all_ids], "A")
                if before["fact_recall"] != row["before"]:
                    raise ValueError("Повторная сверка доказательств расходится с архивом")
                items.append(dict(question_id=qid, shown_ids=all_ids, kept_ids=row["kept"],
                                  before=before["fact_recall"], compact=row["after"], shown=before["fact_recall"],
                                  restored=sum(a == "full" and b != "full"
                                               for a, b in zip(row["before_facts"], row["after_facts"]))))
            results[f"{label}-{split}"] = dict(n=len(items), shown=mean(i["shown"] for i in items),
                compact=mean(i["compact"] for i in items), restored=sum(i["restored"] for i in items), rows=items)
    return results


def review_table(path, docs, base, spec, selected):
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(["ID", "Вопрос", "Необходимый факт", "Документ", "Цитата", "Таймкод", "Статус проверки"])
        cases = list(base.values()) + [q for q in selected if q["split"] == "challenge"]
        for q in cases:
            qid = q["question_id"]
            status = spec["excluded"].get(qid, "Предварительно, требуется проверка человеком")
            if not q["facts"]:
                writer.writerow([qid, q["user_input"], q["reference_answer"], "", "", "", status])
            for fact in q["facts"]:
                for choice, alternative in enumerate(fact["A"], 1):
                    for span in alternative:
                        doc = docs[span["document_id"]]
                        blocks = [b for b in doc.blocks if b.id in span["utterance_ids"]]
                        time = ", ".join(f"{b.start_seconds:.3f}–{b.end_seconds:.3f} с"
                                         for b in blocks if b.start_seconds is not None)
                        writer.writerow([qid, q["user_input"], f"{fact['fact']} (вариант {choice})",
                                         doc.name, span["text"], time, status])


def audit(spec_path, output):
    docs, base, spec, cases = load_cases(spec_path)
    corpus = {key: docs[key] for key in ("one", "incident", "product")}
    output.mkdir(parents=True, exist_ok=True)
    # Freeze all question texts and evidence in a compact artifact before ranking.
    save(output / "evaluation.json", dict(spec=spec, protocol_hash=sha256(spec_path.read_bytes()).hexdigest(),
                                          questions=cases))
    review_table(output / "manual_review.tsv", docs, base, spec, cases)
    c1, dense = read_index(ROOT / "C1", corpus)
    c0 = read_chunks(ROOT / "C0/chunks.json")
    archived = {name: archive_runs("C1", name, base) for name in METHODS}
    archived["bm25"].update(archive_runs("regression_baseline", "bm25", base))
    old_dense = archive_runs("C0", "dense", base) | archive_runs("regression_selected", "dense", base)
    lexical = BM25(c1.values())
    dense.search("Проверка локального поиска", 1)
    result = {name: [] for name in (*METHODS, "dense-c0")}
    for q in cases:
        qid, query = q["question_id"], q["user_input"]
        hits = {}
        times = {}
        for name, engine in (("bm25", lexical), ("dense", dense)):
            if qid in archived[name]:
                hits[name] = [Hit(c1[r["chunk_id"]], r["score"]) for r in archived[name][qid]]
            else:
                started = perf_counter()
                hits[name] = engine.search(query, 20)
                times[name] = (perf_counter() - started) * 1000
        if qid in archived["hybrid"]:
            hits["hybrid"] = [Hit(c1[r["chunk_id"]], r["score"]) for r in archived["hybrid"][qid]]
        else:
            started = perf_counter()
            hits["hybrid"] = rrf((hits["bm25"], hits["dense"]), len(c1))
            if "bm25" in times and "dense" in times:
                times["hybrid"] = (perf_counter() - started) * 1000 + times["bm25"] + times["dense"]
        for name in METHODS:
            archive_source = "archive" if qid in archived[name] else "fresh"
            result[name].append(score(q, corpus, c1, rank_hits(hits[name]), archive_source, times.get(name)))
        if qid in old_dense:
            result["dense-c0"].append(score(q, corpus, c0, old_dense[qid], "archive", None))
    for name, rows in result.items():
        save(output / f"{name}_ranks.json", rows)
    save(output / "overview.json", {name: overview(rows) for name, rows in result.items()})
    save(output / "display.json", audit_display({"C1": c1, "C0": c0}, base))


def lexical_ablation(spec_path, output):
    """Isolate query-only removal of interrogative pronouns, adverbs and ли."""
    docs, _, _, cases = load_cases(spec_path)
    corpus = {key: docs[key] for key in ("one", "incident", "product")}
    chunks = read_chunks(ROOT / "C1/chunks.json")
    previous = {row["question_id"]: row for row in read(output / "bm25_ranks.json")}
    lexical = BM25(chunks.values())
    comparisons = []
    for q in cases:
        query = q["user_input"]
        row = previous[q["question_id"]]
        if [hit.chunk.id for hit in lexical.search(query, 20)] != [h["chunk_id"] for h in row["hits"]]:
            raise ValueError(f'Активный BM25 расходится с baseline: {q["question_id"]}')
        start = perf_counter()
        terms = tokens(query)
        retained = [term for term in terms if term not in INTERROGATIVES]
        use_filtered = any(lexical.postings.get(term) for term in retained)
        hits = lexical.search(" ".join(retained) if use_filtered else query, 20)
        item = score(q, corpus, chunks, rank_hits(hits), "query_interrogatives_ablation",
                     (perf_counter() - start) * 1000)
        item["removed_query_terms"] = sorted(set(terms) & INTERROGATIVES) if use_filtered else []
        comparisons.append(item)
    save(output / "bm25-ablation_ranks.json", comparisons)
    save(output / "lexical_ablation.json", dict(terms=sorted(INTERROGATIVES), overview=overview(comparisons)))


def technical_ablation(spec_path, output):
    """Try corpus-derived aliases only for standalone Latin query tokens."""
    docs, _, _, cases = load_cases(spec_path)
    corpus = {key: docs[key] for key in ("one", "incident", "product")}
    chunks = read_chunks(ROOT / "C1/chunks.json")
    lexical = BM25(chunks.values())
    aliases = {}
    for term in sorted(lexical.postings):
        if match := re.fullmatch(r"([a-z]{2,})-[а-яё]+", term):
            aliases.setdefault(match[1], []).append(term)
    comparisons = []
    for q in cases:
        start = perf_counter()
        original = q["user_input"]
        added = sorted({alias for term in tokens(original) for alias in aliases.get(term, ())})
        hits = lexical.search(" ".join([original, *added]), 20)
        item = score(q, corpus, chunks, rank_hits(hits), "mixed_script_aliases_ablation",
                     (perf_counter() - start) * 1000)
        item["added_query_terms"] = added
        comparisons.append(item)
    save(output / "bm25-technical_ranks.json", comparisons)
    save(output / "technical_ablation.json", dict(aliases=aliases, overview=overview(comparisons)))


def full_facts(row):
    return {i for i, fact in enumerate(row["by_k"]["5"]["evidence"]["facts"]) if fact["state"] == "full"}


def differences(left, right):
    changed = {}
    for before, after in zip(left, right, strict=True):
        a, b = full_facts(before), full_facts(after)
        key = after["question_id"]
        changed[key] = dict(group=after["group"], before=len(a), after=len(b),
                            gained=sorted(b - a), lost=sorted(a - b))
    return dict(improved=[qid for qid, item in changed.items() if item["after"] > item["before"]],
                regressed=[qid for qid, item in changed.items() if item["after"] < item["before"]],
                unchanged=[qid for qid, item in changed.items() if item["after"] == item["before"]],
                gained=sum(len(item["gained"]) for item in changed.values()),
                lost=sum(len(item["lost"]) for item in changed.values()), cases=changed)


def comparison_report(output):
    methods = {path.stem.removesuffix("_ranks"): read(path) for path in output.glob("*_ranks.json")}
    baseline = {r["question_id"]: r for r in methods["bm25"]}
    comparisons, robustness, negatives = {}, {}, {}
    for name, rows in methods.items():
        comparisons[name] = {}
        for split in ("diagnostic", "control", "variants", "challenge"):
            group = [r for r in rows if r["split"] == split and r["comparable"]]
            if group:
                comparisons[name][split] = differences([baseline[r["question_id"]] for r in group], group)
        variant_rows = [r for r in rows if r["split"] == "variants"]
        if variant_rows:
            original = {r["question_id"]: r for r in rows}
            categories = {"all": variant_rows}
            for row in variant_rows:
                categories.setdefault(row["category"], []).append(row)
            robustness[name] = {}
            for label, subset in categories.items():
                groups = {}
                for row in subset:
                    groups.setdefault(row["group"], []).append(row)
                base = [original[v["group"]] for v in subset]
                robustness[name][label] = dict(n=len(subset), groups=len(groups),
                    facts=mean(mean(r["by_k"]["5"]["evidence"]["fact_recall"] for r in group)
                               for group in groups.values()),
                    groups_with_regression=sorted({b["group"] for a, b in zip(base, subset, strict=True)
                                                   if len(full_facts(b)) < len(full_facts(a))}),
                    **differences(base, subset))
        groups = {}
        for row in rows:
            if row["split"] == "challenge" or not row["comparable"]:
                groups.setdefault(row["category"], []).append(row)
        negatives[name] = {}
        for category, group in groups.items():
            negatives[name][category] = dict(n=len(group),
                nonempty=sum(r["by_k"]["5"]["returned"] > 0 for r in group),
                returned=sum(r["by_k"]["5"]["returned"] for r in group),
                unsupported=sum(r["by_k"]["5"]["unannotated"] for r in group) if category != "ambiguous" else None,
                only_unsupported=sum(r["by_k"]["5"]["returned"] == r["by_k"]["5"]["unannotated"] > 0
                                     for r in group) if category != "ambiguous" else None,
                missing_facts=sum(len(r["errors_at_5"]) for r in group),
                causes=dict(Counter(f["cause"] for r in group for f in r["errors_at_5"])))
    save(output / "comparisons.json", dict(changes_against_bm25=comparisons, variants=robustness,
                                           negative=negatives))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cases", type=Path)
    parser.add_argument("output", type=Path)
    choices = parser.add_mutually_exclusive_group()
    choices.add_argument("--lexical-ablation", action="store_true")
    choices.add_argument("--technical-ablation", action="store_true")
    choices.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        comparison_report(args.output)
    elif args.lexical_ablation:
        lexical_ablation(args.cases, args.output)
    elif args.technical_ablation:
        technical_ablation(args.cases, args.output)
    else:
        audit(args.cases, args.output)
