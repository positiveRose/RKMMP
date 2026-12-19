"""Compare context budgets on the same saved diagnostic ranking."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from rag_study.corpus import documents
from rag_study.run import context_cost, frozen_questions, means, numeric_evidence, read_chunks, save
from src.rag.answers import build_context, user_message
from src.rag.evaluation import evidence
from src.rag.search import Hit, WORDS


def profile(run, dataset, budgets):
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    bundle, digest = frozen_questions(dataset, documents())
    if (manifest["split"], manifest["corpus"], manifest["budget_units"], manifest["evaluation_hash"]) != (
            "diagnostic", "author", "word", digest):
        raise ValueError("Нужна зафиксированная диагностика на авторском корпусе в словном режиме")
    questions = {row["question_id"]: row for row in bundle["questions"]}
    chunks = read_chunks(run / "chunks.json")
    rows = json.loads((run / "retrieval.json").read_text(encoding="utf-8"))
    all_results = {}
    for budget in budgets:
        measurements = []
        for row in rows:
            if not row["comparable"]:
                continue
            question = questions[row["question_id"]]
            hits = [Hit(chunks[item["chunk_id"]], item["score"]) for item in row["hits"]]
            start = perf_counter()
            context = build_context(hits, budget, lambda value: len(WORDS.findall(value)),
                                    lambda chosen: user_message(question["user_input"], chosen))
            elapsed = (perf_counter() - start) * 1000
            measurements.append(dict(question_id=row["question_id"], ids=[c.id for c in context.chunks],
                                     units=context.units, skipped=context.skipped_ids, context_ms=elapsed,
                                     evidence=numeric_evidence(evidence(question["facts"], context.chunks, "A")),
                                     cost=context_cost(context, question["facts"], "A")))
        all_results[str(budget)] = dict(rows=measurements, n=len(measurements),
                                       evidence=means([m["evidence"] for m in measurements]),
                                       cost=means([m["cost"] for m in measurements]),
                                       context_median_ms=median([m["context_ms"] for m in measurements]))
    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("questions", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    save(args.output, profile(args.run, args.questions, (160, 200, 240)))
