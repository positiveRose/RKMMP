"""Score saved retrieval runs and probe the installed ID-based metrics."""
import argparse
import asyncio
from collections import Counter
import json
from pathlib import Path
import os
from statistics import mean

from rag_study.ragas_adapter import ID_CLASSES, aggregates, measure, require_version, retrieval
from rag_study.run import save

from config import OUTPUTS

OLD = OUTPUTS / "rag/diagnostic_bm25_c1_64_12/retrieval.json"
BASELINE = OUTPUTS / "study-judge-baseline/results.json"


async def main(root):
    os.environ.update(RAGAS_DO_NOT_TRACK="true", LANGCHAIN_TRACING_V2="false",
                      LANGCHAIN_TRACING="false", LANGSMITH_TRACING="false", OTEL_SDK_DISABLED="true")
    require_version()
    from ragas.dataset_schema import SingleTurnSample
    from ragas.metrics import IDBasedContextPrecision, IDBasedContextRecall

    output = root / "ragas"
    output.mkdir()
    probes = dict(ordinary=(["a", "x"], ["a", "b"]), duplicate_retrieved=(["a", "a", "x"], ["a", "b"]),
                  duplicate_reference=(["a", "x"], ["a", "a", "b"]), empty_retrieval=([], ["a"]),
                  empty_reference=(["a"], []), both_empty=([], []), short_top10=(["a"], ["a"]),
                  two_relevant_chunks=(["a", "b", "x"], ["a", "b", "c"]),
                  one_fact_two_chunks=(["a"], ["a", "b"]))
    results = {}
    for key, (hits, gold) in probes.items():
        sample = SingleTurnSample(retrieved_context_ids=hits, reference_context_ids=gold)
        results[key] = dict(retrieved=hits, gold=gold,
                            precision=await measure(IDBasedContextPrecision(), sample),
                            recall=await measure(IDBasedContextRecall(), sample))
    save(output / "edge_cases.json", results)
    old = json.loads(OLD.read_bytes())
    for path in sorted(root.glob("*/*/retrieval.json")):
        rows = json.loads(path.read_bytes())
        signature = lambda data: [(r["question_id"], r["comparable"], r["reference_context_ids"],
                                   r["retrieved_context_ids"]) for r in data]
        if path.parent.parent.name == "C1" and path.parent.name == "bm25" and signature(rows) == signature(old):
            payload = json.loads(BASELINE.read_bytes())
            assert payload["version"] == "0.4.4" and payload["status"] == "scored"
            by_id = {r["question_id"]: r for r in rows if r["comparable"]}
            assert len(payload["rows"]) == len(by_id)*4
            for record in payload["rows"]:
                item = by_id[record["question_id"]]
                assert record["retrieved_context_ids"] == item["retrieved_context_ids"][:record["k"]]
                assert record["reference_context_ids"] == item["reference_context_ids"]
            payload["reused_from"] = str(BASELINE)
        else:
            scored, manifest = await retrieval(rows)
            payload = dict(version="0.4.4", status="scored", **manifest, rows=scored,
                           aggregate=aggregates(scored, ID_CLASSES))
        payload["excluded"] = dict(Counter(r["answerability"] if r["answerability"] != "answerable"
                                           else "no_reference_ids_or_source_facts"
                                           for r in rows if not r["comparable"]))
        fixed_k_delta = []
        for record in payload["rows"]:
            hits, gold = map(set, (record["retrieved_context_ids"], record["reference_context_ids"]))
            common = len(hits & gold)
            recall = record[ID_CLASSES[1]]
            precision = record[ID_CLASSES[0]]
            assert recall["status"] == "scored" and abs(recall["value"] - common / len(gold)) < 1e-12
            if hits:
                assert precision["status"] == "scored" and abs(precision["value"] - common / len(hits)) < 1e-12
                if precision["value"] != common / record["k"]:
                    fixed_k_delta.append((record["question_id"], record["k"]))
        payload["fixed_k_precision_differences"] = fixed_k_delta
        save(output / f"{path.parent.parent.name}_{path.parent.name}.json", payload)


async def audit(root, method=None):
    """Recalculate actual RAGAS metrics for the v3 inclusion rules and new ranks."""
    require_version()
    from ragas.dataset_schema import SingleTurnSample
    from ragas.metrics import IDBasedContextPrecision, IDBasedContextRecall

    probes = {}
    for label, (hits, gold) in {
        "short_top5": (["x"], ["x", "y"]),
        "duplicates": (["x", "x", "z"], ["x", "y", "y"]),
        "empty_retrieval": ([], ["x"]),
        "empty_gold": (["x"], []),
    }.items():
        sample = SingleTurnSample(retrieved_context_ids=hits, reference_context_ids=gold)
        probes[label] = dict(zip(ID_CLASSES, [await measure(IDBasedContextPrecision(), sample),
                                             await measure(IDBasedContextRecall(), sample)]))
    probe_file = root / "ragas_edge_cases.json"
    if not probe_file.exists():
        save(probe_file, probes)
    paths = [root / f"{method}_ranks.json"] if method else sorted(root.glob("*_ranks.json"))
    for path in paths:
        rows = json.loads(path.read_bytes())
        evaluated, config = await retrieval(rows)
        lookup = {row["question_id"]: row for row in rows}
        groups = {}
        discrepancies = []
        for result in evaluated:
            row = lookup[result["question_id"]]
            k = str(result["k"])
            scopes = groups.setdefault(row["split"], {})
            scopes.setdefault(k, []).append(result)
            precision = result[ID_CLASSES[0]]
            fixed_k = row["by_k"][k]["ranking"]["precision"]
            if precision["status"] == "scored" and precision["value"] != fixed_k:
                discrepancies.append(dict(id=result["question_id"], k=result["k"],
                                          fixed_k=fixed_k, ragas=precision["value"]))
        summary = {}
        for split, scopes in groups.items():
            summary[split] = {}
            for k, members in scopes.items():
                stats = {}
                for name in ID_CLASSES:
                    by_group = {}
                    for member in members:
                        if member[name]["status"] == "scored":
                            key = lookup[member["question_id"]]["group"]
                            by_group.setdefault(key, []).append(member[name]["value"])
                    statuses = Counter(member[name]["status"] for member in members)
                    stats[name] = dict(eligible=len(members), groups=len(by_group),
                                       mean=mean(map(mean, by_group.values())) if by_group else None,
                                       statuses=dict(statuses))
                summary[split][k] = stats
        excluded = Counter(f'{row["split"]}:{row["answerability"]}' for row in rows if not row["comparable"])
        save(root / f"{path.stem.removesuffix('_ranks')}_ragas.json",
             dict(version="0.4.4", **config, rows=evaluated, aggregate=summary,
                  excluded=dict(excluded), fixed_k_precision_differences=discrepancies))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--method")
    args = parser.parse_args()
    asyncio.run(audit(args.experiment, args.method) if args.audit else main(args.experiment))
