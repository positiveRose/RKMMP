"""Analyze archived ranks without rerunning embedding inference."""
from collections import Counter
import json
from pathlib import Path
from statistics import mean
import sys

from transformers import AutoTokenizer

from rag_study.run import KS, read_chunks, save
from src.rag.answers import build_context, user_message
from src.rag.evaluation import evidence, same_source
from src.rag.search import Hit
from rag_study.comparison import ARCHIVE, MODEL


def read(path):
    return json.loads(path.read_bytes())


def states(result):
    return {i for i, fact in enumerate(result["facts"]) if fact["state"] == "full"}


def compact(query, chunks):
    return json.dumps([query, [[i, c.text] for i, c in enumerate(chunks, 1)]],
                      ensure_ascii=False)


def cost(tokenizer, chunks, facts, corpus):
    spans = [s for f in facts for option in f[corpus] for s in option]
    seen = set()
    outside = repeated = total = 0
    for chunk in chunks:
        offsets = tokenizer(chunk.text, add_special_tokens=False, return_offsets_mapping=True,
                            truncation=False, verbose=False).offset_mapping
        for start, end in offsets:
            left, right = start + chunk.start, end + chunk.start
            key = chunk.document_id, chunk.version, left, right
            total += 1
            repeated += key in seen
            seen.add(key)
            outside += not any(same_source(chunk, span) and left < span["end"]
                               and right > span["start"] for span in spans)
    return dict(passage_tokens=total, outside_evidence_spans=outside, repeated_source_offsets=repeated)


def investigate(root):
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    count = lambda text: len(tokenizer.encode(text, truncation=False, verbose=False))
    gold = {r["question_id"]: r for r in read(ARCHIVE / "evidence_v2/questions.json")["questions"]}
    output = root / "analysis"
    output.mkdir()
    sensitivity, collected = {}, {}
    for path in sorted(root.glob("*/*/retrieval.json")):
        label = f"{path.parent.parent.name}_{path.parent.name}"
        chunks = read_chunks(path.parent.parent / "chunks.json")
        corpus = "B" if label.startswith("paired_b") else "A"
        collected[label] = {}
        budget_rows = []
        for row in read(path):
            qid = row["question_id"]
            facts = gold[qid]["facts"]
            hits = [Hit(chunks[h["chunk_id"]], h["score"]) for h in row["candidate_hits"]]
            all_chunks = list(chunks.values())
            got = []
            for n in range(1, len(hits) + 1):
                got.append(states(evidence(facts, [h.chunk for h in hits[:n]], corpus)) if facts else set())
            token_context = [chunks[key] for key in row["token_budgets"]["10"]["kept"]]
            budget_evidence = evidence(facts, token_context, corpus)
            details = []
            for i, fact in enumerate(facts):
                position = next((n for n, result in enumerate(got, 1) if i in result), None)
                indexed = i in states(evidence(facts, all_chunks, corpus))
                if not fact[corpus]:
                    stage = "source_absent_or_distorted"
                elif row["causes"][i]["reason"] in ("source_missing_or_wrong_version", "loader_text_mismatch"):
                    stage = row["causes"][i]["reason"]
                elif not indexed:
                    stage = "chunking"
                elif position is None:
                    stage = "outside_candidates"
                elif position > 10:
                    stage = "rank_below_top10"
                elif i not in states(budget_evidence):
                    stage = "budget"
                else:
                    stage = "available"
                details.append(dict(fact=fact["fact"], evidence=fact[corpus], indexed=indexed,
                                    first_full_prefix=position, stage=stage))
            collected[label][qid] = dict(row=row, facts=details)
            per_k = {}
            for k in KS:
                contexts = {}
                for name, limit, render in (("current512", 512, user_message),
                                            ("current1024", 1024, user_message),
                                            ("compact512", 512, compact)):
                    ctx = build_context(hits[:k], limit, count, lambda chosen: render(row["user_input"], chosen))
                    contexts[name] = dict(units=ctx.units, kept=[c.id for c in ctx.chunks],
                                          evidence=evidence(facts, ctx.chunks, corpus),
                                          **cost(tokenizer, ctx.chunks, facts, corpus))
                assert contexts["current512"]["kept"] == row["token_budgets"][str(k)]["kept"]
                per_k[str(k)] = contexts
            budget_rows.append(dict(question_id=qid, comparable=row["comparable"], by_k=per_k))
        save(output / f"{label}_budget.json", budget_rows)
        sensitivity[label] = {
            k: {name: {metric: mean(r["by_k"][k][name]["evidence"][metric]
                                    for r in budget_rows if r["comparable"])
                       for metric in ("fact_recall", "full_evidence")}
                for name in ("current512", "current1024", "compact512")}
            for k in map(str, KS)}
    save(output / "budget_sensitivity.json", sensitivity)
    deltas = {}
    for mode in ("C0", "C1"):
        baseline = collected[f"{mode}_bm25"]
        for method in ("dense", "hybrid"):
            test = collected[f"{mode}_{method}"]
            questions = {}
            for qid, base in baseline.items():
                changed = test[qid]
                if not (base["row"]["comparable"] and changed["row"]["comparable"]):
                    continue
                a = states(base["row"]["by_k"]["10"]["evidence"])
                b = states(changed["row"]["by_k"]["10"]["evidence"])
                facts = [dict(fact=old["fact"], evidence=old["evidence"], bm25=old, comparison=new)
                         for old, new in zip(base["facts"], changed["facts"])]
                before = base["row"]["by_k"]["10"]["ranking"]
                after = changed["row"]["by_k"]["10"]["ranking"]
                questions[qid] = dict(query=base["row"]["user_input"], recovered=sorted(b-a),
                                      lost=sorted(a-b), before=sorted(a), after=sorted(b),
                                      retrieval_delta={k: after[k]-before[k] for k in ("mrr", "ndcg")},
                                      facts=facts)
            save(output / f"{mode}_{method}_fact_deltas.json", questions)
            deltas[f"{mode}_{method}"] = dict(
                counts=dict(Counter("improved" if len(r["after"]) > len(r["before"])
                                    else "worsened" if len(r["after"]) < len(r["before"])
                                    else "unchanged_count" for r in questions.values())),
                recovered=sum(len(r["recovered"]) for r in questions.values()),
                lost=sum(len(r["lost"]) for r in questions.values()),
                mrr_delta=mean(r["retrieval_delta"]["mrr"] for r in questions.values()),
                ndcg_delta=mean(r["retrieval_delta"]["ndcg"] for r in questions.values()))
    save(output / "fact_delta_summary.json", deltas)
    paired = {}
    for method in ("bm25", "dense", "hybrid"):
        a = collected[f"paired_a_{method}"]
        b = collected[f"paired_b_{method}"]
        shared = [qid for qid in a if a[qid]["row"]["comparable"] and b[qid]["row"]["comparable"]]
        paired[method] = dict(shared=shared, source_unavailable=[qid for qid in a
                              if a[qid]["row"]["comparable"] and not b[qid]["row"]["source_facts_available"]])
        for k in map(str, KS):
            paired[method][k] = [
                dict(mrr=mean(side[q]["row"]["by_k"][k]["ranking"]["mrr"] for q in shared),
                     fact_recall=mean(side[q]["row"]["by_k"][k]["evidence"]["fact_recall"] for q in shared))
                for side in (a, b)]
    save(output / "paired_common.json", paired)
    diagnostics = {}
    for label, rows in collected.items():
        subset = [r for r in rows.values() if r["row"]["comparable"]]
        diagnostics[label] = dict(
            candidate_recall=mean(r["row"]["candidate_evidence"]["fact_recall"] for r in subset),
            top10_recall=mean(r["row"]["by_k"]["10"]["evidence"]["fact_recall"] for r in subset),
            context_recall=mean(r["row"]["token_budgets"]["10"]["evidence"]["fact_recall"] for r in subset),
            causes=dict(Counter(f["stage"] for r in subset for f in r["facts"])),
            questions={qid: dict(facts=r["facts"], filter=None) for qid, r in rows.items()})
    save(output / "localization.json", diagnostics)


if __name__ == "__main__":
    investigate(Path(sys.argv[1]))
