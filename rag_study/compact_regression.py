"""Repack archived rankings at K=5, using the historical E5 proxy tokenizer."""
import argparse
from collections import Counter
from pathlib import Path
from statistics import mean

from transformers import AutoTokenizer

from rag_study.comparison import MODEL
from rag_study.corpus import documents
from rag_study.generation import K, QUESTIONS, ROOT, archived_hits, read
from rag_study.run import frozen_questions, save
from src.rag.answers import build_context, compact_message, compact_sources, user_message
from src.rag.evaluation import evidence
from src.rag.search import ChunkConfig


def run(root):
    docs = documents()
    bundle, digest = frozen_questions(QUESTIONS, docs)
    if read(root / "protocol.json")["evidence_sha256"] != digest:
        raise ValueError("Разные версии эталона и выдачи")
    questions = {q["question_id"]: q for q in bundle["questions"]}
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)

    def count(value, special=True):
        return len(tokenizer.encode(value, add_special_tokens=special, truncation=False, verbose=False))

    results = {}
    for left, right, method, mode in (("A", "B", "bm25", "C1"), ("C", "D", "dense", "C0")):
        for split, branch in (("diagnostic", mode), ("control", "regression_baseline" if mode == "C1"
                                                   else "regression_selected")):
            ranks = archived_hits(root, branch, method, questions, ChunkConfig(mode, 64, 12))
            for label, render in ((left, user_message), (right, compact_message)):
                rows = []
                for qid, (hits, comparable) in ranks.items():
                    if not comparable:
                        continue
                    q = questions[qid]
                    query, facts = q["user_input"], q["facts"]
                    context = build_context(hits, 512, count, lambda chosen: render(query, chosen))
                    chosen = context.chunks
                    for chunk in chosen:
                        doc = docs[chunk.document_id]
                        assert (doc.version, doc.source or doc.name, doc.text[chunk.start:chunk.end]) == (
                            chunk.version, chunk.name, chunk.text)
                        assert all(block in doc.blocks for block in chunk.blocks)
                    metadata = compact_sources(chosen)
                    if render is compact_message:
                        for sid, item in metadata.items():
                            chunk = context.sources[sid]
                            assert (item["t"], item["n"]) == (chunk.text, chunk.name)
                            for block in chunk.blocks:
                                if block.speaker is not None:
                                    interval = [max(block.start, chunk.start) - chunk.start,
                                                min(block.end, chunk.end) - chunk.start]
                                    assert any(entry[:2] == interval
                                               and item["s"][entry[2]] == (block.speaker, block.speaker_name)
                                               and entry[3:5] == [block.start_seconds, block.end_seconds]
                                               and (entry[5] if len(entry) > 5 else None) == block.uncertain
                                               and tuple(entry[6] if len(entry) > 6 else ()) == block.overlapping_speakers
                                               for entry in item["m"])
                    before = evidence(facts, [hit.chunk for hit in hits], "A")
                    after = evidence(facts, chosen, "A")
                    payload = sum(count(chunk.text, False) for chunk in chosen)
                    rows.append(dict(question_id=qid, before=before["fact_recall"], after=after["fact_recall"],
                                     before_facts=[f["state"] for f in before["facts"]],
                                     after_facts=[f["state"] for f in after["facts"]],
                                     kept=[c.id for c in chosen], excluded=context.exclusions,
                                     units=context.units, text_tokens=payload, overhead_tokens=context.units - payload,
                                     speaker_blocks=sum(b.speaker is not None for c in chosen for b in c.blocks),
                                     timed_blocks=sum(b.start_seconds is not None for c in chosen for b in c.blocks)))
                results[f"{label}-{split}"] = dict(n=len(rows), before=mean(r["before"] for r in rows),
                    after=mean(r["after"] for r in rows), chunks=mean(len(r["kept"]) for r in rows),
                    overhead=mean(r["overhead_tokens"] for r in rows),
                    timed_blocks=sum(r["timed_blocks"] for r in rows),
                    speaker_blocks=sum(r["speaker_blocks"] for r in rows),
                    exclusions=dict(Counter(reason for r in rows for _, reason in r["excluded"])), rows=rows)
    return dict(k=K, proxy="E5 encode, full user JSON with special tokens", budget=512,
                dataset_sha256=digest, results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--archive", type=Path, default=ROOT)
    args = parser.parse_args()
    save(args.output, run(args.archive))
