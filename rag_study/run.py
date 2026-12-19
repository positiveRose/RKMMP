"""Reproducible retrieval benchmark; vector models are enabled explicitly."""
import argparse
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import shutil
from statistics import median, quantiles
from tempfile import TemporaryDirectory
from time import perf_counter
import tracemalloc

from rag_study.corpus import documents
from src.rag.answers import build_context, user_message
from src.rag.documents import Block
from src.rag.evaluation import evidence, evidence_errors, ranking_metrics, reference_ids, same_source
from src.rag.search import BM25, Chunk, ChunkConfig, Hybrid, WORDS, split_document
from src.rag.store import Store

KS = (1, 3, 5, 10)


def save(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def read_chunks(path):
    rows = json.loads(path.read_text(encoding="utf-8"))
    chunks = {}
    for row in rows:
        blocks = tuple(Block(**{**block, "overlapping_speakers": tuple(block.get("overlapping_speakers", ()))})
                       for block in row.pop("blocks"))
        row["config"] = ChunkConfig(**row["config"])
        chunk = Chunk(**row, blocks=blocks)
        chunks[chunk.id] = chunk
    return chunks


def frozen_questions(path, docs):
    raw = path.read_bytes()
    expected = path.with_suffix(".sha256").read_text(encoding="ascii").strip()
    if sha256(raw).hexdigest() != expected:
        raise ValueError("Хеш набора вопросов изменился")
    bundle = json.loads(raw)
    for key, doc in docs.items():
        entry = bundle["documents"][key]
        if (entry["file_hash"], entry["text_hash"]) != (doc.file_hash, doc.text_hash):
            raise ValueError(f"Исходный документ изменился: {key}")
    return bundle, expected


def context_cost(context, facts, corpus):
    spans = [s for item in facts for alternative in item[corpus] for s in alternative]
    seen = set()
    off = 0
    repeats = 0
    for chunk in context.chunks:
        for word in WORDS.finditer(chunk.text):
            begin, end = chunk.start + word.start(), chunk.start + word.end()
            key = (chunk.document_id, chunk.version, begin, end)
            repeats += key in seen
            seen.add(key)
            off += not any(same_source(chunk, span) and begin < span["end"]
                           and end > span["start"] for span in spans)
    return dict(words_outside_annotated_spans=off, repeated_words=repeats,
                source_blocks=sum(len(c.blocks) for c in context.chunks),
                source_blocks_split=sum(b.start < c.start or b.end > c.end
                                        for c in context.chunks for b in c.blocks),
                speaker_blocks=sum(b.speaker is not None for c in context.chunks for b in c.blocks),
                timed_blocks=sum(b.start_seconds is not None for c in context.chunks for b in c.blocks))


def measurement(rows, field):
    values = [row[field] for row in rows]
    return dict(n=len(values), median=median(values),
                p95=quantiles(values, n=20, method="inclusive")[-1] if len(values) >= 2 else None)


def means(items):
    items = [item for item in items if item is not None]
    return {key: sum(item[key] for item in items) / len(items)
            for key in items[0]} if items else None


def summary(rows):
    groups = {"all": rows}
    for row in rows:
        groups.setdefault(row["kind"], []).append(row)
    result = {}
    for kind, subset in groups.items():
        result[kind] = dict(
            questions=len(subset), unanswerable=sum(r["answerability"] == "unanswerable" for r in subset),
            ambiguous=sum(r["answerability"] == "ambiguous" for r in subset),
            excluded_no_gold=sum(r["answerability"] == "answerable" and not r["comparable"] for r in subset),
            eligible=sum(r["comparable"] for r in subset),
            ranking={str(k): means([r["by_k"][str(k)]["ranking"] for r in subset]) for k in KS},
            evidence={str(k): means([r["by_k"][str(k)]["evidence_summary"] for r in subset
                                    if r["comparable"]]) for k in KS},
            end_to_end_evidence={str(k): means([r["by_k"][str(k)]["evidence_summary"] for r in subset])
                                 for k in KS},
            context=means([r["budget_evidence_summary"] for r in subset if r["comparable"]]),
            context_cost=means([r["context_cost"] for r in subset if r["comparable"]]),
            context_units=means([{"units": r["context_units"]} for r in subset if r["comparable"]]),
            search_ms=measurement(subset, "search_ms"), context_ms=measurement(subset, "context_ms"),
            response_ms=measurement(subset, "response_ms"),
            unanswerable_with_results=sum(bool(r["hits"]) for r in subset
                                          if r["answerability"] == "unanswerable"))
    return result


def numeric_evidence(value):
    return {key: value[key] for key in ("fact_recall", "full_evidence", "any_evidence")} if value else None


def assess(question, docs, chunks, retriever, corpus, budget, count):
    began = perf_counter()
    hits = retriever.search(question["user_input"], max(KS))
    searched = perf_counter()
    context = build_context(hits, budget, count, lambda chosen: user_message(question["user_input"], chosen))
    contextualized = perf_counter()
    selected = [hit.chunk for hit in hits]
    ids = [chunk.id for chunk in selected]
    facts = question["facts"]
    gold = reference_ids(facts, chunks, corpus)
    by_k = {}
    available = bool(facts) and all(fact[corpus] for fact in facts)
    for k in KS:
        result = evidence(facts, selected[:k], corpus)
        by_k[str(k)] = dict(ranking=ranking_metrics(ids, gold, k) if available else None,
                            evidence=result, evidence_summary=numeric_evidence(result))
    budget_evidence = evidence(facts, context.chunks, corpus)
    return dict(question_id=question["question_id"], kind=question["kind"],
                user_input=question["user_input"], answerability=question["answerability"],
                comparable=bool(gold) and available, source_facts_available=available,
                reference_context_ids=gold, retrieved_context_ids=ids, by_k=by_k,
                hits=[{"chunk_id": hit.chunk.id, "score": hit.score} for hit in hits],
                budget_context_ids=[c.id for c in context.chunks], context_units=context.units,
                budget_skipped_ids=list(context.skipped_ids), budget_evidence=budget_evidence,
                budget_evidence_summary=numeric_evidence(budget_evidence),
                context_cost=context_cost(context, facts, corpus),
                causes=evidence_errors(facts, docs, chunks, selected, context.chunks, corpus),
                search_ms=(searched - began) * 1000, context_ms=(contextualized - searched) * 1000,
                response_ms=(contextualized - began) * 1000)


def package_versions():
    result = {}
    for name in ("numpy", "torch", "transformers", "sentence-transformers", "python-docx",
                 "ragas", "streamlit", "huggingface-hub", "safetensors", "llama-cpp-python", "pip"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    import sqlite3
    return dict(python=platform.python_version(), sqlite=sqlite3.sqlite_version, packages=result)


def run(args):
    started = perf_counter()
    docs = documents()
    bundle, digest = frozen_questions(args.questions, docs)
    loaded = perf_counter()
    corpus = "B" if args.corpus == "paired-b" else "A"
    keys = {"author": ("one", "incident", "product"), "paired-a": ("one",),
            "paired-b": ("asr",)}[args.corpus]
    chosen = tuple(docs[key] for key in keys)
    rows = [row for row in bundle["questions"] if row["split"] == args.split
            and (args.corpus == "author" or row["paired"])]
    provider = None
    if args.e5:
        from src.rag.embeddings import E5
        provider = E5(args.e5, args.device)
    model_ms = (perf_counter() - loaded) * 1000 if provider else None
    if args.method in ("dense", "hybrid") and provider is None:
        raise ValueError("Для этого метода нужен локальный снимок E5")
    version_tag = f"e5-offset-v1:{provider.revision}" if args.units == "e5" and provider else "word-v1"
    if args.units == "e5" and provider is None:
        raise ValueError("Для токенного разбиения нужен E5")
    config = ChunkConfig(args.chunk, args.size, args.overlap, version_tag)
    chunk_start = perf_counter()
    chunks = [c for doc in chosen for c in split_document(
        doc, config, provider.offsets if args.units == "e5" else None)]
    chunk_end = perf_counter()
    args.output.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(prefix="rag-study-") as temp:
        path = Path(temp) / "index.sqlite"
        store = Store(path)
        for doc in chosen:
            store.put(doc)
        reloaded = {doc.id: doc for doc in Store(path).documents()}
        if reloaded != {doc.id: doc for doc in chosen}:
            raise ValueError("Перечитанный индекс отличается")
        store_end = perf_counter()
        tracemalloc.start()
        lexical = BM25(chunks) if args.method in ("bm25", "hybrid") else None
        dense = store.dense_index(chosen, chunks, provider) if args.method != "bm25" else None
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        built = perf_counter()
        if dense:
            dense = store.dense_index(chosen, chunks, provider)
        retriever = {"bm25": lexical, "dense": dense,
                     "hybrid": Hybrid(lexical, dense)}[args.method]
        count = (lambda text: len(provider.tokenizer.encode(text, add_special_tokens=True,
                                                            truncation=False, verbose=False))
                 if args.units == "e5" else len(WORDS.findall(text)))
        assessments = [assess(row, chosen, chunks, retriever, corpus, args.budget, count) for row in rows]
        save(args.output / "summary.json", summary(assessments))
        save(args.output / "retrieval.json", assessments)
        save(args.output / "chunks.json", [asdict(chunk) for chunk in chunks])
        save(args.output / "manifest.json", dict(
            corpus=args.corpus, split=args.split, method=args.method, chunking=asdict(config),
            budget=args.budget, budget_units=args.units, device=args.device if provider else None,
            model=provider.model_id if provider else None, model_revision=provider.revision if provider else None,
            evaluation_hash=digest, documents={key: bundle["documents"][key] for key in keys},
            chunk_count=len(chunks), bm25=dict(k1=1.2, b=0.75), rrf=dict(constant=60, depth=20),
            load_and_verify_ms=(loaded - started) * 1000, model_load_ms=model_ms,
            chunk_ms=(chunk_end - chunk_start) * 1000, store_and_reload_ms=(store_end - chunk_end) * 1000,
            build_index_ms=(built - store_end) * 1000, index_bytes=path.stat().st_size,
            python_allocation_peak_index_bytes=peak,
            dense_vector_bytes=dense.matrix.nbytes if dense else None, versions=package_versions(),
            hf_hub_offline=os.getenv("HF_HUB_OFFLINE"), temp_drive=path.drive,
            disk_free={"temporary": shutil.disk_usage(path).free}))
    print(f"{args.output}: {len(assessments)} вопросов, {len(chunks)} чанков")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("diagnostic", "control"), default="diagnostic")
    parser.add_argument("--corpus", choices=("author", "paired-a", "paired-b"), default="author")
    parser.add_argument("--method", choices=("bm25", "dense", "hybrid"), default="bm25")
    parser.add_argument("--chunk", choices=("C0", "C1"), default="C0")
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--overlap", type=int, default=12)
    parser.add_argument("--budget", type=int, default=200)
    parser.add_argument("--units", choices=("word", "e5"), default="word")
    parser.add_argument("--e5", type=Path)
    parser.add_argument("--device", default="cpu")
    run(parser.parse_args())
