"""Frozen comparison of retrieval methods on the December corpus."""
from config import OUTPUTS
from rag_study.judge_embeddings import E5_PATH
import argparse
from dataclasses import asdict, replace
from hashlib import file_digest
import json
from pathlib import Path
import shutil
import sys
from time import perf_counter

import numpy as np
import torch

from rag_study.run import KS, assess, frozen_questions, measurement, package_versions, save, summary
from rag_study.corpus import documents
from src.rag.answers import build_context, user_message
from src.rag.embeddings import E5, REVISION
from src.rag.evaluation import evidence
from src.rag.search import BM25, ChunkConfig, Dense, Hit, WORDS, rrf, split_document
from src.rag.store import Store

DEPTH = 20
TOKEN_BUDGET = 512
ARCHIVE = OUTPUTS / "rag"
MODEL = E5_PATH


class FrozenRanking:
    def __init__(self, hits):
        self.hits = hits

    def search(self, query, k):
        return self.hits[:k]


def timed(callback, device):
    start = perf_counter()
    result = callback()
    if device == "cuda":
        torch.cuda.synchronize()
    return result, (perf_counter() - start) * 1000


def validate_model(model, chunks):
    text = [c.text for c in chunks[:3]]
    assert len(set(map(len, text))) > 1
    assert model.encode([], "passage").shape == (0, 384)
    observed = []

    def hook(module, args, kwargs, output):
        observed.append(dict(input=str(kwargs["input_ids"].device),
                             mask=str(kwargs["attention_mask"].device),
                             mask_has_padding=bool((kwargs["attention_mask"] == 0).any()),
                             activation=str(output.last_hidden_state.device),
                             dtype=str(output.last_hidden_state.dtype),
                             inference=torch.is_inference_mode_enabled()))

    with model.model.register_forward_hook(hook, with_kwargs=True):
        batch = model.encode(text, "passage")
    again = model.encode(text, "passage")
    single = np.concatenate([model.encode([item], "passage") for item in text])
    assert np.isfinite(batch).all() and batch.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(batch, axis=1), 1, atol=1e-6)
    np.testing.assert_allclose(batch, single, atol=2e-6, rtol=1e-5)
    np.testing.assert_allclose(batch, again, atol=2e-6, rtol=1e-5)
    assert not model.model.training and observed[0]["inference"]
    assert observed[0]["mask_has_padding"]
    assert all(observed[0][field].split(":")[0] == model.device
               for field in ("input", "mask", "activation"))
    for role in ("query", "passage"):
        try:
            model.encode(["long " * 600], role)
        except ValueError as error:
            assert "512" in str(error)
        else:
            raise AssertionError("Long input was accepted")
    return dict(observed=observed, output="CPU float32 NumPy", batch_shape=batch.shape,
                batch_delta=float(np.max(np.abs(batch - single))),
                repeat_delta=float(np.max(np.abs(batch - again))),
                parameter=str(next(model.model.parameters()).device),
                parameter_dtype=str(next(model.model.parameters()).dtype))


def benchmark(device, chunks, questions):
    phase = []
    texts = [c.text for c in chunks]
    for repeat in range(3):
        model, load_ms = timed(lambda: E5(MODEL, device), device)
        if repeat == 0:
            checks = validate_model(model, chunks)
        model.encode(texts[:16], "passage")
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        vectors, index_ms = timed(lambda: model.encode(texts, "passage"), device)
        dense = Dense(chunks, model, vectors)
        query = questions[0]["user_input"]
        q = model.encode([query], "query")[0]
        ready = Dense(chunks, FrozenVector(model, q), vectors)
        phase.append(dict(load_ms=load_ms, indexing_ms=index_ms,
                          throughput=len(texts) * 1000 / index_ms,
                          torch_peak_allocated=torch.cuda.max_memory_allocated() if device == "cuda" else None,
                          torch_peak_reserved=torch.cuda.max_memory_reserved() if device == "cuda" else None))
        del dense, ready, model
    model = E5(MODEL, device)
    dense = Dense(chunks, model, vectors)
    lexical = BM25(chunks)
    samples = []
    ranks = {}
    query_vectors = []
    for row in questions:
        query = row["user_input"]
        q, embedding_ms = timed(lambda: model.encode([query], "query")[0], device)
        query_vectors.append(q)
        ready = Dense(chunks, FrozenVector(model, q), vectors)
        _, ready_ms = timed(lambda: ready.search(query, 10), "cpu")
        dense_hits, dense_ms = timed(lambda: dense.search(query, DEPTH), device)
        lexical_hits, lexical_ms = timed(lambda: lexical.search(query, DEPTH), "cpu")
        hybrid_hits, fusion_ms = timed(lambda: rrf((lexical_hits, dense_hits), 10), "cpu")
        ranks[row["question_id"]] = {name: [h.chunk.id for h in hits[:10]] for name, hits in
                                    zip(("bm25", "dense", "hybrid"), (lexical_hits, dense_hits, hybrid_hits))}
        samples.append(dict(embedding_ms=embedding_ms, ready_index_ms=ready_ms,
                            dense_ms=dense_ms, bm25_ms=lexical_ms,
                            hybrid_ms=dense_ms + lexical_ms + fusion_ms, fusion_ms=fusion_ms))
    return model, vectors, np.asarray(query_vectors), dict(
        checks=checks, passes=phase, samples=samples, ranks=ranks, batch_size=model.batch_size,
        text_count=len(texts), samples_summary={key: measurement(samples, key) for key in samples[0]},
        repeat_summary={key: measurement(phase, key) for key in ("load_ms", "indexing_ms", "throughput")})


class FrozenVector:
    dimension = 384

    def __init__(self, model, vector):
        self.vector = vector

    def encode(self, texts, role):
        return self.vector[None, :]


def evaluate(output, chosen, questions, cfg, model, corpus, reused=None, methods=("bm25", "dense", "hybrid")):
    output.mkdir()
    offsets = model.offsets if cfg.revision != "word-v1" else None
    chunks = [c for doc in chosen for c in split_document(doc, cfg, offsets)]
    save(output / "chunks.json", [asdict(c) for c in chunks])
    store = Store(output / "index.sqlite")
    for doc in chosen:
        store.put(doc)
    assert {d.id: d for d in Store(store.path).documents()} == {d.id: d for d in chosen}
    if reused is not None:
        matrix = {c.id: v for c, v in zip(*reused)}
        if all(c.id in matrix for c in chunks):
            provider = type("CachedPassages", (), dict(
                model_id=model.model_id, revision=model.revision, dimension=384,
                encode=lambda self, texts, role: np.asarray([matrix[c.id] for c in chunks])))()
        else:
            provider = model
    else:
        provider = model
    stored = store.dense_index(chosen, chunks, provider)
    reloaded = Store(store.path).dense_index(chosen, chunks, model)
    np.testing.assert_array_equal(stored.matrix, reloaded.matrix)
    lexical = BM25(chunks)
    token_count = lambda text: len(model.tokenizer.encode(text, truncation=False, verbose=False))
    records = {method: [] for method in methods}
    for row in questions:
        query = row["user_input"]
        bm, bm_ms = timed(lambda: lexical.search(query, DEPTH), "cpu")
        de, de_ms = timed(lambda: reloaded.search(query, DEPTH), model.device)
        hybrid, fusion_ms = timed(lambda: rrf((bm, de), len(bm) + len(de)), "cpu")
        by_method = dict(bm25=(bm, bm_ms), dense=(de, de_ms),
                         hybrid=(hybrid, bm_ms + de_ms + fusion_ms))
        for method in methods:
            hits, elapsed = by_method[method]
            result = assess(row, chosen, chunks, FrozenRanking(hits), corpus, 200,
                            lambda text: len(WORDS.findall(text)))
            result["search_ms"] = elapsed
            result["response_ms"] = elapsed + result["context_ms"]
            result["candidate_hits"] = [{"chunk_id": h.chunk.id, "score": h.score} for h in hits]
            result["candidate_evidence"] = evidence(row["facts"], [h.chunk for h in hits], corpus)
            result["token_budgets"] = {}
            for k in KS:
                ctx = build_context(hits[:k], TOKEN_BUDGET, token_count, lambda chosen: user_message(query, chosen))
                result["token_budgets"][str(k)] = dict(
                    units=ctx.units, kept=[c.id for c in ctx.chunks],
                    skipped=ctx.skipped_ids, evidence=evidence(row["facts"], ctx.chunks, corpus))
            records[method].append(result)
    metrics = {}
    for method, rows in records.items():
        path = output / method
        path.mkdir()
        save(path / "retrieval.json", rows)
        metrics[method] = summary(rows)
        save(path / "summary.json", metrics[method])
    save(output / "manifest.json", dict(config=asdict(cfg), chunks=len(chunks),
                                        index_bytes=store.path.stat().st_size,
                                        vector_bytes=reloaded.matrix.nbytes, corpus=corpus))
    return metrics, (chunks, reloaded.matrix)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    reserves = {"output": shutil.disk_usage(args.output.resolve().parent).free / 2**30}
    docs = documents()
    bundle, digest = frozen_questions(ARCHIVE / "evidence_v2/questions.json", docs)
    original, original_digest = frozen_questions(ARCHIVE / "questions.json", docs)
    by_id = {d.id: d for d in docs.values()}
    for row in bundle["questions"]:
        for fact in row["facts"]:
            for corpus in ("A", "B"):
                for option in fact[corpus]:
                    assert option
                    for span in option:
                        doc = by_id[span["document_id"]]
                        start, end = span["start"], span["end"]
                        assert doc.version == span["version"] and 0 <= start < end <= len(doc.text)
                        assert doc.text[start:end] == span["text"], (row["question_id"], span)
    with (MODEL / "model.safetensors").open("rb") as f:
        weights = file_digest(f, "sha256").hexdigest()
    assert weights == "1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477"
    output.mkdir(parents=True)
    save(output / "protocol.json", dict(
        evidence_version=bundle["version"], evidence_sha256=digest, v1_sha256=original_digest,
        documents=bundle["documents"], question_splits={r["question_id"]: r["split"] for r in bundle["questions"]},
        device_quality="cpu", model_revision=REVISION, weights_sha256=weights, versions=package_versions(),
        paths={name: sys.modules[name].__file__ for name in ("numpy", "torch", "transformers")},
        gpu=torch.cuda.get_device_name(), matmul_precision=torch.get_float32_matmul_precision(),
        allow_tf32=torch.backends.cuda.matmul.allow_tf32, reserves_gib=reserves,
        k=KS, rrf_constant=60, candidate_depth=DEPTH, word_budget=200, token_budget=TOKEN_BUDGET,
        words=dict(size=64, overlap=12), tokens=dict(sizes=[128, 256, 384], overlap_fraction=.1875),
        criteria=["fact coverage at token budget", "all required facts", "nDCG", "latency"],
        relevance="whole annotated span per chunk; union of spans for unique facts",
        control="previous control is regression only; independent material pending"))
    questions = [r for r in bundle["questions"] if r["split"] == "diagnostic"]
    chosen = [docs[key] for key in ("one", "incident", "product")]
    c1 = ChunkConfig("C1", 64, 12)
    chunks = [c for doc in chosen for c in split_document(doc, c1)]
    cpu, cv, cq, cpu_perf = benchmark("cpu", chunks, questions)
    save(output / "cpu.json", cpu_perf)
    cuda, gv, gq, gpu_perf = benchmark("cuda", chunks, questions)
    save(output / "cuda.json", gpu_perf)
    for result in (cpu_perf, gpu_perf):
        assert result["checks"]["parameter_dtype"] == "torch.float32"
        assert result["checks"]["observed"][0]["dtype"] == "torch.float32"
    save(output / "cpu_cuda_delta.json", dict(
        passage_max_abs=float(np.max(np.abs(cv-gv))), query_max_abs=float(np.max(np.abs(cq-gq))),
        passage_min_cos=float(np.min(np.sum(cv*gv, axis=1))),
        query_min_cos=float(np.min(np.sum(cq*gq, axis=1))),
        ranking_changes={key: [qid for qid, ranks in cpu_perf["ranks"].items()
                               if ranks[key] != gpu_perf["ranks"][qid][key]]
                         for key in ("dense", "hybrid")}))
    del cuda
    matrices = {}
    trials = {}
    for cfg in (c1, replace(c1, mode="C0")):
        trials[cfg.mode], matrices[cfg.mode] = evaluate(
            output / cfg.mode, chosen, questions, cfg, cpu, "A", (chunks, cv))
    paired = [r for r in questions if r["paired"]]
    for label, key, corpus in (("paired_a", "one", "A"), ("paired_b", "asr", "B")):
        evaluate(output / label, [docs[key]], paired, c1, cpu, corpus, matrices["C1"])
    def criteria(path):
        rows = json.loads(path.read_bytes())
        values = [r["token_budgets"]["10"]["evidence"] for r in rows if r["comparable"]]
        return tuple(sum(r[key] for r in values) / len(values) for key in ("fact_recall", "full_evidence"))

    contenders = [(mode, name) for mode, methods in trials.items() for name in methods]
    def decision(item):
        mode, name = item
        row = trials[mode][name]["all"]
        return (*criteria(output / mode / name / "retrieval.json"),
                row["ranking"]["10"]["ndcg"], -row["search_ms"]["median"])

    mode, method = max(contenders, key=decision)
    best = (decision((mode, method)), replace(c1, mode=mode))
    for size in (128, 256, 384):
        label = f"{mode}_tokens_{size}"
        cfg = ChunkConfig(mode, size, size * 3 // 16, f"e5-offset-v1:{REVISION}")
        trial, matrices[label] = evaluate(output / label, chosen, questions, cfg, cpu, "A", methods=(method,))
        row = trial[method]["all"]
        score = (*criteria(output / label / method / "retrieval.json"),
                 row["ranking"]["10"]["ndcg"], -row["search_ms"]["median"])
        if score > best[0]:
            best = (score, cfg)
    save(output / "decision.json", dict(method=method, config=asdict(best[1]), k=10,
                                       budget=TOKEN_BUDGET, device="cpu", index_schema=1,
                                       candidate_depth=DEPTH, rrf_constant=60, criteria=best[0]))
    control = [r for r in bundle["questions"] if r["split"] == "control"]
    evaluate(output / "regression_baseline", chosen, control, c1, cpu, "A",
             matrices["C1"], methods=("bm25",))
    label = mode if best[1].revision == "word-v1" else f"{mode}_tokens_{best[1].size}"
    evaluate(output / "regression_selected", chosen, control, best[1], cpu, "A",
             matrices[label], methods=(method,))


if __name__ == "__main__":
    main()
