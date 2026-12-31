"""Freeze the audited corpus generation plan from archived ranks and original spans."""
from argparse import ArgumentParser
from pathlib import Path

from rag_study.deepseek_experiment import (
    ARCHIVE_RANKS, ARTIFACT, K, ROOT, digest, experiment_generator, oracle, plan_row,
    read, runtime_manifest, write,
)
from rag_study.retrieval_audit import load_cases, read_index
from rag_study.run import read_chunks
from src.rag.answers import GROUNDED_PROMPT_VERSION
from src.rag.deepseek import DeepSeek
from src.rag.search import Hit


VERSION = "corpus-generation-source-review-v1"
MODES = (*ARCHIVE_RANKS, "G2")
# Review entries are kept with the corpus. Each question can override its
# reference answer and identify admissible evidence groups by start offsets.
def review_reference(question, review):
    qid = question["question_id"]
    item = review.get(qid, {})
    audited = bool(item.get("evidence"))
    facts = question["facts"]
    if "evidence" in item:
        updated = []
        for fact, groups in zip(facts, item["evidence"], strict=True):
            spans = {alt[0]["start"]: alt for alt in fact["A"]}
            try:
                alternatives = [[span for start in group for span in spans[start]] for group in groups]
            except KeyError:
                raise ValueError(f"Нет проверенного доказательства {qid}") from None
            if not alternatives or any(not group for group in alternatives):
                raise ValueError(f"Пустая группа доказательств {qid}")
            updated.append(fact | {"A": alternatives})
        facts = updated
    expected = {"unanswerable": "insufficient", "ambiguous": "needs_review", "partial": "partial"}
    return question | dict(
        facts=facts,
        reference_answer=item.get("reference_answer", question["reference_answer"]),
        expected_status=item.get("expected_status", expected.get(question["answerability"], "answered")),
        review_status="source_spans_reviewed" if audited else "corpus_preliminary",
    )


def build(path, review):
    docs, _, spec, questions = load_cases(ARTIFACT / "cases.json")
    docs = {key: doc for key, doc in docs.items() if key != "asr"}
    questions = [review_reference(q, review) for q in questions if q["split"] != "variants"]
    generator = experiment_generator(DeepSeek(None), "dry-run", GROUNDED_PROMPT_VERSION)
    ranks, chunks = {}, {}
    for mode, (name, branch) in ARCHIVE_RANKS.items():
        chunks[mode] = read_chunks(ROOT / branch / "chunks.json")
        for chunk in chunks[mode].values():
            doc = docs[chunk.document_id]
            if (chunk.version != doc.version or chunk.text != doc.text[chunk.start:chunk.end]
                    or any(block not in doc.blocks for block in chunk.blocks)):
                raise ValueError("Архивный фрагмент расходится с оригиналом")
        ranks[mode] = {r["question_id"]: r for r in read(ARTIFACT / f"{name}_ranks.json")}
    _, dense = read_index(ROOT / "C0", docs)

    def archived_hits(mode, question):
        rank = ranks[mode].get(question["question_id"])
        if rank is None and mode == "G1-D" and question["split"] == "challenge":
            return dense.search(question["user_input"], K)
        if rank is None or rank["user_input"] != question["user_input"]:
            raise ValueError("Отсутствует сопоставимый архивный ранг")
        hits = rank["hits"][:K]
        if [item["chunk_id"] for item in hits] != rank["retrieved_context_ids"][:K]:
            raise ValueError("Архивные ID расходятся")
        return [Hit(chunks[mode][item["chunk_id"]], item["score"]) for item in hits]

    rows = []
    for question in questions:
        for mode in MODES:
            hits = oracle(question, docs) if mode == "G2" else archived_hits(mode, question)
            universe = [hit.chunk for hit in hits] if mode == "G2" else chunks[mode].values()
            rows.append(plan_row(generator, mode, question, hits, docs.values(), universe,
                                 reference_base_sha256=spec["base_sha256"], category=question["category"],
                                 split=question["split"], answerability=question["answerability"],
                                 reference_version=VERSION))
    exclusions = [{"question_id": qid, "reason": reason} for qid, reason in spec["excluded"].items()]
    exclusions.extend({"question_id": f"v{i:03}", "reason": "Перефразировка уже включённого вопроса",
                       "group": item[0]} for i, item in enumerate(spec["variants"], 1))
    reference = digest([(q["question_id"], q["reference_answer"], q["facts"]) for q in questions])
    versions = sorted({(chunk["document_id"], chunk["version"]) for row in rows
                       for chunk in row["source_map"].values()})
    plan = dict(dataset="corpus", runtime=runtime_manifest(), reference_sha256=reference,
                reference_version=VERSION, visible_document_versions=versions, rows=rows, excluded=exclusions)
    plan["experiment_id"] = digest(plan)
    if path.exists() and digest(read(path)) != digest(plan):
        raise ValueError("Для изменённого корпусного плана укажите новый путь")
    write(path, plan)
    print(f"{len(questions)} questions, {len(rows)} tasks, {len(exclusions)} exclusions, {plan['experiment_id']}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True, help="Local JSON of reviewed answers and evidence")
    args = parser.parse_args()
    build(args.plan, read(args.review))
