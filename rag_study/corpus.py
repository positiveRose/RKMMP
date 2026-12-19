"""Freeze the corpus and question evidence without importing retrieval."""
import argparse
from copy import deepcopy
import csv
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path

from src.rag.documents import assemble, read_document

from config import AI_STORAGE, project_path

CORPUS = project_path(os.getenv("RKMMP_STUDY_CORPUS") or AI_STORAGE / "study-corpus")
SOURCES = {key: CORPUS / filename for key, filename in (
    ("one", "one.csv"), ("incident", "incident.csv"), ("product", "product.csv"),
    ("asr", "transcript.json"),
)}


def documents():
    result = {}
    for key, path in SOURCES.items():
        if key == "asr":
            result[key] = read_document(path, key)
            continue
        raw = path.read_bytes()
        rows = csv.DictReader(StringIO(raw.decode("utf-8-sig"), newline=""))
        result[key] = assemble(path.name, raw, (
            (row["text"], dict(id=row["replica_idx"], speaker=row["speaker_id"],
                               speaker_name=row["speaker_name"], start_seconds=float(row["start"]),
                               end_seconds=float(row["end"]))) for row in rows
        ), key, path.stem)
    return result


def spans(spec, docs):
    alternatives = []
    for option in spec.split(","):
        if option == "-":
            continue
        document_id, ids = option.split(":")
        doc = docs[document_id]
        blocks = {block.id: block for block in doc.blocks}
        references = []
        for original_id in ids.split("+"):
            block = blocks[f"segment:{original_id}" if document_id == "asr" else original_id]
            references.append(dict(document_id=doc.id, version=doc.version,
                                   utterance_ids=[block.id], start=block.start, end=block.end,
                                   text=doc.text[block.start:block.end],
                                   speaker=block.speaker, speaker_name=block.speaker_name))
        alternatives.append(references)
    return alternatives


def questions(docs, version):
    rows = (CORPUS / f"questions_{version}.tsv").read_text(encoding="utf-8").splitlines()
    result = []
    for line in rows:
        if not line or line.startswith("#"):
            continue
        split, kind, query, answer, facts, primary, paired = line.split("|")
        names = facts.split(";") if facts else []
        if names and len(names) != len(primary.split(";")):
            raise ValueError(query)
        asr_specs = paired.split(";") if paired else ["-"] * len(names)
        if len(asr_specs) != len(names):
            raise ValueError(query)
        question = dict(question_id=f"q{len(result)+1:03}", split=split, kind=kind,
                        user_input=query, reference_answer=answer,
                        answerability=kind if not names else "answerable",
                        review_status="preliminary",
                        paired=bool(paired),
                        facts=[])
        if not names:
            question["review_note"] = ("Проверены полные авторские тексты, названных сведений нет."
                                       if kind == "unanswerable" else "Несколько разных задач или сроков.")
            if question["paired"]:
                question["review_note"] += " Просмотрен также полный текст ASR."
        for label, author, observed in zip(names, primary.split(";"), asr_specs):
            question["facts"].append(dict(fact=label, A=spans(author, docs), B=spans(observed, docs)))
        result.append(question)
    return result


def freeze(destination, version):
    destination.mkdir(parents=True, exist_ok=True)
    docs = documents()
    rows = questions(docs, version)
    if version == "v2":
        prior = questions(docs, "v1")
        comparison = deepcopy(rows)
        # Only ASR coordinates may change in a correction after control.
        for row in prior + comparison:
            for fact in row["facts"]:
                fact["B"] = []
        if comparison != prior:
            raise ValueError("Исправление ASR изменило вопросы или авторский эталон")
    payload = dict(version=f"rag-questions-{version}", questions=rows, documents={
        key: dict(name=doc.name, source_path=str(SOURCES[key]), version=doc.version,
                  file_hash=doc.file_hash, text_hash=doc.text_hash, blocks=len(doc.blocks))
        for key, doc in docs.items()})
    encoded = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode()
    with (destination / "questions.json").open("xb") as file:
        file.write(encoded)
    (destination / "questions.sha256").write_text(sha256(encoded).hexdigest() + "\n", encoding="ascii")
    with (destination / "review.tsv").open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file, delimiter="\t")
        writer.writerow(["ID", "Набор", "Тип", "Вопрос", "Ответ", "Факт", "A", "B", "Проверка"])
        for row in rows:
            for fact in row["facts"] or [dict(fact="", A=[], B=[])]:
                writer.writerow([row[key] for key in ("question_id", "split", "kind", "user_input", "reference_answer")]
                                + [fact["fact"], *(json.dumps(fact[key], ensure_ascii=False) for key in ("A", "B")), ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    parser.add_argument("--version", choices=("v1", "v2"), default="v2")
    args = parser.parse_args()
    freeze(args.destination, args.version)
