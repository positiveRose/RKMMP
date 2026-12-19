"""Retrieval ranking and character-span evidence coverage."""
from math import log2


def ranking_metrics(retrieved_ids, relevant_ids, k):
    if k <= 0:
        raise ValueError("K должно быть положительным")
    gold = set(relevant_ids)
    if not gold:
        return None
    seen = set()
    gains = []
    for key in retrieved_ids[:k]:
        gains.append(int(key in gold and key not in seen))
        seen.add(key)
    matches = sum(gains)
    dcg = sum(gain / log2(rank + 1) for rank, gain in enumerate(gains, 1))
    ideal = sum(1 / log2(rank + 1) for rank in range(1, min(k, len(gold)) + 1))
    first = next((rank for rank, gain in enumerate(gains, 1) if gain), None)
    return dict(precision=matches / k, recall=matches / len(gold), hit=float(bool(first)),
                mrr=1 / first if first else 0.0, ndcg=dcg / ideal)


def same_source(chunk, span):
    return chunk.document_id == span["document_id"] and chunk.version == span["version"]


def _coverage(span, chunks):
    start, end = span["start"], span["end"]
    intervals = sorted((max(start, c.start), min(end, c.end)) for c in chunks
                       if same_source(c, span) and c.end > start and c.start < end)
    position = start
    covered = 0
    for left, right in intervals:
        covered += max(0, right - max(position, left))
        position = max(position, right)
    return covered, end - start


def evidence(facts, chunks, corpus):
    if not facts:
        return None
    details = []
    for fact in facts:
        coverage = [[_coverage(span, chunks) for span in option] for option in fact[corpus]]
        full = any(option and all(got == size for got, size in option) for option in coverage)
        overlap = any(got for option in coverage for got, _ in option)
        details.append(dict(fact=fact["fact"], state="full" if full else "partial" if overlap else "missing"))
    full_count = sum(item["state"] == "full" for item in details)
    any_count = sum(item["state"] != "missing" for item in details)
    return dict(fact_recall=full_count / len(facts),
                any_evidence=float(bool(any_count)), full_evidence=float(full_count == len(facts)),
                state="full" if full_count == len(facts) else "partial" if any_count else "none",
                facts=details)


def reference_ids(facts, chunks, corpus):
    # A retrieved chunk earns binary gain only when it contains a whole annotated span.
    spans = [span for fact in facts for alternative in fact[corpus] for span in alternative]
    return [chunk.id for chunk in chunks if any(
        same_source(chunk, span) and chunk.start <= span["start"] and chunk.end >= span["end"]
        for span in spans)]


def evidence_errors(facts, documents, chunks, retrieved, context, corpus):
    # Document level can be evaluated from the frozen source spans before ranking.
    doc_keys = {(doc.id, doc.version) for doc in documents}
    indexed = evidence(facts, chunks, corpus)
    found = evidence(facts, retrieved, corpus)
    sent = evidence(facts, context, corpus)
    result = []
    for i, fact in enumerate(facts):
        alternatives = fact[corpus]
        if not alternatives:
            reason = "source_absent_or_distorted"
        elif not any(all((s["document_id"], s["version"]) in doc_keys for s in alt) for alt in alternatives):
            reason = "source_missing_or_wrong_version"
        elif not any(all(any(doc.id == s["document_id"] and doc.version == s["version"]
                                 and doc.text[s["start"]:s["end"]] == s["text"] for doc in documents)
                             for s in alt) for alt in alternatives):
            reason = "loader_text_mismatch"
        elif indexed["facts"][i]["state"] != "full":
            reason = "chunking_loss"
        elif found["facts"][i]["state"] != "full":
            reason = "retrieval_miss"
        elif sent["facts"][i]["state"] != "full":
            reason = "context_budget_loss"
        else:
            reason = "evidence_available"
        result.append(dict(fact=fact["fact"], reason=reason))
    return result


def answer_rates(rows):
    """Include unknown IDs and exclude unparseable statuses from refusal rates."""
    def rate(eligible, check):
        subset = [row for row in rows if eligible(row)]
        return dict(n=len(subset), value=(sum(check(row) for row in subset) / len(subset)
                                          if subset else None))

    citations = sum(row.get("citation_count", 0) for row in rows)
    return {
        "false_answer_rate": rate(lambda r: "status" in r and r["answerability"] == "unanswerable",
                                  lambda r: r["status"] in ("answered", "partial")),
        "false_refusal_rate": rate(lambda r: "status" in r and r.get("answer_available") is True,
                                   lambda r: r["status"] in ("insufficient", "ambiguous")),
        "citation_id_validity": dict(n=citations, value=(sum(r.get("valid_citation_count", 0) for r in rows)
                                                         / citations if citations else None)),
        "claim_support": rate(lambda r: r.get("claim_support") is not None, lambda r: r["claim_support"]),
        "citation_completeness": rate(lambda r: r.get("citation_completeness") is not None,
                                      lambda r: r["citation_completeness"]),
    }
