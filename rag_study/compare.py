"""Compare identical question IDs and expose improvements and regressions."""
import argparse
import json
from pathlib import Path
from statistics import mean

from rag_study.run import KS, save


def comparison(left, right):
    left_rows = {row["question_id"]: row for row in left}
    right_rows = {row["question_id"]: row for row in right}
    if left_rows.keys() != right_rows.keys():
        raise ValueError("Наборы вопросов отличаются")
    result = {}
    common = [key for key, row in left_rows.items() if row["comparable"] and right_rows[key]["comparable"]]
    result["common_eligible"] = common
    result["excluded"] = [key for key in left_rows if key not in common]

    def compare(get, keys=common):
        pairs = [(key, get(left_rows[key]), get(right_rows[key])) for key in keys]
        return dict(n=len(pairs), left=mean(x[1] for x in pairs) if pairs else None,
                    right=mean(x[2] for x in pairs) if pairs else None,
                    improved=[x for x in pairs if x[2] - x[1] > 1e-10],
                    regressed=[x for x in pairs if x[1] - x[2] > 1e-10],
                    tied=sum(abs(x[1] - x[2]) <= 1e-10 for x in pairs))

    for k in KS:
        def score(item, group, metric, key=str(k)):
            return item["by_k"][key][group][metric]
        result[str(k)] = {
            metric: compare(lambda row: score(row, "ranking", metric))
            for metric in ("precision", "recall", "hit", "mrr", "ndcg")
        }
        result[str(k)].update({
            metric: compare(lambda row: score(row, "evidence_summary", metric))
            for metric in ("fact_recall", "full_evidence")
        })
        result[str(k)]["all_answerable_fact_recall"] = compare(
            lambda row: score(row, "evidence_summary", "fact_recall"),
            [key for key, row in left_rows.items() if row["answerability"] == "answerable"])
    result["budget"] = {metric: compare(lambda row: row["budget_evidence_summary"][metric])
                        for metric in ("fact_recall", "full_evidence")}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    save(args.output, comparison(*(json.loads(path.read_text(encoding="utf-8"))
                                    for path in (args.baseline, args.candidate))))
