"""Academic advising notebook and command-line entry points."""

import argparse
import csv
import json
import math
from pathlib import Path
from tempfile import mkdtemp

from academics import Records, rows
from advising_tools import Unsupported, calculate, operation
from policy_search import PolicyIndex

ROOT = Path(__file__).resolve().parent
FIELDS = ("answerable", "lookup_value", "rule_value", "final_answer")


class Advisor:
    def __init__(self, root=ROOT, hosted=False, semantic=False):
        self.records = Records(root)
        index = PolicyIndex(root)
        self.search = index.search
        self.client = None
        if semantic:
            from providers import semantic_search

            self.search = semantic_search(index)
        if hosted:
            from providers import groq_client

            self.client = groq_client()

    def ask(self, question):
        if self.client is not None:
            from providers import hosted_answer

            result, sections = hosted_answer(
                question, self.records, self.search, self.client
            )
        else:
            name = operation(question)
            sections = self.search(self.records.provider_question(question))
            result = calculate(self.records, name, question)
        return result, list(dict.fromkeys(f"{s.source} / {s.title}" for s in sections))


def run_batch(advisor, inputs, output_parent, evaluate=False):
    items = rows(inputs)
    ids = [item["query_id"] for item in items]
    if not items or not all(ids) or len(ids) != len(set(ids)):
        raise ValueError("Expected nonempty, unique query IDs")
    output_parent.mkdir(parents=True, exist_ok=True)
    dest = Path(mkdtemp(prefix="run-", dir=output_parent))
    predictions, issues, squares = [], [], []
    matches = 0
    for row in items:
        try:
            result, _ = advisor.ask(row["query"])
            if evaluate:
                differences = [float(result[k]) - float(row[k]) for k in FIELDS]
                squares.extend(x * x for x in differences)
                matches += all(abs(x) <= 0.011 for x in differences)
            predictions.append({"query_id": row["query_id"], **result})
        except Exception as error:  # noqa: BLE001 - isolate individual batch failures
            # Provider messages can contain request text. Keep diagnostics free of raw records.
            reason = (
                str(error) if isinstance(error, Unsupported) else type(error).__name__
            )
            issues.append({"query_id": row["query_id"], "error": reason})
    report = {
        "total": len(items),
        "completed": len(predictions),
        "errors": issues,
        "out_of_scope": sum(r["answerable"] == 0 for r in predictions),
    }
    if evaluate:
        report.update(
            matching_rows=matches,
            rmse_on_completed=math.sqrt(sum(squares) / len(squares))
            if squares
            else None,
        )
    name = "predictions.csv" if evaluate or issues else "submission.csv"
    partial = dest / (name + ".partial")
    with partial.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("query_id", *FIELDS))
        writer.writeheader()
        writer.writerows(predictions)
    (dest / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    partial.replace(dest / name)
    return dest, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("ask", "evaluate", "predict"))
    parser.add_argument("question", nargs="?")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--hosted", action="store_true")
    parser.add_argument("--semantic", action="store_true")
    args = parser.parse_args()
    advisor = Advisor(args.root, args.hosted, args.semantic)
    if args.command == "ask":
        if not args.question:
            parser.error("ask requires a question")
        result, sources = advisor.ask(args.question)
        print(json.dumps({"result": result, "policies": sources}, indent=2))
        return 0
    evaluate = args.command == "evaluate"
    dest, report = run_batch(
        advisor,
        args.root / "Query Files" / ("train.csv" if evaluate else "test.csv"),
        args.root / "runs",
        evaluate,
    )
    print(dest)
    print(json.dumps(report, indent=2))
    return int(bool(report["errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
