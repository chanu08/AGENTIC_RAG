import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import Mock, patch

from academics import alert, attendance, components
from advising import ROOT, Advisor, run_batch
from advising_tools import Unsupported
from providers import hosted_answer


def call(name, **args):
    function = SimpleNamespace(name=name, arguments=json.dumps(args))
    message = SimpleNamespace(tool_calls=[SimpleNamespace(id="one", function=function)])
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class AdvisingTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.advisor = Advisor()

    def test_pooled_marks_and_missing_component(self):
        records = [
            {"type": "quiz", "scored": 10, "max_score": 10},
            {"type": "quiz", "scored": 0, "max_score": 30},
        ]
        self.assertEqual(
            components(records), {"quiz": 25, "assignment": 0, "project": 0, "exam": 0}
        )

    def test_weighted_late_lab(self):
        self.assertEqual(
            attendance(
                [
                    {"session_type": "lecture", "status": "present"},
                    {"session_type": "lab", "status": "late"},
                ]
            ),
            70,
        )

    def test_grade_and_attendance_alert_boundaries(self):
        for values, code in [
            ((90, 59.99), 1),
            ((50, 60), 2),
            ((75, 70), 3),
            ((75, 75), 4),
        ]:
            self.assertEqual(alert(*values), code)

    def test_attendance_example_and_sources(self):
        res, docs = self.advisor.ask(
            "Does student STU0498 meet the 75% minimum attendance requirement?"
        )
        self.assertEqual(
            res,
            {
                "answerable": 1,
                "lookup_value": 78.8462,
                "rule_value": 75,
                "final_answer": 1,
            },
        )
        self.assertTrue(any("attendance_policy" in source for source in docs))

    def test_roster_redaction(self):
        s = self.advisor.records.students["STU0498"].info
        q = self.advisor.records.provider_question(f"{s['student_name']} (STU0498)")
        self.assertEqual(q, "person (record)")

    def test_unknown_is_separate_from_unavailable_data(self):
        self.assertEqual(
            self.advisor.ask("How many internship offers?")[0]["answerable"], 0
        )
        with self.assertRaises(Unsupported):
            self.advisor.ask("Calculate something else")

    def test_failed_batch_is_not_a_submission(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            file = root / "queries.csv"
            file.write_text("query_id,query\nq1,Calculate something else\n")
            dest, report = run_batch(self.advisor, file, root)
            self.assertEqual(len(report["errors"]), 1)
            self.assertFalse((dest / "submission.csv").exists())
            self.assertTrue((dest / "predictions.csv").exists())

    def test_hosted_dispatch_uses_local_calculation(self):
        client = Mock()
        client.chat.completions.create.side_effect = [
            call("retrieve_policy", topic="weighted attendance"),
            call("calculate", operation="attendance"),
        ]
        result, docs = hosted_answer(
            "weighted attendance percentage of STU0498",
            self.advisor.records,
            self.advisor.search,
            client,
        )
        self.assertTrue(docs)
        self.assertEqual(result["lookup_value"], 78.8462)

    def test_hosted_loop_has_a_limit(self):
        client = Mock()
        client.chat.completions.create.return_value = call(
            "retrieve_policy", topic="attendance"
        )
        with self.assertRaisesRegex(RuntimeError, "turn limit"):
            hosted_answer(
                "attendance",
                self.advisor.records,
                self.advisor.search,
                client,
                max_turns=2,
            )
        self.assertEqual(client.chat.completions.create.call_count, 2)

    def test_semantic_adapter_with_local_vectors(self):
        try:
            __import__("faiss")
            from google import genai
        except ImportError:
            self.skipTest("Optional semantic dependencies are absent")
        from policy_search import PolicyIndex
        from providers import semantic_search

        def embed(*, model, contents):
            vectors = [
                SimpleNamespace(
                    values=[1.0, 0.0] if "attendance" in text.lower() else [0.0, 1.0]
                )
                for text in contents
            ]
            return SimpleNamespace(embeddings=vectors)

        with (
            patch("providers.secret", return_value="fixture"),
            patch.object(genai, "Client") as client,
        ):
            client.return_value.models.embed_content.side_effect = embed
            search = semantic_search(PolicyIndex(ROOT))
            result = search("attendance", 1)
            self.assertIn("attendance", (result[0].title + result[0].text).lower())

    def test_date_filter_does_not_return_lifetime_rate(self):
        with self.assertRaises(Unsupported):
            self.advisor.ask(
                "What was the weighted attendance percentage last month for STU0498?"
            )

    def test_labeled_and_unlabeled_batch_contract(self):
        with TemporaryDirectory() as temp:
            out = Path(temp)
            a, report = run_batch(
                self.advisor, ROOT / "Query Files/train.csv", out, True
            )
            self.assertEqual(report["completed"], 100)
            self.assertLess(report["rmse_on_completed"], 0.01)
            b, test = run_batch(self.advisor, ROOT / "Query Files/test.csv", out)
            self.assertNotEqual(a, b)
            self.assertEqual(test["errors"], [])
            with (b / "submission.csv").open() as f:
                written = list(csv.DictReader(f))
            self.assertEqual(len({r["query_id"] for r in written}), 50)


if __name__ == "__main__":
    main()
