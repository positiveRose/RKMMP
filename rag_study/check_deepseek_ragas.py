"""Local runtime check using RAGAS 0.4.4, mock HTTP and the installed CPU E5."""
import asyncio
from decimal import Decimal
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from rag_study.deepseek_judge import MAX_CALLS, local_e5, score
from rag_study.ragas_adapter import require_version
from src.rag.deepseek import DeepSeek, JUDGE_INPUT_BYTES, JUDGE_OUTPUT, URL
from src.rag.external_budget import BudgetError, Ledger, Policy


class RuntimeChecks(unittest.TestCase):
    def test_ragas_internal_calls_schema_local_e5_and_resume(self):
        require_version()
        with TemporaryDirectory() as tmp:
            asyncio.run(self.exercise(Path(tmp)))

    async def exercise(self, tmp):
        question = "Сколько дней хранится акт?"
        statement = "Акт хранится 37 дней."
        row = dict(state="succeeded", status="answered", condition="G2", user_input=question,
                   response=statement, reference=statement, reference_review="synthetic_verified",
                   retrieved_contexts=['{"S1":{"t":"Акт хранится 37 дней."}}'])
        calls = []

        def fake_http(request, timeout):
            payload = json.loads(request.data)
            self.assertEqual(URL, request.full_url)
            self.assertEqual({"type": "json_object"}, payload["response_format"])
            system, user = [m["content"] for m in payload["messages"]]
            schema = json.loads(system[system.index('{"'):])
            calls.append(schema["title"])
            if schema["title"] == "StatementGeneratorOutput":
                content = {"statements": [statement]}
            elif schema["title"] == "ClaimDecompositionOutput":
                content = {"claims": [statement]}
            elif schema["title"] == "NLIStatementOutput":
                given = json.loads(user.rpartition("\ninput: ")[2].removesuffix("\nOutput: "))
                if "S1" in given["context"]:
                    self.assertEqual(row["retrieved_contexts"][0], given["context"].strip())
                content = {"statements": [{"statement": s, "verdict": 1, "reason": "Есть в тексте"}
                                          for s in given["statements"]]}
            elif schema["title"] == "AnswerRelevanceOutput":
                content = {"question": question, "noncommittal": 0}
            else:
                self.fail("Неожиданная прикладная схема RAGAS")
            return BytesIO(json.dumps(
                {"choices": [{"message": {"content": json.dumps(content, ensure_ascii=False)},
                              "finish_reason": "stop"}],
                 "usage": {"prompt_tokens": 400, "completion_tokens": 50}},
                ensure_ascii=False).encode())

        policy = Policy(sum(MAX_CALLS.values()), Decimal("1"), Decimal("1"), Decimal("1"))
        ledger = Ledger(tmp / "ragas.sqlite", policy)
        client = DeepSeek(ledger, max_input=JUDGE_INPUT_BYTES, max_output=JUDGE_OUTPUT, role="judge")
        client.opener = SimpleNamespace(open=fake_http)
        with patch.dict("os.environ", {"DEEPSEEK_API_KEY": "mock-ragas-test-only"}), local_e5() as e5:
            vector = await e5.aembed_text("Алёна Ёлкина")
            self.assertEqual(len(vector), 384)
            for name in MAX_CALLS:
                first = await score(name, row, client, name, e5)
                self.assertEqual("scored", first["status"], first)
                self.assertAlmostEqual(1.0, first["value"], places=5)
            self.assertEqual(sum(MAX_CALLS.values()), len(calls))
            self.assertEqual(3, calls.count("AnswerRelevanceOutput"))
            self.assertEqual(len(calls), ledger.summary()[0]["attempts"])
            resumed = DeepSeek(Ledger(ledger.path, policy), max_input=JUDGE_INPUT_BYTES, max_output=JUDGE_OUTPUT,
                               role="judge")
            for name in MAX_CALLS:
                second = await score(name, row, resumed, name, e5)
                self.assertEqual("scored", second["status"], second)
            self.assertEqual(sum(MAX_CALLS.values()), len(calls))
            with self.assertRaises(BudgetError):
                await score("Faithfulness", row, client, "another-question", e5)
            self.assertEqual("excluded_no_documents", (await score(
                "Faithfulness", dict(row, condition="G0"), client, "G0"))["status"])
            self.assertEqual("excluded_refusal", (await score(
                "Faithfulness", dict(row, status="insufficient"), client, "refusal"))["status"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
