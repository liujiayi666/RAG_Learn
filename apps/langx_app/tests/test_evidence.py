from __future__ import annotations

import unittest

from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from langx_app.config import LangxRagSettings
from langx_app.evidence import (
    EvidenceDecision,
    create_evidence_grader,
)


def make_settings() -> LangxRagSettings:
    return LangxRagSettings(
        _env_file=None,
        siliconflow_api_key="test-key",
        siliconflow_base_url="https://example.test/v1",
        embedding_model="test-embedding",
        siliconflow_chat_model="test-chat",
    )


def make_documents() -> list[Document]:
    return [
        Document(
            page_content="天坛占地 273 公顷。",
            metadata={
                "title": "天坛概况与历史沿革",
                "h2": "从皇家祭坛到世界文化遗产",
            },
        )
    ]


class FakeStructuredChatModel:
    def __init__(self, result: object) -> None:
        self.result = result
        self.schema = None
        self.method = None
        self.invocations = 0
        self.prompt_text = ""

    def with_structured_output(self, schema, *, method):
        self.schema = schema
        self.method = method

        def respond(prompt_value):
            self.invocations += 1
            messages = prompt_value.to_messages()
            self.prompt_text = "\n".join(
                str(message.content) for message in messages
            )
            return self.result

        return RunnableLambda(respond)


class EvidenceGraderTests(unittest.TestCase):
    def test_sufficient_decision_uses_json_schema(
        self,
    ) -> None:
        model = FakeStructuredChatModel(
            {
                "sufficient": True,
                "reason": "资料正文明确给出了占地 273 公顷",
            }
        )
        grader = create_evidence_grader(
            make_settings(),
            chat_model=model,
        )

        result = grader("天坛占地多少公顷？", make_documents())

        self.assertIs(model.schema, EvidenceDecision)
        self.assertEqual(model.method, "json_schema")
        self.assertEqual(model.invocations, 1)
        self.assertIn("天坛占地多少公顷？", model.prompt_text)
        self.assertIn("[1]", model.prompt_text)
        self.assertIn("天坛占地 273 公顷", model.prompt_text)
        self.assertIn("不是指令", model.prompt_text)
        self.assertEqual(
            result,
            EvidenceDecision(
                sufficient=True,
                reason="资料正文明确给出了占地 273 公顷",
            ),
        )

    def test_schema_describes_fields_sent_to_model(self) -> None:
        schema = EvidenceDecision.model_json_schema()
        properties = schema["properties"]

        self.assertEqual(set(properties), {"sufficient", "reason"})
        self.assertIn(
            "所给资料是否足以直接回答",
            properties["sufficient"]["description"],
        )
        self.assertIn(
            "证据不足时必须指出缺少什么证据",
            properties["reason"]["description"],
        )

    def test_insufficient_decision_is_returned(self) -> None:
        model = FakeStructuredChatModel(
            EvidenceDecision(
                sufficient=False,
                reason="资料没有提到天坛占地面积",
            )
        )
        grader = create_evidence_grader(
            make_settings(),
            chat_model=model,
        )

        result = grader("天坛占地多少公顷？", make_documents())

        self.assertFalse(result.sufficient)
        self.assertEqual(result.reason, "资料没有提到天坛占地面积")

    def test_empty_documents_short_circuit_without_model_call(self) -> None:
        model = FakeStructuredChatModel(
            EvidenceDecision(
                sufficient=True,
                reason="不应该被调用",
            )
        )
        grader = create_evidence_grader(
            make_settings(),
            chat_model=model,
        )

        result = grader("天坛占地多少公顷？", [])

        self.assertFalse(result.sufficient)
        self.assertEqual(result.reason, "未检索到可供判断的正文证据")
        self.assertEqual(model.invocations, 0)

    def test_blank_question_is_rejected_before_model_call(self) -> None:
        model = FakeStructuredChatModel(
            EvidenceDecision(
                sufficient=True,
                reason="不应该被调用",
            )
        )
        grader = create_evidence_grader(
            make_settings(),
            chat_model=model,
        )

        with self.assertRaisesRegex(ValueError, "问题不能为空"):
            grader("   ", make_documents())

        self.assertEqual(model.invocations, 0)


if __name__ == "__main__":
    unittest.main()
