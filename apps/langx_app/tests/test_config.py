from __future__ import annotations

import unittest

from pydantic import ValidationError

from langx_app.config import LangxRagSettings


def make_settings(
    *,
    dense_weight: float = 0.5,
    bm25_weight: float = 0.5,
) -> LangxRagSettings:
    return LangxRagSettings(
        _env_file=None,
        siliconflow_api_key="test-key",
        siliconflow_base_url="https://example.test/v1",
        embedding_model="test-embedding",
        siliconflow_chat_model="test-chat",
        dense_weight=dense_weight,
        bm25_weight=bm25_weight,
    )


class ConfigTests(unittest.TestCase):
    def test_retrieval_weights_default_to_equal(self) -> None:
        settings = make_settings()

        self.assertEqual(settings.dense_weight, 0.5)
        self.assertEqual(settings.bm25_weight, 0.5)

    def test_retrieval_weights_must_sum_to_one(self) -> None:
        with self.assertRaisesRegex(
            ValidationError,
            "之和必须为 1",
        ):
            make_settings(
                dense_weight=0.7,
                bm25_weight=0.4,
            )


if __name__ == "__main__":
    unittest.main()
