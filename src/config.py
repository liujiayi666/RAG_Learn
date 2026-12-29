from __future__ import annotations

import math
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

APP_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = APP_ROOT
RetrievalMode = Literal["hybrid_child", "parent_document"]


class LangxRagSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=REPOSITORY_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        env_ignore_empty=True,
    )

    project_root: Path = APP_ROOT
    siliconflow_api_key: SecretStr
    siliconflow_base_url: str
    embedding_model: str
    siliconflow_chat_model: str

    default_top_k: int = Field(default=5, ge=1)
    candidate_depth: int = Field(default=20, ge=1)
    dense_weight: float = Field(default=0.5, gt=0.0, lt=1.0)
    bm25_weight: float = Field(default=0.5, gt=0.0, lt=1.0)
    rrf_constant: int = Field(default=60, ge=1)
    graph_max_rewrites: int = Field(default=1, ge=0, le=3)
    retrieval_mode: RetrievalMode = "parent_document"
    context_max_chars: int = Field(default=6000, gt=0)
    chat_temperature: float = Field(default=0.0, ge=0.0, le=2.0)

    ragas_judge_model: str = "deepseek-ai/DeepSeek-V4-Flash"
    ragas_embedding_model: str = "Qwen/Qwen3-VL-Embedding-8B"
    ragas_strictness: int = Field(default=3, ge=1)
    ragas_judge_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    ragas_max_concurrency: int = Field(default=3, ge=1)
    ragas_request_timeout_seconds: float = Field(default=60.0, gt=0)
    ragas_max_retries: int = Field(default=1, ge=0, le=5)
    ragas_retry_max_concurrency: int = Field(default=1, ge=1)
    ragas_retry_request_timeout_seconds: float = Field(
        default=120.0,
        gt=0,
    )
    ragas_retry_max_retries: int = Field(default=3, ge=0, le=5)

    qdrant_path: Path = APP_ROOT / "data" / "qdrant"
    checkpoint_db_path: Path = APP_ROOT / ".langgraph" / "checkpoints.sqlite"

    @model_validator(mode="after")
    def validate_retrieval_weights(self) -> Self:
        if not math.isclose(
            self.dense_weight + self.bm25_weight,
            1.0,
            abs_tol=1e-9,
        ):
            raise ValueError(
                "dense_weight 与 bm25_weight 之和必须为 1"
            )
        return self

    @property
    def repository_root(self) -> Path:
        return self.project_root

    @property
    def data_dir(self) -> Path:
        return self.project_root / "data"

    @property
    def registry_path(self) -> Path:
        return self.data_dir / "registry" / "documents.json"

    @property
    def manifest_dir(self) -> Path:
        return self.data_dir / "manifests"
