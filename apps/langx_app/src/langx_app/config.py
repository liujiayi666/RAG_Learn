from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

APP_ROOT = Path(__file__).resolve().parents[2]
REPOSITORY_ROOT = APP_ROOT.parents[1]
RetrievalMode = Literal["hybrid_child", "parent_document"]


class LangxRagSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(
            REPOSITORY_ROOT / ".env",
            APP_ROOT / ".env",
        ),
        env_file_encoding="utf-8",
        extra="ignore",
        env_ignore_empty=True,
    )

    siliconflow_api_key: SecretStr
    siliconflow_base_url: str
    embedding_model: str
    siliconflow_chat_model: str

    default_top_k: int = Field(default=5, ge=1)
    candidate_depth: int = Field(default=20, ge=1)
    rrf_constant: int = Field(default=60, ge=1)
    graph_max_rewrites: int = Field(default=1, ge=0, le=3)
    retrieval_mode: RetrievalMode = "parent_document"
    context_max_chars: int = Field(default=6000, gt=0)
    chat_temperature: float = Field(default=0.0, ge=0.0, le=2.0)

    qdrant_path: Path = APP_ROOT / ".qdrant" / "data"
    checkpoint_db_path: Path = APP_ROOT / ".langgraph" / "checkpoints.sqlite"

    @property
    def repository_root(self) -> Path:
        return REPOSITORY_ROOT
