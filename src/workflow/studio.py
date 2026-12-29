from __future__ import annotations

from src.config import LangxRagSettings
from src.workflow.graph import create_rag_graph


settings = LangxRagSettings()
vector_store, graph = create_rag_graph(
    settings,
    human_review=True,
)
