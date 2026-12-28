from __future__ import annotations

from langx_app.config import LangxRagSettings
from langx_app.graph import create_rag_graph


settings = LangxRagSettings()
vector_store, graph = create_rag_graph(
    settings,
    human_review=True,
)
