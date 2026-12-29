from __future__ import annotations

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    Runnable,
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
)
from langchain_qdrant import QdrantVectorStore

from src.models.chat import create_chat_model
from src.config import LangxRagSettings
from src.workflow.prompting import create_prompt, format_documents
from src.retrieval.pipeline import open_vector_store


def create_rag_chain(
    settings: LangxRagSettings,
) -> tuple[QdrantVectorStore, Runnable]:
    vector_store = open_vector_store(settings)
    retriever = vector_store.as_retriever(
        search_kwargs={"k": settings.default_top_k},
    )

    prompt = create_prompt()
    chat_model = create_chat_model(settings)
    parser = StrOutputParser()

    chain = (
        RunnableParallel(
            {
                "context": (
                    retriever
                    | RunnableLambda(format_documents)
                ),
                "question": RunnablePassthrough(),
            }
        )
        | prompt
        | chat_model
        | parser
    )

    return vector_store, chain
