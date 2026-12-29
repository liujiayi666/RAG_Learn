from __future__ import annotations

from src.config import LangxRagSettings
from src.index_pipeline import sync_local_documents


def main() -> None:
    """兼容入口：执行一次带 Registry 检测的增量同步。"""

    result = sync_local_documents(LangxRagSettings())
    print("status:", result.status)
    if result.build is not None:
        print("collection:", result.build.collection_name)
        print("manifest:", result.build.manifest_path)


if __name__ == "__main__":
    main()
