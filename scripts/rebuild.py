from __future__ import annotations

from src.config import LangxRagSettings
from src.index_pipeline import rebuild_local_index


def main() -> int:
    result = rebuild_local_index(LangxRagSettings())
    if result.build is None:
        raise RuntimeError("全量重建没有产生索引")

    indexing = result.build.manifest["indexing"]
    print("status:", result.status)
    print("collection:", result.build.collection_name)
    print("points:", result.build.manifest["point_count"])
    print("embedded_chunks:", indexing["embedded_chunk_count"])
    print("registry:", result.registry_path)
    print("manifest:", result.build.manifest_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
