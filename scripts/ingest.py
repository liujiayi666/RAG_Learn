from __future__ import annotations

from src.config import LangxRagSettings
from src.index_pipeline import sync_local_documents


def main() -> int:
    result = sync_local_documents(LangxRagSettings())
    changes = result.changes

    print("status:", result.status)
    print("added:", ", ".join(changes.added) or "-")
    print("modified:", ", ".join(changes.modified) or "-")
    print("deleted:", ", ".join(changes.deleted) or "-")
    print("unchanged:", len(changes.unchanged))
    print("missing:", ", ".join(changes.missing) or "-")
    print("unregistered:", ", ".join(changes.unregistered) or "-")
    print("registry:", result.registry_path)

    if result.build is not None:
        indexing = result.build.manifest["indexing"]
        print("collection:", result.build.collection_name)
        print("reused_chunks:", indexing["reused_chunk_count"])
        print("embedded_chunks:", indexing["embedded_chunk_count"])
        print("upserted_points:", indexing["upserted_point_count"])
        print("deleted_points:", indexing["deleted_point_count"])
        print("manifest:", result.build.manifest_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
