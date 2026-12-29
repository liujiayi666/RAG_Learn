from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from src.config import LangxRagSettings
from src.index_pipeline import rebuild_local_index, sync_local_documents


class FakeEmbeddingModel:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.texts: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self.fail:
            raise RuntimeError("embedding failed")
        self.texts.extend(texts)
        return [
            [
                float(value) / 255
                for value in hashlib.sha256(text.encode()).digest()[:4]
            ]
            for text in texts
        ]


def make_settings(root: Path) -> LangxRagSettings:
    return LangxRagSettings(
        _env_file=None,
        project_root=root,
        qdrant_path=root / "data" / "qdrant",
        siliconflow_api_key="test-key",
        siliconflow_base_url="https://example.test/v1",
        embedding_model="test-embedding",
        siliconflow_chat_model="test-chat",
    )


def write_project(root: Path, *, a_body: str = "甲内容。") -> None:
    catalog = root / "catalog"
    knowledge = root / "knowledge_base"
    catalog.mkdir(exist_ok=True)
    knowledge.mkdir(exist_ok=True)
    (catalog / "catalog.yaml").write_text(
        """schema_version: 1
content_roots:
  - knowledge_base
taxonomy: {}
documents:
  doc-a:
    title: 甲文档
    content_uri: knowledge_base/a.md
    media_type: text/markdown
    source: https://example.test/a
  doc-b:
    title: 乙文档
    content_uri: knowledge_base/b.md
    media_type: text/markdown
    source: https://example.test/b
""",
        encoding="utf-8",
    )
    (knowledge / "a.md").write_text(
        f"# 甲文档\n\n## 正文\n\n{a_body}\n",
        encoding="utf-8",
    )
    (knowledge / "b.md").write_text(
        "# 乙文档\n\n## 正文\n\n乙内容。\n",
        encoding="utf-8",
    )


class DocumentSyncTests(unittest.TestCase):
    def test_detects_add_modify_delete_and_updates_registry_atomically(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            write_project(root)
            settings = make_settings(root)

            first_model = FakeEmbeddingModel()
            first = sync_local_documents(
                settings,
                embedding_model=first_model,
                build_id="sync-001",
            )
            self.assertEqual(first.status, "updated")
            self.assertEqual(first.changes.added, ("doc-a", "doc-b"))
            self.assertEqual(len(first_model.texts), 2)
            self.assertTrue(settings.registry_path.is_file())
            active_path = settings.manifest_dir / "index_manifest.json"
            self.assertEqual(
                json.loads(active_path.read_text(encoding="utf-8"))[
                    "build_id"
                ],
                "sync-001",
            )

            second_model = FakeEmbeddingModel()
            second = sync_local_documents(
                settings,
                embedding_model=second_model,
                build_id="sync-unchanged",
            )
            self.assertEqual(second.status, "unchanged")
            self.assertIsNone(second.build)
            self.assertEqual(second_model.texts, [])
            self.assertFalse(
                (settings.manifest_dir / "sync-unchanged.json").exists()
            )

            catalog_path = root / "catalog" / "catalog.yaml"
            catalog_path.write_text(
                catalog_path.read_text(encoding="utf-8").replace(
                    "https://example.test/a",
                    "https://example.test/a-v2",
                ),
                encoding="utf-8",
            )
            metadata_model = FakeEmbeddingModel()
            metadata_sync = sync_local_documents(
                settings,
                embedding_model=metadata_model,
                build_id="sync-metadata",
            )
            self.assertEqual(metadata_sync.changes.modified, ("doc-a",))
            self.assertEqual(metadata_model.texts, [])
            self.assertEqual(
                metadata_sync.build.manifest["indexing"][
                    "embedded_chunk_count"
                ],
                0,
            )
            self.assertEqual(
                metadata_sync.build.manifest["indexing"][
                    "reused_chunk_count"
                ],
                1,
            )

            (root / "knowledge_base" / "a.md").write_text(
                "# 甲文档\n\n## 正文\n\n甲内容已经修改。\n",
                encoding="utf-8",
            )
            (root / "knowledge_base" / "extra.md").write_text(
                "未登记内容。",
                encoding="utf-8",
            )
            modified_model = FakeEmbeddingModel()
            modified = sync_local_documents(
                settings,
                embedding_model=modified_model,
                build_id="sync-002",
            )
            self.assertEqual(modified.changes.modified, ("doc-a",))
            self.assertEqual(
                modified.changes.unregistered,
                ("knowledge_base/extra.md",),
            )
            self.assertEqual(len(modified_model.texts), 1)
            self.assertEqual(
                modified.build.manifest["indexing"]["reused_chunk_count"],
                0,
            )
            self.assertEqual(
                modified.build.manifest["indexing"]["embedded_chunk_count"],
                1,
            )
            self.assertEqual(
                modified.build.manifest["indexing"]["deleted_point_count"],
                1,
            )

            registry = json.loads(
                settings.registry_path.read_text(encoding="utf-8")
            )
            self.assertEqual(set(registry["documents"]), {"doc-a", "doc-b"})

            (root / "knowledge_base" / "b.md").unlink()
            deleted_model = FakeEmbeddingModel()
            deleted = sync_local_documents(
                settings,
                embedding_model=deleted_model,
                build_id="sync-003",
            )
            self.assertEqual(deleted.changes.deleted, ("doc-b",))
            self.assertEqual(deleted.changes.missing, ("doc-b",))
            self.assertEqual(deleted_model.texts, [])
            self.assertEqual(
                deleted.build.manifest["indexing"]["deleted_point_count"],
                1,
            )
            registry = json.loads(
                settings.registry_path.read_text(encoding="utf-8")
            )
            self.assertEqual(set(registry["documents"]), {"doc-a"})

            (root / "knowledge_base" / "a.md").write_text(
                "# 甲文档\n\n## 正文\n\n这次 Embedding 会失败。\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "embedding failed"):
                sync_local_documents(
                    settings,
                    embedding_model=FakeEmbeddingModel(fail=True),
                    build_id="sync-failed",
                )
            self.assertEqual(
                json.loads(active_path.read_text(encoding="utf-8"))[
                    "build_id"
                ],
                "sync-003",
            )
            failed_registry = json.loads(
                settings.registry_path.read_text(encoding="utf-8")
            )
            self.assertEqual(
                failed_registry["documents"]["doc-a"]["file_sha256"],
                registry["documents"]["doc-a"]["file_sha256"],
            )

    def test_rebuild_ignores_old_vectors_and_registers_current_files(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            write_project(root)
            settings = make_settings(root)
            first = sync_local_documents(
                settings,
                embedding_model=FakeEmbeddingModel(),
                build_id="sync-001",
            )

            rebuild_model = FakeEmbeddingModel()
            rebuilt = rebuild_local_index(
                settings,
                embedding_model=rebuild_model,
                build_id="rebuild-001",
            )

            self.assertEqual(rebuilt.status, "rebuilt")
            self.assertEqual(len(rebuild_model.texts), 2)
            self.assertEqual(rebuilt.build.manifest["operation"], "rebuild")
            self.assertEqual(
                rebuilt.build.manifest["indexing"]["reused_chunk_count"],
                0,
            )
            self.assertEqual(
                rebuilt.build.collection_name,
                "langchain_attractions_v4",
            )


if __name__ == "__main__":
    unittest.main()
