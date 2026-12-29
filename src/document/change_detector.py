from __future__ import annotations

from dataclasses import dataclass

from src.document.registry import DocumentRegistry
from src.document.scanner import ScanResult


@dataclass(frozen=True)
class ChangeSet:
    added: tuple[str, ...]
    modified: tuple[str, ...]
    deleted: tuple[str, ...]
    unchanged: tuple[str, ...]
    missing: tuple[str, ...]
    unregistered: tuple[str, ...]

    @property
    def has_changes(self) -> bool:
        return bool(self.added or self.modified or self.deleted)


def detect_changes(
    scan: ScanResult,
    registry: DocumentRegistry,
) -> ChangeSet:
    current = {
        document.doc_id: document
        for document in scan.documents
    }
    added: list[str] = []
    modified: list[str] = []
    unchanged: list[str] = []

    for doc_id, document in current.items():
        previous = registry.documents.get(doc_id)
        if previous is None:
            added.append(doc_id)
        elif (
            previous.relative_path != document.relative_path
            or previous.file_sha256 != document.sha256
            or previous.catalog_entry_sha256
            != document.catalog_entry_sha256
        ):
            modified.append(doc_id)
        else:
            unchanged.append(doc_id)

    deleted = sorted(set(registry.documents) - set(current))
    return ChangeSet(
        added=tuple(sorted(added)),
        modified=tuple(sorted(modified)),
        deleted=tuple(deleted),
        unchanged=tuple(sorted(unchanged)),
        missing=scan.missing,
        unregistered=scan.unregistered,
    )
