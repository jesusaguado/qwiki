"""Data models for document management."""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional
from uuid import UUID


@dataclass
class DocumentMetadata:
    """Metadata for a document in the index."""

    id: UUID
    file_path: Path
    file_name: str
    content_hash: str
    file_size: int
    last_modified: datetime
    indexed_at: datetime
    last_queried_at: Optional[datetime]
    chunk_count: int
    status: str
    created_at: datetime


@dataclass
class DocumentAddResult:
    """Result of adding a document to the index."""

    success: bool
    file_path: Path
    doc_id: Optional[UUID] = None
    chunks_created: int = 0
    error: Optional[str] = None


@dataclass
class DocumentUpdateResult:
    """Result of updating a document in the index."""

    success: bool
    file_path: Path
    changed: bool
    doc_id: Optional[UUID] = None
    chunks_created: int = 0
    error: Optional[str] = None


@dataclass
class ChangeSet:
    """Set of file changes detected during directory scan."""

    new_files: list[Path]
    modified_files: list[Path]
    deleted_files: list[Path]

    @property
    def total_changes(self) -> int:
        """Total number of changes across all categories."""
        return len(self.new_files) + len(self.modified_files) + len(self.deleted_files)

    @property
    def has_changes(self) -> bool:
        """Whether there are any changes."""
        return self.total_changes > 0


@dataclass
class RefreshResult:
    """Result of a refresh operation."""

    added: int
    updated: int
    deleted: int
    errors: list[str]
    duration_seconds: float

    @property
    def total_processed(self) -> int:
        """Total files processed (successful operations only)."""
        return self.added + self.updated + self.deleted

    @property
    def has_errors(self) -> bool:
        """Whether any errors occurred."""
        return len(self.errors) > 0


@dataclass
class RebuildResult:
    """Result of a rebuild operation."""

    indexed: int
    errors: list[str]
    duration_seconds: float

    @property
    def has_errors(self) -> bool:
        """Whether any errors occurred."""
        return len(self.errors) > 0
