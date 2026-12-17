"""Repository protocol boundaries (Postgres-backed today)."""
from __future__ import annotations

from typing import Any, Protocol, Sequence


class CatalogPort(Protocol):
    """Read-only catalogue: sources, segments, chunk text."""

    async def list_sources(self) -> list[dict[str, Any]]: ...

    async def list_segments(self, source_id: str) -> list[dict[str, Any]]: ...

    async def get_chunk_text(self, chunk_id: str, *, source_id: str | None = None) -> dict[str, Any] | None: ...
