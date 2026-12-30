"""Word variants for the BM25 branch, e.g. name forms that differ between editions.

The groups live in ragkeep (``wortvarianten.yaml``) and apply to every collection.
A query containing one form is searched with the others as well. The file is
optional and read again when it changes.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

import yaml

from app.config import settings

logger = logging.getLogger(__name__)

_WORD = re.compile(r"\w+")
Table = dict[str, tuple[str, ...]]
_cache: tuple[Path, int, Table] | None = None


def variants_path() -> Path:
    return Path(settings.assistants_root).parent / "wortvarianten.yaml"


def _parse(raw: str) -> Table:
    table: Table = {}
    for group in yaml.safe_load(raw) or []:
        forms = tuple(str(form) for form in group)
        for form in forms:
            table[form.lower()] = tuple(
                dict.fromkeys((*table.get(form.lower(), ()), *forms))
            )
    return table


def _load() -> Table:
    global _cache
    path = variants_path()
    try:
        stamp = path.stat().st_mtime_ns
    except FileNotFoundError:
        return {}
    if _cache and _cache[:2] == (path, stamp):
        return _cache[2]
    try:
        table = _parse(path.read_text(encoding="utf-8"))
    except (yaml.YAMLError, TypeError, OSError):
        # A typo in the list must not break search: keep the last good version.
        logger.exception("Cannot read %s", path)
        table = _cache[2] if _cache else {}
    _cache = (path, stamp, table)
    return table


def with_word_variants(query: str) -> str:
    """The query followed by the other forms of every listed word in it."""
    table = _load()
    words = [w.lower() for w in _WORD.findall(query)]
    seen = set(words)
    added: list[str] = []
    for word in words:
        forms = table.get(word) or (table.get(word[:-1]) if word.endswith("s") else None)
        for form in forms or ():
            if form.lower() not in seen:
                seen.add(form.lower())
                added.append(form)
    return f"{query} {' '.join(added)}" if added else query
