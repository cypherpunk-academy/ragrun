#!/usr/bin/env python3
"""Copy a Qdrant collection into a new one with a server-side German BM25 slot.

Qdrant cannot add a named sparse vector to an existing collection. This script
creates ``<source><suffix>`` with the same dense vector config, copies dense
vectors and payloads, recreates the payload indexes (plus ``source_id``), and
fills the sparse slot ``bm25`` (modifier idf) from payload ``text`` via Qdrant's
built-in ``qdrant/bm25`` inference (German Snowball stemmer, no stopwords).

The source collection is only read.

Usage:
    python scripts/qdrant_copy_with_bm25.py --source philo-von-freisinn
    python scripts/qdrant_copy_with_bm25.py --source rudolf-steiner-ga --batch 128
"""
from __future__ import annotations

import argparse
import sys
import time
from typing import Any

import httpx

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from app.infra.bm25_native import BM25_VECTOR, bm25_document  # noqa: E402


def _check(resp: httpx.Response) -> dict[str, Any]:
    if resp.status_code >= 400:
        raise SystemExit(f"{resp.request.method} {resp.request.url}: {resp.status_code} {resp.text[:500]}")
    return resp.json()


def create_target(client: httpx.Client, source: str, target: str, recreate: bool) -> dict[str, Any]:
    info = _check(client.get(f"/collections/{source}"))["result"]
    params = info["config"]["params"]
    vectors = params["vectors"]
    if not (isinstance(vectors, dict) and "size" in vectors):
        raise SystemExit(f"{source}: expected one unnamed dense vector, got {vectors}")
    exists = client.get(f"/collections/{target}").status_code == 200
    if exists and not recreate:
        raise SystemExit(f"{target} exists; pass --recreate to drop it first")
    if exists:
        _check(client.delete(f"/collections/{target}"))
    body = {
        "vectors": {"size": vectors["size"], "distance": vectors["distance"]},
        "sparse_vectors": {BM25_VECTOR: {"modifier": "idf"}},
    }
    _check(client.put(f"/collections/{target}", json=body))
    schema = dict(info.get("payload_schema") or {})
    schema.setdefault("source_id", {"data_type": "keyword"})
    for field, spec in schema.items():
        field_schema: Any = spec.get("params") or spec.get("data_type")
        _check(client.put(f"/collections/{target}/index", params={"wait": "true"},
                          json={"field_name": field, "field_schema": field_schema}))
    return info


def copy_points(client: httpx.Client, source: str, target: str, batch: int, total: int) -> int:
    offset: Any = None
    copied = 0
    started = time.time()
    while True:
        body: dict[str, Any] = {"limit": batch, "with_payload": True, "with_vector": True}
        if offset is not None:
            body["offset"] = offset
        page = _check(client.post(f"/collections/{source}/points/scroll", json=body))["result"]
        points = page.get("points") or []
        if points:
            out = []
            for p in points:
                vec = p.get("vector")
                dense = vec.get("") if isinstance(vec, dict) else vec
                vectors: dict[str, Any] = {"": dense}
                text = (p.get("payload") or {}).get("text")
                if isinstance(text, str) and text.strip():
                    vectors[BM25_VECTOR] = bm25_document(text)
                out.append({"id": p["id"], "vector": vectors, "payload": p.get("payload") or {}})
            _check(client.put(f"/collections/{target}/points", params={"wait": "true"}, json={"points": out}))
            copied += len(out)
            rate = copied / max(time.time() - started, 1e-6)
            print(f"{target}: {copied}/{total} ({rate:.0f}/s)", flush=True)
        offset = page.get("next_page_offset")
        if offset is None:
            return copied


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", default="http://localhost:6333")
    ap.add_argument("--source", required=True)
    ap.add_argument("--suffix", default="-bm25de")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--recreate", action="store_true")
    args = ap.parse_args()
    target = args.source + args.suffix
    with httpx.Client(base_url=args.url, timeout=300) as client:
        info = create_target(client, args.source, target, args.recreate)
        total = int(info.get("points_count") or 0)
        copied = copy_points(client, args.source, target, args.batch, total)
        count = _check(client.post(f"/collections/{target}/points/count", json={"exact": True}))["result"]["count"]
    print(f"done: {args.source} -> {target}, copied {copied}, target count {count}, source {total}")
    return 0 if count == total else 1


if __name__ == "__main__":
    sys.exit(main())
