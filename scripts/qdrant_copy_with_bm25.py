#!/usr/bin/env python3
"""Copy a Qdrant collection into a new one with a server-side German BM25 slot.

Qdrant cannot add a named sparse vector to an existing collection. This script
creates the target with the source's dense vector, HNSW and optimizer config,
copies dense vectors and payloads unchanged (nothing is re-embedded), recreates
the payload indexes (plus ``source_id``), and fills the sparse slot ``bm25``
(modifier idf) via Qdrant's built-in ``qdrant/bm25`` inference from the
normalized chunk text (same normalization as ingest: no <q>/<i> tags, no
"16| " markers, no soft hyphens).

With ``--keep-text-sparse`` the old fastembed slot ``text-sparse`` is copied
too, so the target also serves the current code. That makes an alias switch
safe before the code switch (RAGRUN_BM25_NATIVE).

The source collection is only read.

Usage (local experiment, target <source>-bm25de):
    python scripts/qdrant_copy_with_bm25.py --source philo-von-freisinn --recreate
Production (separate target, then switch an alias by hand):
    QDRANT_API_KEY=... python scripts/qdrant_copy_with_bm25.py --url https://... \\
        --source rudolf-steiner-ga --target rudolf-steiner-ga-v2 --keep-text-sparse
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any

import httpx

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from app.infra.bm25_native import (  # noqa: E402
    BM25_VECTOR,
    bm25_document,
    normalize_index_text,
)

OLD_SPARSE = "text-sparse"


def _check(resp: httpx.Response) -> dict[str, Any]:
    if resp.status_code >= 400:
        raise SystemExit(f"{resp.request.method} {resp.request.url}: {resp.status_code} {resp.text[:500]}")
    return resp.json()


def create_target(
    client: httpx.Client, source: str, target: str, *, recreate: bool, keep_text_sparse: bool
) -> dict[str, Any]:
    info = _check(client.get(f"/collections/{source}"))["result"]
    config = info["config"]
    params = config["params"]
    vectors = params["vectors"]
    if not (isinstance(vectors, dict) and "size" in vectors):
        raise SystemExit(f"{source}: expected one unnamed dense vector, got {vectors}")
    exists = client.get(f"/collections/{target}").status_code == 200
    if exists and not recreate:
        raise SystemExit(f"{target} exists; pass --recreate to drop it first")
    if exists:
        _check(client.delete(f"/collections/{target}"))
    sparse: dict[str, Any] = {BM25_VECTOR: {"modifier": "idf"}}
    if keep_text_sparse:
        old = (params.get("sparse_vectors") or {}).get(OLD_SPARSE)
        if old is None:
            raise SystemExit(f"{source} has no {OLD_SPARSE} slot to keep")
        sparse[OLD_SPARSE] = old
    body: dict[str, Any] = {
        "vectors": {"size": vectors["size"], "distance": vectors["distance"]},
        "sparse_vectors": sparse,
    }
    hnsw = config.get("hnsw_config") or {}
    if hnsw.get("m") or hnsw.get("ef_construct"):
        body["hnsw_config"] = {k: hnsw[k] for k in ("m", "ef_construct") if hnsw.get(k)}
    _check(client.put(f"/collections/{target}", json=body))
    schema = dict(info.get("payload_schema") or {})
    schema.setdefault("source_id", {"data_type": "keyword"})
    for field, spec in schema.items():
        field_schema: Any = spec.get("params") or spec.get("data_type")
        _check(client.put(f"/collections/{target}/index", params={"wait": "true"},
                          json={"field_name": field, "field_schema": field_schema}))
    return info


def target_point(point: dict[str, Any], *, keep_text_sparse: bool) -> dict[str, Any]:
    """One source point as target point: same id, dense vector and payload, plus BM25."""
    vec = point.get("vector")
    dense = vec.get("") if isinstance(vec, dict) else vec
    vectors: dict[str, Any] = {"": dense}
    if keep_text_sparse and isinstance(vec, dict) and vec.get(OLD_SPARSE):
        vectors[OLD_SPARSE] = vec[OLD_SPARSE]
    payload = point.get("payload") or {}
    text = payload.get("text")
    if payload.get("embed_text_hash"):
        # Indexed from embed_text, which is not in the payload: reuse the vector, never the text.
        if not (isinstance(vec, dict) and vec.get(BM25_VECTOR)):
            raise SystemExit(f"point {point['id']} has embed_text but no bm25 vector; re-embed it")
        vectors[BM25_VECTOR] = vec[BM25_VECTOR]
    elif isinstance(text, str):
        index_text = normalize_index_text(text)
        if index_text.strip():
            vectors[BM25_VECTOR] = bm25_document(index_text)
    return {"id": point["id"], "vector": vectors, "payload": point.get("payload") or {}}


def copy_points(
    client: httpx.Client, source: str, target: str, batch: int, total: int, *, keep_text_sparse: bool
) -> int:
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
            out = [target_point(p, keep_text_sparse=keep_text_sparse) for p in points]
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
    ap.add_argument("--api-key", default=os.environ.get("QDRANT_API_KEY", ""))
    ap.add_argument("--source", required=True)
    ap.add_argument("--target", help="target collection (default: <source><suffix>)")
    ap.add_argument("--suffix", default="-bm25de")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--recreate", action="store_true")
    ap.add_argument("--keep-text-sparse", action="store_true", help="copy the old fastembed slot too")
    args = ap.parse_args()
    target = args.target or (args.source + args.suffix)
    if target == args.source:
        raise SystemExit("target must differ from source")
    headers = {"api-key": args.api_key} if args.api_key else {}
    with httpx.Client(base_url=args.url, timeout=300, headers=headers) as client:
        info = create_target(
            client, args.source, target, recreate=args.recreate, keep_text_sparse=args.keep_text_sparse
        )
        total = int(info.get("points_count") or 0)
        copied = copy_points(
            client, args.source, target, args.batch, total, keep_text_sparse=args.keep_text_sparse
        )
        count = _check(client.post(f"/collections/{target}/points/count", json={"exact": True}))["result"]["count"]
    print(f"done: {args.source} -> {target}, copied {copied}, target count {count}, source {total}")
    return 0 if count == total else 1


if __name__ == "__main__":
    sys.exit(main())
