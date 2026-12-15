#!/usr/bin/env python3
"""Point a collection name at a copied collection via a Qdrant alias.

After ``qdrant_copy_with_bm25.py`` built ``--target`` from ``--name``, this
script makes ``--name`` an alias of ``--target``. The code keeps using
``--name`` (search, ingest and payload updates all work through an alias).

Two cases:
- ``--name`` is already an alias: one atomic alias change, no gap. The old
  collection stays for a rollback (switch the alias back).
- ``--name`` is a real collection: it must be deleted before an alias of the
  same name can exist. Between the delete and the alias (well under a second)
  requests to ``--name`` fail. Needs ``--delete-original``.

Checks before any change: target exists and is green, exact point counts
match, same dense vector size and distance, target has the ``bm25`` slot, and
target keeps ``text-sparse`` if the source has it (so the current code works
on the target before RAGRUN_BM25_NATIVE is switched on).

Dry run by default; ``--execute`` makes the change.

Usage:
    python scripts/qdrant_swap_to_alias.py --name rudolf-steiner-ga --target rudolf-steiner-ga-v2
    QDRANT_API_KEY=... python scripts/qdrant_swap_to_alias.py --url https://... \\
        --name rudolf-steiner-ga --target rudolf-steiner-ga-v2 --delete-original --execute
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any

import httpx

BM25_VECTOR = "bm25"
OLD_SPARSE = "text-sparse"


def _json(resp: httpx.Response) -> dict[str, Any]:
    if resp.status_code >= 400:
        raise SystemExit(f"{resp.request.method} {resp.request.url}: {resp.status_code} {resp.text[:500]}")
    return resp.json()


def alias_target(client: httpx.Client, name: str) -> str | None:
    """Collection that alias ``name`` points to, or None if ``name`` is no alias."""
    for item in _json(client.get("/aliases"))["result"]["aliases"]:
        if item["alias_name"] == name:
            return str(item["collection_name"])
    return None


def collection_info(client: httpx.Client, name: str) -> dict[str, Any]:
    return _json(client.get(f"/collections/{name}"))["result"]


def exact_count(client: httpx.Client, name: str) -> int:
    return int(_json(client.post(f"/collections/{name}/points/count", json={"exact": True}))["result"]["count"])


def check(client: httpx.Client, name: str, target: str) -> list[str]:
    """Problems that block the swap (empty list = ok)."""
    problems: list[str] = []
    src, dst = collection_info(client, name), collection_info(client, target)
    if dst.get("status") != "green":
        problems.append(f"{target} status is {dst.get('status')}, not green")
    n_src, n_dst = exact_count(client, name), exact_count(client, target)
    if n_src != n_dst:
        problems.append(f"point counts differ: {name}={n_src}, {target}={n_dst}")
    v_src = src["config"]["params"]["vectors"]
    v_dst = dst["config"]["params"]["vectors"]
    if (v_src.get("size"), v_src.get("distance")) != (v_dst.get("size"), v_dst.get("distance")):
        problems.append(f"dense vectors differ: {v_src} vs {v_dst}")
    sp_src = set((src["config"]["params"].get("sparse_vectors") or {}).keys())
    sp_dst = set((dst["config"]["params"].get("sparse_vectors") or {}).keys())
    if BM25_VECTOR not in sp_dst:
        problems.append(f"{target} has no '{BM25_VECTOR}' slot")
    if OLD_SPARSE in sp_src and OLD_SPARSE not in sp_dst:
        problems.append(f"{target} lacks '{OLD_SPARSE}' (copy with --keep-text-sparse)")
    print(f"{name}: {n_src} points, sparse {sorted(sp_src)}")
    print(f"{target}: {n_dst} points, sparse {sorted(sp_dst)}, status {dst.get('status')}")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", default="http://localhost:6333")
    ap.add_argument("--api-key", default=os.environ.get("QDRANT_API_KEY", ""))
    ap.add_argument("--name", required=True, help="name the code uses (collection or alias)")
    ap.add_argument("--target", required=True, help="copied collection the name should point to")
    ap.add_argument("--delete-original", action="store_true",
                    help="allowed to delete --name when it is a real collection")
    ap.add_argument("--execute", action="store_true", help="make the change (default: dry run)")
    args = ap.parse_args()
    if args.name == args.target:
        raise SystemExit("--name and --target must differ")
    headers = {"api-key": args.api_key} if args.api_key else {}
    with httpx.Client(base_url=args.url, timeout=120, headers=headers) as client:
        current = alias_target(client, args.name)
        if current == args.target:
            print(f"{args.name} already points to {args.target}; nothing to do")
            return 0
        problems = check(client, args.name, args.target)
        if problems:
            for p in problems:
                print("BLOCKED:", p)
            return 1
        if current is not None:
            plan = f"switch alias {args.name}: {current} -> {args.target} (atomic; {current} stays)"
            actions = [
                {"delete_alias": {"alias_name": args.name}},
                {"create_alias": {"collection_name": args.target, "alias_name": args.name}},
            ]
        else:
            if not args.delete_original:
                print(f"BLOCKED: {args.name} is a real collection; deleting it needs --delete-original")
                return 1
            plan = f"delete collection {args.name}, then alias {args.name} -> {args.target}"
            actions = [{"create_alias": {"collection_name": args.target, "alias_name": args.name}}]
        print("PLAN:", plan)
        if not args.execute:
            print("dry run; pass --execute to apply")
            return 0
        started = time.perf_counter()
        if current is None:
            _json(client.delete(f"/collections/{args.name}"))
        _json(client.post("/collections/aliases", json={"actions": actions}))
        gap_ms = (time.perf_counter() - started) * 1000
        now = alias_target(client, args.name)
        count = exact_count(client, args.name)
        print(f"done in {gap_ms:.0f} ms: {args.name} -> {now}, {count} points")
        return 0 if now == args.target else 1


if __name__ == "__main__":
    sys.exit(main())
