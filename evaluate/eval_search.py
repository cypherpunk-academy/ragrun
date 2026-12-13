#!/usr/bin/env python3
"""Run the search test corpus (E2) for search_corpus and search_ga and freeze a baseline.

Plan: ragxxx/plans/in_progress/suche-lesen-web-testkorpus-baseline.md

Calls the MCP tool functions directly (no MCP transport). Needs the same environment as
the server (``.env`` in the repo root: Qdrant, Postgres, embeddings).

  .venv/bin/python evaluate/eval_search.py --label baseline-A
  .venv/bin/python evaluate/eval_search.py --compare evaluate/results/<file>.json
  .venv/bin/python evaluate/eval_search.py --rescore evaluate/results/<file>.json

``--rescore`` recomputes the metrics of a stored run against the current YAML
(after expected places were corrected) without searching again.

Writes ``evaluate/results/<stamp>-search-<label>.json`` and prints a summary.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import statistics
import subprocess
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import yaml  # noqa: E402

DEFAULT_CORPORA = (
    ROOT / "evaluate" / "corpus_search_testkorpus.yaml",
    ROOT / "evaluate" / "ga_search_testkorpus.yaml",
)
RUN_STATUSES = ("review", "ready", "observe")
RUN_TOOLS = ("search_corpus", "search_ga")
POOL_K = 50  # candidate pool checked for recall_at_pool (app_search caps at 50)
TITLE_SCORE = 0.5  # app_search gives title-path hits a fixed score >= 0.5; hybrid RRF is ~0.03


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------


def _norm(value: Any) -> str:
    return str(value or "").replace("­", "").strip()


def _hit_matches(hit: dict[str, Any], item: dict[str, Any]) -> bool:
    """True when every key given in ``item`` matches the hit."""
    keys = [k for k in ("chunk_id", "source_id", "segment_title", "lecture_id", "ga") if item.get(k)]
    if not keys and item.get("page") is None:
        return False
    for key in keys:
        if _norm(hit.get(key)).casefold() != _norm(item.get(key)).casefold():
            return False
    if item.get("page") is not None:
        lo = int(item["page"])
        hi = int(item.get("page_to") or lo)
        start = hit.get("page_start")
        end = hit.get("page_end") or start
        if start is None:
            return False
        if int(end) < lo or int(start) > hi:
            return False
    return True


def _assign(hits: list[dict[str, Any]], expected: list[dict[str, Any]], k: int) -> tuple[list[float], dict[int, int]]:
    """Grades of the first ``k`` hits and the first rank (1-based) of each expected item."""
    grades: list[float] = []
    first_rank: dict[int, int] = {}
    for rank, hit in enumerate(hits[:k], start=1):
        grade = 0.0
        for idx, item in enumerate(expected):
            if _hit_matches(hit, item):
                if idx not in first_rank:
                    first_rank[idx] = rank
                    grade = max(grade, float(item.get("relevance") or 0))
        grades.append(grade)
    return grades, first_rank


def _dcg(grades: list[float]) -> float:
    return sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(grades))


def _recall(first_rank: dict[int, int], expected: list[dict[str, Any]], levels: set[int], k: int) -> float | None:
    wanted = [i for i, item in enumerate(expected) if int(item.get("relevance") or 0) in levels]
    if not wanted:
        return None
    return sum(1 for i in wanted if first_rank.get(i, k + 1) <= k) / len(wanted)


def _wegweiser_match(entry: dict[str, Any], item: dict[str, Any]) -> bool:
    if item.get("kind") and _norm(entry.get("kind")) != _norm(item["kind"]):
        return False
    title = _norm(entry.get("titel"))
    if item.get("titel") and title != _norm(item["titel"]):
        return False
    if item.get("titel_prefix") and not title.startswith(_norm(item["titel_prefix"])):
        return False
    return True


def score_case(row: dict[str, Any], case: dict[str, Any]) -> dict[str, Any]:
    """Metrics for one stored run row against the case's current expectations."""
    hits = row.get("hits") or []
    pool = row.get("pool") or []
    expected = list(case.get("expected") or [])
    status = case.get("status")
    metrics: dict[str, Any] = {}

    # Shape metrics, also for observe and negative cases.
    segments = Counter((_norm(h.get("source_id")), _norm(h.get("segment_title") or h.get("lecture_id"))) for h in hits[:10])
    metrics["max_per_segment_top10"] = max(segments.values()) if segments else 0
    metrics["distinct_sources_top10"] = len({_norm(h.get("source_id") or h.get("ga")) for h in hits[:10]})
    metrics["type_mix_top10"] = dict(Counter(h.get("chunk_type") for h in hits[:10]))
    metrics["title_hits_top10"] = sum(1 for h in hits[:10] if (h.get("score") or 0) >= TITLE_SCORE) if row.get("tool") == "search_corpus" else None
    accept = case.get("accept") or {}
    if accept.get("max_per_segment_top10") is not None:
        metrics["accept_max_per_segment"] = metrics["max_per_segment_top10"] <= int(accept["max_per_segment_top10"])

    if status == "observe":
        metrics["kind"] = "observe"
        return metrics
    if not expected:
        metrics["kind"] = "negative"
        metrics["top_score"] = hits[0].get("score") if hits else None
        return metrics

    metrics["kind"] = "positive"
    grades, first_rank = _assign(hits, expected, 10)
    ideal = sorted((float(i.get("relevance") or 0) for i in expected), reverse=True)[:10]
    idcg = _dcg(ideal)
    metrics["ndcg_at_10"] = _dcg(grades) / idcg if idcg > 0 else 0.0
    metrics["recall_at_5_haupt"] = _recall(first_rank, expected, {2}, 5)
    metrics["recall_at_10_haupt"] = _recall(first_rank, expected, {2}, 10)
    metrics["recall_at_10_all"] = _recall(first_rank, expected, {1, 2}, 10)
    haupt_ranks = [r for i, r in first_rank.items() if int(expected[i].get("relevance") or 0) == 2]
    metrics["mrr_haupt"] = (1.0 / min(haupt_ranks)) if haupt_ranks else (0.0 if any(int(e.get("relevance") or 0) == 2 for e in expected) else None)
    metrics["expected_in_top10"] = len(first_rank)
    metrics["expected_ranks"] = {str(i): first_rank.get(i) for i in range(len(expected))}
    if pool:
        _g, pool_rank = _assign(pool, expected, len(pool))
        metrics["recall_at_pool_haupt"] = _recall(pool_rank, expected, {2}, len(pool))
    weg_expected = list(case.get("expected_wegweiser") or [])
    if weg_expected:
        weg = row.get("wegweiser") or []
        found = sum(1 for item in weg_expected if any(_wegweiser_match(w, item) for w in weg))
        metrics["recall_wegweiser"] = found / len(weg_expected)
    return metrics


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------


def _slim_corpus_hit(hit: dict[str, Any]) -> dict[str, Any]:
    cit = hit.get("citation") or {}
    return {
        "chunk_id": hit.get("chunk_id"),
        "chunk_type": hit.get("chunk_type"),
        "source_id": hit.get("source_id"),
        "segment_title": hit.get("segment_title") or cit.get("segment_title"),
        "title": hit.get("title"),
        "paragraph_number": cit.get("paragraph_number"),
        "score": hit.get("score"),
        "text": _norm(hit.get("text"))[:200],
    }


def _slim_ga_hit(hit: dict[str, Any]) -> dict[str, Any]:
    return {
        "chunk_id": hit.get("chunk_id"),
        "chunk_type": hit.get("chunk_type"),
        "ga": hit.get("ga"),
        "page_start": hit.get("page_start"),
        "page_end": hit.get("page_end"),
        "lecture_id": hit.get("lecture_id"),
        "lecture_date": hit.get("lecture_date"),
        "segment_id": hit.get("segment_id"),
        "vortragstitel": hit.get("vortragstitel"),
        "score": hit.get("score"),
        "text": _norm(hit.get("text"))[:200],
    }


async def _run_one(case: dict[str, Any], query: str, variant: str) -> dict[str, Any]:
    from app.mcp_server.tools import _search_ga_collection, get_engine, search_corpus
    from app.services.app_search_service import app_search

    tool = case["tool"]
    limit = int(case.get("limit") or 10)
    row: dict[str, Any] = {"id": case["id"], "variant": variant, "tool": tool, "query": query}
    started = time.perf_counter()
    if tool == "search_corpus":
        result = await search_corpus(
            query=query, types=case.get("types"), limit=limit, source_id=case.get("source_id")
        )
        row["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
        if result.get("error"):
            row["error"] = result
            return row
        row["hits"] = [_slim_corpus_hit(h) for h in result.get("hits") or []]
        row["wegweiser"] = [
            {"kind": w.get("kind"), "titel": w.get("titel"), "ref": w.get("ref")}
            for w in result.get("wegweiser") or []
        ]
        pool = await app_search(query=query, types=case.get("types"), limit=POOL_K, engine=get_engine())
        row["pool"] = [
            {k: p.get(k) for k in ("chunk_id", "chunk_type", "source_id", "segment_title", "score")}
            for p in pool
        ]
    else:
        result = await _search_ga_collection(
            query=query,
            chunk_types=list(case.get("chunk_types") or ["ga_text"]),
            ga=case.get("ga"),
            lecture_id=case.get("lecture_id"),
            limit=limit,
            full_text=False,
        )
        row["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
        if isinstance(result, dict) and result.get("error"):
            row["error"] = result
            return row
        row["hits"] = [_slim_ga_hit(h) for h in (result if isinstance(result, list) else [])]
    return row


async def _run_with_retry(case: dict[str, Any], query: str, variant: str, attempts: int = 3) -> dict[str, Any]:
    """Retry on dropped DB/Qdrant connections (remote Postgres times out now and then)."""
    from app.mcp_server.tools import get_engine

    last: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return await _run_one(case, query, variant)
        except Exception as exc:  # noqa: BLE001 - recorded in the report
            last = exc
            print(f"{case['id']:5} {variant:5} attempt {attempt} failed: {type(exc).__name__}: {str(exc)[:120]}", flush=True)
            try:
                get_engine().dispose()
            except Exception:  # noqa: BLE001
                pass
            await asyncio.sleep(5 * attempt)
    return {
        "id": case["id"],
        "variant": variant,
        "tool": case["tool"],
        "query": query,
        "error": {"type": type(last).__name__, "message": str(last)[:500]},
    }


def _load_cases(paths: list[Path]) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for path in paths:
        doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        for case in doc.get("cases") or []:
            case["_file"] = path.name
            cases.append(case)
    return cases


def _runnable(case: dict[str, Any], statuses: tuple[str, ...]) -> bool:
    return case.get("status") in statuses and case.get("tool") in RUN_TOOLS and bool(case.get("query"))


def _environment() -> dict[str, Any]:
    from app.config import settings

    env: dict[str, Any] = {"timestamp": datetime.now().isoformat(timespec="seconds")}
    try:
        env["git_commit"] = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT
        ).stdout.strip()
        env["git_dirty"] = bool(
            subprocess.run(["git", "status", "--porcelain", "app"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
        )
    except OSError:
        pass
    base = str(settings.qdrant_url).rstrip("/")
    env["qdrant_url"] = base
    try:
        with urllib.request.urlopen(base + "/", timeout=5) as resp:
            env["qdrant_version"] = json.load(resp).get("version")
        counts = {}
        for coll in ("philo-von-freisinn", "rudolf-steiner-ga"):
            with urllib.request.urlopen(f"{base}/collections/{coll}", timeout=5) as resp:
                counts[coll] = (json.load(resp).get("result") or {}).get("points_count")
        env["qdrant_points"] = counts
    except Exception as exc:  # noqa: BLE001 - metadata only
        env["qdrant_error"] = str(exc)
    for key in (
        "use_hybrid_retrieval",
        "bm25_native",
        "bm25_collection_suffix",
        "ga_search_group_by_lecture",
        "ga_search_rerank",
        "ga_search_rrf_k",
        "ga_search_sparse_weight",
        "ga_search_phrase_bonus",
        "corpus_title_weight",
    ):
        if hasattr(settings, key):
            env[key] = getattr(settings, key)
    return env


async def run(cases: list[dict[str, Any]], statuses: tuple[str, ...]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    selected = [c for c in cases if _runnable(c, statuses)]
    if selected:  # warm-up, not measured
        try:
            await _run_one(selected[0], str(selected[0]["query"]), "warmup")
        except Exception as exc:  # noqa: BLE001
            print(f"warmup failed: {exc}", flush=True)
    for case in selected:
        variants = [("query", str(case["query"]))]
        if case.get("query_raw") and case.get("prompt"):
            variants.append(("raw", str(case["prompt"])))
        for variant, query in variants:
            row = await _run_with_retry(case, query, variant)
            rows.append(row)
            print(f"{case['id']:5} {variant:5} {row.get('latency_ms', 0):8.0f} ms  {'ERROR' if row.get('error') else ''}", flush=True)
    return rows


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

SUMMARY_KEYS = ("ndcg_at_10", "recall_at_5_haupt", "recall_at_10_haupt", "recall_at_10_all", "mrr_haupt", "recall_at_pool_haupt", "recall_wegweiser")


def _mean(values: list[Any]) -> float | None:
    nums = [float(v) for v in values if v is not None]
    return sum(nums) / len(nums) if nums else None


def summarize(rows: list[dict[str, Any]], cases_by_id: dict[str, dict[str, Any]]) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    latencies: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if row.get("error") or "metrics" not in row:
            continue
        case = cases_by_id[row["id"]]
        tool = row["tool"]
        latencies[tool].append(float(row.get("latency_ms") or 0))
        if row["metrics"].get("kind") != "positive":
            continue
        keys = [f"{tool}/{row['variant']}/all", f"{tool}/{row['variant']}/block:{case.get('block')}"]
        keys += [f"{tool}/{row['variant']}/tag:{t}" for t in case.get("tags") or []]
        for key in keys:
            groups[key].append(row["metrics"])
    out: dict[str, Any] = {}
    for key, items in sorted(groups.items()):
        out[key] = {"cases": len(items), **{k: _mean([m.get(k) for m in items]) for k in SUMMARY_KEYS}}
    for tool, vals in latencies.items():
        ordered = sorted(vals)
        out[f"{tool}/latency"] = {
            "median_ms": round(statistics.median(ordered), 1),
            "p95_ms": round(ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))], 1),
        }
    return out


def _fmt(value: Any) -> str:
    return "    -" if value is None else f"{value:5.2f}" if isinstance(value, float) else str(value)


def print_report(report: dict[str, Any]) -> None:
    summary = report["summary"]
    print("\nGesamt (positive Faelle)")
    print(f"{'Gruppe':32} {'n':>3} {'nDCG':>6} {'R@5h':>6} {'R@10h':>6} {'R@10':>6} {'MRR':>6} {'Pool':>6} {'Wegw':>6}")
    for key, s in summary.items():
        if key.endswith("/latency"):
            continue
        if "/block:" in key or "/tag:" in key:
            continue
        print(f"{key:32} {s['cases']:>3} " + " ".join(f"{_fmt(s.get(k)):>6}" for k in SUMMARY_KEYS))
    for key, s in summary.items():
        if key.endswith("/latency"):
            print(f"{key:32} median {s['median_ms']} ms, p95 {s['p95_ms']} ms")
    print("\nJe Fall (query): Rang der erwarteten Stellen, nDCG")
    for row in report["rows"]:
        if row.get("variant") != "query" or "metrics" not in row:
            continue
        m = row["metrics"]
        if m["kind"] == "positive":
            print(f"  {row['id']:5} nDCG {m['ndcg_at_10']:.2f}  Raenge {list(m['expected_ranks'].values())}  Pool-Haupt {_fmt(m.get('recall_at_pool_haupt'))}  max/Seg {m['max_per_segment_top10']}")
        else:
            print(f"  {row['id']:5} {m['kind']:8} max/Seg {m['max_per_segment_top10']}  Quellen {m['distinct_sources_top10']}")


def compare(report: dict[str, Any], base: dict[str, Any]) -> None:
    before = {(r["id"], r["variant"]): r for r in base["rows"] if "metrics" in r}
    print(f"\nVergleich mit {base['environment'].get('label')} ({base['environment'].get('timestamp')})")
    for row in report["rows"]:
        old = before.get((row["id"], row["variant"]))
        if not old or "metrics" not in row:
            continue
        m, o = row["metrics"], old["metrics"]
        new_ids = [h["chunk_id"] for h in row.get("hits", [])[:10]]
        old_ids = [h["chunk_id"] for h in old.get("hits", [])[:10]]
        gained = len(set(new_ids) - set(old_ids))
        if m.get("kind") == "positive":
            d_exp = m["expected_in_top10"] - o.get("expected_in_top10", 0)
            d_ndcg = m["ndcg_at_10"] - (o.get("ndcg_at_10") or 0)
            flag = "LOSS" if d_exp < -1 else "worse" if d_ndcg < -0.05 else "better" if d_ndcg > 0.05 else "same"
            print(f"  {row['id']:5} {row['variant']:5} nDCG {o.get('ndcg_at_10', 0):.2f} -> {m['ndcg_at_10']:.2f}  expected@10 {o.get('expected_in_top10')} -> {m['expected_in_top10']}  neu in Top10: {gained}  {flag}")
        else:
            print(f"  {row['id']:5} {row['variant']:5} {m.get('kind'):8} neu in Top10: {gained}  max/Seg {o.get('max_per_segment_top10')} -> {m.get('max_per_segment_top10')}")
    old_sum, new_sum = base.get("summary", {}), report.get("summary", {})
    print("\nGesamt nDCG@10:")
    for key in new_sum:
        if key.endswith("/all"):
            print(f"  {key:30} {_fmt((old_sum.get(key) or {}).get('ndcg_at_10'))} -> {_fmt(new_sum[key].get('ndcg_at_10'))}")


def rescore(report: dict[str, Any], cases_by_id: dict[str, dict[str, Any]]) -> None:
    for row in report["rows"]:
        case = cases_by_id.get(row["id"])
        if case is None or row.get("error"):
            continue
        row["metrics"] = score_case(row, case)
    report["summary"] = summarize(report["rows"], cases_by_id)


def main() -> None:
    parser = argparse.ArgumentParser(description="Search test corpus (E2): search_corpus and search_ga")
    parser.add_argument("--corpus", type=Path, action="append", help="YAML file(s); default: corpus + ga search testkorpus")
    parser.add_argument("--status", default=",".join(RUN_STATUSES), help="case statuses to run")
    parser.add_argument("--only", default="", help="comma-separated case ids")
    parser.add_argument("--label", default="run")
    parser.add_argument("--compare", type=Path, help="stored report to compare against")
    parser.add_argument("--rescore", type=Path, help="recompute metrics of a stored report, no search")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    cases = _load_cases(args.corpus or list(DEFAULT_CORPORA))
    if args.only:
        wanted = {x.strip() for x in args.only.split(",") if x.strip()}
        cases = [c for c in cases if c["id"] in wanted]
    cases_by_id = {c["id"]: c for c in cases}

    if args.rescore:
        report = json.loads(args.rescore.read_text(encoding="utf-8"))
        rescore(report, cases_by_id)
        report["environment"]["rescored_at"] = datetime.now().isoformat(timespec="seconds")
        out = args.output or args.rescore
    else:
        statuses = tuple(s.strip() for s in args.status.split(",") if s.strip())
        env = _environment()
        env["label"] = args.label
        rows = asyncio.run(run(cases, statuses))
        report = {"environment": env, "rows": rows}
        rescore(report, cases_by_id)
        stamp = datetime.now().strftime("%Y-%m-%dT%H%M%S")
        out = args.output or (ROOT / "evaluate" / "results" / f"{stamp}-search-{args.label}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print_report(report)
    if args.compare:
        compare(report, json.loads(args.compare.read_text(encoding="utf-8")))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
