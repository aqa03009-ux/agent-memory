#!/usr/bin/env python3
"""
bench.py — reproducible CLI latency benchmark for agent-memory.

Measures wall-clock time of a fresh `memory.py search` subprocess, including
interpreter start-up and (for `--mode semantic`) lazy model loading. This is
the latency an agent actually pays per command; it is not an in-process
microbenchmark.

Usage:
    python3 bench.py --mode fts
    python3 bench.py --mode both --runs 10 --top 5
    python3 bench.py --query "lazy model" --query "session handoff" --json

The vault is selected exactly like memory.py: AGENT_MEMORY_VAULT and
AGENT_MEMORY_DB, falling back to ~/memory. Point those variables at a test
vault for reproducible numbers.

Requires only the Python standard library (3.10+).
"""
import argparse
import importlib.util
import json
import math
import os
import platform
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
MEMORY_PY = HERE / "memory.py"
DEFAULT_QUERIES = ["lazy model", "confidence gate", "session handoff"]


class BenchError(RuntimeError):
    """A benchmark run could not be completed."""


def load_memory_module():
    """Import the sibling memory.py without executing its CLI entry point."""
    spec = importlib.util.spec_from_file_location("_agent_memory_bench", MEMORY_PY)
    if spec is None or spec.loader is None:
        raise BenchError(f"cannot load {MEMORY_PY}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def resolve_paths(mod):
    """Return (vault, db, model_id, dim, version), tolerating import failure."""
    if mod is not None:
        return (mod.VAULT, mod.DB, mod.MODEL_ID, int(mod.DIM),
                getattr(mod, "__version__", "unknown"))
    vault = Path(os.path.expanduser(
        os.environ.get("AGENT_MEMORY_VAULT", "~/memory"))).resolve()
    db = Path(os.path.expanduser(os.environ.get(
        "AGENT_MEMORY_DB", str(vault / ".vectors" / "memory.db")))).resolve()
    model_id = os.environ.get("AGENT_MEMORY_MODEL", "Qwen/Qwen3-Embedding-0.6B")
    try:
        dim = int(os.environ.get("AGENT_MEMORY_DIM", "256"))
    except ValueError:
        dim = 0
    return vault, db, model_id, dim, "unknown"


def count_notes(db_path):
    """Read the note count straight from SQLite; 0 when the DB/index is absent."""
    if not db_path.is_file():
        return 0
    try:
        con = sqlite3.connect(str(db_path), timeout=5)
        try:
            row = con.execute("SELECT COUNT(*) FROM docs").fetchone()
            return int(row[0]) if row else 0
        finally:
            con.close()
    except (sqlite3.Error, OSError, ValueError):
        return 0


def percentile(sorted_values, pct):
    """Linear-interpolated percentile, so p95 is defined for any n >= 1."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    k = (len(sorted_values) - 1) * (pct / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return sorted_values[lo]
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (k - lo)


def summarize(samples_ms):
    ordered = sorted(samples_ms)
    return {
        "n": len(ordered),
        "min_ms": round(ordered[0], 3),
        "median_ms": round(percentile(ordered, 50), 3),
        "mean_ms": round(sum(ordered) / len(ordered), 3),
        "p95_ms": round(percentile(ordered, 95), 3),
    }


def run_search(memory_py, query, mode, top):
    """Run one search subprocess and return its wall-clock time in milliseconds."""
    flag = "--fts" if mode == "fts" else "--semantic"
    cmd = [sys.executable, str(memory_py), "search", query, "--top", str(top), flag]
    start = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        if len(detail) > 1200:
            detail = detail[-1200:]
        raise BenchError(
            f"search subprocess failed ({mode}, rc={proc.returncode}):\n"
            f"  command: {' '.join(cmd)}\n"
            f"  output: {detail or '(no output)'}")
    return elapsed_ms


def benchmark(memory_py, queries, runs, top, modes):
    results = {}
    for mode in modes:
        per_query = {}
        all_samples = []
        for query in queries:
            samples = []
            for _ in range(runs):
                samples.append(run_search(memory_py, query, mode, top))
            per_query[query] = summarize(samples)
            all_samples.extend(samples)
        results[mode] = {
            "stats": summarize(all_samples),
            "per_query": per_query,
        }
    return results


def print_header(meta):
    print(f"agent-memory {meta['memory_version']} search benchmark")
    print(f"vault: {meta['vault']}")
    print(f"notes: {meta['notes']}")
    print(f"model: {meta['model']} (dim {meta['dim']})")
    print(f"python: {meta['python_version']} ({meta['platform']})")
    print(f"runs: {meta['runs']} | top: {meta['top']} | queries: {len(meta['queries'])}")


def print_results(results):
    for mode, data in results.items():
        print()
        print(f"mode: {mode}")
        s = data["stats"]
        print(f"  all (n={s['n']}): min {s['min_ms']:.2f} ms | "
              f"median {s['median_ms']:.2f} ms | mean {s['mean_ms']:.2f} ms | "
              f"p95 {s['p95_ms']:.2f} ms")
        for query, qs in data["per_query"].items():
            print(f"  {query!r} (n={qs['n']}): min {qs['min_ms']:.2f} ms | "
                  f"median {qs['median_ms']:.2f} ms | mean {qs['mean_ms']:.2f} ms | "
                  f"p95 {qs['p95_ms']:.2f} ms")


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Benchmark memory.py search latency with fresh subprocesses.")
    ap.add_argument("--mode", choices=("fts", "semantic", "both"), default="both",
                    help="search mode to benchmark (default: both)")
    ap.add_argument("--runs", type=int, default=5,
                    help="subprocess runs per query per mode (default: 5)")
    ap.add_argument("--top", type=int, default=3,
                    help="number of results passed to search (default: 3)")
    ap.add_argument("--query", action="append", metavar="TEXT",
                    help="query to benchmark; repeatable (defaults to three sample queries)")
    ap.add_argument("--json", action="store_true",
                    help="print a single JSON object instead of text")
    args = ap.parse_args(argv)

    if args.runs < 1:
        ap.error("--runs must be at least 1")
    if args.top < 1:
        ap.error("--top must be at least 1")
    queries = args.query or list(DEFAULT_QUERIES)
    if any(not q.strip() for q in queries):
        ap.error("--query must not be empty")
    if not MEMORY_PY.is_file():
        ap.error(f"memory.py not found next to bench.py: {MEMORY_PY}")

    try:
        mod = load_memory_module()
    except Exception as exc:
        print(f"[bench] warning: could not import memory.py ({exc}); "
              "using environment defaults", file=sys.stderr)
        mod = None

    vault, db, model_id, dim, version = resolve_paths(mod)
    meta = {
        "vault": str(vault),
        "notes": count_notes(db),
        "model": model_id,
        "dim": dim,
        "memory_version": version,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "runs": args.runs,
        "top": args.top,
        "queries": queries,
    }
    modes = ("fts", "semantic") if args.mode == "both" else (args.mode,)

    try:
        results = benchmark(MEMORY_PY, queries, args.runs, args.top, modes)
    except BenchError as exc:
        message = str(exc)
        print(f"[bench] error: {message}", file=sys.stderr)
        if args.json:
            print(json.dumps({"ok": False, "error": message}, indent=2,
                             ensure_ascii=False))
        return 1

    payload = {"ok": True, **meta, "results": results}
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print_header(meta)
        print_results(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
