#!/usr/bin/env python3
"""
Ollama LLM Benchmark Tool

Tests prompt processing and token generation performance across:
- Input sizes: 2K, 4K, 8K, 16K tokens
- Output targets: ~2K, ~4K, ~8K tokens
- Thread counts: 1, 2, 4 concurrent requests

Metrics per run:
- Prompt eval speed (tokens/sec)
- Generation speed (tokens/sec)
- Time to first token (TTFT)
- Latency percentiles (p50, p95, p99)

Usage:
    python benchmark.py --host 192.168.1.100 --model llama3.2
"""

import argparse
import csv
import json
import math
import os
import statistics
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import requests

# --- Constants ---

INPUT_SIZES = [2048, 4096, 8192, 16384]
OUTPUT_TARGETS = [2048, 4096, 8192]
THREAD_COUNTS = [1, 2, 4]
WARMUP_RUNS = 1
REPEATS = 3

# English sentence template for synthetic prompts.
# ~7 tokens per sentence with most models' tokenizers.
SENTENCE_TEMPLATES = [
    "The quick brown fox jumps over the lazy dog near the river.",
    "A bright red balloon floated above the green meadow at sunset.",
    "She walked through the old forest path carrying a heavy backpack.",
    "The mountain peak was covered with snow during the winter months.",
    "Children played in the park while their parents watched from benches.",
    "An ancient library contained thousands of books about history and science.",
    "The ocean waves crashed against the rocky shore every evening.",
    "He built a wooden house near the edge of the quiet village.",
    "Stars appeared in the dark sky after the sun had completely set.",
    "The garden was filled with colorful flowers during spring time.",
]

# Prompt that encourages long output for generation testing.
OUTPUT_PROMPT_TAIL = (
    "\n\nPlease generate a long list of items. Each item should be on its own line. "
    "Do not use bullet points or numbering. Just write one item per line. "
    "Continue until you have written many lines."
)


# --- Data classes ---

@dataclass
class SingleRunResult:
    """Metrics from a single API call."""
    input_tokens: int
    output_tokens: int
    prompt_eval_speed: float  # tokens/sec
    generation_speed: float   # tokens/sec
    ttft_seconds: float       # time to first token
    total_duration: float     # end-to-end wall time


@dataclass
class BenchmarkResult:
    """Aggregated results for one config (input_size, output_target, threads)."""
    input_tokens: int
    output_target: int
    thread_count: int
    runs: List[SingleRunResult] = field(default_factory=list)

    @property
    def prompt_eval_speed_avg(self) -> float:
        return statistics.mean(r.prompt_eval_speed for r in self.runs)

    @property
    def gen_speed_avg(self) -> float:
        return statistics.mean(r.generation_speed for r in self.runs)

    @property
    def ttft_avg(self) -> float:
        return statistics.mean(r.ttft_seconds for r in self.runs)

    @property
    def total_duration_p50(self) -> float:
        return statistics.median(r.total_duration for r in self.runs)

    @property
    def total_duration_p95(self) -> float:
        vals = sorted(r.total_duration for r in self.runs)
        idx = max(0, int(math.ceil(0.95 * len(vals))) - 1)
        return vals[idx]

    @property
    def total_duration_p99(self) -> float:
        vals = sorted(r.total_duration for r in self.runs)
        idx = max(0, int(math.ceil(0.99 * len(vals))) - 1)
        return vals[idx]


# --- Prompt generation ---

def _build_synthetic_prompt(target_tokens: int) -> str:
    """Build a synthetic English prompt approximating target_tokens."""
    # ~7 tokens per sentence on average for most tokenizers.
    sentences_needed = max(1, target_tokens // 7)
    chosen = []
    for i in range(sentences_needed):
        chosen.append(SENTENCE_TEMPLATES[i % len(SENTENCE_TEMPLATES)])
    return " ".join(chosen) + OUTPUT_PROMPT_TAIL


# --- API client ---

def _run_single_benchmark(
    host: str, model: str, prompt: str, output_target: int
) -> SingleRunResult:
    """Send a single generate request and collect metrics."""
    url = f"http://{host}/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": True,
        "options": {
            "num_predict": output_target * 2,  # ask for extra to ensure we hit target
            "temperature": 0,
        },
    }

    start = time.monotonic()
    first_token_time: Optional[float] = None
    total_prompt_eval_duration_ns = 0
    total_eval_duration_ns = 0
    prompt_eval_count = 0
    eval_count = 0

    resp = requests.post(url, json=payload, stream=True, timeout=600)
    if resp.status_code != 200:
        raise RuntimeError(
            f"API error {resp.status_code}: {resp.text[:200]}"
        )

    for line in resp.iter_lines(decode_unicode=True):
        if not line:
            continue
        try:
            chunk = json.loads(line)
        except json.JSONDecodeError:
            continue

        # Accumulate token counts and durations from each chunk.
        prompt_eval_count += chunk.get("prompt_eval_count", 0) or 0
        total_prompt_eval_duration_ns += (
            chunk.get("prompt_eval_duration", 0) or 0
        )
        eval_count += chunk.get("eval_count", 0) or 0
        total_eval_duration_ns += chunk.get("eval_duration", 0) or 0

        if first_token_time is None and chunk.get("response"):
            first_token_time = time.monotonic() - start

    end = time.monotonic()
    total_duration = end - start

    # If the model stopped early (no prompt_eval_count in chunks), fall back.
    if not eval_count:
        raise RuntimeError(
            f"No output tokens generated for input ~{prompt_eval_count or '?'} "
            f"tokens, target {output_target}. The model may have refused or "
            f"context window exceeded."
        )

    prompt_eval_speed = 0.0
    if total_prompt_eval_duration_ns > 0:
        prompt_eval_speed = (
            prompt_eval_count / (total_prompt_eval_duration_ns / 1e9)
        )

    gen_speed = 0.0
    if total_eval_duration_ns > 0:
        gen_speed = eval_count / (total_eval_duration_ns / 1e9)

    ttft = first_token_time if first_token_time is not None else total_duration

    return SingleRunResult(
        input_tokens=prompt_eval_count,
        output_tokens=eval_count,
        prompt_eval_speed=prompt_eval_speed,
        generation_speed=gen_speed,
        ttft_seconds=ttft,
        total_duration=total_duration,
    )


# --- Concurrent runner ---

_lock = threading.Lock()


def _worker(
    host: str, model: str, prompt: str, output_target: int, results_list: list
):
    """Thread worker that runs one benchmark and appends to shared list."""
    result = _run_single_benchmark(host, model, prompt, output_target)
    with _lock:
        results_list.append(result)


def run_concurrent_batch(
    host: str, model: str, input_size: int, output_target: int, threads: int
) -> List[SingleRunResult]:
    """Run `threads` concurrent requests for one config."""
    prompt = _build_synthetic_prompt(input_size)
    results_list: List[SingleRunResult] = []
    worker_threads = []

    for _ in range(threads):
        t = threading.Thread(
            target=_worker,
            args=(host, model, prompt, output_target, results_list),
        )
        worker_threads.append(t)

    for t in worker_threads:
        t.start()
    for t in worker_threads:
        t.join(timeout=600)

    return results_list


# --- Reporting ---

def _print_header(text: str):
    print(f"\n{'=' * 70}")
    print(f"  {text}")
    print(f"{'=' * 70}")


def _print_table(results: List[BenchmarkResult]):
    """Print a summary table to stdout."""
    header = (
        f"{'Input':>6} {'Output':>7} {'Threads':>7} "
        f"{'Prompt tok/s':>12} {'Gen tok/s':>10} "
        f"{'TTFT(s)':>8} {'p50(s)':>7} {'p95(s)':>7} {'p99(s)':>7}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        if not r.runs:
            continue
        line = (
            f"{r.input_tokens:>6} {r.output_target:>7} {r.thread_count:>7} "
            f"{r.prompt_eval_speed_avg:>12.1f} {r.gen_speed_avg:>10.1f} "
            f"{r.ttft_avg:>8.3f} {r.total_duration_p50:>7.3f} "
            f"{r.total_duration_p95:>7.3f} {r.total_duration_p99:>7.3f}"
        )
        print(line)


def _write_csv(results: List[BenchmarkResult], path: str):
    """Write results to a CSV file."""
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "input_tokens", "output_target", "thread_count",
            "prompt_eval_speed_avg", "gen_speed_avg",
            "ttft_avg_s", "p50_s", "p95_s", "p99_s",
            "actual_input_tokens_min", "actual_input_tokens_max",
            "actual_output_tokens_min", "actual_output_tokens_max",
        ])
        for r in results:
            if not r.runs:
                continue
            writer.writerow([
                r.input_tokens,
                r.output_target,
                r.thread_count,
                round(r.prompt_eval_speed_avg, 1),
                round(r.gen_speed_avg, 1),
                round(r.ttft_avg, 3),
                round(r.total_duration_p50, 3),
                round(r.total_duration_p95, 3),
                round(r.total_duration_p99, 3),
                min(run.input_tokens for run in r.runs),
                max(run.input_tokens for run in r.runs),
                min(run.output_tokens for run in r.runs),
                max(run.output_tokens for run in r.runs),
            ])


# --- Progress display ---

class _Progress:
    """Cumulative progress tracker shared across all batches."""
    def __init__(self, total: int):
        self.total = total
        self.done = 0
        self.lock = threading.Lock()

    def tick(self):
        with self.lock:
            self.done += 1
            sys.stdout.write(
                f"\r  Run {self.done}/{self.total}"
            )
            sys.stdout.flush()
            if self.done == self.total:
                print()


def run_concurrent_batch_progress(
    host: str, model: str, input_size: int, output_target: int, threads: int,
    progress: _Progress,
) -> List[SingleRunResult]:
    """Concurrent batch with live progress bar. Ticks once per batch."""
    try:
        results = run_concurrent_batch(host, model, input_size, output_target, threads)
    except Exception as e:
        print(f"\n  [WARN] Batch failed: {e}")
        raise
    finally:
        progress.tick()

    return results


# --- Main orchestration ---

def _validate_connection(host: str, model: str):
    """Check that the Ollama host is reachable and the model exists."""
    try:
        resp = requests.get(f"http://{host}/api/tags", timeout=10)
        if resp.status_code != 200:
            raise RuntimeError(f"Ollama at {host} returned HTTP {resp.status_code}")
        models = [m["name"] for m in resp.json().get("models", [])]
        if model not in models:
            print(f"\n  Model '{model}' not found on host.")
            print(f"  Available: {', '.join(models) or '(none)'}")
            sys.exit(1)
    except requests.ConnectionError:
        raise RuntimeError(f"Cannot connect to Ollama at http://{host}")


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark Ollama LLM performance",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python benchmark.py --host 192.168.1.50 --model llama3.2\n"
            "  python benchmark.py --host localhost -m mistral:7b --threads 1 4\n"
        ),
    )
    parser.add_argument(
        "--host", required=True,
        help="Ollama server host (IP or hostname, no http:// prefix)",
    )
    parser.add_argument(
        "-m", "--model", required=True,
        help="Model name as registered in Ollama",
    )
    parser.add_argument(
        "--threads", nargs="+", type=int, default=THREAD_COUNTS,
        help=f"Thread counts to test (default: {THREAD_COUNTS})",
    )
    parser.add_argument(
        "--input-sizes", nargs="+", type=int, default=INPUT_SIZES,
        help=f"Input token sizes to test (default: {INPUT_SIZES})",
    )
    parser.add_argument(
        "--output-targets", nargs="+", type=int, default=OUTPUT_TARGETS,
        help=f"Output token targets (default: {OUTPUT_TARGETS})",
    )
    parser.add_argument(
        "--repeats", type=int, default=REPEATS,
        help=f"Repetitions per config for statistical significance (default: {REPEATS})",
    )
    parser.add_argument(
        "--max-context", type=int, default=32768,
        help="Maximum context window size in tokens. Configs exceeding this will be skipped (default: 32768)",
    )
    parser.add_argument(
        "--output-csv", default=None,
        help="Path to write CSV results (default: benchmark_results_<timestamp>.csv)",
    )

    args = parser.parse_args()

    # Validate connection.
    print(f"Connecting to Ollama at http://{args.host} ...")
    _validate_connection(args.host, args.model)
    print(f"  Model '{args.model}' found.")

    # Build config matrix.
    configs = []
    for inp in args.input_sizes:
        for out in args.output_targets:
            for thr in args.threads:
                configs.append((inp, out, thr))

    total_runs = len(configs) * args.repeats
    print(f"\n  Configurations: {len(configs)}")
    print(f"  Total runs:     {total_runs}")
    _print_header("Starting benchmark")

    all_results: List[BenchmarkResult] = []
    overall_start = time.monotonic()
    progress = _Progress(total_runs)

    for input_size, output_target, thread_count in configs:
        # Skip if combined input+output exceeds max context.
        if input_size + output_target > args.max_context:
            print(
                f"\n⊘ Input {input_size // 1024}K → Output {output_target // 1024}K "
                f"[{thread_count}t]: SKIPPED (total {input_size + output_target} > --max-context {args.max_context})"
            )
            continue

        config_label = (
            f"Input {input_size // 1024}K → Output {output_target // 1024}K "
            f"[{thread_count} thread{'s' if thread_count > 1 else ''}]"
        )
        print(f"\n▶ {config_label}")

        bench = BenchmarkResult(
            input_tokens=input_size,
            output_target=output_target,
            thread_count=thread_count,
        )

        for repeat in range(args.repeats):
            label = f"repeat {repeat + 1}/{args.repeats}"
            if args.repeats == 1:
                label = "warmup" if repeat == 0 else ""

            try:
                runs = run_concurrent_batch_progress(
                    args.host, args.model, input_size, output_target, thread_count,
                    progress,
                )
                # Filter out zero-result (error) entries.
                valid = [r for r in runs if r.output_tokens > 0]
                bench.runs.extend(valid)
            except Exception as e:
                print(f"\n  [ERROR] {config_label} {label}: {e}")

        all_results.append(bench)

    elapsed = time.monotonic() - overall_start

    # Report.
    _print_header("Results Summary")
    _print_table(all_results)

    csv_path = args.output_csv or (
        f"benchmark_results_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    )
    _write_csv(all_results, csv_path)
    print(f"\n  CSV written to: {csv_path}")
    print(f"  Total wall time: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
