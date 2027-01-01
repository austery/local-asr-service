"""
ASR Benchmark Runner

Measures transcription performance against a running local-asr-service instance.
Outputs RTF (Real-Time Factor), latency, and result summary.

Usage:
    # Benchmark the first local audio file in benchmarks/samples/ (sorted by name)
    uv run python benchmarks/run.py

    # Compare ALL registered models on the same file (requires SPEC-108 dynamic switching)
    uv run python benchmarks/run.py --compare

    # Compare specific models
    uv run python benchmarks/run.py --models paraformer qwen3-asr

    # Benchmark a specific file
    uv run python benchmarks/run.py --file path/to/audio.wav

    # Benchmark against a different server
    uv run python benchmarks/run.py --base-url http://localhost:50700

    # Run all files in benchmarks/samples/
    uv run python benchmarks/run.py --all

    # Save results to JSON
    uv run python benchmarks/run.py --save
"""

import argparse
import json
import os
import secrets
import subprocess
import sys
import time
import wave
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.evidence import evidence_root, prepare_evidence_directory  # noqa: E402
from src.config import RUN_RECORDS_DIR  # noqa: E402
from src.services import run_records  # noqa: E402

DEFAULT_BASE_URL = "http://localhost:50700"
SAMPLES_DIR = Path(__file__).parent / "samples"
RESULTS_DIR = evidence_root() / "results"
_RUN_ID = f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{secrets.token_hex(3)}"


def _copy_run_records() -> None:
    records: list[tuple[str, bytes]] = []
    try:
        source_path = RUN_RECORDS_DIR.expanduser()
        with suppress(FileNotFoundError), run_records.record_directory(source_path, create=False) as source, os.scandir(source) as entries:
            for entry in sorted(entries, key=lambda entry: entry.name):
                if not run_records.MONTHLY_NAME.fullmatch(entry.name) or not entry.is_file(follow_symlinks=False):
                    continue
                with suppress(FileNotFoundError), run_records.record_file(source, entry.name, os.O_RDONLY) as (fd, size), os.fdopen(fd, "rb", closefd=False) as stream:
                    for line in iter(lambda: stream.readline(size - stream.tell()), b""):
                        with suppress(ValueError, AttributeError):
                            if json.loads(line).get("attributes", {}).get("run.id") == _RUN_ID:
                                records.append((entry.name, line.rstrip(b"\r\n") + b"\n"))
        if records:
            destination = evidence_root() / "run-records.noindex"
            with run_records.record_directory(destination) as target:
                if destination.resolve() == source_path.resolve():
                    print("Run records already in the evidence directory.")
                    return
                for name, line in records:
                    run_records.append_record(target, name, line)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Run record copy failed ({type(exc).__name__}).")
    else:
        print(f"Copied {len(records)} run records." if records else "No run records found.")


def get_audio_duration(file_path: Path) -> float:
    """Get audio duration in seconds. Tries wave module first, falls back to ffprobe."""
    if file_path.suffix.lower() == ".wav":
        try:
            with wave.open(str(file_path), "rb") as wf:
                return wf.getnframes() / wf.getframerate()
        except wave.Error:
            pass

    # Fallback to ffprobe for non-WAV formats
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(file_path),
        ],
        capture_output=True,
        text=True,
    )
    return float(result.stdout.strip())


def get_server_info(base_url: str) -> dict[str, Any]:
    """Fetch current model info from the server."""
    resp = requests.get(f"{base_url}/v1/models/current", timeout=5)
    resp.raise_for_status()
    result: dict[str, Any] = resp.json()
    return result


def get_registered_models(base_url: str) -> list[dict[str, Any]]:
    """Fetch all registered model aliases from GET /v1/models."""
    resp = requests.get(f"{base_url}/v1/models", timeout=5)
    resp.raise_for_status()
    data: dict[str, Any] = resp.json()
    models: list[dict[str, Any]] = data.get("models", [])
    return models


def _post_audio(
    file_path: Path,
    base_url: str,
    mime_type: str,
    post_data: dict[str, str],
    client_id: str,
) -> tuple[requests.Response, float]:
    """Send one transcription request and return (response, elapsed_seconds)."""
    start_time = time.time()
    with open(file_path, "rb") as f:
        resp = requests.post(
            f"{base_url}/v1/audio/transcriptions",
            files={"file": (file_path.name, f, mime_type)},
            data=post_data,
            headers={"X-Client-Request-ID": client_id},
            timeout=600,
        )
    return resp, time.time() - start_time


def run_benchmark(  # noqa: PLR0913
    file_path: Path,
    base_url: str,
    output_format: str = "json",
    model: str | None = None,
    two_pass: bool = False,
    *,
    case: int = 1,
) -> dict[str, Any]:
    """Run a benchmark against the transcription endpoint.

    model=None uses whatever is currently loaded (no switch).
    model="paraformer" triggers a hot-swap via SPEC-108.

    two_pass=True (used in --compare mode):
      Pass 1 — triggers the hot-swap; elapsed includes swap + inference.
      Pass 2 — model already loaded; elapsed is pure inference time.
      Result includes both swap_elapsed_s and inference_elapsed_s so the
      comparison table can show them as separate columns.
    """
    duration = get_audio_duration(file_path)
    file_size_mb = file_path.stat().st_size / (1024 * 1024)

    mime_map = {
        ".wav": "audio/wav",
        ".mp3": "audio/mpeg",
        ".m4a": "audio/x-m4a",
        ".flac": "audio/flac",
        ".ogg": "audio/ogg",
    }
    mime_type = mime_map.get(file_path.suffix.lower(), "audio/wav")

    model_label = model or "(current)"
    print(f"  Model: {model_label}")
    print(f"  File: {file_path.name}  ({duration:.1f}s, {file_size_mb:.2f}MB)")
    print(f"  Format: {output_format}  |  two_pass: {two_pass}")

    post_data: dict[str, str] = {"output_format": output_format}
    if model is not None:
        post_data["model"] = model

    swap_elapsed: float | None = None

    if two_pass:
        # Pass 1: triggers model hot-swap (or no-op if already loaded)
        print("  [pass 1/2] triggering swap...")
        resp1, swap_elapsed = _post_audio(file_path, base_url, mime_type, post_data, f"bench.{_RUN_ID}.{case}.1")
        if resp1.status_code != 200:
            return {
                "model": model_label,
                "file": file_path.name,
                "error": f"HTTP {resp1.status_code} on warmup: {resp1.text[:200]}",
                "swap_elapsed_s": round(swap_elapsed, 2),
            }
        print(f"  [pass 1/2] done  swap+inference={swap_elapsed:.1f}s")
        print("  [pass 2/2] measuring inference...")

    # Final (or only) timed pass — model is warm, no swap overhead
    resp, elapsed = _post_audio(file_path, base_url, mime_type, post_data, f"bench.{_RUN_ID}.{case}.{2 if two_pass else 1}")

    if resp.status_code != 200:
        return {
            "model": model_label,
            "file": file_path.name,
            "error": f"HTTP {resp.status_code}: {resp.text[:200]}",
            "elapsed_seconds": elapsed,
        }

    rtf = elapsed / duration if duration > 0 else 0
    speed_ratio = duration / elapsed if elapsed > 0 else 0

    result_data: dict[str, Any] = {}
    if output_format == "json":
        result_data = resp.json()
        text = result_data.get("text", "")
        num_segments = len(result_data.get("segments") or [])
    else:
        text = resp.text
        num_segments = 0

    result: dict[str, Any] = {
        "model": model or "(current)",
        "file": file_path.name,
        "audio_duration_s": round(duration, 1),
        "file_size_mb": round(file_size_mb, 2),
        "elapsed_s": round(elapsed, 2),
        "rtf": round(rtf, 4),
        "speed_ratio": round(speed_ratio, 1),
        "num_segments": num_segments,
        "text_length": len(text),
        "text_preview": text[:150].replace("\n", " "),
        "output_format": output_format,
    }
    if swap_elapsed is not None:
        result["swap_elapsed_s"] = round(swap_elapsed, 2)
        result["swap_overhead_s"] = round(swap_elapsed - elapsed, 2)

    return result


def print_result(result: dict[str, Any]) -> None:
    """Print a single benchmark result."""
    if "error" in result:
        print(f"  ERROR: {result['error']}")
        return

    if "swap_elapsed_s" in result:
        print(f"  Swap+infer: {result['swap_elapsed_s']:.2f}s  |  Inference: {result['elapsed_s']:.2f}s  |  Overhead: {result['swap_overhead_s']:.2f}s")
    else:
        print(f"  Elapsed: {result['elapsed_s']:.2f}s")
    print(f"  RTF: {result['rtf']:.4f} ({result['speed_ratio']:.1f}x realtime)  [inference only]")
    print(f"  Segments: {result['num_segments']}, Text length: {result['text_length']} chars")
    print(f"  Preview: {result['text_preview'][:100]}...")


def print_summary_table(results: list[dict[str, Any]]) -> None:
    """Print a summary table of all benchmark results (single-model, multi-file)."""
    print("\n" + "=" * 90)
    print(f"{'File':<30} {'Duration':>8} {'Elapsed':>8} {'RTF':>8} {'Speed':>8} {'Segments':>8}")
    print("-" * 90)
    for r in results:
        if "error" in r:
            print(f"{r['file']:<30} {'ERROR':>8}")
            continue
        print(
            f"{r['file']:<30} {r['audio_duration_s']:>7.1f}s {r['elapsed_s']:>7.2f}s "
            f"{r['rtf']:>8.4f} {r['speed_ratio']:>7.1f}x {r['num_segments']:>8}"
        )
    print("=" * 90)


def print_comparison_table(
    results: list[dict[str, Any]],
    model_infos: dict[str, dict[str, Any]],
) -> None:
    """Print a side-by-side model comparison table (multi-model, same file).

    When results include swap_elapsed_s (two_pass mode), adds Swap and Overhead
    columns so inference time can be compared fairly across models.
    """
    has_swap = any("swap_elapsed_s" in r for r in results if "error" not in r)
    col_w = 20

    if has_swap:
        width = 115
        print("\n" + "=" * width)
        print("MODEL COMPARISON  (two-pass: inference time excludes model swap overhead)")
        print("=" * width)
        print(
            f"{'Model':<{col_w}} {'Engine':<8} {'Swap+inf':>9} {'Overhead':>9} {'Infer':>8} "
            f"{'RTF':>8} {'Speed':>8} {'Segs':>5} {'Chars':>6}  Capabilities"
        )
        print("-" * width)
    else:
        width = 95
        print("\n" + "=" * width)
        print("MODEL COMPARISON")
        print("=" * width)
        print(
            f"{'Model':<{col_w}} {'Engine':<8} {'Elapsed':>8} {'RTF':>8} {'Speed':>8} "
            f"{'Segs':>5} {'Chars':>6}  Capabilities"
        )
        print("-" * width)

    for r in results:
        if "error" in r:
            print(f"{r['model']:<{col_w}} {'ERROR: ' + r['error'][:60]}")
            continue

        alias = r["model"]
        info = model_infos.get(alias, {})
        engine = info.get("engine_type", "?")[:7]
        caps_raw: dict[str, bool] = info.get("capabilities", {})
        cap_flags = [k[:3] for k, v in caps_raw.items() if v]
        caps_str = " ".join(cap_flags) if cap_flags else "-"

        if has_swap:
            swap_s = r.get("swap_elapsed_s", float("nan"))
            overhead_s = r.get("swap_overhead_s", float("nan"))
            print(
                f"{alias:<{col_w}} {engine:<8} {swap_s:>8.2f}s {overhead_s:>8.2f}s "
                f"{r['elapsed_s']:>7.2f}s {r['rtf']:>8.4f} {r['speed_ratio']:>7.1f}x "
                f"{r['num_segments']:>5} {r['text_length']:>6}  {caps_str}"
            )
        else:
            print(
                f"{alias:<{col_w}} {engine:<8} {r['elapsed_s']:>7.2f}s {r['rtf']:>8.4f} "
                f"{r['speed_ratio']:>7.1f}x {r['num_segments']:>5} {r['text_length']:>6}  {caps_str}"
            )

    print("=" * width)
    if has_swap:
        print("Columns: Swap+inf=first request (swap+inference)  Overhead=swap cost  Infer=pure inference")
        print("RTF & Speed are based on Infer time only — apples-to-apples model comparison.")
    print("Capabilities key: tim=timestamp  dia=diarization  emo=emotion_tags  lan=language_detect")

    # Print text previews for qualitative comparison
    print("\n── Text Previews ──────────────────────────────────────────────────────────────────")
    for r in results:
        if "error" not in r:
            print(f"\n[{r['model']}]")
            print(f"  {r['text_preview'][:200]}")


def save_results(
    results: list[dict[str, Any]],
    server_info: dict[str, Any],
    mode: str = "single",
) -> Path:
    """Save benchmark results to JSON file."""
    prepare_evidence_directory(RESULTS_DIR)

    timestamp = datetime.now(tz=UTC).strftime("%Y%m%d_%H%M%S")
    engine = server_info.get("engine_type", "unknown")
    label = "compare" if mode == "compare" else f"benchmark_{engine}"
    output_path = RESULTS_DIR / f"{label}_{timestamp}.json"

    payload = {
        "timestamp": datetime.now(tz=UTC).isoformat(),
        "mode": mode,
        "server": server_info,
        "results": results,
    }

    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    return output_path


def collect_files(args: argparse.Namespace) -> list[Path]:
    """Collect audio files to benchmark based on CLI args."""
    if args.file:
        p = Path(args.file)
        if not p.exists():
            print(f"Error: file not found: {p}")
            sys.exit(1)
        return [p]

    files = sorted(
        path
        for path in SAMPLES_DIR.glob("*")
        if path.suffix.lower() in {".wav", ".mp3", ".m4a", ".flac", ".ogg"} and path.is_file()
    )
    if not files:
        print(
            f"No audio files found in {SAMPLES_DIR}. Use --file <path> or see "
            "benchmarks/samples/README.md to add a local sample.",
            file=sys.stderr,
        )
        sys.exit(1)
    return files if args.all else files[:1]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "ASR Benchmark Runner. By default, use the first audio file by name in benchmarks/samples/."
        )
    )
    parser.add_argument("--file", type=str, help="Path to a specific audio file")
    parser.add_argument(
        "--all", action="store_true", help="Benchmark all audio files in benchmarks/samples/"
    )
    parser.add_argument("--base-url", type=str, default=DEFAULT_BASE_URL, help="Server base URL")
    parser.add_argument(
        "--format",
        type=str,
        default="json",
        choices=["json", "txt", "srt"],
        help="Output format to request",
    )
    parser.add_argument("--save", action="store_true", help="Save results to benchmarks/results/")
    # Multi-model comparison (SPEC-108)
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Compare ALL registered models on the same file using dynamic model switching",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        metavar="ALIAS",
        help="Compare specific model aliases, e.g. --models paraformer qwen3-asr-mini",
    )
    args = parser.parse_args()
    files = collect_files(args)
    try:
        _run(args, files)
    finally:
        _copy_run_records()


def _run(args: argparse.Namespace, files: list[Path]) -> None:
    # 1. Check server
    print(f"Connecting to {args.base_url}...")
    try:
        server_info = get_server_info(args.base_url)
    except requests.ConnectionError:
        print(f"Error: cannot connect to {args.base_url}. Is the service running?")
        sys.exit(1)

    print(f"Engine: {server_info.get('engine_type','?')}, Model: {server_info.get('model_id','?')}")
    caps = server_info.get("capabilities", {})
    cap_flags = [k for k, v in caps.items() if v]
    print(f"Capabilities: {', '.join(cap_flags) if cap_flags else 'none'}")
    print()

    # 2. Multi-model comparison mode
    if args.compare or args.models:
        file_path = files[0]  # comparison uses a single file

        if args.models:
            model_aliases = args.models
            # Build a minimal info dict for the requested aliases
            all_models = get_registered_models(args.base_url)
            model_infos = {m["alias"]: m for m in all_models}
        else:
            # --compare: fetch all registered models
            all_models = get_registered_models(args.base_url)
            model_aliases = [m["alias"] for m in all_models]
            model_infos = {m["alias"]: m for m in all_models}

        print(f"Comparing {len(model_aliases)} models on: {file_path.name}")
        print(f"Models: {', '.join(model_aliases)}")
        print("(Each request triggers a hot-swap via SPEC-108 dynamic switching)\n")

        results: list[dict[str, Any]] = []
        for i, alias in enumerate(model_aliases):
            print(f"[{i + 1}/{len(model_aliases)}] ─────────────────────────────")
            result = run_benchmark(
                file_path, args.base_url, output_format=args.format, model=alias, two_pass=True, case=i + 1
            )
            print_result(result)
            results.append(result)
            print()

        print_comparison_table(results, model_infos)

        if args.save:
            output_path = save_results(results, server_info, mode="compare")
            print(f"\nResults saved to: {output_path}")
        return

    # 3. Standard single-model benchmark (original behaviour)
    results = []
    for i, f in enumerate(files):
        print(f"[{i + 1}/{len(files)}] Benchmarking...")
        result = run_benchmark(f, args.base_url, output_format=args.format, case=i + 1)
        print_result(result)
        results.append(result)
        print()

    if len(results) > 1:
        print_summary_table(results)

    if args.save:
        output_path = save_results(results, server_info)
        print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
