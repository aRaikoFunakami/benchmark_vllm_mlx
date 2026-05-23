#!/usr/bin/env python3
"""BFCL benchmark runner for vllm-mlx.

Manages the full lifecycle: server start → BFCL generate → BFCL evaluate → cleanup.
Each model/category gets isolated result directories to prevent cross-contamination.
Outputs structured JSON/JSONL/Markdown for LLM analysis.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TextIO

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_MODELS = [
    #"mlx-community/Qwen3.5-122B-A10B-8bit",
    ## "mlx-community/Qwen3.5-122B-A10B-bf16",  # OOM: ~244GB bf16, exceeds available memory
    #"mlx-community/Qwen3.5-122B-A10B-mxfp4",
    ##"mlx-community/Qwen3.5-397B-A17B-4bit",
    "mlx-community/Qwen3.5-9B-MLX-4bit",
    "mlx-community/Qwen3.5-9B-bf16",
    "mlx-community/Qwen3.6-27B-8bit",
    "mlx-community/Qwen3.6-27B-OptiQ-4bit",
    "mlx-community/Qwen3.6-27B-bf16",
    "mlx-community/Qwen3.6-27B-mxfp4",
    "mlx-community/Qwen3.6-35B-A3B-8bit",
    "mlx-community/Qwen3.6-35B-A3B-bf16",
    "mlx-community/Qwen3.6-35B-A3B-nvfp4",
]

DEFAULT_CATEGORIES = ["simple_python", "single_turn", "multi_turn"]

DEFAULT_TIMEOUT_SERVER = 900
DEFAULT_TIMEOUT_GENERATE = 36000
DEFAULT_TIMEOUT_EVALUATE = 600
DEFAULT_NUM_THREADS = 4


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class RunConfig:
    run_id: str
    categories: list[str]
    models: list[str]
    output_dir: Path
    port: int = 8000
    host: str = "0.0.0.0"
    public_host: str = "localhost"
    num_threads: int = DEFAULT_NUM_THREADS
    timeout_server: int = DEFAULT_TIMEOUT_SERVER
    timeout_generate: int = DEFAULT_TIMEOUT_GENERATE
    timeout_evaluate: int = DEFAULT_TIMEOUT_EVALUATE
    continue_on_error: bool = False
    allow_overwrite: bool = False
    prompt_mode: bool = False
    dry_run: bool = False


@dataclass
class ModelResult:
    model: str
    model_repo: str
    category: str
    status: str = "pending"  # ok|failed|timeout|skipped
    accuracy: float | None = None
    generate_duration_sec: float | None = None
    evaluate_duration_sec: float | None = None
    failure_reason: str | None = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def sanitize(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name)


def port_is_free(port: int, host: str = "127.0.0.1") -> bool:
    """Check if a port is free using socket connect."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1)
        result = s.connect_ex((host, port))
        return result != 0


def wait_port_free(port: int, timeout: int = 60) -> bool:
    """Wait until port is free."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if port_is_free(port):
            return True
        time.sleep(1)
    return False


def kill_process(pid: int, timeout: int = 30) -> None:
    """SIGTERM then SIGKILL a process by PID."""
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(1)

    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def check_server_model(port: int, host: str, expected_model: str) -> tuple[bool, str]:
    """GET /v1/models and verify the expected model is present."""
    import urllib.request
    import urllib.error

    url = f"http://{host}:{port}/v1/models"
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read())
            models = [m["id"] for m in data.get("data", [])]
            if expected_model in models:
                return True, ""
            return False, f"model mismatch: got {models}, expected {expected_model}"
    except Exception as e:
        return False, str(e)


def parse_accuracy_from_log(log_path: Path) -> float | None:
    """Extract accuracy percentage from BFCL evaluate output."""
    if not log_path.exists():
        return None
    text = log_path.read_text()
    match = re.search(r"Accuracy:\s*([\d.]+)%", text)
    if match:
        return float(match.group(1))
    return None


# ---------------------------------------------------------------------------
# Event logging
# ---------------------------------------------------------------------------


class EventLogger:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._fh: TextIO | None = None

    def open(self) -> None:
        self._fh = open(self.path, "a")

    def close(self) -> None:
        if self._fh:
            self._fh.close()
            self._fh = None

    def log(self, **kwargs) -> None:
        event = {"ts": now_iso(), **kwargs}
        if self._fh:
            self._fh.write(json.dumps(event, ensure_ascii=False) + "\n")
            self._fh.flush()


# ---------------------------------------------------------------------------
# Server management
# ---------------------------------------------------------------------------


def start_server(
    repo: str, model: str, port: int, host: str, log_path: Path
) -> subprocess.Popen:
    """Start vllm-mlx serve as a subprocess."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_fh = open(log_path, "w")
    proc = subprocess.Popen(
        [
            "vllm-mlx", "serve", repo,
            "--port", str(port),
            "--continuous-batching",
            "--host", host,
            "--served-model-name", model,
            "--enable-auto-tool-choice",
            "--tool-call-parser", "qwen3_coder",
        ],
        stdout=log_fh,
        stderr=subprocess.STDOUT,
    )
    # Attach log file handle for cleanup
    proc._log_fh = log_fh  # type: ignore[attr-defined]
    return proc


def wait_server_ready(
    proc: subprocess.Popen,
    port: int,
    public_host: str,
    expected_model: str,
    timeout: int,
    events: EventLogger,
) -> tuple[bool, str]:
    """Wait for the server to become ready and serve the expected model."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        # Check if process has died
        if proc.poll() is not None:
            return False, f"server exited with code {proc.returncode}"

        ok, err = check_server_model(port, public_host, expected_model)
        if ok:
            return True, ""

        time.sleep(2)

    return False, f"timeout after {timeout}s waiting for server (last: {err})"


def cleanup_server(proc: subprocess.Popen, port: int) -> None:
    """Stop the server process and wait for port to be free."""
    if proc.poll() is None:
        kill_process(proc.pid)

    # Wait for process to fully exit
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass

    # Close log file handle
    log_fh = getattr(proc, "_log_fh", None)
    if log_fh:
        log_fh.close()

    # Wait for port to be released
    wait_port_free(port, timeout=30)


# ---------------------------------------------------------------------------
# BFCL execution
# ---------------------------------------------------------------------------


def _run_bfcl_with_env(
    cmd: list[str],
    log_path: Path,
    timeout: int,
    server_proc: subprocess.Popen | None,
    env: dict[str, str],
) -> tuple[int, float]:
    """Run a BFCL command with custom environment, timeout, and server monitoring.

    Returns (exit_code, duration_seconds).
    Special exit codes: -1 = server died, -2 = timeout.
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w") as log_fh:
        child = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, env=env)
        start = time.monotonic()
        deadline = start + timeout

        while child.poll() is None:
            if server_proc and server_proc.poll() is not None:
                child.terminate()
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
                duration = time.monotonic() - start
                log_fh.write(
                    f"\n[run_bfcl] Server exited (code={server_proc.returncode})"
                    f" — killed BFCL child after {duration:.1f}s\n"
                )
                return -1, duration

            if time.monotonic() > deadline:
                child.terminate()
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
                duration = time.monotonic() - start
                log_fh.write(f"\n[run_bfcl] Timeout after {duration:.1f}s\n")
                return -2, duration

            time.sleep(2)

        duration = time.monotonic() - start
        return child.returncode, duration


# ---------------------------------------------------------------------------
# Summary generation
# ---------------------------------------------------------------------------


def generate_summary_json(
    config: RunConfig, results: list[ModelResult], started_at: str, finished_at: str
) -> dict:
    counts = {"total": 0, "ok": 0, "failed": 0, "timeout": 0, "skipped": 0}
    for r in results:
        counts["total"] += 1
        counts[r.status] = counts.get(r.status, 0) + 1

    return {
        "run_id": config.run_id,
        "started_at": started_at,
        "finished_at": finished_at,
        "categories": config.categories,
        "models": [m.split("/")[-1] for m in config.models],
        "results": [asdict(r) for r in results],
        "counts": counts,
    }


def generate_summary_md(summary: dict) -> str:
    lines = [f"# BFCL Run {summary['run_id']}\n"]
    lines.append(f"Started: {summary['started_at']}  ")
    lines.append(f"Finished: {summary['finished_at']}\n")

    # Build accuracy table
    categories = summary["categories"]
    models = summary["models"]

    header = "| Model | " + " | ".join(categories) + " |"
    sep = "|-------|" + "|".join(["-------"] * len(categories)) + "|"
    lines.append(header)
    lines.append(sep)

    # Index results
    result_map: dict[tuple[str, str], ModelResult | dict] = {}
    for r in summary["results"]:
        result_map[(r["model"], r["category"])] = r

    for model in models:
        row = f"| {model} |"
        for cat in categories:
            r = result_map.get((model, cat))
            if r is None:
                row += " — |"
            elif r["status"] == "ok":
                acc = r.get("accuracy")
                if acc is not None:
                    row += f" ✅ {acc:.1f}% |"
                else:
                    row += " ✅ |"
            elif r["status"] == "timeout":
                row += " ⏱ timeout |"
            elif r["status"] == "skipped":
                row += " ⏭ skipped |"
            else:
                reason = r.get("failure_reason", "unknown")
                row += f" ❌ {reason[:30]} |"
        lines.append(row)

    # Failures section
    failures = [r for r in summary["results"] if r["status"] not in ("ok", "skipped")]
    if failures:
        lines.append("\n## Failures\n")
        lines.append("| Model | Category | Reason |")
        lines.append("|-------|----------|--------|")
        for f in failures:
            lines.append(f"| {f['model']} | {f['category']} | {f.get('failure_reason', '?')} |")

    # Counts
    c = summary["counts"]
    lines.append(f"\n## Summary\n")
    lines.append(f"Total: {c['total']} | OK: {c['ok']} | Failed: {c['failed']} | Timeout: {c['timeout']} | Skipped: {c['skipped']}")

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Main orchestration
# ---------------------------------------------------------------------------


def run_model_category(
    config: RunConfig,
    repo: str,
    model: str,
    category: str,
    events: EventLogger,
) -> ModelResult:
    """Run BFCL generate + evaluate for one model and one category."""
    result = ModelResult(model=model, model_repo=repo, category=category)

    model_dir = config.output_dir / category / sanitize(model)
    model_dir.mkdir(parents=True, exist_ok=True)
    server_log = model_dir / "server.log"
    generate_log = model_dir / "generate.log"
    evaluate_log = model_dir / "evaluate.log"

    # Isolated BFCL project root for this model
    bfcl_project_root = model_dir / "bfcl_results"
    bfcl_project_root.mkdir(parents=True, exist_ok=True)

    # --- Preflight ---
    events.log(category=category, model=model, phase="preflight", status="started")
    if not port_is_free(config.port):
        result.status = "failed"
        result.failure_reason = f"port {config.port} already in use"
        events.log(category=category, model=model, phase="preflight", status="failed",
                   detail=result.failure_reason)
        return result
    events.log(category=category, model=model, phase="preflight", status="ok")

    # --- Server start ---
    events.log(category=category, model=model, phase="server_start", status="started")
    server_proc = start_server(repo, model, config.port, config.host, server_log)

    try:
        # --- Wait ready ---
        ok, err = wait_server_ready(
            server_proc, config.port, config.public_host, model,
            config.timeout_server, events,
        )
        if not ok:
            result.status = "failed" if "exited" in err else "timeout"
            result.failure_reason = err
            events.log(category=category, model=model, phase="server_ready",
                       status=result.status, detail=err)
            return result

        events.log(category=category, model=model, phase="server_ready", status="ok")

        # --- Generate ---
        events.log(category=category, model=model, phase="generate", status="started")
        gen_cmd = [
            sys.executable, "scripts/bfcl_local.py", "generate",
            "--model-id", model,
            "--model-repo", repo,
            "--served-model-name", model,
            "--test-category", category,
            "--num-threads", str(config.num_threads),
            "--result-dir", "result",
        ]
        if config.allow_overwrite:
            gen_cmd.append("--allow-overwrite")
        if config.prompt_mode:
            gen_cmd.append("--prompt-mode")

        gen_env = os.environ.copy()
        gen_env["BFCL_PROJECT_ROOT"] = str(bfcl_project_root)
        gen_env["REMOTE_OPENAI_BASE_URL"] = f"http://{config.public_host}:{config.port}/v1"
        gen_env["REMOTE_OPENAI_API_KEY"] = gen_env.get("REMOTE_OPENAI_API_KEY", "EMPTY")
        gen_env["REMOTE_OPENAI_TOKENIZER_PATH"] = gen_env.get("REMOTE_OPENAI_TOKENIZER_PATH", repo)
        gen_env["TOKENIZERS_PARALLELISM"] = "false"

        gen_exit, gen_dur = _run_bfcl_with_env(
            gen_cmd, generate_log, config.timeout_generate, server_proc, gen_env,
        )
        result.generate_duration_sec = gen_dur

        if gen_exit != 0:
            if gen_exit == -1:
                result.status = "failed"
                result.failure_reason = "server exited during generate"
            elif gen_exit == -2:
                result.status = "timeout"
                result.failure_reason = f"generate timeout after {gen_dur:.0f}s"
            else:
                result.status = "failed"
                result.failure_reason = f"generate exit_code={gen_exit}"
            events.log(category=category, model=model, phase="generate",
                       status=result.status, duration_sec=gen_dur, exit_code=gen_exit,
                       detail=result.failure_reason)
            return result

        events.log(category=category, model=model, phase="generate", status="ok",
                   duration_sec=gen_dur)

        # --- Evaluate ---
        events.log(category=category, model=model, phase="evaluate", status="started")
        eval_cmd = [
            sys.executable, "scripts/bfcl_local.py", "evaluate",
            "--model-id", model,
            "--model-repo", repo,
            "--served-model-name", model,
            "--test-category", category,
            "--result-dir", "result",
            "--score-dir", "score",
        ]
        if config.prompt_mode:
            eval_cmd.append("--prompt-mode")

        eval_env = gen_env.copy()

        eval_exit, eval_dur = _run_bfcl_with_env(
            eval_cmd, evaluate_log, config.timeout_evaluate, server_proc, eval_env,
        )
        result.evaluate_duration_sec = eval_dur

        if eval_exit != 0:
            if eval_exit == -2:
                result.status = "timeout"
                result.failure_reason = f"evaluate timeout after {eval_dur:.0f}s"
            else:
                result.status = "failed"
                result.failure_reason = f"evaluate exit_code={eval_exit}"
            events.log(category=category, model=model, phase="evaluate",
                       status=result.status, duration_sec=eval_dur, exit_code=eval_exit,
                       detail=result.failure_reason)
            return result

        # Parse accuracy from evaluate log
        result.accuracy = parse_accuracy_from_log(evaluate_log)
        result.status = "ok"
        events.log(category=category, model=model, phase="evaluate", status="ok",
                   duration_sec=eval_dur, detail=f"accuracy={result.accuracy}")

        return result

    finally:
        # --- Cleanup ---
        events.log(category=category, model=model, phase="cleanup", status="started")
        cleanup_server(server_proc, config.port)
        events.log(category=category, model=model, phase="cleanup", status="ok")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="BFCL benchmark runner for vllm-mlx models."
    )
    parser.add_argument("--categories", default=None,
                        help="Comma-separated test categories (default: simple_python,single_turn,multi_turn)")
    parser.add_argument("--models", default=None,
                        help="Comma-separated model repos (default: all configured)")
    parser.add_argument("--run-id", default=None,
                        help="Run identifier (default: timestamp)")
    parser.add_argument("--output-dir", default=None,
                        help="Output directory (default: bfcl_runs/<run_id>)")
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--host", default=None)
    parser.add_argument("--public-host", default=None)
    parser.add_argument("--num-threads", type=int, default=None)
    parser.add_argument("--timeout-server", type=int, default=None)
    parser.add_argument("--timeout-generate", type=int, default=None)
    parser.add_argument("--timeout-evaluate", type=int, default=None)
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--allow-overwrite", action="store_true")
    parser.add_argument("--prompt-mode", action="store_true")
    parser.add_argument("--dry-run", action="store_true")

    args = parser.parse_args()

    # Build config from args + env
    run_id = args.run_id or os.environ.get("BFCL_RUN_ID") or datetime.now().strftime("%Y%m%dT%H%M%S%z")
    if not run_id:
        run_id = datetime.now().strftime("%Y%m%dT%H%M%S")

    categories = DEFAULT_CATEGORIES
    if args.categories:
        categories = [c.strip() for c in args.categories.split(",")]
    elif os.environ.get("BFCL_TEST_CATEGORIES"):
        categories = [c.strip() for c in os.environ["BFCL_TEST_CATEGORIES"].replace(",", " ").split()]
    elif os.environ.get("BFCL_TEST_CATEGORY"):
        categories = [c.strip() for c in os.environ["BFCL_TEST_CATEGORY"].split(",")]

    models = DEFAULT_MODELS
    if args.models:
        models = [m.strip() for m in args.models.split(",")]
    # Normalize: add mlx-community/ prefix if not already a full repo path
    models = [m if "/" in m else f"mlx-community/{m}" for m in models]

    output_dir = Path(args.output_dir) if args.output_dir else Path("bfcl_runs") / run_id

    config = RunConfig(
        run_id=run_id,
        categories=categories,
        models=models,
        output_dir=output_dir,
        port=args.port or int(os.environ.get("PORT", "8000")),
        host=args.host or os.environ.get("HOST", "0.0.0.0"),
        public_host=args.public_host or os.environ.get("PUBLIC_HOST", "localhost"),
        num_threads=args.num_threads or int(os.environ.get("BFCL_NUM_THREADS", str(DEFAULT_NUM_THREADS))),
        timeout_server=args.timeout_server or int(os.environ.get("BFCL_TIMEOUT_SERVER", str(DEFAULT_TIMEOUT_SERVER))),
        timeout_generate=args.timeout_generate or int(os.environ.get("BFCL_TIMEOUT_GENERATE", str(DEFAULT_TIMEOUT_GENERATE))),
        timeout_evaluate=args.timeout_evaluate or int(os.environ.get("BFCL_TIMEOUT_EVALUATE", str(DEFAULT_TIMEOUT_EVALUATE))),
        continue_on_error=args.continue_on_error or os.environ.get("BFCL_CONTINUE_ON_ERROR", "0") == "1",
        allow_overwrite=args.allow_overwrite or os.environ.get("BFCL_ALLOW_OVERWRITE", "0") == "1",
        prompt_mode=args.prompt_mode or os.environ.get("BFCL_PROMPT_MODE", "0") == "1",
        dry_run=args.dry_run,
    )

    # --- Dry run ---
    if config.dry_run:
        print(f"BFCL dry run")
        print(f"  Run ID:     {config.run_id}")
        print(f"  Output:     {config.output_dir}")
        print(f"  Categories: {config.categories}")
        print(f"  Models:     {len(config.models)}")
        for m in config.models:
            print(f"    {m}")
        print(f"  Threads:    {config.num_threads}")
        print(f"  Port:       {config.port}")
        print(f"  Host:       {config.public_host}")
        print(f"  Timeouts:   server={config.timeout_server}s generate={config.timeout_generate}s evaluate={config.timeout_evaluate}s")
        return 0

    # --- Run ---
    config.output_dir.mkdir(parents=True, exist_ok=True)
    events = EventLogger(config.output_dir / "events.jsonl")
    events.open()

    started_at = now_iso()
    results: list[ModelResult] = []
    total = len(config.models) * len(config.categories)
    current = 0
    had_failure = False

    print(f"BFCL Run {config.run_id}")
    print(f"  Categories: {config.categories}")
    print(f"  Models: {len(config.models)}")
    print(f"  Output: {config.output_dir}")
    print()

    for category in config.categories:
        print(f"{'='*60}")
        print(f"Category: {category}")
        print(f"{'='*60}")

        for repo in config.models:
            model = repo.split("/")[-1]
            current += 1
            prefix = f"[{current}/{total}]"

            print(f"{prefix} {model} {category}: starting...", flush=True)

            result = run_model_category(config, repo, model, category, events)
            results.append(result)

            # Print result
            if result.status == "ok":
                acc_str = f" {result.accuracy:.1f}%" if result.accuracy is not None else ""
                gen_str = f"{result.generate_duration_sec:.0f}s" if result.generate_duration_sec else "?"
                eval_str = f"{result.evaluate_duration_sec:.0f}s" if result.evaluate_duration_sec else "?"
                print(f"{prefix} ✅{acc_str} (generate={gen_str}, evaluate={eval_str})")
            elif result.status == "timeout":
                print(f"{prefix} ⏱  {result.failure_reason}")
            elif result.status == "skipped":
                print(f"{prefix} ⏭  skipped")
            else:
                print(f"{prefix} ❌ {result.failure_reason}")

            if result.status in ("failed", "timeout"):
                had_failure = True
                if not config.continue_on_error:
                    print(f"\nStopping due to failure (use --continue-on-error to proceed)")
                    break

        if had_failure and not config.continue_on_error:
            break

    # --- Write summaries ---
    finished_at = now_iso()
    summary = generate_summary_json(config, results, started_at, finished_at)

    summary_json_path = config.output_dir / "run_summary.json"
    with open(summary_json_path, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    summary_md_path = config.output_dir / "run_summary.md"
    with open(summary_md_path, "w") as f:
        f.write(generate_summary_md(summary))

    events.close()

    print()
    print(f"{'='*60}")
    print(f"Run complete: {summary['counts']}")
    print(f"  Summary JSON: {summary_json_path}")
    print(f"  Summary MD:   {summary_md_path}")
    print(f"  Events:       {config.output_dir / 'events.jsonl'}")

    return 1 if had_failure else 0


if __name__ == "__main__":
    sys.exit(main())
