#!/usr/bin/env python3
"""Run Minima's held-out language and reasoning benchmark using isolated, greedy chat prompts.

Reference answers and scoring notes are read only by this Python process.
Only each prompt, wrapped in the normal Human:/Assistant: chat format, is sent
to Minima. The chat engine's /clear command keeps cases independent.
"""
from __future__ import annotations
import argparse
import re
from collections import Counter
import hashlib
import json
import subprocess
import queue
import threading
import time
import math
import shutil
import struct
import tempfile
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = REPOSITORY_ROOT / "data" / "evaluation" / "logic.jsonl"
DEFAULT_EXE = REPOSITORY_ROOT / "x64" / "Release" / "Minima.exe"

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def patterns(items):
    starts, replies = Counter(), Counter()
    loops, missing = [], []
    for item in items:
        text = " ".join(item["answer"].casefold().split())
        if item["status"]!="ok" or not text:
            missing.append(item["id"])
            continue
        replies[text]+=1
        words=re.findall(r"[\w']+|[^\w\s]+",text)
        starts[words[0]]+=1
        if any(words[i:i+n]*3==words[i:i+n*3] for n in range(1,7)
               for i in range(len(words)-3*n+1)):
            loops.append(item["id"])
    word,count=starts.most_common(1)[0] if starts else ("",0)
    usable=sum(starts.values())
    warnings=[]
    if missing: warnings.append("missing replies")
    if usable and count>=usable*.60: warnings.append("dominant opening")
    if len(loops)>=len(items)*.10: warnings.append("repeated phrases")
    if usable and len(replies)<=usable*.50: warnings.append("low answer diversity")
    return dict(usable=usable,missing=missing,distinct=len(replies),opening=word,
                opening_count=count,loops=loops,warnings=warnings)


def show_patterns(label, stats):
    print(f"{label} | {stats['usable']} usable, {stats['distinct']} distinct, "
          f"most common opening {stats['opening']!r} ({stats['opening_count']}), "
          f"{len(stats['loops'])} loops. "+", ".join(stats["warnings"]),flush=True)


def bpe_fingerprint(path: Path) -> int:
    """Match the engine's BPE1 fingerprint on little-endian Windows."""
    data = path.read_bytes()
    if len(data) < 12:
        raise ValueError("truncated BPE1 header")
    magic, vocab, merges = struct.unpack_from("<III", data)
    roles = magic == 0x42505231
    if (magic != 0x42504531 and not roles) or not 260 <= vocab <= 32768 or merges > vocab - 260:
        raise ValueError("invalid BPE1 header")
    h = 14695981039346656037
    def update(chunk: bytes):
        nonlocal h
        for b in chunk:
            h = ((h ^ b) * 1099511628211) & 0xffffffffffffffff
    if roles:
        if vocab != merges + 262:
            raise ValueError("Invalid BPR1 vocabulary")
        update(b"BPR1")
    update(data[4:12])
    pos = 12
    for index in range(vocab):
        if pos + 2 > len(data):
            raise ValueError("truncated BPE1 token length")
        length = struct.unpack_from("<H", data, pos)[0]
        pos += 2
        if not 1 <= length <= 64 or pos + length > len(data):
            raise ValueError("invalid BPE1 token")
        update(struct.pack("<I", length))
        if roles and index>=vocab-2 and data[pos:pos+length]!=(b"<user>",b"<assistant>")[index-vocab+2]:
            raise ValueError("Invalid BPR1 role token")
        update(data[pos:pos + length])
        pos += length
    if len(data) - pos != merges * 4:
        raise ValueError("invalid BPE1 merge data")
    update(data[pos:])
    return h or 1


def resolve_checkpoint_pair(workdir: Path, checkpoint_dir: Path | None = None) -> tuple[Path, Path]:
    directory = checkpoint_dir.resolve() if checkpoint_dir is not None else workdir / "checkpoints"
    if checkpoint_dir is None and not (directory / "minima.model").is_file():
        directory = workdir
    model = directory / "minima.model"
    with model.open("rb") as f:
        header = f.read(68)
    if len(header) != 68 or header[:8] not in (b"MINIMA04", b"MINIMA05", b"MINIMA06", b"MINIMA07", b"MINIMA08", b"MINIMA09"):
        raise ValueError("invalid primary checkpoint header; repair it before evaluation")
    version = struct.unpack_from("<I", header, 8)[0]
    if version != int(header[6:8]):
        raise ValueError("checkpoint magic/version mismatch")
    expected = struct.unpack_from("<Q", header, 60)[0]
    active = directory / "minima.bpe"
    for candidate in (active, directory / f"minima.bpe.snapshot.{expected:016x}",
                      directory / "minima.bpe.previous"):
        try:
            if bpe_fingerprint(candidate) == expected:
                return model, candidate
        except (OSError, ValueError):
            continue
    raise ValueError("no tokenizer matches the primary checkpoint fingerprint")


def load_cases(path: Path) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    with path.open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            for field in ("id", "category", "difficulty", "prompt", "reference_answer", "scoring_notes"):
                if not isinstance(item.get(field), str) or not item[field]:
                    raise ValueError(f"{path}:{line_number}: missing or invalid {field!r}")
            if item["id"] in seen_ids:
                raise ValueError(f"{path}:{line_number}: duplicate case ID {item['id']!r}")
            prompt = item["prompt"]
            if (any(ord(ch) < 32 or ord(ch) == 127 for ch in prompt) or
                    prompt.startswith("/") or not prompt.strip() or len(prompt.encode("utf-8")) > 8000):
                raise ValueError(f"{path}:{line_number}: invalid single-line evaluation prompt")
            seen_ids.add(item["id"])
            if "short_prompt" in item:
                brief=item["short_prompt"]
                if (not isinstance(brief,str) or not brief.strip() or brief.startswith("/") or
                    any(ord(c)<32 or ord(c)==127 for c in brief) or len(brief.encode())>8000):
                    raise ValueError("invalid compact prompt")
            cases.append(item)
    if not cases:
        raise ValueError(f"{path}: no evaluation cases found")
    return cases

def build_chat_input(cases: list[dict[str, Any]], max_new_tokens: int) -> str:
    """Build normal chat turns, clearing history before every independent case."""
    del max_new_tokens  # The executable's CLI controls the generation budget.
    chunks: list[str] = []
    for case in cases:
        chunks.append(f"/clear\n{case['prompt']}\n")
    chunks.append("/quit\n")
    return "".join(chunks)

def parse_chat_responses(stdout: str) -> list[str]:
    """Extract multiline BOT responses, ending at the chat-ready protocol line."""
    responses: list[str] = []
    current: list[str] | None = None
    for line in stdout.splitlines():
        if current is None:
            if line.startswith("BOT: "):
                current = [line[len("BOT: "):]]
        elif line == "CHAT_READY":
            responses.append("\n".join(current).strip())
            current = None
        elif not line.startswith("CHAT_STATS: "):
            current.append(line)
    if current is not None:
        raise ValueError("Minima output ended before CHAT_READY after a BOT response")
    return responses

def parse_eval_frame(line: str, context: int = 512) -> dict:
    parts = line.split(" ")
    if len(parts) != 6 or parts[0] != "CHAT_EVAL:":
        raise ValueError("malformed evaluation frame")
    _, status, prompt, generated, seconds, payload = parts
    if status not in ("ok", "ended", "context_limit", "invalid_prompt", "generation_error", "decode_error"):
        raise ValueError("unknown evaluation status")
    prompt, generated, seconds = int(prompt), int(generated), float(seconds)
    if not 0 <= prompt <= context or not 0 <= generated <= 512 or prompt + generated > context or not math.isfinite(seconds) or seconds < 0:
        raise ValueError("invalid evaluation frame counts")
    raw = b"" if payload == "-" else bytes.fromhex(payload)
    if len(raw) > 32768 or (status != "ok" and raw):
        raise ValueError("invalid evaluation frame payload")
    if status == "ok" and (prompt == 0 or generated == 0):
        raise ValueError("invalid successful frame counts")
    try:
        answer = raw.decode("utf-8")
    except UnicodeDecodeError:
        status, answer = "invalid_utf8", raw.decode("utf-8", errors="replace")
    return {"status": status, "generated_answer": answer,
            "answer_hex": raw.hex(), "prompt_tokens": prompt,
            "generated_tokens": generated, "generation_seconds": seconds}


class TimedLines:
    """One background pipe reader; all waits share a monotonic deadline."""
    def __init__(self, stream, timeout: int, transcript=None):
        self.lines = queue.Queue()
        self.deadline = time.monotonic() + timeout
        self.transcript = transcript
        def pump():
            try:
                for line in stream:
                    self.lines.put(line)
            finally:
                self.lines.put(None)
        threading.Thread(target=pump, daemon=True).start()

    def get(self):
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError("evaluation deadline exceeded")
        try:
            line = self.lines.get(timeout=remaining)
        except queue.Empty as exc:
            raise RuntimeError("evaluation deadline exceeded") from exc
        if line is None:
            raise RuntimeError("unexpected engine end of output")
        if self.transcript:
            self.transcript.write(line)
            self.transcript.flush()
        return line.rstrip("\r\n")

    def expect(self, expected):
        line = self.get()
        if line != expected:
            raise RuntimeError(f"expected {expected!r}, received {line[:160]!r}")


def checkpoint_dimensions(path: Path) -> dict:
    with path.open("rb") as f:
        header = f.read(36)
    if len(header) != 36:
        raise ValueError("truncated checkpoint dimensions")
    return dict(zip(("vocab_size", "dim", "layers", "heads", "ffn_dim", "max_seq"),
                    struct.unpack_from("<6I", header, 12)))


def run(args: argparse.Namespace) -> int:
    executable = args.exe.resolve()
    dataset = args.dataset.resolve()
    if args.workdir is not None:
        workdir = args.workdir.resolve()
    else:
        candidates = (Path.cwd(), Path.cwd() / "Minima")
        workdir = next(
            (candidate.resolve() for candidate in candidates
             if (candidate / "checkpoints" / "minima.model").is_file()
             or (candidate / "minima.model").is_file()),
            Path.cwd().resolve(),
        )
    output = args.output.resolve()
    if not executable.is_file():
        raise FileNotFoundError(f"Minima executable not found: {executable}")
    model_path, tokenizer_path = resolve_checkpoint_pair(workdir, args.checkpoint_dir)
    # Evaluate private copies; the engine cannot repair or replace the active
    # model, and the reported hashes describe the actual staged files.
    with tempfile.TemporaryDirectory(prefix="minima-eval-") as temporary:
        directory = Path(temporary)
        model = directory / "minima.model"
        tokenizer = directory / "minima.bpe"
        shutil.copyfile(model_path, model)
        shutil.copyfile(tokenizer_path, tokenizer)
        # Revalidate the staged pair, rather than trust a source that may
        # have been replaced during copying.
        resolve_checkpoint_pair(directory, directory)
        return run_staged(args, executable, dataset, directory, output, model, tokenizer)


def run_staged(args, executable, dataset, workdir, output, model_path, tokenizer_path):
    cases = load_cases(dataset)
    command = [
        str(executable), "--chat", "--resume", "--evaluation-protocol", "--batch-size", "1", "--sequence-length", "8",
        "--checkpoint-dir", str(model_path.parent), "--threads", str(args.threads),
        "--temperature", str(args.temperature),
        "--top-k", str(args.top_k),
        "--top-p", str(args.top_p),
        "--min-p", str(args.min_p),
        "--repetition-penalty", str(args.repetition_penalty),
        "--frequency-penalty", str(args.frequency_penalty),
        "--presence-penalty", str(args.presence_penalty),
        "--no-repeat-ngram", str(args.no_repeat_ngram),
        "--min-new-tokens", str(args.min_new_tokens),
        "--sampling-seed", str(args.sampling_seed),
        "--max-new-tokens", str(args.max_new_tokens),
    ]
    if args.stop_sequence is not None:
        command.extend(("--stop-sequence", args.stop_sequence))
    if args.memory_budget_gb > 0:
        command.extend(("--memory-budget-gb", str(args.memory_budget_gb)))
    model_options = (
        ("--vocab-size", args.vocab_size),
        ("--dim", args.dim),
        ("--layers", args.layers),
        ("--heads", args.heads),
        ("--ffn-dim", args.ffn_dim),
        ("--max-seq", args.max_seq),
    )
    dimensions = checkpoint_dimensions(model_path)
    for option, value in model_options:
        stored = dimensions[option[2:].replace("-", "_")]
        if value is not None and value != stored:
            raise ValueError(f"{option} disagrees with checkpoint header ({stored})")
        command.extend((option, str(stored)))
    print(f"Loading checkpoint once for {len(cases)} isolated test prompts...", flush=True)

    timestamp = datetime.now(timezone.utc).isoformat()
    decoding = {
        "temperature": args.temperature,
        "top_k": args.top_k,
        "top_p": args.top_p,
        "min_p": args.min_p,
        "repetition_penalty": args.repetition_penalty,
        "frequency_penalty": args.frequency_penalty,
        "presence_penalty": args.presence_penalty,
        "no_repeat_ngram": args.no_repeat_ngram,
        "min_new_tokens": args.min_new_tokens,
        "sampling_seed": args.sampling_seed,
        "stop_sequence": args.stop_sequence,
        "max_new_tokens": args.max_new_tokens,
        "profile_name": args.profile_name,
        "strategy": "greedy" if args.top_k == 1 else "sampling",
    }
    model_hash = sha256_file(model_path)
    tokenizer_hash = sha256_file(tokenizer_path)
    dataset_hash = sha256_file(dataset)
    executable_hash = sha256_file(executable)
    output.parent.mkdir(parents=True, exist_ok=True)
    failed = 0
    completed_count = 0
    from contextlib import ExitStack
    with ExitStack() as stack:
        stream = stack.enter_context(output.open("x", encoding="utf-8", newline="\n"))
        transcript = (stack.enter_context(args.transcript.open("x", encoding="utf-8", newline="\n"))
                      if args.transcript else None)
        process = subprocess.Popen(command, cwd=workdir, stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, encoding="utf-8", errors="replace", bufsize=1)
        try:
            assert process.stdin is not None and process.stdout is not None
            reader = TimedLines(process.stdout, args.timeout, transcript)
            while reader.get() != "CHAT_EVAL_PROTOCOL: 1":
                pass
            reader.expect("ProjectMinima chat. Type /clear to reset history or /quit to exit.")
            for index, case in enumerate(cases, 1):
                started = time.perf_counter()
                process.stdin.write("/clear\n")
                process.stdin.flush()
                reader.expect("CHAT_READY")
                process.stdin.write(case["prompt"] + "\n")
                process.stdin.flush()
                frame = parse_eval_frame(reader.get(),dimensions["max_seq"])
                reader.expect("CHAT_READY")
                compact=frame["status"]=="context_limit" and "short_prompt" in case
                sent=case["short_prompt"] if compact else case["prompt"]
                if compact:
                    process.stdin.write("/clear\n")
                    process.stdin.flush()
                    reader.expect("CHAT_READY")
                    process.stdin.write(sent+"\n")
                    process.stdin.flush()
                    frame=parse_eval_frame(reader.get(),dimensions["max_seq"])
                    reader.expect("CHAT_READY")
                if frame["status"] in ("generation_error", "decode_error", "invalid_prompt"):
                    raise RuntimeError(f"{case['id']}: {frame['status']}")
                usable = frame["status"] == "ok" and bool(frame["generated_answer"].strip())
                if not usable:
                    failed += 1
                row = {
                    "schema_version": 2, "run_utc": timestamp,
                    "checkpoint_sha256": model_hash, "tokenizer_sha256": tokenizer_hash,
                    "dataset_sha256": dataset_hash, "executable_sha256": executable_hash,
                    "model": dimensions, "decoding": decoding,
                    "id": case["id"], "category": case["category"], "difficulty": case["difficulty"],
                    "compact":compact, "sent_prompt":sent,
                    "reply_budget":min(args.max_new_tokens,dimensions["max_seq"]-frame["prompt_tokens"]) if frame["prompt_tokens"] else 0,
                    "prompt": case["prompt"], "reference_answer": case["reference_answer"],
                    "scoring_notes": case["scoring_notes"], **frame, "usable": usable,
                    "wall_seconds": time.perf_counter() - started,
                }
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
                completed_count += 1
                print(f"[{index}/{len(cases)}] {case['id']} {frame['status']}: "
                      f"{frame['generated_answer']!r}", flush=True)
            process.stdin.write("/quit\n")
            process.stdin.flush()
            process.stdin.close()
            reader.expect("CHAT_CLOSED")
            return_code = process.wait(timeout=max(0.001, reader.deadline - time.monotonic()))
            if return_code != 0:
                raise RuntimeError(f"Minima exited with status {return_code}")
            if sha256_file(model_path) != model_hash or sha256_file(tokenizer_path) != tokenizer_hash:
                raise RuntimeError("staged checkpoint changed during evaluation")
            if sha256_file(executable) != executable_hash or sha256_file(dataset) != dataset_hash:
                raise RuntimeError("executable or dataset changed during evaluation")
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            if process.stdin and not process.stdin.closed:
                process.stdin.close()
            if process.stdout:
                process.stdout.close()

    print(f"Completed: {completed_count - failed}/{len(cases)} usable responses", flush=True)
    print("Decoding: " + json.dumps(decoding, ensure_ascii=False, sort_keys=True), flush=True)
    print("Checkpoint SHA-256: " + model_hash, flush=True)
    print("Tokenizer SHA-256:  " + tokenizer_hash, flush=True)
    print("Results: " + str(output), flush=True)
    if failed:
        print(f"Warning: {failed} case(s) did not produce a usable response.", flush=True)
        if not args.allow_unanswered:
            return 1
    print("No scores were assigned. Review and score the answers using the rubric.", flush=True)
    return 0

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Minima's held-out language and reasoning evaluation.")
    parser.add_argument("--exe", type=Path, default=DEFAULT_EXE,
                        help="Path to Minima.exe (default: x64/Release/Minima.exe)")
    parser.add_argument("--workdir", type=Path, default=None,
                        help="Repository/work directory containing checkpoints/minima.model and checkpoints/minima.bpe (legacy root-level pairs are also accepted)")
    parser.add_argument("--checkpoint-dir", type=Path, default=None,
                        help="Explicit checkpoint directory; primary must be valid")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--transcript", type=Path, default=None)
    parser.add_argument("--allow-unanswered", action="store_true", help="Record model/context failures without failing the completed run")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET,
                        help="Evaluation JSONL file (default: data/evaluation/logic.jsonl)")
    parser.add_argument("--output", type=Path, default=Path("logic_results.jsonl"),
                        help="Output JSONL path (default: logic_results.jsonl)")
    parser.add_argument("--memory-budget-gb", type=int, default=0,
                        help="Aggregate committed arena budget in GiB; 0 disables it")
    parser.add_argument("--max-new-tokens", type=int, default=64,
                        help="Maximum generated tokens per case (default: 64)")
    parser.add_argument("--profile-name", default="baseline",
                        help="Name of the harness profile recorded in each result")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--min-p", type=float, default=0.0)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--frequency-penalty", type=float, default=0.0)
    parser.add_argument("--presence-penalty", type=float, default=0.0)
    parser.add_argument("--no-repeat-ngram", type=int, default=0)
    parser.add_argument("--min-new-tokens", type=int, default=0)
    parser.add_argument("--sampling-seed", type=int, default=0)
    parser.add_argument("--stop-sequence", default=None)
    parser.add_argument("--vocab-size", type=int, default=None,
                        help="Checkpoint vocabulary size, if it differs from the engine default")
    parser.add_argument("--dim", type=int, default=None,
                        help="Checkpoint model dimension, if non-default")
    parser.add_argument("--layers", type=int, default=None,
                        help="Checkpoint transformer layer count, if non-default")
    parser.add_argument("--heads", type=int, default=None,
                        help="Checkpoint attention head count, if non-default")
    parser.add_argument("--ffn-dim", type=int, default=None,
                        help="Checkpoint feed-forward dimension, if non-default")
    parser.add_argument("--max-seq", type=int, default=None,
                        help="Checkpoint context length, if non-default")
    parser.add_argument("--timeout", type=int, default=900,
                        help="Whole evaluation deadline in seconds (default: 900)")
    args = parser.parse_args()
    if not 0 <= args.threads <= 256:
        parser.error("--threads must be between 0 and 256")
    if not 0 <= args.memory_budget_gb <= 64:
        parser.error("--memory-budget-gb must be between 0 and 64")
    if not 1 <= args.max_new_tokens <= 512:
        parser.error("--max-new-tokens must be between 1 and 512")
    if not 0.05 <= args.temperature <= 5.0:
        parser.error("--temperature must be between 0.05 and 5")
    if not 1 <= args.top_k <= 256:
        parser.error("--top-k must be between 1 and 256")
    if not 0.01 <= args.top_p <= 1.0:
        parser.error("--top-p must be between 0.01 and 1")
    if not 0.0 <= args.min_p <= 1.0:
        parser.error("--min-p must be between 0 and 1")
    if not 1.0 <= args.repetition_penalty <= 3.0:
        parser.error("--repetition-penalty must be between 1 and 3")
    if not -2.0 <= args.frequency_penalty <= 2.0:
        parser.error("--frequency-penalty must be between -2 and 2")
    if not -2.0 <= args.presence_penalty <= 2.0:
        parser.error("--presence-penalty must be between -2 and 2")
    if not 0 <= args.no_repeat_ngram <= 16:
        parser.error("--no-repeat-ngram must be between 0 and 16")
    if not 0 <= args.min_new_tokens <= args.max_new_tokens:
        parser.error("--min-new-tokens must be between 0 and max-new-tokens")
    if not 0 <= args.sampling_seed <= 9223372036854775807:
        parser.error("--sampling-seed must be between 0 and 2^63-1")
    bounds = {
        "vocab_size": (260, 32768), "dim": (1, 512), "layers": (1, 16),
        "heads": (1, 32), "ffn_dim": (1, 1024), "max_seq": (32, 2048),
    }
    for name, (minimum, maximum) in bounds.items():
        value = getattr(args, name)
        if value is not None and not minimum <= value <= maximum:
            parser.error(f"--{name.replace('_', '-')} must be between {minimum} and {maximum}")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    return args

if __name__ == "__main__":
    try:
        raise SystemExit(run(parse_args()))
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
