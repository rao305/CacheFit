#!/usr/bin/env python3
"""Run an exploratory, CPU-only stock KV cache comparison on macOS."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
CONTEXT = 8192
MODEL_SHA256 = "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"
RUNTIME_COMMIT = "1579b0254"
KEY_TYPES = ("f16", "q8_0")
FILLER = [
    "The public ledger describes a routine inspection of the riverbank and the nearby footpath.",
    "The team reviewed weather notes, equipment lists, meeting minutes and the schedule for deliveries.",
    "A regional library recorded ordinary correspondence about maps, labels, boxes and storage shelves.",
    "The workshop discussed maintenance plans, visitor access, transport routes and safety procedures.",
    "Old reports list measurements and dates, along with comments about work completed during the season.",
    "The office filed a summary of staffing, supplies, communication and the next scheduled meeting.",
    "A planning note covers the route to the site, the opening hours and the handling of documents.",
    "Several records describe routine work in different towns and contain no answer to the question.",
]


def make_prompt(case):
    # Different documents rotate the filler sequence; fact positions are deterministic.
    filler = case.get("filler", FILLER)  # held-out cases supply their own filler
    if not filler or not all(isinstance(line, str) and line for line in filler):
        raise ValueError(f"{case['id']}: filler must be a non-empty list of sentences")
    offset = sum(case["id"].encode()) % len(filler)
    lines = [filler[(i + offset) % len(filler)] for i in range(case["sentences"])]
    if "fact_tail_sentences" in case:
        return render_prompt(_place_by_tail(case, lines), case["question"])
    if any("tail_sentences" in d for d in case.get("distractors", [])):
        raise ValueError(f"{case['id']}: distractor tail_sentences requires fact_tail_sentences")
    # Optional per-fact positions; otherwise the first fact uses "position" and later links 0.8.
    positions = case.get("fact_positions")
    if positions is not None and len(positions) != len(case["facts"]):
        raise ValueError(f"{case['id']}: fact_positions must match facts")
    for i, (fact, _) in enumerate(case["facts"]):
        position = positions[i] if positions else (case["position"] if i == 0 else 0.8)
        if not 0 <= position <= 1:
            raise ValueError(f"{case['id']}: position must be between 0 and 1")
        lines.insert(round(position * len(lines)), fact)
    for distractor in case.get("distractors", []):
        lines.insert(round(distractor["position"] * len(lines)), distractor["text"])
    return render_prompt(lines, case["question"])


def render_prompt(lines, question):
    return ("Read the document and answer using only its contents. Give only the answer.\n"
            "DOCUMENT:\n" + "\n".join(lines) + "\nQUESTION: " + question + "\n")


def _place_by_tail(case, lines):
    """Insert each item with exactly `tail` filler sentences between it and the question.

    Tails count filler sentences only, so items never shift one another. Items with equal tails
    keep their listed order (facts first, then distractors).
    """
    tails = case["fact_tail_sentences"]
    if "position" in case or "fact_positions" in case:
        raise ValueError(f"{case['id']}: use either fact_tail_sentences or fractional positions")
    if not isinstance(tails, list) or len(tails) != len(case["facts"]):
        raise ValueError(f"{case['id']}: fact_tail_sentences must match facts")
    items = [(tail, fact) for tail, (fact, _) in zip(tails, case["facts"])]
    for distractor in case.get("distractors", []):
        if "tail_sentences" not in distractor or "position" in distractor:
            raise ValueError(f"{case['id']}: every distractor needs tail_sentences and no position")
        items.append((distractor["tail_sentences"], distractor["text"]))
    for tail, _ in items:
        if type(tail) is not int or not 0 <= tail <= len(lines):
            raise ValueError(f"{case['id']}: tail_sentences must be integers from 0 to sentences")
    before = {}
    for tail, text in items:
        before.setdefault(len(lines) - tail, []).append(text)
    placed = []
    for index in range(len(lines) + 1):
        placed += before.get(index, [])
        if index < len(lines):
            placed.append(lines[index])
    return placed


def extract_answer(output):
    # This CLI build prints a truncated prompt preview before the generated answer.
    # Require that delimiter so an explanation or extra lines cannot be silently ignored.
    match = re.search(r"\.\.\. \(truncated\)\n(.*?)\n\s*\[ Prompt: ([0-9.]+) t/s \| Generation: ([0-9.]+) t/s \]", output, re.DOTALL)
    if not match:
        raise ValueError("Could not locate answer and timings in llama-cli output")
    return match.group(1).strip(), float(match.group(2)), float(match.group(3))


def _tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def matches(answer, expected):
    # Exact match after case, punctuation and whitespace normalization; no substring credit.
    return _tokens(answer) == _tokens(", ".join(expected))


def contains_expected(answer, expected):
    """Secondary score: every expected answer appears, in order, as whole normalized tokens.

    Unlike `matches`, this tolerates explanatory wording around the answer. It is not a
    semantic judge: an answer that names the right value alongside wrong ones still passes.
    """
    words = _tokens(answer)
    start = 0
    for item in expected:
        target = _tokens(item)
        if not target:
            raise ValueError("expected answers must contain letters or digits")
        for i in range(start, len(words) - len(target) + 1):
            if words[i:i + len(target)] == target:
                start = i + len(target)
                break
        else:
            return False
    return True


def parse_swap_used_mib(output):
    match = re.search(r"used =\s*([0-9.]+)([KMG])", output)
    if not match:
        raise RuntimeError("Cannot determine swap usage")
    return float(match.group(1)) * {"K": 1 / 1024, "M": 1, "G": 1024}[match.group(2)]


def parse_swapouts(output):
    match = re.search(r"^Swapouts:\s*(\d+)\.?\s*$", output, re.MULTILINE)
    if not match:
        raise RuntimeError("Cannot determine swapouts")
    return int(match.group(1))


def swap_used_mib():
    return parse_swap_used_mib(subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True))


def swapouts():
    # A cumulative counter: an increase means pages were swapped out during the run.
    # Allocated swap alone can persist long after unrelated earlier pressure.
    return parse_swapouts(subprocess.check_output(["vm_stat"], text=True, timeout=5))


def free_memory_percent():
    output = subprocess.check_output(["memory_pressure"], text=True, timeout=5)
    match = re.search(r"System-wide memory free percentage:\s*(\d+)%", output)
    if not match:
        raise RuntimeError("Cannot determine memory pressure")
    return int(match.group(1))


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


STOP_GRACE_SECONDS = 2.0  # llama-cli treats TERM as a soft interrupt it ignores during prefill
STOP_SETTLE_SECONDS = 5.0


def group_empty(proc):
    """True once no process remains in the group led by our start_new_session child.

    Reaping the leader first keeps its zombie from holding the group open. While any
    member survives, the kernel does not reuse the group ID, so signals sent while this
    returns False cannot reach an unrelated process.
    """
    if proc.pid <= 1:
        raise ValueError(f"refusing to signal process group {proc.pid}")
    proc.poll()
    try:
        os.killpg(proc.pid, 0)
    except ProcessLookupError:
        return True
    return False


def wait_group_empty(proc, seconds):
    deadline = time.monotonic() + seconds
    while not group_empty(proc):
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.05)
    return True


def stop_group(proc):
    """TERM, then KILL, our child's whole process group; True only if confirmed empty.

    /usr/bin/time leads the group and dies on TERM without forwarding it, so waiting on
    the leader alone would miss a llama-cli that is still prefilling.
    """
    for sig, seconds in ((signal.SIGTERM, STOP_GRACE_SECONDS), (signal.SIGKILL, STOP_SETTLE_SECONDS)):
        if group_empty(proc):
            return True
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            return True
        if wait_group_empty(proc, seconds):
            return True
    return False


def running_pids(names):
    """PIDs of processes whose name exactly matches one of the runtime binaries."""
    found = {}
    for name in names:
        result = subprocess.run(["pgrep", "-x", name], capture_output=True, text=True, timeout=5)
        if result.returncode not in (0, 1):
            raise RuntimeError(f"pgrep failed for {name}: {result.returncode}")
        pids = sorted(int(pid) for pid in result.stdout.split())
        if pids:
            found[name] = pids
    return found


class ScreenGuard:
    """One cumulative counter and pressure sampling clock for a whole screen."""

    def __init__(self, watched=()):
        self.watched = list(watched)
        self.baseline = swapouts()
        self.low_samples = 0
        self.next_sample = 0
        self.unconfirmed_groups = []

    def check(self):
        if time.monotonic() >= self.next_sample:
            self.low_samples = self.low_samples + 1 if free_memory_percent() < 10 else 0
            self.next_sample = time.monotonic() + 2
            if self.low_samples >= 3:
                raise RuntimeError("sustained memory pressure")
        current = swapouts()
        if current != self.baseline:
            raise RuntimeError(f"swapout counter changed from {self.baseline} to {current}")
        return current

    def require_no_leftovers(self):
        # Never signals these: they are not ours, so the screen refuses to measure instead.
        leftovers = running_pids(self.watched)
        if leftovers:
            raise RuntimeError(f"runtime processes already running: {leftovers}")

    def _cleanup(self, proc):
        try:
            emptied = stop_group(proc)
        except Exception:
            emptied = False
        finally:
            for pipe in (proc.stdout, proc.stderr):
                if pipe is not None:
                    pipe.close()
        if not emptied:
            self.unconfirmed_groups.append(proc.pid)
        return emptied

    def run(self, command, timeout, *, stdin=None, stdout=subprocess.PIPE, stderr=subprocess.PIPE):
        self.check()
        self.require_no_leftovers()
        deadline = time.monotonic() + timeout
        proc = subprocess.Popen(command, stdin=stdin, stdout=stdout, stderr=stderr,
                                text=True, start_new_session=True)
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"{command[0]} exceeded {timeout} seconds")
                try:
                    output, _ = proc.communicate(timeout=min(2, remaining))
                    break
                except subprocess.TimeoutExpired:
                    self.check()
            lingering = not group_empty(proc)
        except BaseException:
            self._cleanup(proc)
            raise
        if not self._cleanup(proc):
            raise RuntimeError(f"process group {proc.pid} not confirmed empty after cleanup")
        if lingering:
            raise RuntimeError(f"{command[0]} exited but left processes in its group")
        self.check()
        if proc.returncode:
            raise RuntimeError(f"{command[0]} failed: {proc.returncode}")
        return output


def inspect_runtime(cli, model, mode, guard):
    """Verify CPU placement and reserved KV bytes using a short verbose probe."""
    command = [cli, "-m", str(model), "--offline", "--device", "none", "-ngl", "0",
               "--no-op-offload", "-fit", "off", "-c", str(CONTEXT), "-b", "128", "-ub", "128",
               "-t", "4", "-tb", "4", "-ctk", mode, "-ctv", "f16", "-fa", "off",
               "--no-context-shift", "--temp", "0", "-n", "1", "-st", "--simple-io", "-v", "-p", "Hi"]
    output = guard.run(command, 120, stderr=subprocess.STDOUT)
    return parse_probe(output, mode)


def parse_probe(output, mode):
    """Check all placement evidence for the pinned Qwen model and 8192 cells."""
    offloads = re.findall(r"offloaded (\d+)/(\d+) layers to GPU", output)
    counts = re.findall(r"\bn_layer\s*=\s*(\d+)", output)
    assignments = re.findall(r"layer\s+(\d+) assigned to device ([^\s,]+)", output)
    if (not (offloads or assignments) or len(offloads) != output.count("offloaded ") or
            any(pair != ("0", "29") for pair in offloads) or
            re.search(r"offloading (?:output layer|[1-9]\d* repeating layers) to GPU", output) or
            any(count != "28" for count in counts) or
            len(assignments) != output.count("assigned to device") or
            (assignments and (not counts or len(assignments) != 29 or
                              {int(i) for i, device in assignments if device == "CPU"} != set(range(29))))):
        raise ValueError("Could not verify zero model layers offloaded")
    if re.findall(r"\bflash_attn\s*=\s*(\S+)", output) != ["disabled"]:
        raise ValueError("Could not verify Flash Attention is disabled")

    buffers = re.findall(r"(\S+) KV buffer size =\s*([0-9.]+) MiB", output)
    types = re.findall(r"K \(([^)]+)\):\s*([0-9.]+) MiB, V \(([^)]+)\):\s*([0-9.]+) MiB", output)
    if (len(buffers) != 1 or output.count("KV buffer size") != 1 or
            len(types) != 1 or output.count("K (") != 1 or output.count("V (") != 1):
        raise ValueError("Missing or ambiguous KV evidence")
    device, size = buffers[0]
    key_type, key, value_type, value = types[0]
    expected_key = {"f16": 112.0, "q8_0": 59.5}.get(mode)
    if (device != "CPU" or key_type != mode or value_type != "f16" or
            float(key) != expected_key or float(value) != 112 or float(size) != float(key) + float(value)):
        raise ValueError("Unexpected CPU KV allocation or cache types")
    return {"kv_mib": float(size), "key_mib": float(key), "value_mib": float(value),
            "device": "CPU", "gpu_layers": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="new output directory")
    parser.add_argument("--cli", default="llama-cli")
    parser.add_argument("--cases", type=Path, default=HERE / "cases.json")
    parser.add_argument("--tokenizer", help="optional matching llama-tokenize; captures and counts rendered prompts")
    parser.add_argument("--key-types", nargs="+", choices=KEY_TYPES, default=list(KEY_TYPES),
                        help="cache modes to run (default both; a single mode is for calibration pilots only)")
    args = parser.parse_args()
    if len(set(args.key_types)) != len(args.key_types):
        parser.error("--key-types must not repeat a mode")
    if sys.platform != "darwin":
        parser.error("this experiment currently requires macOS")
    if free_memory_percent() < 10:
        parser.error("memory pressure is high; stop before benchmarking")
    model_hash = sha256(args.model)
    if model_hash != MODEL_SHA256:
        parser.error("model checksum does not match the pinned Qwen GGUF")
    cli_path = shutil.which(args.cli)
    if not cli_path:
        parser.error("llama-cli not found")
    version = subprocess.check_output([cli_path, "--version"], text=True, stderr=subprocess.STDOUT).strip()
    if f"commit {RUNTIME_COMMIT}" not in version:
        parser.error(f"llama-cli must report commit {RUNTIME_COMMIT}")
    tokenizer = None
    if args.tokenizer:
        tokenizer = shutil.which(args.tokenizer)
        if not tokenizer:
            parser.error("llama-tokenize not found")
        token_version = subprocess.check_output([tokenizer, "--version"], text=True, stderr=subprocess.STDOUT).strip()
        if f"commit {RUNTIME_COMMIT}" not in token_version:
            parser.error(f"llama-tokenize must report commit {RUNTIME_COMMIT}")
    cases = json.loads(args.cases.read_text())
    guard = ScreenGuard([Path(cli_path).name] + ([Path(tokenizer).name] if tokenizer else []))
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = {
        "model_sha256": model_hash,
        "llama_version": version,
        "llama_binary_sha256": sha256(cli_path),
        "runner_sha256": sha256(Path(__file__)),
        "python_version": sys.version,
        "model_filename": args.model.name,
        "cases_sha256": sha256(args.cases),
        "hardware": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
        "memory_bytes": int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True)),
        "os": subprocess.check_output(["sw_vers"], text=True).strip(),
        "context": CONTEXT, "threads": 4, "batch": 128, "microbatch": 128,
        "note": "Exploratory synthetic cases; one run per configuration and case.",
        "key_types": list(args.key_types),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "running",
        "runtime_probe": {},
        "swap_used_mib_at_start": swap_used_mib(),
        "swapouts_at_start": guard.baseline,
    }
    if tokenizer:
        metadata["tokenizer_version"] = token_version
        metadata["tokenizer_sha256"] = sha256(tokenizer)
    write_metadata = lambda: (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    write_metadata()
    try:
        for mode in ("f16", "q8_0"):
            metadata["runtime_probe"][mode] = inspect_runtime(cli_path, args.model, mode, guard)
        write_metadata()
        records = run_cases(args, cli_path, cases, guard, tokenizer)
        metadata["swapouts_at_finish"] = guard.check()
        guard.require_no_leftovers()
        metadata["runtime_processes_at_finish"] = {}
    except BaseException as error:
        metadata["status"] = "aborted"
        metadata["abort_reason"] = f"{type(error).__name__}: {error}"
        try:
            metadata["runtime_processes_at_finish"] = running_pids(guard.watched)
        except Exception as lookup:
            metadata["runtime_processes_at_finish"] = f"unknown: {lookup}"
        metadata["unconfirmed_process_groups"] = guard.unconfirmed_groups
        metadata["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        write_metadata()
        raise
    metadata["status"] = "complete"
    metadata["unconfirmed_process_groups"] = guard.unconfirmed_groups
    metadata["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    write_metadata()
    print(f"Wrote {len(records)} results to {args.output}")


def count_logged_prompt(log_dir, tokenizer, model, guard):
    from count_logged_prompts import count_tokens

    logs = list(log_dir.glob("*.txt"))
    if len(logs) != 1:
        raise ValueError("expected exactly one rendered prompt log per case and cache mode")
    with logs[0].open("rb") as prompt:
        command = [tokenizer, "-m", str(model), "--offline", "--stdin", "--ids"]
        output = guard.run(command, 120, stdin=prompt)
    return {"prompt_tokens": count_tokens(output),
            "rendered_prompt_sha256": sha256(logs[0]),
            "rendered_prompt_log": str(logs[0].relative_to(log_dir.parent.parent))}


def case_modes(index, key_types=None):
    """Cache modes for one case, alternating order across cases to reduce order effects."""
    modes = list(key_types or KEY_TYPES)
    if not modes or len(set(modes)) != len(modes) or not set(modes) <= set(KEY_TYPES):
        raise ValueError(f"invalid key types: {modes}")
    return modes if index % 2 == 0 else modes[::-1]


def run_cases(args, cli_path, cases, guard, tokenizer=None):
    records = []
    for index, case in enumerate(cases):
        prompt_path = args.output / (case["id"] + ".txt")
        prompt_path.write_text(make_prompt(case))
        # Alternate order to reduce, but not eliminate, order effects.
        for mode in case_modes(index, getattr(args, "key_types", None)):
            command = ["/usr/bin/time", "-l", cli_path, "-m", str(args.model), "--offline",
                       "--device", "none", "-ngl", "0", "--no-op-offload", "-fit", "off",
                       "-c", str(CONTEXT), "-b", "128", "-ub", "128", "-t", "4", "-tb", "4",
                       "-ctk", mode, "-ctv", "f16", "-fa", "off", "--no-context-shift",
                       "--temp", "0", "-s", "42", "-n", "32", "--perf", "-st", "--simple-io",
                       "--no-display-prompt", "-f", str(prompt_path)]
            log_dir = args.output / "prompt-logs" / f"{case['id']}-{mode}"
            if tokenizer:
                command += ["--log-prompts-dir", str(log_dir)]
            print(f"Running {case['id']} / {mode}", flush=True)
            stdout_path = args.output / f"{case['id']}-{mode}.stdout"
            stderr_path = args.output / f"{case['id']}-{mode}.stderr"
            with stdout_path.open("w") as out, stderr_path.open("w") as err:
                guard.run(command, 600, stdout=out, stderr=err)
            stdout, stderr = stdout_path.read_text(), stderr_path.read_text()
            answer, prefill_tps, decode_tps = extract_answer(stdout)
            rss = re.search(r"(\d+)\s+maximum resident set size", stderr)
            if not rss:
                raise ValueError("Cannot find peak resident memory")
            expected = case.get("answers", [fact[1] for fact in case["facts"]])
            record = {"case": case["id"], "key_type": mode, "answer": answer,
                            "expected": expected, "correct": matches(answer, expected),
                            "contains_expected": contains_expected(answer, expected),
                            "prefill_tokens_per_second": prefill_tps,
                            "decode_tokens_per_second": decode_tps, "peak_rss_bytes": int(rss.group(1)),
                            "command": command}
            if tokenizer:
                record.update(count_logged_prompt(log_dir, tokenizer, args.model, guard))
            records.append(record)
            (args.output / "results.json").write_text(json.dumps(records, indent=2) + "\n")
    return records


if __name__ == "__main__":
    main()
