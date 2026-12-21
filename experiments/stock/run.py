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
    return parse_swapouts(subprocess.check_output(["vm_stat"], text=True))


def free_memory_percent():
    output = subprocess.check_output(["memory_pressure"], text=True)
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


def inspect_runtime(cli, model, mode):
    """Verify CPU placement and reserved KV bytes using a short verbose probe."""
    command = [cli, "-m", str(model), "--offline", "--device", "none", "-ngl", "0",
               "--no-op-offload", "-fit", "off", "-c", str(CONTEXT), "-b", "128", "-ub", "128",
               "-t", "4", "-tb", "4", "-ctk", mode, "-ctv", "f16", "-fa", "off",
               "--no-context-shift", "--temp", "0", "-n", "1", "-st", "--simple-io", "-v", "-p", "Hi"]
    output = subprocess.check_output(command, stderr=subprocess.STDOUT, text=True, timeout=120)
    return parse_probe(output, mode)


def parse_probe(output, mode):
    offloads = re.findall(r"offloaded (\d+)/(\d+) layers to GPU", output)
    layer_count = re.search(r"\bn_layer\s*=\s*(\d+)", output)
    assignments = re.findall(r"layer\s+(\d+) assigned to device ([^\s,]+)", output)
    cpu_assignments = (layer_count is not None and int(layer_count.group(1)) > 0 and
                       len(assignments) == int(layer_count.group(1)) + 1 and
                       {int(index) for index, device in assignments if device == "CPU"} ==
                       set(range(int(layer_count.group(1)) + 1)) and
                       all(device == "CPU" for _, device in assignments))
    if (any(int(count) != 0 for count, _ in offloads) or
            any(device != "CPU" for _, device in assignments) or not (offloads or cpu_assignments)):
        raise ValueError("Could not verify zero model layers offloaded")
    if not re.search(r"flash_attn\s*= disabled", output):
        raise ValueError("Could not verify Flash Attention is disabled")
    pattern = r"CPU KV buffer size =\s*([0-9.]+) MiB"
    allocation = re.search(pattern, output)
    types = re.search(r"K \(([^)]+)\):\s*([0-9.]+) MiB, V \(([^)]+)\):\s*([0-9.]+) MiB", output)
    if not allocation or not types or types.group(1) != mode or types.group(3) != "f16":
        raise ValueError("Could not verify CPU KV allocation and cache types")
    return {"kv_mib": float(allocation.group(1)), "key_mib": float(types.group(2)),
            "value_mib": float(types.group(4)), "device": "CPU", "gpu_layers": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="new output directory")
    parser.add_argument("--cli", default="llama-cli")
    parser.add_argument("--cases", type=Path, default=HERE / "cases.json")
    parser.add_argument("--tokenizer", help="optional matching llama-tokenize; captures and counts rendered prompts")
    args = parser.parse_args()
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
    # Probe before creating the output directory so a failed probe leaves nothing behind.
    runtime_probe = {mode: inspect_runtime(cli_path, args.model, mode) for mode in ("f16", "q8_0")}
    baseline_swapouts = swapouts()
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
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "running",
        "runtime_probe": runtime_probe,
        "swap_used_mib_at_start": swap_used_mib(),
        "swapouts_at_start": baseline_swapouts,
    }
    if tokenizer:
        metadata["tokenizer_version"] = token_version
        metadata["tokenizer_sha256"] = sha256(tokenizer)
    write_metadata = lambda: (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    write_metadata()
    try:
        records = run_cases(args, cli_path, cases, baseline_swapouts, tokenizer)
    except BaseException as error:
        metadata["status"] = "aborted"
        metadata["abort_reason"] = f"{type(error).__name__}: {error}"
        metadata["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        write_metadata()
        raise
    metadata["status"] = "complete"
    metadata["swapouts_at_finish"] = swapouts()
    metadata["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    write_metadata()
    print(f"Wrote {len(records)} results to {args.output}")


def count_logged_prompt(log_dir, tokenizer, model):
    from count_logged_prompts import count_tokens

    logs = list(log_dir.glob("*.txt"))
    if len(logs) != 1:
        raise ValueError("expected exactly one rendered prompt log per case and cache mode")
    with logs[0].open("rb") as prompt:
        result = subprocess.run([tokenizer, "-m", str(model), "--offline", "--stdin", "--ids"],
                                stdin=prompt, capture_output=True, text=True, check=True, timeout=120)
    return {"prompt_tokens": count_tokens(result.stdout),
            "rendered_prompt_sha256": sha256(logs[0]),
            "rendered_prompt_log": str(logs[0].relative_to(log_dir.parent.parent))}


def run_cases(args, cli_path, cases, baseline_swapouts, tokenizer=None):
    records = []
    for index, case in enumerate(cases):
        prompt_path = args.output / (case["id"] + ".txt")
        prompt_path.write_text(make_prompt(case))
        # Alternate order to reduce, but not eliminate, order effects.
        for mode in (["f16", "q8_0"] if index % 2 == 0 else ["q8_0", "f16"]):
            if swapouts() != baseline_swapouts:
                raise RuntimeError("swapping began; stopping")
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
                proc = subprocess.Popen(command, stdout=out, stderr=err, text=True, start_new_session=True)
                try:
                    low_memory_samples = 0
                    start = time.monotonic()
                    while proc.poll() is None:
                        time.sleep(2)
                        low_memory_samples = low_memory_samples + 1 if free_memory_percent() < 10 else 0
                        if swapouts() != baseline_swapouts or low_memory_samples >= 3 or time.monotonic() - start > 600:
                            raise RuntimeError("swap, sustained memory pressure, or timeout; stopped")
                finally:
                    if proc.poll() is None:
                        os.killpg(proc.pid, signal.SIGTERM)
                        proc.wait()
            stdout, stderr = stdout_path.read_text(), stderr_path.read_text()
            if proc.returncode:
                raise RuntimeError(f"llama-cli failed: {proc.returncode}")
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
                record.update(count_logged_prompt(log_dir, tokenizer, args.model))
            records.append(record)
            (args.output / "results.json").write_text(json.dumps(records, indent=2) + "\n")
    return records


if __name__ == "__main__":
    main()
