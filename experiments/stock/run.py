#!/usr/bin/env python3
"""Run an exploratory, CPU-only stock KV cache comparison on macOS."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
CONTEXT = 8192
MODEL_SHA256 = "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"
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
    offset = sum(case["id"].encode()) % len(FILLER)
    lines = [FILLER[(i + offset) % len(FILLER)] for i in range(case["sentences"])]
    for i, (fact, _) in enumerate(case["facts"]):
        position = case["position"] if i == 0 else 0.8
        lines.insert(round(position * len(lines)), fact)
    return ("Read the document and answer using only its contents. Give only the answer.\n"
            "DOCUMENT:\n" + "\n".join(lines) + "\nQUESTION: " + case["question"] + "\n")


def extract_answer(output):
    # This CLI build prints a truncated prompt preview before the generated answer.
    # Require that delimiter so an explanation or extra lines cannot be silently ignored.
    match = re.search(r"\.\.\. \(truncated\)\n(.*?)\n\s*\[ Prompt: ([0-9.]+) t/s \| Generation: ([0-9.]+) t/s \]", output, re.DOTALL)
    if not match:
        raise ValueError("Could not locate answer and timings in llama-cli output")
    return match.group(1).strip(), float(match.group(2)), float(match.group(3))


def matches(answer, expected):
    # Exact match after case, punctuation and whitespace normalization; no substring credit.
    normalize = lambda s: " ".join(re.findall(r"[a-z0-9]+", s.lower()))
    return normalize(answer) == normalize(", ".join(expected))


def swap_used():
    output = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True)
    match = re.search(r"used =\s*([0-9.]+)([MG])", output)
    if not match:
        raise RuntimeError("Cannot determine swap usage")
    return float(match.group(1))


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="new output directory")
    parser.add_argument("--cli", default="llama-cli")
    args = parser.parse_args()
    if sys.platform != "darwin":
        parser.error("this experiment currently requires macOS")
    if swap_used() != 0:
        parser.error("swap is in use; stop before benchmarking")
    if free_memory_percent() < 10:
        parser.error("memory pressure is high; stop before benchmarking")
    if sha256(args.model) != MODEL_SHA256:
        parser.error("model checksum does not match the pinned Qwen GGUF")
    cases = json.loads((HERE / "cases.json").read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = {
        "model_sha256": sha256(args.model),
        "llama_version": subprocess.check_output([args.cli, "--version"], text=True,
                                                stderr=subprocess.STDOUT).strip(),
        "model_path": str(args.model),
        "cases_sha256": sha256(HERE / "cases.json"),
        "hardware": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
        "memory_bytes": int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True)),
        "os": subprocess.check_output(["sw_vers"], text=True).strip(),
        "context": CONTEXT, "threads": 4, "batch": 128, "microbatch": 128,
        "note": "Exploratory synthetic cases; one run per configuration and case.",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    records = []
    for index, case in enumerate(cases):
        prompt_path = args.output / (case["id"] + ".txt")
        prompt_path.write_text(make_prompt(case))
        # Alternate order to reduce, but not eliminate, order effects.
        for mode in (["f16", "q8_0"] if index % 2 == 0 else ["q8_0", "f16"]):
            if swap_used() != 0:
                raise RuntimeError("swap in use; stopping")
            command = ["/usr/bin/time", "-l", args.cli, "-m", str(args.model), "--offline",
                       "--device", "none", "-ngl", "0", "--no-op-offload", "-fit", "off",
                       "-c", str(CONTEXT), "-b", "128", "-ub", "128", "-t", "4", "-tb", "4",
                       "-ctk", mode, "-ctv", "f16", "-fa", "off", "--no-context-shift",
                       "--temp", "0", "-s", "42", "-n", "32", "--perf", "-st", "--simple-io",
                       "--no-display-prompt", "-f", str(prompt_path)]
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
                        if swap_used() != 0 or low_memory_samples >= 3 or time.monotonic() - start > 600:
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
            expected = [fact[1] for fact in case["facts"]]
            records.append({"case": case["id"], "key_type": mode, "answer": answer,
                            "expected": expected, "correct": matches(answer, expected),
                            "prefill_tokens_per_second": prefill_tps,
                            "decode_tokens_per_second": decode_tps, "peak_rss_bytes": int(rss.group(1)),
                            "command": command})
            (args.output / "results.json").write_text(json.dumps(records, indent=2) + "\n")
    print(f"Wrote {len(records)} results to {args.output}")


if __name__ == "__main__":
    main()
