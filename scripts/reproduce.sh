#!/usr/bin/env bash
# Reproduce CacheFit's published measurements on an Apple Silicon Mac.
#
#   scripts/reproduce.sh OUTPUT_DIR                 # standalone: build, tests, error report, kernel benchmark
#   scripts/reproduce.sh OUTPUT_DIR --model FILE    # also rerun the stock llama.cpp held-out and balanced screens
#
# OUTPUT_DIR must not exist. Close other heavy applications first. Monitor the
# standalone measurements and stop them if swapping or sustained memory pressure
# occurs; they do not have an automatic guard. Stock screens take about 40 minutes
# each and monitor swap and memory pressure during inference.
set -euo pipefail

usage() { echo "usage: $0 OUTPUT_DIR [--model FILE] [--cli PATH]" >&2; exit 2; }
[[ $# -ge 1 ]] || usage
out=$1; shift
model=""; cli=$(command -v llama-cli || true)
while [[ $# -gt 0 ]]; do
  case $1 in
    --model) model=${2:?}; shift 2 ;;
    --cli) cli=${2:?}; shift 2 ;;
    *) usage ;;
  esac
done
[[ ! -e $out ]] || { echo "error: $out already exists" >&2; exit 2; }
[[ $(uname -m) == arm64 ]] || echo "warning: published numbers were measured on arm64 macOS" >&2
root=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$out"
out=$(cd "$out" && pwd)

{
  echo "commit: $(git -C "$root" rev-parse HEAD)"
  echo "dirty: $(git -C "$root" status --porcelain | wc -l | tr -d ' ') files"
  echo "cpu: $(sysctl -n machdep.cpu.brand_string 2>/dev/null || uname -m)"
  echo "memory_bytes: $(sysctl -n hw.memsize 2>/dev/null || echo unknown)"
  sw_vers 2>/dev/null || uname -a
  echo "compiler: $(cc --version | head -1)"
  echo "cmake: $(cmake --version | head -1)"
  echo "power: $(pmset -g batt 2>/dev/null | head -1 || echo unknown)"
  echo "swap: $(sysctl -n vm.swapusage 2>/dev/null || echo unknown)"
} > "$out/environment.txt"

cmake -S "$root" -B "$out/build" -DCMAKE_BUILD_TYPE=Release > "$out/cmake.log"
cmake --build "$out/build" >> "$out/cmake.log"
ctest --test-dir "$out/build" --output-on-failure | tee "$out/ctest.log"
"$out/build/cachefit_error_report" > "$out/error-report.csv"
if [[ -x $out/build/cachefit_bench ]]; then
  for n in 4096 262144 1048576; do "$out/build/cachefit_bench" 128 "$n" 15; done \
    | awk 'NR == 1 || !/^kernel,/' > "$out/kernel-bench.csv"
fi
echo "standalone results written to $out"

if [[ -n $model ]]; then
  [[ -n $cli ]] || { echo "error: llama-cli not found; pass --cli" >&2; exit 2; }
  for set in heldout-linked balanced-linked; do
    python3 "$root/experiments/stock/run.py" --model "$model" --cli "$cli" \
      --cases "$root/experiments/stock/$set-cases.json" --output "$out/stock-$set"
  done
  echo "stock results written to $out/stock-*"
fi
