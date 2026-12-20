# Exploratory stock cache evaluation

This compares stock llama.cpp with FP16 keys/FP16 values and Q8_0 keys/FP16 values. It is not a CacheFit kernel and does not establish statistical equivalence or a speed advantage. Cases use synthetic, repetitive filler; their purpose is to exercise the paired workflow and expose obvious regressions, not to serve as a final held-out evaluation.

Prerequisites: macOS on Apple Silicon, Python 3, an installed `llama-cli`, sufficient free memory and disk, and the official [Qwen2.5-1.5B-Instruct GGUF](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) Q4_K_M file at revision `91cad51170dc346986eccefdc2dd33a9da36ead9`. Its expected SHA-256 is checked by the runner. Do not commit the model. The initial run used llama.cpp build 12977, commit `1579b0254`; other builds can have different CLI behavior and require separate validation.

```sh
python3 -m unittest discover -s experiments/stock -p 'test_*.py' -v
python3 experiments/stock/run.py --model /path/to/qwen.gguf --output /path/to/new-results-directory
```

The output directory must not already exist. The runner saves generated prompts, full CLI stdout and stderr, commands, system metadata, exact answers, strict normalized exact-match scores, reported prompt and decode throughput, and peak process RSS. It alternates cache order across cases. It stops if swap is in use, sustained memory pressure is detected, or an individual run exceeds ten minutes. Do not publish local paths, private prompts, or other sensitive data without reviewing the artifacts.

The cases contain a short and longer document with facts at three positions and one longer multi-fact question. They are development cases: no final guardrails or held-out accuracy claims are established. Prompt throughput includes the runtime's reported prompt processing; generation throughput is based on very short answers and should not be treated as a robust decode benchmark. Full tokenized lengths, CPU kernel dispatch, repeated timing, realistic documents, positive controls and evaluation sensitivity require further work.
