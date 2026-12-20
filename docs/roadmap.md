# Roadmap and gates

**Status (2026-12-20):** steps 1 and 2 are complete, and the result is published in [the report](report.md). The maintainer decided not to start step 3 (integration), so step 4 applies only to the standalone results.

The maintainer has authorized a short stock feasibility pass, not a commitment to a full llama.cpp fork. Decisions to expand scope follow measured evidence.

1. **Stock feasibility:** expand the initial screen to distinct development and held-out documents, multiple lengths and positions, and multi-fact questions. Verify CPU execution, cache types, actual allocation, model hash, supported context and reproducibility. Compare FP16 K/V against Q8 keys and FP16 values. Select and freeze quality and latency guardrails before final evaluation.
2. **Standalone milestone:** define the packed format and memory accounting, implement a portable reference, then NEON and handwritten ARM64 scoring. Test boundary conditions and numerical correctness against the same packed data. Report actual allocations and timings. A correct standalone result is an acceptable fallback.
3. **Integration decision:** only if justified, instrument one pinned CPU attention path and obtain approval for the major architecture change. Prove live assembly dispatch, correct outputs, and lower allocated cache memory without a second full key copy. If this fails, publish the standalone result honestly.
4. **Evaluation and replay:** compare stock and CacheFit paths at fixed lengths and cache budgets with held-out tasks. Publish raw measured results, limitations and a static recorded replay. If stock wins, say so.

Do not infer model recall, a speedup, or longer usable context from a standalone kernel benchmark. Avoid broad model support, layer-wise tuning, GPU execution and training in the initial scope.
