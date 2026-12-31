# iLLM V0.2 development release notes

> **Lightweight V0.2 closure (`learning_complete`):** these notes describe the
> `0.2.0.dev0` snapshot after WSL2 CUDA verification (`py312-linux-x86_64-cu126`),
> resetting the `3,600s` GPU wall-clock budget to `3600s available (baseline reset)`,
> freezing the V0.2 `Engine.stream()` / `cancel()` / `abandon()` contract, and
> stopping `PolicyDecoder` / `schema3` expansion. No `v0.2.0` Git tag or
> production tarball is emitted in this lightweight closure.

## What this version adds

- Added `configs/models/v0_2_fp32.yaml` (`Qwen/Qwen2.5-0.5B`, `runtime_dtype: "fp32"`,
  `max_context_tokens: 512`) and sequential VRAM-safe `validate_model()` on CUDA
  (~2.2 GiB peak VRAM on RTX 3070).
- Revised V0.2 numerical validation (`illm.numerical_contracts`,
  `scripts/validate_stateful.py`, `illm.stateful_validation`): strict
  elementwise tolerance (`atol=1e-4, rtol=1e-3`) preserved for `tiny-decoder` and
  `v0_2_fp32.yaml`; `distribution_and_greedy_v1` (KL divergence, cosine
  similarity, top-10 overlap, `top1_exact`, greedy match, plus `legacy_elementwise`
  diagnostics) introduced for real `bf16` and `fp16` validation.
- Stopped `PolicyDecoder` / `schema3` expansion (`codex/v02-release3-preflight`
  not merged); mainline V0.2 freezes `illm.engine.streaming.Engine` (`generate()`,
  `stream()`, `cancel()`, `abandon()`), `ContiguousKVStore`, and `IncrementalDecoder`.

- A separate stateful `illm.engine.streaming.Engine` facade with single-request
  `generate()` and ordered `stream()` entry points.
- Explicit metadata, token and terminal DTOs, including incremental text deltas,
  terminal `final_text_delta` and a complete schema2 result.
- Synchronous prefill/decode execution with a contiguous KV cache and a
  full-context control. Under an explicit candidate, `none=B` and
  `contiguous=C`; B is not an independent oracle. `legacy+none=A` preserves
  the old reference, while unrecorded C0 remains development diagnostics.
- Immutable single-request `MemoryPlan`, capacity checks, execution tickets,
  completion fences, resource leases and fail-stop quarantine.
- Idempotent cancellation, unique logical terminal arbitration and separation
  between terminal decision and terminal-ready cleanup.
- schema2 metadata-only capture, typed stateful events, R0 Request Story, derived
  Chrome trace, and fail-closed rejection of higher replay modes, for the retained
  unrecorded C0 path, plus a separate policy-aware schema3 family with exactly R0.
- Experimental `MetricRegistryV1` with five frozen, fully-qualified streaming
  metric definitions and deterministic report/conformance validation.
- Local CLI commands `run`, `verify --fixture tiny-decoder` and `inspect request`.

## Compatibility

V0.1 model math, strict loader, canonical `SamplingSpec`, model/tokenizer identity
and original facade/DTO imports remain unchanged. V0.2 lives at new import paths
and uses a new capture family rather than silently changing schema1 semantics.
Old readers may reject schema2; the V0.2 reader keeps schema0/schema1 behavior
and advertises only R0 for the new family.

The real-model V0.2 profiles increase the declared context capacity to 512 for
the predeclared 256-prompt/64-output workload. They do not mutate the old V0.1
capacity-256 profiles or the upstream model revision.

## User-visible behavior

- A normal stream emits one metadata chunk, committed token chunks with
  contiguous output indexes, and one terminal chunk after safe cleanup.
- `contiguous` mode performs one full prefill then one-token decode steps;
  `none` recomputes full context. B/C under the same explicit candidate must
  pass complete-sequence gates and independent checks; KV mode alone is not a
  numerical identity or proof that historical C0 GPU compatibility passed.
- `FINISHED`, `CANCELLED` and `FAILED` are implemented accepted outcomes.
  `DEADLINE_EXCEEDED` is reserved and must remain absent in V0.2 reports.
- The first CLI interrupt requests cancellation after acceptance and waits. A
  second interrupt uses emergency abandon and exits 130 without claiming safe
  release.
- Captures on the retained unrecorded C0 path default to metadata-only and R0.
  Explicit-policy schema3 capture is also metadata-only and R0. The live result may expose text and
  token IDs, but the capture does not retain them by implication.

## Evidence status

V0.2 reaches **`qualification_tier: learning_complete`** on WSL2 `Ubuntu-24.04`
CUDA (`py312-linux-x86_64-cu126`, RTX 3070, `allow_tf32=False`) with the `3,600s`
GPU budget reset to **`3600s available (baseline reset)`**:

- **FP32 (`configs/models/v0_2_fp32.yaml`, `cuda:0`)**: Sequential `validate_model()`
  against `TransformersOracle` passed (`20/20` ops & greedy tokens, `max_op_abs_err=3.66e-4`,
  `0` mismatches), and `validate_stateful.py --scope real-smoke` passed under
  strict elementwise tolerance (`20/20` prompts, `160/160` steps, `max_abs_err=9.44e-5`,
  `0` mismatches).
- **FP16 & BF16 (`distribution_and_greedy_v1`, `cuda:0`, `real-smoke`)**: FP16
  passed `19/20` prompts (`fixed-greedy-03` step 4 hit a 1-ULP top-1 tie at `17.2812`
  with `KL=4.09e-5` and `cosine=0.999997`); BF16 passed `16/20` prompts (`KL <= 8.09e-3`
  on `20/20`, `top_k_overlap >= 0.8` on `20/20`, `3` prompts with `cosine` in
  `[0.9958, 0.9982]`, and `fixed-greedy-08` step 3 hitting a 1-ULP top-1 tie at `16.875`).
- **256+64 Streaming Benchmark (`v0_2.yaml` BF16 `cuda:0`, `tuning`)**: Passed
  (`16/16` exact greedy parity across all four groups, `0` accepted failures,
  `contiguous-off` query tokens `319` vs `none-off` `18,400`, `-0.802s` median
  server E2E, zero leaked resources).
- **Cancel / Emergency Abandon (`Qwen/Qwen2.5-0.5B` `cuda:0`)**: `Engine.stream()`
  + `cancel()` (`CANCELLED`, zero resources) and `abandon()` (`quarantined_requests=1`,
  `ENGINE_UNHEALTHY`, `close() is False`) both verified on GPU.

See [implementation status](implementation/v0.2-status.md),
[known limitations](known-limitations-v0.2.md), and
[teach-back](teach-back-v0.2.md).

## Upgrade and rollback boundary

Create a fresh source-bound V0.2 environment; do not copy an environment or
manifest from another checkout. V0.1 and V0.2 capture/API families remain
separate, so callers should select explicit import paths and reject unknown
schema/capability combinations.

Until V0.2 is formally qualified, the release fallback remains the independently
verified V0.1 artifact/tag in an isolated checkout and its own locked environment.
Rollback must not use `git reset --hard` on the active development tree, reuse a
V0.2 environment for V0.1, or reinterpret schema2 evidence as V0.1 evidence.

