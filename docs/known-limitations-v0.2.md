# V0.2 known limitations

> This list describes the `0.2.0.dev0` implementation at lightweight V0.2
> closure (`qualification_tier: learning_complete`, WSL2 CUDA verified).
> See [development status](implementation/v0.2-status.md) for the exact
> evidence boundary and the `3,600s` GPU wall-clock budget baseline reset.

## Execution and scale

- `PolicyDecoder` / `schema3` expansion (`codex/v02-release3-preflight`) has been
  stopped and superseded. Mainline V0.2 freezes `illm.engine.streaming.Engine`
  (`generate()` / `stream()` + `cancel()` / `abandon()`), `ContiguousKVStore`,
  and `IncrementalDecoder`. The historical explicit numerical-policy CPU slice
  is retained only as unpromoted pre-closure code.
- Tiny context capacity remains 256. The V0.2 real-model profiles (`v0_2_fp32.yaml`,
  `v0_2.yaml`, `v0_2_fp16.yaml`) declare 512.
- On WSL2 CUDA (`py312-linux-x86_64-cu126`, RTX 3070, `allow_tf32=False`):
  - `v0_2_fp32.yaml` (`FP32`) passes sequential `validate_model()` against
    `TransformersOracle` (`20/20`, `0` mismatches) and `validate_stateful.py
    --scope real-smoke` under strict elementwise tolerance (`atol=1e-4, rtol=1e-3`,
    `20/20` prompts, `max_abs_err=9.44e-5`).
  - Under `distribution_and_greedy_v1` (replaces frozen elementwise checks for
    real `bf16`/`fp16` without weakening thresholds), `v0_2_fp16.yaml` (`FP16`)
    passes `19/20` prompts (`fixed-greedy-03` step 4 hits a 1-ULP top-1 tie at
    `17.2812`), and `v0_2.yaml` (`BF16`) passes `16/20` prompts (`KL <= 8.09e-3`
    on `20/20`, `top_k_overlap >= 0.8` on `20/20`, `3` prompts with `cosine` in
    `[0.9958, 0.9982] < 0.999` due to 7-bit BF16 mantissa GEMM-vs-GEMV rounding,
    and `fixed-greedy-08` step 3 hitting a 1-ULP top-1 tie at `16.875`).
    Historical elementwise counts are preserved under `legacy_elementwise`.
  - See [preserved numerical investigation](implementation/v0.2-numerical-investigation.md).
- The built-in tiny decoder is deterministic synthetic test data. It is not a
  chat model and its text is not an indication of language quality.

## Lifecycle and failure handling

- Accepted terminal outcomes reserve `DEADLINE_EXCEEDED`, but V0.2 exposes no
  deadline API and valid reports require its count to remain zero.
- Cancellation becomes logically final before it can become terminal-ready.
  Resource reuse still waits for a known-complete fence and successful cleanup.
- A permanently unknown fence or forced second CLI interrupt quarantines retained
  references and fail-stops the engine. The process may exit 130 with an
  incomplete capture; it cannot promise that resources were released.
- The CLI's first interrupt waits for cancellation cleanup. A warning after 30
  seconds is only a warning and never a release-success signal.
- Client interruption after proved server completion still exits130, but does
  not invalidate an already completed immutable server capture or fabricate
  quarantined GPU leases. Server completion and client delivery are distinct.

## Observability and replay

- The new JSON Schemas document development envelopes, not a complete independent
  validator. Nested fields and kind/code relationships remain underconstrained
  there. Always use the policy capture reader for closed payloads, canonical
  digests, plan/event cross-bindings and lifecycle verification; schema-only
  validation cannot establish capture validity.

- Policy-aware fault learning views are derived host-event chronology, not a
  profiler or benchmark. An interrupted forward has no measured completion or
  duration; the view must not substitute terminal-ready time for either.
- Standalone `inspect --chrome-trace` uses non-overwriting hard-link publication.
  A filesystem without hard-link support fails closed; it does not fall back to
  replacing an existing destination. Capture/learning roots may be new or empty;
  example roots must not already exist.

- schema2 capture on the retained unrecorded C0 path and explicit-policy schema3
  capture are metadata-only and have capability exactly `[R0]`. Both omit
  raw prompt/text, token IDs, logits and activation values. Live CLI results may
  contain token IDs and text, but those values are not silently copied into the
  capture.
- Request Story and Chrome trace are derived timelines. There is no V0.2 R1
  control-state reconstruction, R2 numerical re-execution or R3 what-if policy
  simulation. Unsupported replay modes fail closed.
- Timings are host monotonic wall-time boundaries. They are not per-kernel GPU
  timings and do not allocate all overhead to model execution.
- A bounded optional exporter may drop diagnostic copies and increment a counter.
  It is intentionally not a lossless required capture channel.

## Metrics

- `MetricRegistryV1` is experimental. Only its five fully-qualified streaming
  IDs are defined; changing a boundary, denominator, weighting, unit or censor
  rule requires a new metric ID.
- Engine observations currently contain server `perf_counter_ns` timestamps.
  CLI execution does not fabricate client E2E from server timestamps, so missing
  client pairs increment `client_e2e_missing`. The separate benchmark driver
  records an independently paired client clock domain; those observations are
  not invented by the engine or ordinary CLI.
- The registry uses nearest-rank p99. With small sample counts, p99 is often the
  maximum; it should not be interpreted as a production SLO distribution.
- V0.2 has no open-loop workload generator and no multi-request throughput or
  scheduling fairness metric.

## Interfaces and configuration

- `illm.engine.streaming` and `streaming_contracts` are V0.2 versioned surfaces;
  the V0.1 facade remains separate. The new APIs are not yet declared stable.
- `--model-config` accepts an exact model profile document. There is no general
  engine/session JSON configuration consumer, so this repository does not ship a
  misleading `configs/examples/v0_2_streaming.json`. Use the
  [Python API example](examples/v0_2_streaming.py) or explicit CLI flags.
- The CLI is local process I/O only. There is no HTTP/OpenAI-compatible endpoint,
  WebSocket, daemon, authentication, tenant isolation or interactive Web UI.
- Only the fixed model/spec/tokenizer and canonical sampling contracts are
  accepted. Unsupported model fields, dtype, processor or context values fail
  closed rather than being approximated.

## Qualification and portability

- The final-source V0.2 CPU/GPU/clean-room set is not complete. An earlier
  `44e7ddc` clean-room profile, `7d17bcd` isolated rollback rehearsal and
  `9ca0507` Windows CPU preflight passed, but their different source identities
  cannot be combined into a final release. The public-example changes are later
  source again. Development tests and tiny-model runs do not replace the GPU gate.
- Source-bound toolchain manifests cannot be moved between checkouts or retained
  after source changes. Re-bootstrap the current source; do not copy an old
  environment.
- Windows and Linux locked profiles use different Python patch releases
  (3.12.14 and 3.12.3 respectively). A pass in one environment does not imply a
  pass in the other.
- Promotion uses an exclusive lock outside the release bundle. A concurrent or
  crash-left lock blocks promotion; the tool does not reclaim it automatically.
  Inspect the interrupted transaction and verify its metadata before manually
  resolving a stale lock. Unconfirmed metadata restoration or lock ownership is
  a no-publish condition, not evidence of a completed release.

