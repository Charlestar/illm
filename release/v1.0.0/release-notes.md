# iLLM v1.0.0 Release Notes (Core Single-GPU Release Candidate)

## Highlights
- **Config & Preflight (`EngineConfigV1`, `illm doctor`, `illm config migrate`)**: Versioned JSON-in-YAML config (`examples/v1.0/single-gpu.yaml`), fail-closed single-GPU/eager topology enforcement, v0.8 workload migration, and CUDA/weight/VRAM preflight checks.
- **HTTP + SSE API & Lifecycle (`illm serve`, `illm server wait-ready`, `illm server shutdown`, `illm completions`)**: Stdlib `ThreadingHTTPServer` implementing `/v1/completions` (non-streaming and SSE streaming), `/health/live`, `/health/ready`, exclusive control file with loopback capability token, client-disconnect cancellation, watermark `429` backpressure, `408` deadlines, `503` drain/unhealthy responses, and verified zero-leak shutdown.
- **R0/R1 Observability & Stability Contract**: Frozen `public-stability-manifest.yaml` (explicitly excluding provisional v0.x/deferred objects), frozen finite `qualification-matrix.yaml`, and schema v3 `illm release verify` enforcing honest 6-axis qualification.

## Qualification Status
- `spec_status`: `implemented`
- `release_stage`: `release_candidate`
- `qualification_tier`: `learning_complete`
- `cpu-regression-v1`: `pass`
- `single-nvidia-gpu-v1`: `pass`
- `clean-room-release-v1`: `not_run` (`deferred_per_r3_core_single_gpu_scope`)
