# External Gap Study Report (v1.1-external-gap-r2-skip)

## 1. Execution Policy & Fairness Audit
- **Execution Policy**: `r2_skip_external_containers`
- **Study Digest**: `b7a3b672a8e64a7688cfe7f15914497ffa64eb48a3005a9023779e95bc4ff209`
- **External Baseline Manifest Digest**: `17ffbe5380fd865e394392d0b98031ce8a9e4b6f63e112c270996d9893718fd9`
- **Metric Registry Schema Digest**: `46fc739c8ea5e9f56bdbf26b778ddf224f6e16ca35bbedc846c9f88352529533` (`illm.study-metric-registry.v1`)
- **Workload Suite Digest**: `52cb6af1db79d2f529530bcbf05d2b489801bb83a76c2b81a9241a7581a52217`
- **Equal Budget Per Engine**: `8.0 GPU-hours`, `12 configs`, `3 pilots`, `5 confirmations`
- **Compatibility Boundary**: CUDA `12.6`, PyTorch `2.6`, `single-gpu-nvidia-rtx-3070-sm86`

## 2. Measured vs Skipped / Unknown Boundary

| Engine | Pinned Release | Status | `illm.benchmark.request_goodput.slo.v1` | `illm.server.ttft.request_weighted.p99.v1` | `illm.server.itl.token_weighted.p99.v1` | `illm.client.e2e.request_weighted.p99.v1` | `illm.request.terminal.failure_rate.accepted_request_weighted.v1` |
|---|---|---|---:|---:|---:|---:|---:|
| iLLM | `v1.1.0` | `measured` | `0.0000` | `4.165926354` | `4.262791078` | `133.150671699` | `0.0000` (`0/6`) |
| vLLM | `v0.7.3` | `skipped_disk_policy` | `unknown (skipped_per_r2_disk_policy)` | `unknown` | `unknown` | `unknown` | `unknown` |
| SGLang | `v0.4.3.post2` | `skipped_disk_policy` | `unknown (skipped_per_r2_disk_policy)` | `unknown` | `unknown` | `unknown` | `unknown` |

## 3. Accepted-Request Failure Denominator & R2 Boundary Notes
- **iLLM Failure Accounting**: `accepted_requests=6`, `failed_count=0`, `deadline_exceeded_count=0`, `non_client_cancelled_count=0`, `failure_numerator=0`.
- **External Containers**: Excluded per `skipped_per_r2_disk_policy_external_containers_excluded` (`installed=false`, `container_pulled=false`, `equal_budget_ledger_reserved=true`).
- **Relative Gap**: `unknown` (no fabricated external benchmark numbers; ledger digest `85b3e18059fd05de8f2c6706eaf703d37f72d159aff9da2d72a63ad2c29f5e19`).
