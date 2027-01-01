# v1.1.0 Held-Out Study Report (v1.1-m7b-compile-only-rtx3070)

- **Selected Branch**: `m7b` (`m7b-compile-only-v1`)
- **Outcome**: `No-go`
- **Recommended Config**: `examples/v1.1/reference.yaml`
- **Primary Metric**: `illm.benchmark.request_goodput.slo.v1`
- **Reference Median**: `0.0000 req/s`
- **Candidate Median**: `0.0000 req/s`
- **Median Improvement**: `0.00%` (95% bootstrap CI: `[0.00%, 0.00%]`)
- **MemoryPlan KV Capacity Preserved**: `True` (`max_kv_pages_equal=True`)

## Reasons
- reference illm.benchmark.request_goodput.slo.v1 includes 0.0 req/s under frozen SLO (median=0.0000); relative improvement undefined
