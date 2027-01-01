# iLLM v1.1.0 Teach-Back

1. **Evidence -> 0..1 Branch -> Implementation -> E2E Result -> No-go**: Profile Gate selected M7b (`compile_only`) from forward-step launch gap (`54.5%-91.7%`), while pure-Python `SamplingSpec v1` (`83.51%` E2E wall) bounds overall E2E speedup.
2. **Counterexample**: Accelerating microbenchmark forward steps alone does not guarantee `>= 10%` E2E `request_goodput` gain; when E2E gain is below threshold, `No-go` preserves `examples/v1.1/reference.yaml`.
3. **External Gap Accounting**: `illm.request.terminal.failure_rate.accepted_request_weighted.v1` includes `FAILED`, `DEADLINE_EXCEEDED`, and non-client cancellations in numerator and keeps all accepted requests in denominator.
