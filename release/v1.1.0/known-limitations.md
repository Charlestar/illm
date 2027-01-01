# iLLM v1.1.0 Known Limitations

- **Performance Season Outcome**: `No-go` (immutable reference `examples/v1.1/reference.yaml` remains recommended on `No-go`/`NoCandidate`).
- **R2 External Baseline Containers**: vLLM (`v0.7.3`) and SGLang (`v0.4.3.post2`) container installation skipped per `skipped_per_r2_disk_policy_external_containers_excluded` (`status=skipped_disk_policy`).
- **Scope**: Single-process, single-worker, single-GPU only; multi-GPU, structured grammar, and speculative decoding fail closed.
