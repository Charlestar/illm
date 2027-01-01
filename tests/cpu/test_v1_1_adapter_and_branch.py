"""CPU unit and integration tests for M7b GraphExecutor, Engine integration, and HTTP metadata."""

from __future__ import annotations

import http.client
import json
import os
import threading
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import pytest
import torch

from illm.api.http_server import create_http_server
from illm.api.service_lifecycle import ServiceLifecycle, compute_env_digest
from illm.capture.engine_r1 import EngineR1CaptureBundle
from illm.config import OptimizationConfigV1, load_engine_config, validate_engine_config
from illm.domain.batched_events import BatchedEventKind
from illm.domain.errors import ErrorCode, IllmError
from illm.domain.events import DomainEvent
from illm.engine.streaming import Engine
from illm.engine.streaming_contracts import GenerationRequest, MetadataChunk, TerminalChunk
from illm.executor.batch import BatchedEagerExecutor
from illm.executor.fence import ImmediateFence
from illm.executor.graph import (
    DEFAULT_M7B_TOKEN_BUCKETS,
    GraphExecutor,
    GraphInstance,
    GraphKey,
    GraphState,
    M7B_CANDIDATE_MODES,
    check_compile_backend_availability,
    resolve_token_bucket,
)
from illm.kv_cache import PagedKVLayoutSpec
from illm.kv_cache.paged import PagedKVStore
from illm.model.incremental import IncrementalDecoder
from illm.model.loader import load_model
from illm.model.spec import ModelError
from illm.observability.bus import EventSink
from illm.optimization.adapter import CircuitBreakerConfig
from illm.replay.engine_r1 import replay_engine_r1
from illm.sampling import SamplingSpec
from illm.scheduler.continuous import ChunkRangeSpec

ROOT = Path(__file__).resolve().parents[2]


class _CollectingSink(EventSink):
    def __init__(self) -> None:
        self.events: list[DomainEvent] = []

    def emit(self, event: DomainEvent) -> None:
        self.events.append(event)

    def close(self, timeout: float = 1.0) -> bool:
        del timeout
        return True


def _make_graph_key(**overrides: Any) -> GraphKey:
    base: dict[str, Any] = {
        "candidate_mode": "compile_only",
        "model_spec_id": "a" * 64,
        "weights_digest": "b" * 64,
        "runtime_dtype": "fp32",
        "device": "cpu",
        "kv_mode": "paged",
        "kv_layout_id": "paged-v1",
        "page_size_tokens": 8,
        "group_kind": "mixed",
        "token_bucket": 16,
        "compile_backend": "aot_eager",
        "torch_version": str(torch.__version__),
        "triton_version": "none",
        "compile_options_digest": "c" * 64,
    }
    base.update(overrides)
    return GraphKey(**base)


def _tiny_v11_config(**overrides: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "schema_version": 1,
        "model": "fixture:tiny-decoder",
        "model_alias": "illm-v1",
        "device": "cpu",
        "executor_mode": "compile_only",
        "kv_mode": "paged",
        "batching_mode": "continuous_sync",
        "page_size_tokens": 8,
        "max_kv_pages": 16,
        "max_context_tokens": 64,
        "memory_budget_bytes": 128 * 1024 * 1024,
        "max_active_sequences": 2,
        "max_queued_requests": 4,
        "max_queued_tokens": 256,
        "high_watermark_requests": 3,
        "low_watermark_requests": 1,
        "high_watermark_tokens": 192,
        "low_watermark_tokens": 64,
        "prefill_mode": "chunked",
        "chunk_size_tokens": 4,
        "preemption_mode": "recompute",
        "prefix_index_mode": "radix",
        "prefix_cache_eviction": "lru_leaf_v1",
        "prefix_cache_max_pages": 8,
        "prefix_tiebreak": "prefix_tiebreak_v1",
        "capture_profile": "off",
        "max_body_bytes": 4096,
        "max_prompt_tokens": 48,
        "max_output_tokens": 32,
        "max_connections": 16,
        "optimization": {
            "selected_branch": "m7b",
            "candidate_enabled": True,
            "candidate_id": "m7b-compile-only-v1",
            "candidate_mode": "compile_only",
            "branch_config": {
                "token_buckets": [4, 8, 16, 32],
                "compile_backend": "aot_eager",
                "candidate_workspace_bytes": 1024 * 1024,
            },
            "experimental_repro": True,
        },
    }
    cfg.update(overrides)
    return cfg


def test_candidate_yaml_loads_and_validates_with_no_go_experimental_repro() -> None:
    cand_path = ROOT / "examples" / "v1.1" / "candidate.yaml"
    cfg = load_engine_config(cand_path)
    assert cfg.executor_mode == "compile_only"
    assert cfg.optimization is not None
    assert cfg.optimization.selected_branch == "m7b"
    assert cfg.optimization.candidate_enabled is True
    assert cfg.optimization.candidate_mode == "compile_only"
    assert cfg.optimization.experimental_repro is True

    # Also accepted when release_outcome="No-go" because experimental_repro=True
    validated = validate_engine_config(cfg.to_dict(), release_outcome="No-go")
    assert validated.digest == cfg.digest


def test_graph_key_enum_buckets_and_invalidation() -> None:
    assert M7B_CANDIDATE_MODES == ("compile_only", "compiler_cudagraph", "manual_cudagraph")
    assert "eager" not in M7B_CANDIDATE_MODES
    assert len(DEFAULT_M7B_TOKEN_BUCKETS) <= 8

    assert resolve_token_bucket(1) == 4
    assert resolve_token_bucket(4) == 4
    assert resolve_token_bucket(5) == 8
    assert resolve_token_bucket(256) == 256
    assert resolve_token_bucket(257) is None

    k1 = _make_graph_key(token_bucket=8)
    k2 = _make_graph_key(token_bucket=8)
    k3 = _make_graph_key(token_bucket=16)
    k4 = _make_graph_key(token_bucket=8, compile_options_digest="d" * 64)
    assert k1.digest == k2.digest
    assert k1.digest != k3.digest
    assert k1.digest != k4.digest
    assert "max_kv_bucket" not in k1.to_dict()


def test_graph_instance_lifecycle_and_fence_guarded_destruction() -> None:
    class _ManualFence:
        def __init__(self) -> None:
            self._done = False

        def wait(self) -> None:
            self._done = True

        def is_complete(self) -> bool | None:
            return self._done

        @property
        def succeeded(self) -> bool | None:
            return True if self._done else None

    def _state(g: GraphInstance) -> GraphState:
        return g.state

    key = _make_graph_key(token_bucket=4)
    inst = GraphInstance(graph_key=key)
    assert _state(inst) == "WARMING"

    with pytest.raises(ModelError):
        inst.begin_inflight()

    inst.mark_ready(cast(Any, None))
    assert _state(inst) == "READY"
    fence = _ManualFence()
    inst.begin_inflight(fence)
    assert _state(inst) == "IN_FLIGHT"

    # Cannot destroy while fence is incomplete and no fence attached / incomplete fence
    inst_incomplete = GraphInstance(graph_key=key, state="IN_FLIGHT")
    with pytest.raises(ModelError) as exc_info:
        inst_incomplete.destroy()
    assert exc_info.value.code == "EXECUTION_STATE_UNKNOWN"

    # Invalidation while IN_FLIGHT defers until end_inflight
    inst.invalidate("KEY_DRIFT")
    assert _state(inst) == "IN_FLIGHT"
    fence.wait()
    inst.end_inflight(fence)
    assert _state(inst) == "INVALID"
    inst.destroy()
    assert _state(inst) == "DESTROYED"


def test_compiler_availability_cpu_fallback_and_aot_eager_override() -> None:
    with patch("illm.executor.graph.shutil.which", return_value=None):
        with patch("illm.executor.graph.importlib.util.find_spec", return_value=None):
            avail, backend, reason = check_compile_backend_availability("cpu", "inductor")
            assert avail is False
            assert backend == "inductor"
            assert reason is not None and "COMPILE_BACKEND_UNAVAILABLE" in reason

    avail_aot, backend_aot, reason_aot = check_compile_backend_availability("cpu", "aot_eager")
    assert avail_aot is True
    assert backend_aot == "aot_eager"
    assert reason_aot is None


def test_engine_init_fails_closed_on_unimplemented_branches_and_bad_modes() -> None:
    for branch in ("m7a", "m7c", "m7d"):
        with pytest.raises(IllmError) as exc_info:
            Engine(
                model="fixture:tiny-decoder",
                device="cpu",
                executor_mode="eager",
                optimization=OptimizationConfigV1(
                    selected_branch=branch,
                    candidate_enabled=True,
                    candidate_id=f"{branch}-test",
                ),
            )
        assert exc_info.value.code is ErrorCode.UNSUPPORTED

    with pytest.raises(IllmError) as mode_exc:
        Engine(
            model="fixture:tiny-decoder",
            device="cpu",
            executor_mode="compile_only",
            optimization=None,
        )
    assert mode_exc.value.code is ErrorCode.UNSUPPORTED


def test_pre_side_effect_fallbacks_bucket_miss_compiler_unavailable_and_group_kind() -> None:
    loaded = load_model("fixture:tiny-decoder", device="cpu", project_root=ROOT)
    layout = PagedKVLayoutSpec.for_model(loaded.spec, device="cpu", page_size_tokens=8, num_pages=16)
    store = PagedKVStore(layout)
    inc = IncrementalDecoder(loaded.reference, layout)

    # 1) CPU inductor unavailable -> clean pre-side-effect fallback
    with patch("illm.executor.graph.shutil.which", return_value=None):
        with patch("illm.executor.graph.importlib.util.find_spec", return_value=None):
            gexec_unavail = GraphExecutor(
                loaded,
                kv_mode="paged",
                kv_layout_id=layout.layout_id,
                page_size_tokens=8,
                batching_mode="continuous_sync",
                max_active_sequences=2,
                uses_prefix_cache=False,
                candidate_id="m7b-unavail",
                branch_config={"token_buckets": [4, 8], "compile_backend": "inductor"},
            )
    dec_unavail, bucket, pad = gexec_unavail.evaluate_step(group_kind="mixed", batch_size=1, token_count=4)
    assert dec_unavail.execution_path == "fallback"
    assert dec_unavail.fallback_reason is not None
    assert "COMPILE_BACKEND_UNAVAILABLE" in dec_unavail.fallback_reason
    assert bucket is None and pad == 0
    assert store.in_use_bytes == 0
    gexec_unavail.close()

    # 2) Bucket miss & unsupported group_kind -> clean pre-side-effect fallback
    gexec = GraphExecutor(
        loaded,
        kv_mode="paged",
        kv_layout_id=layout.layout_id,
        page_size_tokens=8,
        batching_mode="continuous_sync",
        max_active_sequences=2,
        uses_prefix_cache=False,
        candidate_id="m7b-aot",
        branch_config={"token_buckets": [4, 8], "compile_backend": "aot_eager"},
    )
    dec_miss, bucket_miss, pad_miss = gexec.evaluate_step(group_kind="mixed", batch_size=1, token_count=9)
    assert dec_miss.execution_path == "fallback"
    assert dec_miss.fallback_reason is not None and "bucket_miss" in dec_miss.fallback_reason
    assert bucket_miss is None and pad_miss == 0

    dec_decode, _, _ = gexec.evaluate_step(group_kind="decode", batch_size=1, token_count=1)
    assert dec_decode.execution_path == "fallback"
    assert dec_decode.fallback_reason == "UNSUPPORTED_CAPABILITY:group_kind:decode"

    dec_prefill, _, _ = gexec.evaluate_step(group_kind="full_prefill", batch_size=1, token_count=4)
    assert dec_prefill.execution_path == "fallback"
    assert dec_prefill.fallback_reason == "UNSUPPORTED_CAPABILITY:group_kind:full_prefill"

    # Zero KV pages allocated during fallback evaluations
    assert store.allocator.allocated_pages == 0
    assert inc is not None
    gexec.close()
    store.close()


def test_graph_executor_invalidation_and_compile_storm_circuit_breaker() -> None:
    loaded = load_model("fixture:tiny-decoder", device="cpu", project_root=ROOT)
    layout = PagedKVLayoutSpec.for_model(loaded.spec, device="cpu", page_size_tokens=8, num_pages=16)
    gexec = GraphExecutor(
        loaded,
        kv_mode="paged",
        kv_layout_id=layout.layout_id,
        page_size_tokens=8,
        batching_mode="continuous_sync",
        max_active_sequences=2,
        uses_prefix_cache=False,
        candidate_id="m7b-storm",
        branch_config={
            "token_buckets": [4, 8, 16, 32],
            "compile_backend": "aot_eager",
            "max_compile_events": 2,
            "max_fallback_events": 2,
        },
    )
    k4 = gexec.build_graph_key(4)
    k8 = gexec.build_graph_key(8)
    gexec._compile_subgraph(gexec.get_or_create_instance(k4))
    assert gexec.stats["cached_graphs"] == 1
    gexec._compile_subgraph(gexec.get_or_create_instance(k8))
    assert gexec.stats["cached_graphs"] == 2
    assert gexec.adapter.stats["circuit_open"] is False

    # 3rd compile event exceeds max_compile_events=2 -> trips COMPILE_STORM
    k16 = gexec.build_graph_key(16)
    gexec._compile_subgraph(gexec.get_or_create_instance(k16))
    assert gexec.adapter.stats["circuit_open"] is True
    assert gexec.adapter.stats["circuit_open_reason"] == "COMPILE_STORM"

    dec_after, bucket_after, _ = gexec.evaluate_step(group_kind="mixed", batch_size=1, token_count=4)
    assert dec_after.execution_path == "reference"
    assert dec_after.fallback_reason == "CIRCUIT_OPEN:COMPILE_STORM"
    assert bucket_after is None

    # Invalidate on GraphKey change
    inv_count = gexec.invalidate_mismatched(compile_options={"mode": "reduce-overhead"})
    assert inv_count == 3
    assert gexec.stats["cached_graphs"] == 0
    assert gexec.stats["destroyed_graphs"] == 3
    gexec.close()


def test_numerical_error_pre_commit_abort_before_any_kv_commit() -> None:
    loaded = load_model("fixture:tiny-decoder", device="cpu", project_root=ROOT)
    layout = PagedKVLayoutSpec.for_model(loaded.spec, device="cpu", page_size_tokens=8, num_pages=16)
    store = PagedKVStore(layout)
    inc = IncrementalDecoder(loaded.reference, layout)
    gexec = GraphExecutor(
        loaded,
        kv_mode="paged",
        kv_layout_id=layout.layout_id,
        page_size_tokens=8,
        batching_mode="continuous_sync",
        max_active_sequences=2,
        uses_prefix_cache=False,
        candidate_id="m7b-nan-test",
        branch_config={"token_buckets": [4, 8], "compile_backend": "aot_eager"},
    )
    executor = BatchedEagerExecutor(loaded, store, inc, graph_executor=gexec)

    tbl = store.register_request("req-nan")
    spec = ChunkRangeSpec(
        request_id="req-nan",
        row_type="prefill",
        start_token=0,
        query_len=3,
        end_token=3,
        total_prefill_tokens=3,
        is_final_chunk=True,
        is_recompute=False,
        expected_request_generation=0,
        expected_table_version=tbl.table_version,
    )
    dec, pad = executor.plan_mixed_dispatch(batch_size=1, total_valid_tokens=3)
    assert dec is not None and dec.execution_path == "candidate" and pad == 1
    group = executor.prepare_mixed_group(
        group_id="grp-nan",
        chunk_specs=(spec,),
        token_slices=((1, 2, 3),),
        snapshot_version=0,
        padding_tokens=pad,
        execution_decision=dec,
    )
    executor.launch_group(group)
    assert group.logits is not None
    # Inject NaN into valid logit position before resolve_group
    bad_logits = group.logits.clone()
    bad_logits[0, 2, 0] = float("nan")
    group.logits = bad_logits

    with pytest.raises(ModelError) as exc_info:
        executor.resolve_group(group)
    assert exc_info.value.code == "NUMERICAL_ERROR"
    # Leases aborted BEFORE any KV commit
    assert tbl.valid_tokens == 0
    assert tbl.active_lease is None
    assert group.leases[0].state == "aborted"
    assert gexec.adapter.stats["error_count"] == 1

    executor.finish_group(group)
    store.release_request("req-nan", ImmediateFence())
    store.allocator.reclaim_completed()
    assert store.allocator.free_pages == 16
    assert store.allocator.conservation_ok()
    executor.close()


def test_engine_single_request_fallback_and_r1_events_and_http_sse(tmp_path: Path) -> None:
    # 1) Single-request mode with m7b enabled falls back cleanly to eager and records metadata
    sink_sr = _CollectingSink()
    engine_sr = Engine(
        model="fixture:tiny-decoder",
        device="cpu",
        kv_mode="paged",
        batching_mode="single_request",
        executor_mode="compile_only",
        optimization=OptimizationConfigV1(
            selected_branch="m7b",
            candidate_enabled=True,
            candidate_id="m7b-sr",
            candidate_mode="compile_only",
            branch_config={"token_buckets": [4, 8], "compile_backend": "aot_eager"},
            experimental_repro=True,
        ),
        exporters=(sink_sr,),
    )
    try:
        req = GenerationRequest(
            model_spec_id=engine_sr.model_spec_id,
            max_new_tokens=3,
            sampling=SamplingSpec(mode="greedy"),
            prompt="hello",
            telemetry="request",
        )
        chunks = list(engine_sr.stream(req))
        assert isinstance(chunks[0], MetadataChunk)
        assert chunks[-1] is not None and isinstance(chunks[-1], TerminalChunk)
        res = chunks[-1].result
        assert res.execution_path == "fallback"
        assert res.fallback_reason is not None and "single_request" in res.fallback_reason
        assert res.to_dict()["execution_path"] == "fallback"
    finally:
        assert engine_sr.close() is True

    batched_codes = [ev.payload["batched_event"]["kind_code"] for ev in sink_sr.events if "batched_event" in ev.payload]
    assert int(BatchedEventKind.OPTIMIZATION_SELECTED) in batched_codes
    assert int(BatchedEventKind.CANDIDATE_DISPATCHED) in batched_codes
    assert int(BatchedEventKind.CANDIDATE_FALLBACK) in batched_codes

    # 2) Continuous batching + R1 capture + HTTP/SSE diagnostic metadata parity
    capture_dir = tmp_path / "cand-r1"
    cfg = validate_engine_config(_tiny_v11_config(capture_profile="engine-r1", capture_path=str(capture_dir)))
    sink_b = _CollectingSink()
    engine = Engine(**cfg.engine_kwargs(), exporters=(sink_b,))
    lifecycle = ServiceLifecycle(config_digest=cfg.digest, env_digest=compute_env_digest())
    server = create_http_server(engine, cfg, lifecycle, host="127.0.0.1", port=0)
    lifecycle.mark_ready()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = str(server.server_address[0]), int(server.server_address[1])
    try:
        # Non-streaming HTTP completion
        body_bytes = json.dumps({
            "model": "illm-v1",
            "prompt": "hello",
            "max_tokens": 4,
            "temperature": 0.0,
            "stream": False,
        }).encode("utf-8")
        conn = http.client.HTTPConnection(host, port, timeout=15.0)
        conn.request(
            "POST",
            "/v1/completions",
            body=body_bytes,
            headers={"Content-Type": "application/json", "Content-Length": str(len(body_bytes))},
        )
        resp = conn.getresponse()
        assert resp.status == 200
        non_stream = json.loads(resp.read().decode("utf-8"))
        conn.close()
        assert non_stream["illm"]["execution_path"] == "candidate"
        assert "fallback_reason" not in non_stream["illm"]

        # Streaming SSE completion
        sse_bytes = json.dumps({
            "model": "illm-v1",
            "prompt": "hello",
            "max_tokens": 4,
            "temperature": 0.0,
            "stream": True,
        }).encode("utf-8")
        conn = http.client.HTTPConnection(host, port, timeout=15.0)
        conn.request(
            "POST",
            "/v1/completions",
            body=sse_bytes,
            headers={"Content-Type": "application/json", "Content-Length": str(len(sse_bytes))},
        )
        sse_resp = conn.getresponse()
        assert sse_resp.status == 200
        sse_objs: list[dict[str, Any]] = []
        while True:
            line = sse_resp.readline().decode("utf-8").rstrip("\r\n")
            if not line:
                if sse_resp.closed:
                    break
                continue
            if line.startswith("data: "):
                data = line[6:]
                if data == "[DONE]":
                    break
                sse_objs.append(json.loads(data))
        conn.close()
        assert sse_objs[-1]["choices"][0]["text"] == ""
        assert sse_objs[-1]["illm"]["execution_path"] == "candidate"
        assert "".join(c["choices"][0]["text"] for c in sse_objs[:-1]) == non_stream["choices"][0]["text"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)
        audit = lifecycle.shutdown_and_verify(engine, deadline_s=10.0)
        assert audit.clean is True

    # R1 replay must succeed with assert_digests=True even with 3500..3503 events in capture!
    bundle = EngineR1CaptureBundle.open(capture_dir)
    replay_res = replay_engine_r1(bundle, assert_digests=True)
    assert replay_res.deltas_applied > 0
    ev_codes = {int(ev["kind_code"]) for ev in bundle.events}
    assert int(BatchedEventKind.OPTIMIZATION_SELECTED) in ev_codes
    assert int(BatchedEventKind.CANDIDATE_DISPATCHED) in ev_codes


def test_no_go_experimental_repro_enforced_in_doctor_serve_and_engine(tmp_path: Path) -> None:
    from illm.api.http_server import serve_http
    from illm.doctor import run_doctor

    fake_root = tmp_path / "repo"
    rel_dir = fake_root / "release" / "v1.1.0"
    rel_dir.mkdir(parents=True)
    (rel_dir / "optimization-outcome.json").write_text(
        json.dumps({"outcome": "No-go"}),
        encoding="utf-8",
    )

    non_repro_cfg = _tiny_v11_config()
    non_repro_cfg["optimization"] = {**non_repro_cfg["optimization"], "experimental_repro": False}
    cfg_path = tmp_path / "non_repro.yaml"
    cfg_path.write_text(json.dumps(non_repro_cfg), encoding="utf-8")

    # 1. run_doctor rejects candidate_enabled=True, experimental_repro=False under No-go
    with pytest.raises(IllmError) as doc_exc:
        run_doctor(config_path=cfg_path, project_root=fake_root)
    assert doc_exc.value.code is ErrorCode.UNSUPPORTED

    # 2. serve_http rejects candidate_enabled=True, experimental_repro=False under No-go
    with pytest.raises(IllmError) as srv_exc:
        serve_http(
            config_path=cfg_path,
            control_file=tmp_path / "srv.control.json",
            project_root=fake_root,
        )
    assert srv_exc.value.code is ErrorCode.UNSUPPORTED

    # 3. Engine rejects candidate_enabled=True, experimental_repro=False under No-go
    with pytest.raises(IllmError) as eng_exc:
        Engine(
            model="fixture:tiny-decoder",
            device="cpu",
            kv_mode="paged",
            batching_mode="continuous_sync",
            executor_mode="compile_only",
            project_root=fake_root,
            optimization=OptimizationConfigV1(
                selected_branch="m7b",
                candidate_enabled=True,
                candidate_id="m7b-compile-only-v1",
                candidate_mode="compile_only",
                branch_config={"token_buckets": [4, 8], "compile_backend": "aot_eager"},
                experimental_repro=False,
            ),
        )
    assert eng_exc.value.code is ErrorCode.UNSUPPORTED

    # 4. Also reject candidate_enabled=True under NoCandidate even with experimental_repro=True
    with pytest.raises(IllmError) as nc_exc:
        Engine(
            model="fixture:tiny-decoder",
            device="cpu",
            kv_mode="paged",
            batching_mode="continuous_sync",
            executor_mode="compile_only",
            release_outcome="NoCandidate",
            optimization=OptimizationConfigV1(
                selected_branch="m7b",
                candidate_enabled=True,
                candidate_id="m7b-compile-only-v1",
                candidate_mode="compile_only",
                branch_config={"token_buckets": [4, 8], "compile_backend": "aot_eager"},
                experimental_repro=True,
            ),
        )
    assert nc_exc.value.code is ErrorCode.UNSUPPORTED


def test_resolve_group_fence_failure_transitions_graph_instance_to_invalid_and_recovers() -> None:
    class _FailedCompletedFence:
        def wait(self) -> None:
            return None

        def is_complete(self) -> bool | None:
            return True

        @property
        def succeeded(self) -> bool | None:
            return False

    class _FailOnceExecutor(BatchedEagerExecutor):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.fail_next = True

        def _wrap_fence(self, fence: Any) -> Any:
            if self.fail_next:
                self.fail_next = False
                return _FailedCompletedFence()
            return fence

    loaded = load_model("fixture:tiny-decoder", device="cpu", project_root=ROOT)
    layout = PagedKVLayoutSpec.for_model(loaded.spec, device="cpu", page_size_tokens=8, num_pages=16)
    store = PagedKVStore(layout)
    inc = IncrementalDecoder(loaded.reference, layout)
    gexec = GraphExecutor(
        loaded,
        kv_mode="paged",
        kv_layout_id=layout.layout_id,
        page_size_tokens=8,
        batching_mode="continuous_sync",
        max_active_sequences=2,
        uses_prefix_cache=False,
        candidate_id="m7b-fence-fail-recover",
        branch_config={"token_buckets": [4, 8], "compile_backend": "aot_eager"},
    )
    executor = _FailOnceExecutor(loaded, store, inc, graph_executor=gexec)

    try:
        # First dispatch fails on fence.succeeded == False -> GraphInstance must transition IN_FLIGHT -> INVALID
        tbl1 = store.register_request("req-f1")
        spec1 = ChunkRangeSpec("req-f1", "prefill", 0, 3, 3, 3, True, False, 0, tbl1.table_version)
        dec1, pad1 = executor.plan_mixed_dispatch(batch_size=1, total_valid_tokens=3)
        assert dec1 is not None and dec1.execution_path == "candidate" and pad1 == 1
        g1 = executor.prepare_mixed_group(
            group_id="grp-f1",
            chunk_specs=(spec1,),
            token_slices=((1, 2, 3),),
            snapshot_version=0,
            padding_tokens=pad1,
            execution_decision=dec1,
        )
        executor.launch_group(g1)
        def _graph_state(inst: GraphInstance) -> GraphState:
            return inst.state

        first_inst = g1.graph_instance
        assert first_inst is not None
        assert _graph_state(first_inst) == "IN_FLIGHT"

        with pytest.raises(ModelError) as exc_info:
            executor.resolve_group(g1)
        assert exc_info.value.code == "EXECUTION_FAILED"
        assert _graph_state(first_inst) == "INVALID"
        executor.finish_group(g1)
        store.release_request("req-f1", ImmediateFence())
        store.allocator.reclaim_completed()

        # Second dispatch with same GraphKey destroys the INVALID instance and builds a fresh READY one
        tbl2 = store.register_request("req-f2")
        spec2 = ChunkRangeSpec("req-f2", "prefill", 0, 3, 3, 3, True, False, 0, tbl2.table_version)
        dec2, pad2 = executor.plan_mixed_dispatch(batch_size=1, total_valid_tokens=3)
        assert dec2 is not None and dec2.execution_path == "candidate" and pad2 == 1
        g2 = executor.prepare_mixed_group(
            group_id="grp-f2",
            chunk_specs=(spec2,),
            token_slices=((1, 2, 3),),
            snapshot_version=1,
            padding_tokens=pad2,
            execution_decision=dec2,
        )
        executor.launch_group(g2)
        logits = executor.resolve_group(g2)
        assert len(logits) == 1
        second_inst = g2.graph_instance
        assert second_inst is not None and second_inst is not first_inst
        assert _graph_state(second_inst) == "READY"
        assert _graph_state(first_inst) == "DESTROYED"
        assert gexec.stats["destroyed_graphs"] >= 1
        executor.commit_row(g2, 0)
        executor.finish_group(g2)
        store.release_request("req-f2", ImmediateFence())
        store.allocator.reclaim_completed()
    finally:
        executor.close()
