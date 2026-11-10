"""Verify the complete V0.2 formal benchmark matrix from synthetic facts."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from itertools import product
import json
from pathlib import Path
from typing import Any

import pytest

from illm import stateful_policy_benchmark_archive as archive
from illm import stateful_policy_benchmark_formal as formal
from illm.canonical import canonical_json_bytes, sha256_bytes, sha256_json
from illm.domain.errors import IllmError
from illm.metrics import METRIC_IDS, RequestObservation
from illm.numerical_policy import candidate_policy
from illm.stateful_benchmark import RESOURCE_FIELDS
from illm.stateful_policy_benchmark_allocator import PolicyMemoryAuthority
from illm.stateful_policy_benchmark_plan import FORMAL_BENCHMARK, TUNING_COST_PROBE
from illm.stateful_policy_gate_contract import METRIC_REGISTRY_DIGEST, POLICY_BENCHMARK_REPORT_KIND, PROTOCOL_SHA256
from test_stateful_policy_benchmark_allocator import _allocator, authorities as authorities, projections as projections
from test_stateful_policy_benchmark_plan import _timing


_DTYPES = ("bf16", "fp16")
_SUITES = ("tuning", "heldout")
_GROUPS = ("none-request", "none-off", "contiguous-request", "contiguous-off")
_CELLS = {f"{dtype}-{suite}" for dtype in _DTYPES for suite in _SUITES}
_PROMPT_CYCLES = {
    "tuning": [72, 4086, 44, 647, 15, 13, 17, 584, 27268, 41338, 53596, 13, 3234, 1262, 47116, 323, 66503, 84648, 13, 220],
    "heldout": [72, 4086, 44, 647, 15, 13, 17, 584, 5644, 9794, 8500, 13, 34104, 13064, 11,
                21129, 39421, 11, 1281, 902, 4628, 3717, 13, 220],
}
_EOS_ID = 151643
_VOCAB_SIZE = 151936
_TOKENIZER_DIGEST = "e14f0b0445b5fa49758860c20a7ad12200f65a1f23d144b6ac0afbab16fc765b"
_CLIENT_DOMAIN = "benchmark-client.perf_counter_ns"
_SERVER_DOMAIN = "host.perf_counter_ns"


@dataclass
class _Evidence:
    captures: Path
    timing: dict[str, Any]
    allocator: dict[str, Any]
    requests: dict[str, Any]
    identity: dict[str, Any]
    authorities: dict[str, PolicyMemoryAuthority]

    def verify(self) -> dict[str, Any]:
        return formal.derive_formal_benchmark(
            self.captures, timing_input=self.timing, allocator_input=self.allocator,
            request_input=self.requests, memory_authorities=self.authorities, identity=self.identity,
        )

    def replace_cell_tokens(self, tokens: list[Any]) -> None:
        """Reseal the first cell's timing projection so bad facts cannot fail only on its pin."""
        digest = sha256_json({"token_ids": tokens})
        for timing_group, raw_group in zip(self.timing["groups"][:4], self.requests["groups"][:4], strict=True):
            for expected, observed in zip(timing_group["requests"], raw_group["requests"], strict=True):
                expected["output_tokens_sha256"] = digest
                observed["output_token_ids"] = list(tokens)
        self.allocator["timing_input_digest"] = sha256_json(self.timing)


def _identity() -> dict[str, Any]:
    driver = {"kind": "nvidia", "reported_versions": ["570.00"]}
    hardware = {
        "device": "cuda:0", "cpu_threads": 1, "torch_version": "2.8.0+cu126", "python_version": "3.12.3",
        "platform": "Linux-6.8.0-x86_64", "machine": "x86_64", "processor": None,
        "cuda_runtime": "12.6", "live_free_memory_queried": False, "driver": driver,
        "driver_digest": sha256_json(driver), "gpu_name": "Synthetic GPU archive", "total_device_memory_bytes": 8 * 1024**3,
        "compute_capability": [8, 0], "multiprocessor_count": 32,
    }
    hardware["hardware_digest"] = sha256_json(hardware)
    source = {"project_root_digest": "1" * 64, "bootstrap_digest": "2" * 64, "base_lock_digest": "3" * 64}
    environment = {
        "backend": "cuda", "python_version": hardware["python_version"], "platform": hardware["platform"],
        "machine": hardware["machine"], "torch_version": hardware["torch_version"],
        "cuda_arithmetic": candidate_policy("bf16").to_dict()["flags"],
        "cuda_execution_authorized": True,
    }
    return {
        "git_commit": "4" * 40, "engine_version": "0.2.0", "source_identity": source,
        "execution_binding": {
            "schema_version": 1, "implementation_source_scope": "project-root-v1",
            "implementation_source_digest": source["project_root_digest"], "environment": environment,
            "environment_digest": sha256_json(environment), "protocol_sha256": PROTOCOL_SHA256,
            "toolchain": {"binding": "source-bound-manifest", "manifest_digest": "5" * 64,
                          "environment_id": "synthetic-archive-environment", "lock_digest": "6" * 64},
        },
        "hardware": hardware,
    }


def _matrix(
    captures: Path, authorities: dict[str, PolicyMemoryAuthority], projections: dict[str, dict[str, Any]],
    *, stage: str = FORMAL_BENCHMARK,
) -> _Evidence:
    timing = _timing(stage)
    captures.mkdir()
    tokens_by_cell = {cell: list(range(128 + index * 64, 192 + index * 64))
                      for index, cell in enumerate(product(_DTYPES, _SUITES))}
    for group in timing["groups"]:
        tokens = tokens_by_cell[group["runtime_dtype"], group["suite"]]
        for request in group["requests"]:
            request["output_tokens_sha256"] = sha256_json({"token_ids": tokens})
    allocator = _allocator(timing, projections)

    raw_groups = []
    for group, window_group in zip(timing["groups"], allocator["groups"], strict=True):
        on = group["group_id"].endswith("-request")
        tokens = tokens_by_cell[group["runtime_dtype"], group["suite"]]
        raw_requests = []
        for request, window in zip(group["requests"], window_group["requests"], strict=True):
            start = window["started_ns"]
            end = window["terminal_and_capture_ready_ns"]
            accepted = start + 2
            # Warmups are deliberately much slower at first token. Their outliers must not enter p99.
            first = accepted + (20 if request["phase"] == "warmup" else 4 + request["iteration"])
            ready = list(range(first, first + 64))
            terminal = ready[-1] + 3
            client_start = 10_000_000 + start
            client_elapsed = 250 + request["iteration"]
            request_id = request["request_id"]
            if on:
                (captures / request_id).mkdir()
            raw_requests.append({
                "request_id": request_id, "output_token_ids": list(tokens),
                "resource_status": {key: 0 for key in RESOURCE_FIELDS},
                "server_timings": {"clock_domain": _SERVER_DOMAIN, "accepted_ns": accepted, "token_ready_ns": ready,
                                   "terminal_ready_ns": terminal, "tokenization_wall_time_ns": 1,
                                   "per_forward_wall_time_ns": [1] * 64, "server_e2e_wall_time_ns": terminal - accepted,
                                   "critical_capture_event_drop_count": 0, "telemetry": "request" if on else "off",
                                   "evidence_kind": "measured"},
                "client_timing": {"clock_domain": _CLIENT_DOMAIN, "send_ns": client_start,
                                  "terminal_observed_ns": client_start + client_elapsed, "elapsed_ns": client_elapsed},
                "capture_manifest_digest": sha256_json({"request_id": request_id}) if on else None,
                "intervals": {"cuda_event_elapsed_ns": 50, "transfer": [[start, start + 1]],
                              "cpu": [[start + 1, start + 2]], "export": [[terminal, end]] if on else []},
            })
        raw_groups.append({"initialization_id": group["initialization_id"], "requests": raw_requests})
    inputs = {suite: (cycle * (256 // len(cycle) + 1))[:256] for suite, cycle in _PROMPT_CYCLES.items()}
    return _Evidence(captures, timing, allocator,
                     {"schema_version": 1, "groups": raw_groups, "materialized_input_token_ids": inputs},
                     _identity(), authorities)


@pytest.fixture
def evidence(
    tmp_path: Path, authorities: dict[str, PolicyMemoryAuthority], projections: dict[str, dict[str, Any]],
) -> _Evidence:
    return _matrix(tmp_path / "captures", authorities, projections)


@pytest.fixture
def replayed(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Path, dict[str, Any]]]:
    observed: list[tuple[Path, dict[str, Any]]] = []

    def replay(path: Path, **facts: Any) -> RequestObservation:
        observed.append((path, facts))
        server, client = facts["server_timings"], facts["client_timing"]
        return RequestObservation(
            request_id=facts["request_id"], accepted_ns=server["accepted_ns"], token_ready_ns=tuple(server["token_ready_ns"]),
            terminal_ready_ns=server["terminal_ready_ns"], outcome="FINISHED", client_send_ns=client["send_ns"],
            client_terminal_ns=client["terminal_observed_ns"], preaccept_reason=None,
            server_clock_domain=server["clock_domain"], client_clock_domain=client["clock_domain"],
        )

    monkeypatch.setattr(formal, "replay_policy_benchmark_capture", replay)
    return observed


def test_formal_reports_rederive_four_cells_and_measured_only_metrics(
    evidence: _Evidence, replayed: list[tuple[Path, dict[str, Any]]],
) -> None:
    result = evidence.verify()
    assert set(result["cell_reports"]) == _CELLS
    assert result["request_count"] == 160
    assert result["initialization_count"] == 16
    assert result["request_input_digest"] == sha256_json(evidence.requests)
    for name, cell in result["cell_reports"].items():
        assert cell["report_kind"] == POLICY_BENCHMARK_REPORT_KIND
        assert name == f"{cell['runtime_dtype']}-{cell['suite']}"
        assert cell["model"]["tokenizer_digest"] == _TOKENIZER_DIGEST
        assert cell["report_digest"] == sha256_json({key: val for key, val in cell.items() if key != "report_digest"})
        assert [group["group_id"] for group in cell["groups"]] == list(_GROUPS)
        for group in cell["groups"]:
            assert group["warmup_count"] == 3 and group["measurement_count"] == 7
            metrics = group["metrics"]
            assert metrics["registry_digest"] == METRIC_REGISTRY_DIGEST
            assert metrics["request_totals"] == {"offered": 7, "accepted": 7, "preaccept": 0}
            assert metrics["terminal_outcomes"]["FINISHED"] == 7
            assert all(count == 0 for count in metrics["counters"].values())
            assert [metrics["metrics"][key]["sample_count"] for key in METRIC_IDS] == [7, 441, 7, 7, 7]
            assert metrics["metrics"][METRIC_IDS[0]]["p99"] == 10 / 1_000_000_000
            assert metrics["metrics"][METRIC_IDS[4]]["p99"] == 256 / 1_000_000_000
            assert group["observed"]["total_query_tokens_per_request"] == [
                319 if group["group_id"].startswith("contiguous") else 18_400
            ] * 7

    on_rows = [row for group in evidence.requests["groups"] for row in group["requests"]
               if row["capture_manifest_digest"] is not None]
    assert len(replayed) == len(on_rows) == 80
    for (path, call), row in zip(replayed, on_rows, strict=True):
        assert path.is_dir() and path.samefile(evidence.captures / row["request_id"])
        assert call["request_id"] == row["request_id"]
        assert call["manifest_digest"] == row["capture_manifest_digest"]
        assert call["execution_binding"] == evidence.identity["execution_binding"]
        assert call["memory_plan"]["device"] == "cuda:0"
        assert call["memory_plan"]["required_bytes"] > call["memory_plan"]["weights_bytes"]
        assert len(call["expected_query"]) == len(call["expected_kv"]) == 64


def test_rejects_complete_tuning_probe_as_formal_evidence(
    tmp_path: Path, authorities: dict[str, PolicyMemoryAuthority], projections: dict[str, dict[str, Any]],
    replayed: list[tuple[Path, dict[str, Any]]],
) -> None:
    evidence = _matrix(tmp_path / "pilot-captures", authorities, projections, stage=TUNING_COST_PROBE)
    with pytest.raises((ValueError, IllmError), match="formal"):
        evidence.verify()
    assert not replayed


@pytest.mark.parametrize("replacement", [_EOS_ID, _VOCAB_SIZE, -1, True, 4.5])
def test_resealed_raw_sequence_still_rejects_eos_and_non_vocabulary_values(
    evidence: _Evidence, replayed: list[tuple[Path, dict[str, Any]]], replacement: object,
) -> None:
    tokens = [*range(128, 191), replacement]
    evidence.replace_cell_tokens(tokens)
    with pytest.raises((ValueError, IllmError), match="token"):
        evidence.verify()
    assert not replayed


@pytest.mark.parametrize("fault", [
    "group-order", "request-order", "materialized-input", "raw-token-hash", "nonzero-resource", "boolean-resource",
    "warmup-ready-order", "server-clock-domain", "host-window", "client-elapsed", "client-clock-domain",
    "cuda-elapsed", "cuda-exceeds-window", "cpu-window", "missing-export", "off-export",
    "off-capture-claim", "on-capture-pin", "missing-capture", "unclaimed-capture",
])
def test_rejects_inconsistent_formal_request_evidence(
    evidence: _Evidence, replayed: list[tuple[Path, dict[str, Any]]], fault: str,
) -> None:
    groups = evidence.requests["groups"]
    on = groups[0]["requests"][0]
    off = groups[1]["requests"][0]
    window = evidence.allocator["groups"][0]["requests"][0]
    if fault == "group-order":
        groups[0], groups[1] = groups[1], groups[0]
    elif fault == "request-order":
        rows = groups[0]["requests"]
        rows[0], rows[1] = rows[1], rows[0]
    elif fault == "materialized-input":
        evidence.requests["materialized_input_token_ids"]["tuning"][0] += 1
    elif fault == "raw-token-hash":
        on["output_token_ids"][-1] += 1
    elif fault == "nonzero-resource":
        off["resource_status"]["active_tickets"] = 1
    elif fault == "boolean-resource":
        off["resource_status"]["active_tickets"] = False
    elif fault == "warmup-ready-order":
        on["server_timings"]["token_ready_ns"][1] = on["server_timings"]["token_ready_ns"][0]
    elif fault == "server-clock-domain":
        on["server_timings"]["clock_domain"] = _CLIENT_DOMAIN
    elif fault == "host-window":
        server = on["server_timings"]
        server["accepted_ns"] = window["started_ns"] - 1
        server["server_e2e_wall_time_ns"] = server["terminal_ready_ns"] - server["accepted_ns"]
    elif fault == "client-elapsed":
        on["client_timing"]["elapsed_ns"] += 1
    elif fault == "client-clock-domain":
        on["client_timing"]["clock_domain"] = _SERVER_DOMAIN
    elif fault == "cuda-elapsed":
        on["intervals"]["cuda_event_elapsed_ns"] = 0
    elif fault == "cuda-exceeds-window":
        on["intervals"]["cuda_event_elapsed_ns"] = window["ended_ns"] - window["started_ns"] + 1
    elif fault == "cpu-window":
        on["intervals"]["cpu"] = [[window["ended_ns"], window["ended_ns"] + 1]]
    elif fault == "missing-export":
        on["intervals"]["export"] = []
    elif fault == "off-export":
        start = evidence.allocator["groups"][1]["requests"][0]["started_ns"]
        off["intervals"]["export"] = [[start, start + 1]]
    elif fault == "off-capture-claim":
        off["capture_manifest_digest"] = on["capture_manifest_digest"]
    elif fault == "on-capture-pin":
        on["capture_manifest_digest"] = None
    elif fault == "missing-capture":
        (evidence.captures / on["request_id"]).rmdir()
    elif fault == "unclaimed-capture":
        (evidence.captures / off["request_id"]).mkdir()
    with pytest.raises((ValueError, IllmError)):
        evidence.verify()


def _write_archive(evidence: _Evidence) -> tuple[Path, dict[str, Any], str]:
    root = evidence.captures.parent
    contents = {
        "timing.json": canonical_json_bytes(evidence.timing),
        "allocator.json": canonical_json_bytes(evidence.allocator),
        "requests.json": canonical_json_bytes(evidence.requests),
    }
    for dtype, authority in evidence.authorities.items():
        (root / "models" / dtype).mkdir(parents=True)
        sources = {
            "profile.yaml": authority.model_profile,
            "model-spec.json": authority.model_metadata / "model-spec.json",
            "weight-load-manifest.json": authority.model_metadata / "weight-load-manifest.json",
        }
        for filename, source in sources.items():
            contents[f"models/{dtype}/{filename}"] = source.read_bytes()
    for relative, raw in contents.items():
        (root / relative).write_bytes(raw)
    manifest = {
        **evidence.identity, "schema_version": 1, "report_kind": archive.ARCHIVE_KIND,
        "protocol_sha256": PROTOCOL_SHA256, "metric_registry_digest": METRIC_REGISTRY_DIGEST,
        "memory_budget_bytes": evidence.authorities["bf16"].memory_budget_bytes,
        "files": {name: sha256_bytes(raw) for name, raw in contents.items()},
    }
    return root, manifest, _seal_manifest(root, manifest)


def _seal_manifest(root: Path, manifest: dict[str, Any]) -> str:
    raw = canonical_json_bytes(manifest)
    (root / "manifest.json").write_bytes(raw)
    return sha256_bytes(raw)


def _expected_environment(manifest: dict[str, Any]) -> dict[str, Any]:
    toolchain = manifest["execution_binding"]["toolchain"]
    hardware = manifest["hardware"]
    return {
        "source_identity": dict(manifest["source_identity"]),
        "project_version": manifest["engine_version"],
        "toolchain_manifest_digest": toolchain["manifest_digest"],
        "environment_id": toolchain["environment_id"], "lock_digest": toolchain["lock_digest"],
        "runtime_profile_id": "py312-linux-x86_64-cu126",
        "runtime_probe": {
            "device": "cuda", "gpu_name": hardware["gpu_name"], "device_capability": hardware["compute_capability"],
            "cuda_build": hardware["cuda_runtime"], "torch": hardware["torch_version"],
        },
    }


def test_portable_cli_recomputes_four_cell_digests_with_no_execution_authority(
    evidence: _Evidence, replayed: list[tuple[Path, dict[str, Any]]], capsys: pytest.CaptureFixture[str],
) -> None:
    root, manifest, pin = _write_archive(evidence)
    result = archive.verify_formal_benchmark_archive(
        root, manifest_sha256=pin, expected_source_identity=manifest["source_identity"],
        expected_toolchain_manifest_digest=manifest["execution_binding"]["toolchain"]["manifest_digest"],
        expected_environment=_expected_environment(manifest), expected_git_commit=manifest["git_commit"],
    )
    assert archive.main([str(root), "--manifest-sha256", pin]) == 0
    captured = capsys.readouterr()
    assert not captured.err and json.loads(captured.out) == result
    assert len(replayed) == 160  # 80 request-profile captures for each of the two reads.
    assert result["archive_manifest_sha256"] == pin and set(result["cell_reports"]) == _CELLS
    assert result["verification_digest"] == sha256_json({k: v for k, v in result.items() if k != "verification_digest"})
    assert result["runtime_provenance_verified"] is result["qualification_granted"] is result["gpu_authorized"] is False


@pytest.mark.parametrize(("field", "mismatch", "error"), [
    ("source_identity", {}, "source identity differs"),
    ("project_version", "0.2.0.dev1", "runtime or project version differs"),
    ("runtime_profile_id", "py312-linux-x86_64-cpu", "runtime or project version differs"),
    ("toolchain_manifest_digest", "0" * 64, "toolchain identity differs"),
    ("environment_id", "another-environment", "toolchain identity differs"),
    ("lock_digest", "0" * 64, "toolchain identity differs"),
    ("runtime_probe.device", "cpu", "differs from the portable environment probe"),
    ("runtime_probe.gpu_name", "other GPU", "differs from the portable environment probe"),
    ("runtime_probe.device_capability", [9, 0], "differs from the portable environment probe"),
    ("runtime_probe.cuda_build", "12.7", "differs from the portable environment probe"),
    ("runtime_probe.torch", "2.8.0+cpu", "differs from the portable environment probe"),
])
def test_portable_environment_must_match_before_benchmark_replay(
    evidence: _Evidence, replayed: list[tuple[Path, dict[str, Any]]],
    field: str, mismatch: object, error: str,
) -> None:
    root, manifest, pin = _write_archive(evidence)
    expected = _expected_environment(manifest)
    parent, separator, name = field.partition(".")
    if separator:
        expected[parent][name] = mismatch
    else:
        expected[field] = mismatch
    with pytest.raises(ValueError, match=error):
        archive.verify_formal_benchmark_archive(root, manifest_sha256=pin, expected_environment=expected)
    assert not replayed


def test_portable_benchmark_requires_expected_git_commit(
    evidence: _Evidence, replayed: list[tuple[Path, dict[str, Any]]],
) -> None:
    root, _, pin = _write_archive(evidence)
    with pytest.raises(ValueError, match="different git commit"):
        archive.verify_formal_benchmark_archive(root, manifest_sha256=pin, expected_git_commit="0" * 40)
    assert not replayed


@pytest.mark.parametrize("fault", ["source", "device-capacity", "capture-observation"])
def test_portable_archive_rejects_inconsistent_rehashed_evidence(
    evidence: _Evidence, replayed: list[tuple[Path, dict[str, Any]]], monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str], fault: str,
) -> None:
    root, manifest, _ = _write_archive(evidence)
    if fault == "source":
        manifest["source_identity"]["project_root_digest"] = "9" * 64
        expected = "different source"
    elif fault == "device-capacity":
        evidence.allocator["device_total_bytes"] -= 1
        raw = canonical_json_bytes(evidence.allocator)
        (root / "allocator.json").write_bytes(raw)
        manifest["files"]["allocator.json"] = sha256_bytes(raw)
        expected = "device capacity"
    else:
        # Seal a changed raw clock and simulate replay of the previously archived capture clock.
        server = evidence.requests["groups"][0]["requests"][0]["server_timings"]
        server["token_ready_ns"][0] -= 1
        raw = canonical_json_bytes(evidence.requests)
        (root / "requests.json").write_bytes(raw)
        manifest["files"]["requests.json"] = sha256_bytes(raw)
        replay: Callable[..., RequestObservation] = getattr(formal, "replay_policy_benchmark_capture")

        def old_capture(path: Path, **facts: Any) -> RequestObservation:
            observation = replay(path, **facts)
            ready = observation.token_ready_ns
            return replace(observation, token_ready_ns=(ready[0] + 1, *ready[1:]))

        monkeypatch.setattr(formal, "replay_policy_benchmark_capture", old_capture)
        expected = "capture observation"
    pin = _seal_manifest(root, manifest)
    assert archive.main([str(root), "--manifest-sha256", pin]) == 1
    captured = capsys.readouterr()
    assert not captured.out
    rejection = json.loads(captured.err)
    assert rejection["status"] == "invalid_input" and rejection["gpu_authorized"] is False
    assert expected in rejection["error"]
    assert len(replayed) == (1 if fault == "capture-observation" else 0)
