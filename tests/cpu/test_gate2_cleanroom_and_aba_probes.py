"""Gate 2 regression probes for P0 cleanroom exception cleanup, docs/ digest invariance, and V0.4 rapid ABA/fences."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from illm.executor.fence import ImmediateFence
from illm.kv_cache import PagedKVLayoutSpec, PagedKVStore, PageHandleV1
from illm.model.loader import build_weight_manifest, resolve_model
from illm.model.paged_attention import AttentionPlanV1
from illm.model.spec import ModelError
from illm.policy_binding import _project_digest as policy_project_digest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import run_v02_linux_cleanroom as launcher  # noqa: E402
from _toolchain_common import project_digest  # noqa: E402


class _ControllableFence:
    def __init__(self, *, complete: bool | None = False, succeeded: bool | None = None) -> None:
        self._complete = complete
        self._succeeded = succeeded

    def set_complete(self, *, succeeded: bool = True) -> None:
        self._complete = True
        self._succeeded = succeeded

    def wait(self) -> None:
        if self._complete is not True:
            raise RuntimeError("fence incomplete")
        if self._succeeded is not True:
            raise RuntimeError("fence failed")

    def is_complete(self) -> bool | None:
        return self._complete

    @property
    def succeeded(self) -> bool | None:
        return self._succeeded


@pytest.fixture(scope="module")
def model_contract() -> Any:
    source = resolve_model(project_root=ROOT)
    manifest = build_weight_manifest(source.weight_paths, source.spec)
    return SimpleNamespace(
        spec=source.spec,
        weight_manifest=manifest,
        max_context_tokens=source.max_context_tokens,
        reference=SimpleNamespace(canonical_weight=lambda name: SimpleNamespace(device="cpu")),
    )


@pytest.mark.parametrize("fault_point", ["clone", "subprocess", "archive"])
def test_cleanroom_cleans_scratch_base_on_midrun_exceptions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fault_point: str,
) -> None:
    project = tmp_path / f"project-{fault_point}"
    (project / ".illm/cache/runtime").mkdir(parents=True)
    scratch_base = tmp_path / f"scratch-{fault_point}"
    scratch_base.mkdir()
    output = project / "out/r3"
    receipt = project / "out/r3.native-cleanroom"

    monkeypatch.setattr(launcher, "PROJECT", project)
    monkeypatch.setattr(launcher, "SCRATCH_MIN_BYTES", 0)
    monkeypatch.setattr(launcher, "_assert_linux_host", lambda: None)
    monkeypatch.setattr(launcher, "_probe_native_fifo", lambda owned: None)
    monkeypatch.setattr(launcher, "_assert_checkout", lambda root, commit: None)
    monkeypatch.setattr(launcher, "_identity", lambda root: {"source": "gate2-probe"})
    if not getattr(shutil.rmtree, "avoids_symlink_attacks", False):
        def portable_cleanup(owned: Path, base: Path, original: os.stat_result) -> None:
            assert base == scratch_base and owned.parent == scratch_base
            assert os.path.samestat(owned.lstat(), original)
            shutil.rmtree(owned)

        monkeypatch.setattr(launcher, "_cleanup", portable_cleanup)

    if fault_point == "clone":
        def bad_clone(root: Path, clone: Path, commit: str, identity: dict[str, str]) -> None:
            clone.mkdir(parents=True, exist_ok=True)
            (clone / "partial.txt").write_text("partial", encoding="utf-8")
            raise RuntimeError("injected clone failure")

        monkeypatch.setattr(launcher, "_clone", bad_clone)
    else:
        monkeypatch.setattr(
            launcher,
            "_clone",
            lambda root, clone, commit, identity: clone.mkdir(parents=True, exist_ok=True),
        )

    if fault_point == "subprocess":
        def bad_sub(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
            raise OSError("injected subprocess failure")

        monkeypatch.setattr(subprocess, "run", bad_sub)
    else:
        def ok_sub(
            command: list[str], *, cwd: Path, env: dict[str, str], check: bool
        ) -> subprocess.CompletedProcess[bytes]:
            native_out = Path(command[command.index("--output") + 1])
            native_out.mkdir(parents=True, exist_ok=True)
            (native_out / "INCOMPLETE").write_text("incomplete\n", encoding="utf-8")
            return subprocess.CompletedProcess(command, 2)

        monkeypatch.setattr(subprocess, "run", ok_sub)

    if fault_point == "archive":
        def bad_archive(source: Path, destination: Path) -> launcher._Inventory:
            raise ValueError("injected archive failure")

        monkeypatch.setattr(launcher, "_archive", bad_archive)

    with pytest.raises((RuntimeError, OSError, ValueError), match="injected"):
        launcher._run("r3", "a" * 40, output, scratch_base)

    assert list(scratch_base.iterdir()) == []
    assert not output.exists()
    result_json = json.loads((receipt / "result.json").read_text(encoding="utf-8"))
    cleanup_json = json.loads((receipt / "cleanup.json").read_text(encoding="utf-8"))
    assert result_json["archive_verified"] is False
    assert "injected" in str(result_json["error"])
    assert cleanup_json == {"native_cleaned": True}


def test_project_digest_is_invariant_to_docs_and_invalidated_by_src(tmp_path: Path) -> None:
    proj = tmp_path / "proj"
    for rel in (
        "README.md",
        "pyproject.toml",
        "requirements-bootstrap.lock",
        "requirements-dev.lock",
        "vendor/wheels/dummy.whl",
        "src/illm/__init__.py",
        "docs/spec.md",
    ):
        target = proj / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(f"initial {rel}\n", encoding="utf-8")

    d0 = project_digest(proj)
    d0_docs = project_digest(proj, include_docs=True)
    p0 = policy_project_digest(proj)

    (proj / "docs/spec.md").write_text("modified documentation\n", encoding="utf-8")
    (proj / "docs/extra.md").write_text("added documentation\n", encoding="utf-8")
    assert project_digest(proj) == d0
    assert policy_project_digest(proj) == p0
    assert project_digest(proj, include_docs=True) != d0_docs

    (proj / "src/illm/__init__.py").write_text("modified source\n", encoding="utf-8")
    assert project_digest(proj) != d0
    assert policy_project_digest(proj) != p0


def test_rapid_page0_aba_reuse_and_unresolved_fence_boundary(model_contract: Any) -> None:
    layout = PagedKVLayoutSpec.for_model(
        model_contract.spec,
        device="cpu",
        page_size_tokens=4,
        num_pages=1,
    )
    store = PagedKVStore(layout, poison_free_slots=True)
    alloc = store.allocator
    old_handles: list[PageHandleV1] = []

    for epoch in range(4):
        rid = f"aba-{epoch}"
        tbl = store.register_request(rid)
        lease = store.begin_write(tbl, (1, 10 + epoch))
        for layer in range(layout.num_layers):
            k = torch.full((1, layout.num_kv_heads, 2, layout.head_dim), float(epoch + 1))
            v = torch.full((1, layout.num_kv_heads, 2, layout.head_dim), float(epoch + 2))
            lease.stage_layer(layer, k, v)
        store.commit_write(lease, ImmediateFence())
        handle = tbl.pages[0]
        assert handle.page_id == 0
        assert handle.allocation_epoch == epoch
        if epoch < 3:
            store.release_request(rid, ImmediateFence())
            old_handles.append(handle)
        else:
            for stale in old_handles:
                with pytest.raises(ModelError, match="ABA rejected"):
                    alloc.validate_handle(stale, expected_state="ALLOCATED")
                lease_bad = store.begin_write(tbl, (55,))
                bad_plan = AttentionPlanV1(
                    is_prefill=False,
                    batch_size=1,
                    query_lengths=(1,),
                    context_lengths=(3,),
                    page_size_tokens=4,
                    block_tables=((stale,),),
                    expected_table_versions=(tbl.table_version,),
                    write_positions=((2,),),
                    attention_mask=None,
                )
                with pytest.raises(ModelError):
                    bad_plan.validate_against(store, (lease_bad,))
                lease_bad.abort(ImmediateFence())

            # Stale expected_table_version fails closed
            lease_ver = store.begin_write(tbl, (55,))
            stale_ver_plan = AttentionPlanV1(
                is_prefill=False,
                batch_size=1,
                query_lengths=(1,),
                context_lengths=(3,),
                page_size_tokens=4,
                block_tables=(tbl.pages,),
                expected_table_versions=(tbl.table_version - 1,),
                write_positions=((2,),),
                attention_mask=None,
            )
            with pytest.raises(ModelError, match="expected_table_version mismatch"):
                stale_ver_plan.validate_against(store, (lease_ver,))
            lease_ver.abort(ImmediateFence())

            # Both complete=False and complete=None block reclaim from PENDING_FREE
            for state_val in (False, None):
                tbl_f = tbl if rid in store._tables else store.register_request(f"f-{state_val}")
                if tbl_f.valid_tokens == 0:
                    lf = store.begin_write(tbl_f, (1, 2))
                    for layer in range(layout.num_layers):
                        lf.stage_layer(
                            layer,
                            torch.ones((1, layout.num_kv_heads, 2, layout.head_dim)),
                            torch.ones((1, layout.num_kv_heads, 2, layout.head_dim)),
                        )
                    store.commit_write(lf, ImmediateFence())
                fence = _ControllableFence(complete=state_val)
                store.release_request(tbl_f.request_id, fence)
                assert alloc.pending_free_pages == 1
                assert alloc.free_pages == 0
                assert store.reclaim_completed() == ()
                with pytest.raises(ModelError) as oom_exc:
                    alloc.reserve("blocked", 1)
                assert oom_exc.value.code == "RESOURCE_EXHAUSTED"
                fence.set_complete(succeeded=True)
                reclaimed = store.reclaim_completed()
                assert len(reclaimed) == 1
                assert alloc.free_pages == 1 and alloc.pending_free_pages == 0
                assert alloc._keys is not None and torch.isnan(alloc._keys[0]).all()
    store.close()
