"""Exercise the opt-in native wire and frozen directional comparison on CPU."""

from __future__ import annotations

from dataclasses import replace
import json
import math
import os
import struct
from pathlib import Path
from typing import Any

import pytest

from illm import policy_tensor_evidence as evidence
from illm.canonical import sha256_bytes
from illm.policy_tensor_evidence import EvidenceError, EvidenceTensor, TensorPack, TensorPackWriter, slice_position
from illm.stateful_policy_native_comparison import compare_policy_native_pair
from test_policy_tensor_evidence import _read_index, _resign, _tensor


def test_native_writer_leaves_a_competing_directory_untouched(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "contended"
    original = Path.mkdir

    def compete(path: Path, mode: int = 0o777, parents: bool = False, exist_ok: bool = False) -> None:
        if path == root:
            original(path)
            raise FileExistsError("another writer created the directory")
        original(path, mode=mode, parents=parents, exist_ok=exist_ok)

    monkeypatch.setattr(Path, "mkdir", compete)
    with pytest.raises(EvidenceError, match="initialize tensor pack"):
        TensorPackWriter(root, schema_version=2)
    assert root.is_dir() and list(root.iterdir()) == []


@pytest.mark.parametrize("file_name", ["data.bin", "index.jsonl"])
def test_native_writer_rejects_same_size_drift_before_sealing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, file_name: str,
) -> None:
    root = tmp_path / "native"
    writer = TensorPackWriter(root, schema_version=2)
    writer.write_tensor("one", "bf16", (1,), b"\x80\x3f")
    close = writer._close_streams

    def close_then_alter(*, sync: bool) -> None:
        close(sync=sync)
        path = root / file_name
        raw = path.read_bytes()
        path.write_bytes(bytes([raw[0] ^ 1]) + raw[1:])

    monkeypatch.setattr(writer, "_close_streams", close_then_alter)
    with pytest.raises(EvidenceError, match="changed before finalization"):
        writer.finalize()
    assert (root / "INCOMPLETE").is_file() and not (root / "COMPLETE").exists()


def _raw16(*values: int) -> bytes:
    return struct.pack(f"<{len(values)}H", *values)


@pytest.mark.parametrize("tensor_kind", ["activation", "attention_probability"])
def test_fp32_auxiliary_cannot_stand_in_for_native_comparison_boundary(tensor_kind: str) -> None:
    value = _tensor("fp32", (1,), [0.5])
    with pytest.raises(EvidenceError, match="differs from the runtime profile"):
        compare_policy_native_pair(value, value, runtime_dtype="bf16", expected_path="B", actual_path="C", tensor_kind=tensor_kind)


def _tensor16(dtype: str, *words: int) -> EvidenceTensor:
    raw = _raw16(*words)
    if dtype == "bf16":
        values = tuple(struct.unpack("<f", struct.pack("<I", word << 16))[0] for word in words)
    else:
        values = tuple(value[0] for value in struct.iter_unpack("<e", raw))
    return EvidenceTensor(dtype, (len(words),), values, sha256_bytes(raw), raw)


def _pin(root: Path) -> str:
    return sha256_bytes((root / "manifest.json").read_bytes())


def _native_pack(root: Path) -> str:
    writer = TensorPackWriter(root, schema_version=2)
    writer.write_tensor("b/layer/q", "bf16", (2, 2), _raw16(0x3F80, 0x4000, 0x4040, 0x4080))
    writer.write_tensor("c/layer/q", "fp16", (1,), _raw16(0x3C00))
    writer.write_tensor("intermediate", "fp32", (1,), struct.pack("<f", 1.0))
    manifest = writer.finalize()
    assert manifest["schema_version"] == 2
    assert manifest["kind"] == "illm-policy-tensor-pack-v2"
    assert manifest["byte_order"] == "little"
    return _pin(root)


@pytest.mark.parametrize(("dtype", "words", "subnormal"), [
    ("bf16", (0x0000, 0x8000, 0x0001, 0x8001, 0x3F80, 0x7FC1, 0x7F80, 0xFF80), 2.0**-133),
    ("fp16", (0x0000, 0x8000, 0x0001, 0x8001, 0x3C00, 0x7E01, 0x7C00, 0xFC00), 2.0**-24),
])
def test_native_roundtrip_retains_exact_little_endian_float_bits(
    tmp_path: Path, dtype: str, words: tuple[int, ...], subnormal: float,
) -> None:
    root = tmp_path / "pack"
    raw = _raw16(*words)
    writer = TensorPackWriter(root, schema_version=2)
    writer.write_tensor("logits", dtype, (1, 2, 4), raw)
    writer.finalize()
    pack = TensorPack.open_native(root, expected_manifest_sha256=_pin(root))
    result = pack.tensor("logits")
    assert result.dtype == dtype and result.shape == (1, 2, 4)
    assert result.raw == raw and result.raw_sha256 == sha256_bytes(raw)
    assert math.copysign(1, result.values[0]) == 1.0
    assert math.copysign(1, result.values[1]) == -1.0
    assert result.values[2:5] == (subnormal, -subnormal, 1.0)
    assert math.isnan(result.values[5])
    assert result.values[6:] == (math.inf, -math.inf)
    selected = slice_position(result, "logits", 1)
    assert selected.shape == (1, 4) and selected.dtype == dtype
    assert selected.raw == raw[8:]


@pytest.mark.parametrize("dtype", ["bf16", "fp16"])
def test_native_batch_decode_matches_scalar_reference_for_every_word(tmp_path: Path, dtype: str) -> None:
    # Include a distinct tail after the first 256 KiB of native words.
    words = tuple(range(1 << 16)) * 2 + (0x8000, 0x7FFF, 0x8001)
    raw = _raw16(*words)
    shape = (len(words),)
    root = tmp_path / "pack"
    writer = TensorPackWriter(root, schema_version=2)
    writer.write_tensor("all-words", dtype, shape, raw)
    writer.finalize()

    decoded = TensorPack.open_native(root, expected_manifest_sha256=_pin(root)).tensor("all-words")
    if dtype == "bf16":
        expected = tuple(struct.unpack("<f", struct.pack("<I", word << 16))[0] for word in words)
    else:
        expected = tuple(value for (value,) in struct.iter_unpack("<e", raw))

    # Compare Python float bits to retain the scalar decoder's signed-zero and NaN behavior.
    # The original native bytes retain every input NaN payload regardless of float conversion.
    float_format = f"<{len(words)}d"
    assert struct.pack(float_format, *decoded.values) == struct.pack(float_format, *expected)
    assert decoded.raw == raw and decoded.raw_sha256 == sha256_bytes(raw)
    assert decoded.dtype == dtype and decoded.shape == shape


@pytest.mark.parametrize(("changes", "error"), [
    ({"dtype": "fp8"}, "dtype"),
    ({"shape": [3]}, "shape"),
    ({"shape": (True, 3)}, "shape"),
    ({"raw": b"\x00"}, "raw bytes"),
    ({"raw_sha256": "0" * 64}, "SHA-256"),
    ({"values": [-0.0, math.nan, 1.0]}, "tuple of floats"),
    ({"values": (-0.0, math.nan, 1)}, "tuple of floats"),
    ({"values": (-0.0, math.nan)}, "decode from raw bytes"),
    ({"values": (0.0, math.nan, 1.0)}, "decode from raw bytes"),
    ({"values": (-0.0, math.inf, 1.0)}, "decode from raw bytes"),
    ({"values": (-0.0, math.nan, 2.0)}, "decode from raw bytes"),
])
def test_native_tensor_constructor_rejects_malformed_external_values(changes: dict[str, Any], error: str) -> None:
    valid = _tensor16("bf16", 0x8000, 0x7FC1, 0x3F80)
    with pytest.raises(EvidenceError, match=error):
        replace(valid, **changes)


def test_legacy_default_and_native_entrypoints_are_distinct(tmp_path: Path) -> None:
    old = tmp_path / "old"
    legacy = TensorPackWriter(old)
    legacy.write_tensor("old", "fp64", (1,), struct.pack("<d", 1.0))
    result = legacy.finalize()
    assert result["kind"] == "illm-policy-tensor-pack-v1" and result["schema_version"] == 1
    assert TensorPack.open(old).tensor("old").values == (1.0,)
    with pytest.raises(EvidenceError):
        TensorPack.open_native(old, expected_manifest_sha256=_pin(old))

    native = tmp_path / "native"
    pin = _native_pack(native)
    assert TensorPack.open_native(native, expected_manifest_sha256=pin).tensor("intermediate").values == (1.0,)
    with pytest.raises(EvidenceError):
        TensorPack.open(native)
    internal = json.loads((native / "manifest.json").read_bytes())["manifest_digest"]
    assert internal != pin
    with pytest.raises(EvidenceError):
        TensorPack.open_native(native, expected_manifest_sha256=internal)


def test_writers_enforce_versioned_dtype_sets(tmp_path: Path) -> None:
    for schema, dtype, raw in ((1, "bf16", _raw16(0x3F80)), (2, "fp64", struct.pack("<d", 1.0))):
        root = tmp_path / f"pack-{schema}"
        writer = TensorPackWriter(root, schema_version=schema)
        with pytest.raises(EvidenceError):
            writer.write_tensor("forbidden", dtype, (1,), raw)
        assert (root / "INCOMPLETE").is_file()
        assert not (root / "COMPLETE").exists()


@pytest.mark.parametrize("version", [True, 0, 3])
def test_writer_does_not_create_unknown_schema_pack(tmp_path: Path, version: int) -> None:
    root = tmp_path / "pack"
    with pytest.raises(EvidenceError):
        TensorPackWriter(root, schema_version=version)
    assert not root.exists()


def test_rehashed_native_claim_cannot_change_legacy_dtype_contract(tmp_path: Path) -> None:
    root = tmp_path / "legacy"
    writer = TensorPackWriter(root)
    writer.write_tensor("historical", "fp32", (1,), struct.pack("<f", 1.0))
    writer.finalize()
    records = _read_index(root)
    records[0].update(dtype="bf16", shape=[2])
    _resign(root, records=records)
    with pytest.raises(EvidenceError):
        TensorPack.open(root)


@pytest.mark.parametrize("mutation", ["wrong-dtype", "bool-offset", "overlap", "length", "rank", "unterminated-line"])
def test_native_reader_rejects_resigned_malformed_records(tmp_path: Path, mutation: str) -> None:
    root = tmp_path / "pack"
    _native_pack(root)
    records = _read_index(root)
    if mutation == "wrong-dtype":
        records[0].update(dtype="fp64", shape=[1])
    elif mutation == "bool-offset":
        records[0]["offset"] = False
    elif mutation == "overlap":
        records[1]["offset"] -= 2
    elif mutation == "length":
        records[0]["length"] = 7
    elif mutation == "rank":
        records[0]["shape"] = [1] * 8 + [4]
    else:
        index = root / "index.jsonl"
        index.write_bytes(index.read_bytes().removesuffix(b"\n"))
    _resign(root, records=None if mutation == "unterminated-line" else records)
    with pytest.raises(EvidenceError):
        TensorPack.open_native(root, expected_manifest_sha256=_pin(root))


@pytest.mark.parametrize("limit", [
    "_NATIVE_MAX_DATA_BYTES", "_NATIVE_MAX_INDEX_BYTES", "_NATIVE_MAX_RECORD_BYTES",
    "_NATIVE_MAX_RECORDS", "_NATIVE_MAX_LINE_BYTES", "_NATIVE_MAX_RANK",
])
def test_native_reader_enforces_independent_small_limits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limit: str) -> None:
    root = tmp_path / "pack"
    pin = _native_pack(root)
    assert len(TensorPack.open_native(root, expected_manifest_sha256=pin).records) == 3
    monkeypatch.setattr(evidence, limit, 1)
    with pytest.raises(EvidenceError):
        TensorPack.open_native(root, expected_manifest_sha256=pin)


def test_same_size_data_drift_after_open_is_refused_even_if_new_pack_is_rehashed(tmp_path: Path) -> None:
    root = tmp_path / "pack"
    pin = _native_pack(root)
    pack = TensorPack.open_native(root, expected_manifest_sha256=pin)
    data_path = root / "data.bin"
    data = bytearray(data_path.read_bytes())
    data[0] ^= 1
    data_path.write_bytes(data)
    with pytest.raises(EvidenceError):
        pack.tensor("b/layer/q")
    records = _read_index(root)
    records[0]["sha256"] = sha256_bytes(bytes(data[:8]))
    _resign(root, records=records)
    with pytest.raises(EvidenceError):
        TensorPack.open_native(root, expected_manifest_sha256=pin)
    assert TensorPack.open_native(root, expected_manifest_sha256=_pin(root)).tensor("b/layer/q").raw == bytes(data[:8])


def test_native_tensor_read_refuses_new_hard_link_even_when_bytes_match(tmp_path: Path) -> None:
    root = tmp_path / "pack"
    pack = TensorPack.open_native(root, expected_manifest_sha256=_native_pack(root))
    try:
        os.link(root / "data.bin", tmp_path / "alias")
    except OSError:
        pytest.skip("hard links unavailable on test volume")
    with pytest.raises(EvidenceError):
        pack.tensor("b/layer/q")


@pytest.mark.parametrize(("dtype", "small", "large"), [("bf16", 0x3E00, 0x3E43), ("fp16", 0x3002, 0x304D)])
def test_hard_gate_comparison_is_directional(dtype: str, small: int, large: int) -> None:
    left, right = _tensor16(dtype, small), _tensor16(dtype, large)
    forward = compare_policy_native_pair(left, right, runtime_dtype=dtype, expected_path="B", actual_path="C",
                                         tensor_kind="activation")
    reverse = compare_policy_native_pair(right, left, runtime_dtype=dtype, expected_path="B", actual_path="C",
                                         tensor_kind="activation")
    assert forward["scope"] == "native-tensor-comparison-only"
    assert forward["expected_sha256"] == left.raw_sha256 and forward["actual_sha256"] == right.raw_sha256
    assert forward["status"] == "fail" and forward["reason"] == "outside_tolerance"
    assert forward["hard_failure"] is True
    assert reverse["status"] == "pass" and reverse["hard_failure"] is False


@pytest.mark.parametrize(("dtype", "atol", "rtol", "prob_atol", "word"), [
    ("bf16", 0.0625, 0.02, 0.005, 0x3D80), ("fp16", 0.0078125, 0.01, 0.001, 0x2000),
])
def test_frozen_activation_and_probability_profiles_are_distinct(
    dtype: str, atol: float, rtol: float, prob_atol: float, word: int,
) -> None:
    expected, actual = _tensor16(dtype, 0), _tensor16(dtype, word)
    activation = compare_policy_native_pair(expected, actual, runtime_dtype=dtype, expected_path="D-native", actual_path="B",
                                            tensor_kind="activation")
    probability = compare_policy_native_pair(expected, actual, runtime_dtype=dtype, expected_path="D-native", actual_path="C",
                                             tensor_kind="attention_probability")
    assert (activation["atol"], activation["rtol"]) == (atol, rtol)
    assert (probability["atol"], probability["rtol"]) == (prob_atol, rtol)
    assert activation["status"] == "pass" and activation["hard_failure"] is False
    assert probability["status"] == "fail" and probability["hard_failure"] is True


@pytest.mark.parametrize("actual_path", ["B", "C"])
def test_only_finite_legacy_tolerance_failure_is_report_only(actual_path: str) -> None:
    expected = _tensor16("bf16", 0)
    finite = compare_policy_native_pair(expected, _tensor16("bf16", 0x3F80), runtime_dtype="bf16", expected_path="A",
                                        actual_path=actual_path, tensor_kind="activation")
    assert finite["status"] == "fail" and finite["reason"] == "outside_tolerance"
    assert finite["hard_failure"] is False
    for bad, reason in ((_tensor16("bf16", 0x7FC1), "non_finite"), (_tensor16("bf16", 0x7F80), "non_finite"),
                        (_tensor16("bf16", 0, 0), "shape_mismatch"), (_tensor16("fp16", 0), "dtype_mismatch")):
        result = compare_policy_native_pair(expected, bad, runtime_dtype="bf16", expected_path="A",
                                            actual_path=actual_path, tensor_kind="activation")
        assert result["status"] == "fail" and result["reason"] == reason and result["hard_failure"] is True
        json.dumps(result, allow_nan=False)


def test_disallowed_role_direction_and_same_wrong_storage_dtype_are_rejected() -> None:
    valid = _tensor16("bf16", 0)
    with pytest.raises(EvidenceError):
        compare_policy_native_pair(valid, valid, runtime_dtype="bf16", expected_path="C", actual_path="B", tensor_kind="activation")
    wrong = _tensor16("fp16", 0)
    with pytest.raises(EvidenceError):
        compare_policy_native_pair(wrong, wrong, runtime_dtype="bf16", expected_path="B", actual_path="C", tensor_kind="activation")
