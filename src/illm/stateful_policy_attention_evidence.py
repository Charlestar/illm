"""Verify captured attention support and GQA operands before row comparison."""

from __future__ import annotations

from dataclasses import dataclass
import math

from illm.canonical import sha256_json
from illm.model.spec import SupportedModelSpec
from illm.policy_tensor_evidence import EvidenceError, EvidenceTensor, slice_position
from illm.stateful_policy_native_comparison import compare_policy_native_pair


_DENSE_PATHS = ("A", "D-native")
_ROW_PATHS = ("B", "C")


@dataclass(frozen=True, slots=True)
class AttentionTrace:
    """Post-mask dense scores and probabilities, or an unpadded absolute row."""

    spec: SupportedModelSpec
    path_id: str
    layer: int
    context_token_ids: tuple[int, ...]
    scores: EvidenceTensor
    probabilities: EvidenceTensor
    position: int | None = None

    def __post_init__(self) -> None:
        spec = self.spec
        tokens = self.context_token_ids
        if type(tokens) is not tuple or not 1 <= len(tokens) <= spec.max_position_embeddings or any(
            type(token) is not int or not 0 <= token < spec.vocab_size for token in tokens
        ):
            raise EvidenceError("attention context must contain valid immutable token IDs")
        if type(self.layer) is not int or not 0 <= self.layer < spec.num_layers:
            raise EvidenceError("attention layer is outside the model spec")

        position = self.position
        if self.path_id in _DENSE_PATHS:
            if position is not None:
                raise EvidenceError("full attention trace cannot declare a single position")
            queries = keys = len(tokens)
        elif self.path_id in _ROW_PATHS:
            if type(position) is not int or not 0 <= position < len(tokens):
                raise EvidenceError("row attention trace requires a valid absolute position")
            queries, keys = 1, position + 1
        else:
            raise EvidenceError("unknown attention trace path")
        shape = (1, spec.num_attention_heads, queries, keys)
        for tensor in (self.scores, self.probabilities):
            if tensor.dtype != spec.runtime_dtype or tensor.shape != shape:
                raise EvidenceError("attention trace shape or storage dtype differs from the model and position")
        self._verify_support(queries, keys)

    def _verify_support(self, queries: int, keys: int) -> None:
        for head in range(self.spec.num_attention_heads):
            for query in range(queries):
                position = query if self.position is None else self.position
                start = (head * queries + query) * keys
                legal_end = start + position + 1
                legal_scores = self.scores.values[start:legal_end]
                legal_probabilities = self.probabilities.values[start:legal_end]
                if any(not math.isfinite(score) for score in legal_scores):
                    raise EvidenceError(f"non-finite score in legal attention prefix at head {head}, position {position}")
                if any(not 0.0 <= value <= 1.0 for value in legal_probabilities):
                    raise EvidenceError(f"invalid probability in legal attention prefix at head {head}, position {position}")
                if max(legal_probabilities) == 0.0 or (position == 0 and legal_probabilities[0] != 1.0):
                    raise EvidenceError(f"legal attention prefix has invalid probability mass at head {head}, position {position}")
                if legal_end == start + keys:
                    continue
                if any(value != 0.0 for value in self.probabilities.values[legal_end:start + keys]):
                    raise EvidenceError(f"nonzero or non-finite future attention probability at head {head}, position {position}")
                largest_legal_score = max(legal_scores)
                # Native masks add finfo.min, which can round or underflow to
                # -Inf. A future score as large as a legal maximum cannot have
                # zero probability under the recorded causal softmax.
                if any(not score < largest_legal_score for score in self.scores.values[legal_end:start + keys]):
                    raise EvidenceError(f"invalid future attention score at head {head}, position {position}")

    def rows(self, position: int) -> tuple[EvidenceTensor, EvidenceTensor]:
        """Return score and probability bytes for the same legal causal prefix."""
        if type(position) is not int or not 0 <= position < len(self.context_token_ids):
            raise EvidenceError("requested attention position is outside the context")
        if self.position is not None:
            if position != self.position:
                raise EvidenceError("requested attention position differs from the recorded row")
            return self.scores, self.probabilities
        return (slice_position(self.scores, "attention_scores", position),
                slice_position(self.probabilities, "attention_probabilities", position))


@dataclass(frozen=True, slots=True)
class GQARouting:
    """Original and query-head-routed operands supplied by a capture reader."""

    key_prefix: EvidenceTensor
    value_prefix: EvidenceTensor
    routed_key: EvidenceTensor
    routed_value: EvidenceTensor


def verify_attention_gqa(trace: AttentionTrace, routing: GQARouting) -> tuple[int, ...]:
    """Check the raw operand relation for the trace's model and support shape."""
    spec = trace.spec
    width = trace.scores.shape[-1]
    group = spec.num_attention_heads // spec.num_kv_heads
    head_map = tuple(head // group for head in range(spec.num_attention_heads))
    prefix_shape = (1, spec.num_kv_heads, width, spec.head_dim)
    routed_shape = (1, spec.num_attention_heads, width, spec.head_dim)
    for label, prefix, routed in (("key", routing.key_prefix, routing.routed_key),
                                  ("value", routing.value_prefix, routing.routed_value)):
        if (prefix.shape != prefix_shape or routed.shape != routed_shape
                or prefix.dtype != spec.runtime_dtype or routed.dtype != spec.runtime_dtype):
            raise EvidenceError(f"GQA {label} operand shape or storage dtype differs from the legal support")
        if any(not math.isfinite(value) for value in prefix.values):
            raise EvidenceError(f"GQA {label} prefix contains a non-finite value")
        head_bytes = len(prefix.raw) // spec.num_kv_heads
        prefix_bytes, routed_bytes = memoryview(prefix.raw), memoryview(routed.raw)
        for head, kv_head in enumerate(head_map):
            source_start, routed_start = kv_head * head_bytes, head * head_bytes
            if routed_bytes[routed_start:routed_start + head_bytes] != prefix_bytes[source_start:source_start + head_bytes]:
                raise EvidenceError(f"GQA {label} bytes do not match KV head {kv_head} at query head {head}")
    return head_map


def _routing_hashes(routing: GQARouting) -> dict[str, str]:
    return {"key_prefix": routing.key_prefix.raw_sha256, "value_prefix": routing.value_prefix.raw_sha256,
            "routed_key": routing.routed_key.raw_sha256, "routed_value": routing.routed_value.raw_sha256}


def compare_attention_rows(
    expected: AttentionTrace, actual: AttentionTrace, *, position: int,
    expected_routing: GQARouting, actual_routing: GQARouting,
) -> dict[str, object]:
    """Check two captures' support, head routing and aligned native row values."""
    if expected.spec != actual.spec or expected.layer != actual.layer or expected.context_token_ids != actual.context_token_ids:
        raise EvidenceError("attention comparison needs identical model, layer and context tokens")
    expected_scores, expected_probabilities = expected.rows(position)
    actual_scores, actual_probabilities = actual.rows(position)
    head_map = verify_attention_gqa(expected, expected_routing)
    verify_attention_gqa(actual, actual_routing)

    dtype = expected.spec.runtime_dtype
    scores = compare_policy_native_pair(expected_scores, actual_scores, runtime_dtype=dtype,
                                        expected_path=expected.path_id, actual_path=actual.path_id, tensor_kind="activation")
    probabilities = compare_policy_native_pair(
        expected_probabilities, actual_probabilities, runtime_dtype=dtype,
        expected_path=expected.path_id, actual_path=actual.path_id, tensor_kind="attention_probability",
    )
    return {
        "scope": "native-attention-row-comparison-only", "model_spec_id": expected.spec.spec_id, "runtime_dtype": dtype,
        "expected_path": expected.path_id, "actual_path": actual.path_id, "layer": expected.layer, "position": position,
        "context_digest": sha256_json({"schema_version": 1, "input_token_ids": list(expected.context_token_ids)}),
        "trace_sha256": {
            "expected": {"scores": expected.scores.raw_sha256, "probabilities": expected.probabilities.raw_sha256},
            "actual": {"scores": actual.scores.raw_sha256, "probabilities": actual.probabilities.raw_sha256},
        },
        "gqa_scope": "supplied-operand-byte-relation",
        "gqa_operands_sha256": {"expected": _routing_hashes(expected_routing), "actual": _routing_hashes(actual_routing)},
        "query_to_kv_heads": list(head_map), "scores": scores, "probabilities": probabilities,
        "status": "pass" if scores["status"] == probabilities["status"] == "pass" else "fail",
        "hard_failure": scores["hard_failure"] is True or probabilities["hard_failure"] is True,
    }
