"""Canonical cache pool identity and exact prefix key contracts (torch-free, time-free)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from illm.canonical import sha256_json
from illm.domain.errors import ErrorCode, IllmError


_VALID_DTYPES = frozenset({"fp32", "fp16", "bf16"})
_HEX64_CHARS = frozenset("0123456789abcdef")


def _require_hex64(value: object, field: str, *, error_code: ErrorCode = ErrorCode.INVALID_ARGUMENT) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(ch not in _HEX64_CHARS for ch in value)
    ):
        raise IllmError(
            error_code,
            f"{field} must be a 64-character lowercase hex SHA-256 digest",
            details={"field": field},
        )
    return value


def _require_nonempty_str(value: object, field: str, *, error_code: ErrorCode = ErrorCode.INVALID_ARGUMENT) -> str:
    if not isinstance(value, str) or not value.strip():
        raise IllmError(
            error_code,
            f"{field} must be a nonempty string",
            details={"field": field},
        )
    return value


def resolve_prefix_namespace(
    namespace: str | None,
    *,
    require_explicit_namespace: bool = False,
    default_namespace: str = "engine-local-default",
) -> str:
    """Resolve and validate a prefix cache namespace before request acceptance."""
    if namespace is None:
        if require_explicit_namespace:
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "explicit prefix namespace is required when require_explicit_namespace=True",
                details={"field": "namespace"},
            )
        return _require_nonempty_str(default_namespace, "default_namespace")
    return _require_nonempty_str(namespace, "namespace")


@dataclass(frozen=True, slots=True)
class CachePoolIdentityV1:
    """Canonical identity of an in-process prefix KV cache pool (format_frozen_for_v0)."""

    software_numerical_contract_digest: str
    model_spec_id: str
    weights_digest: str
    load_manifest_digest: str
    runtime_dtype: str
    kv_layout_id: str
    kv_layout_digest: str
    rope_position_config_digest: str
    attention_backend_contract: str
    adapter_identity: str = "none"
    schema_version: int = 1

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "CachePoolIdentityV1 schema_version must be 1",
                details={"field": "schema_version"},
            )
        _require_hex64(self.software_numerical_contract_digest, "software_numerical_contract_digest")
        _require_hex64(self.model_spec_id, "model_spec_id", error_code=ErrorCode.INVALID_MODEL_CONFIG)
        _require_hex64(self.weights_digest, "weights_digest", error_code=ErrorCode.INVALID_MODEL_CONFIG)
        _require_hex64(self.load_manifest_digest, "load_manifest_digest", error_code=ErrorCode.INVALID_MODEL_CONFIG)
        if not isinstance(self.runtime_dtype, str) or self.runtime_dtype not in _VALID_DTYPES:
            raise IllmError(
                ErrorCode.INVALID_MODEL_CONFIG,
                f"runtime_dtype must be one of {sorted(_VALID_DTYPES)}",
                details={"field": "runtime_dtype"},
            )
        _require_nonempty_str(self.kv_layout_id, "kv_layout_id", error_code=ErrorCode.INVALID_MODEL_CONFIG)
        _require_hex64(self.kv_layout_digest, "kv_layout_digest", error_code=ErrorCode.INVALID_MODEL_CONFIG)
        _require_hex64(
            self.rope_position_config_digest,
            "rope_position_config_digest",
            error_code=ErrorCode.INVALID_MODEL_CONFIG,
        )
        _require_nonempty_str(self.attention_backend_contract, "attention_backend_contract")
        _require_nonempty_str(self.adapter_identity, "adapter_identity")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "software_numerical_contract_digest": self.software_numerical_contract_digest,
            "model_spec_id": self.model_spec_id,
            "weights_digest": self.weights_digest,
            "load_manifest_digest": self.load_manifest_digest,
            "runtime_dtype": self.runtime_dtype,
            "kv_layout_id": self.kv_layout_id,
            "kv_layout_digest": self.kv_layout_digest,
            "rope_position_config_digest": self.rope_position_config_digest,
            "attention_backend_contract": self.attention_backend_contract,
            "adapter_identity": self.adapter_identity,
        }

    @property
    def digest(self) -> str:
        return sha256_json(self.to_dict())


@dataclass(frozen=True, slots=True)
class PrefixKeyV1:
    """Exact canonical prefix key excluding SamplingSpec and RNG state (format_frozen_for_v0)."""

    pool_identity_digest: str
    tokenizer_revision: str
    input_template_digest: str
    namespace: str
    token_ids: tuple[int, ...]
    namespace_salt: str = ""
    schema_version: int = 1

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "PrefixKeyV1 schema_version must be 1",
                details={"field": "schema_version"},
            )
        _require_hex64(self.pool_identity_digest, "pool_identity_digest")
        _require_nonempty_str(self.tokenizer_revision, "tokenizer_revision")
        _require_hex64(self.input_template_digest, "input_template_digest")
        _require_nonempty_str(self.namespace, "namespace")
        if not isinstance(self.namespace_salt, str):
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "namespace_salt must be a string",
                details={"field": "namespace_salt"},
            )
        if (
            not isinstance(self.token_ids, tuple)
            or not self.token_ids
            or any(type(tok) is not int or tok < 0 for tok in self.token_ids)
        ):
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "token_ids must be a nonempty tuple of nonnegative integers",
                details={"field": "token_ids"},
            )

    @property
    def key_digest(self) -> str:
        return sha256_json(
            [
                self.schema_version,
                self.pool_identity_digest,
                self.tokenizer_revision,
                self.input_template_digest,
                self.namespace,
                self.namespace_salt,
                list(self.token_ids),
            ]
        )

    @property
    def opaque_namespace(self) -> str:
        digest_hex = sha256_json({"namespace": self.namespace, "namespace_salt": self.namespace_salt})
        return f"ns:{digest_hex[:16]}"

    def to_metadata_dict(self) -> dict[str, Any]:
        """Return safe metadata excluding raw token_ids and raw namespace/salt."""
        return {
            "schema_version": self.schema_version,
            "pool_identity_digest": self.pool_identity_digest,
            "tokenizer_revision": self.tokenizer_revision,
            "input_template_digest": self.input_template_digest,
            "opaque_namespace": self.opaque_namespace,
            "token_count": len(self.token_ids),
            "key_digest": self.key_digest,
        }

    def slice_prefix(self, num_tokens: int) -> PrefixKeyV1:
        if type(num_tokens) is not int or not 1 <= num_tokens <= len(self.token_ids):
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "slice_prefix num_tokens must satisfy 1 <= num_tokens <= len(token_ids)",
                details={"field": "num_tokens"},
            )
        return PrefixKeyV1(
            pool_identity_digest=self.pool_identity_digest,
            tokenizer_revision=self.tokenizer_revision,
            input_template_digest=self.input_template_digest,
            namespace=self.namespace,
            token_ids=self.token_ids[:num_tokens],
            namespace_salt=self.namespace_salt,
            schema_version=self.schema_version,
        )
