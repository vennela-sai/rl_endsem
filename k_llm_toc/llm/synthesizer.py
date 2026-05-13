"""
Deterministic synthesis fingerprints for seed-locked LLM codegen enablement.

Hashes canonical inputs (RAG/context + system prompt + user payload + model + seed +
temperature) so repeated failure→code mappings are auditable and tamper-evident.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

# Bump when the platform changes how prompts are assembled.
SYNTHESIS_SPEC_VERSION = "kllm_toc_synthesis_v1"


def _canonical_dumps(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def system_prompt_hash(system_prompt: str) -> str:
    """SHA-256 hex of the exact system string (versioning / audit)."""
    return hashlib.sha256(system_prompt.encode("utf-8")).hexdigest()


def compute_synthesis_fingerprint(
    *,
    rag_context: str,
    system_prompt: str,
    user_payload: str,
    model_id: str,
    synthesis_seed: int,
    temperature: float,
    extra: dict[str, Any] | None = None,
) -> str:
    """
    Cryptographic fingerprint of everything that should pin LLM outputs for enablement.

    ``rag_context`` should be the serialized RAG / constraint block seen by the model
    (e.g. wiki snippets + env constraints).
    """
    payload = {
        "spec": SYNTHESIS_SPEC_VERSION,
        "rag_context": rag_context,
        "system_prompt": system_prompt,
        "user_payload": user_payload,
        "model_id": model_id,
        "synthesis_seed": int(synthesis_seed),
        "temperature": float(temperature),
        "extra": extra or {},
    }
    return hashlib.sha256(_canonical_dumps(payload).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class SynthesisFingerprintRecord:
    fingerprint: str
    system_prompt_sha256: str
    model_id: str
    synthesis_seed: int
    temperature: float
    spec_version: str = SYNTHESIS_SPEC_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "fingerprint": self.fingerprint,
            "system_prompt_sha256": self.system_prompt_sha256,
            "model_id": self.model_id,
            "synthesis_seed": self.synthesis_seed,
            "temperature": self.temperature,
            "spec_version": self.spec_version,
        }


def build_fingerprint_record(
    *,
    rag_context: str,
    system_prompt: str,
    user_payload: str,
    model_id: str,
    synthesis_seed: int,
    temperature: float,
    extra: dict[str, Any] | None = None,
) -> SynthesisFingerprintRecord:
    fp = compute_synthesis_fingerprint(
        rag_context=rag_context,
        system_prompt=system_prompt,
        user_payload=user_payload,
        model_id=model_id,
        synthesis_seed=synthesis_seed,
        temperature=temperature,
        extra=extra,
    )
    return SynthesisFingerprintRecord(
        fingerprint=fp,
        system_prompt_sha256=system_prompt_hash(system_prompt),
        model_id=model_id,
        synthesis_seed=int(synthesis_seed),
        temperature=float(temperature),
    )


def safety_gate_tier(
    *,
    observed_fingerprint: str | None,
    expected_fingerprint: str | None,
) -> str:
    """
    If an expected fingerprint was recorded for the product path and the observed
    synthesis differs, mark the run as experimental (non-frozen prompt path).
    """
    if not observed_fingerprint:
        return "UNKNOWN"
    if expected_fingerprint and observed_fingerprint != expected_fingerprint:
        return "EXPERIMENTAL_SYNTHESIS_MISMATCH"
    return "CERTIFIED_PATH"
