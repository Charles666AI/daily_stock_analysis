# -*- coding: utf-8 -*-
"""Generation backend factory."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from src.llm.acp_backend import AcpGenerationBackend, resolve_acp_preset
from src.llm.backend_registry import (
    ACP_GENERATION_BACKEND_IDS,
    EXEC_CLI_GENERATION_BACKEND_IDS,
    LITELLM_BACKEND_ID,
)
from src.llm.generation_backend import GenerationBackend, GenerationError, GenerationErrorCode
from src.llm.litellm_backend import LiteLLMCallable, LiteLLMGenerationBackend
from src.llm.local_cli_backend import LocalCliGenerationBackend, resolve_local_cli_preset


@dataclass(frozen=True)
class LocalBackendMetadata:
    """Display and executable metadata for local subprocess backends."""

    backend_id: str
    executable: str
    display_name: str


def get_local_backend_metadata(backend_id: str) -> LocalBackendMetadata:
    """Return executable and display label for a local CLI or ACP backend."""

    normalized = (backend_id or "").strip().lower()
    if normalized in ACP_GENERATION_BACKEND_IDS:
        preset = resolve_acp_preset(normalized)
        return LocalBackendMetadata(
            backend_id=preset.preset_id,
            executable=preset.executable,
            display_name=preset.display_name,
        )
    preset = resolve_local_cli_preset(normalized)
    return LocalBackendMetadata(
        backend_id=preset.preset_id,
        executable=preset.executable,
        display_name=preset.display_name,
    )


def create_generation_backend(
    backend_id: str,
    *,
    config: Any,
    litellm_completion_callable: Optional[LiteLLMCallable] = None,
) -> GenerationBackend:
    """Create the configured generation backend."""

    normalized = (backend_id or "").strip().lower()
    if normalized == LITELLM_BACKEND_ID:
        if litellm_completion_callable is None:
            raise GenerationError(
                error_code=GenerationErrorCode.BACKEND_NOT_CONFIGURED,
                stage="configuration",
                retryable=False,
                fallbackable=False,
                backend=LITELLM_BACKEND_ID,
                provider=LITELLM_BACKEND_ID,
                details={"reason": "missing_litellm_completion_callable"},
            )
        return LiteLLMGenerationBackend(litellm_completion_callable)
    if normalized in EXEC_CLI_GENERATION_BACKEND_IDS:
        return LocalCliGenerationBackend(config, preset_id=normalized)
    if normalized in ACP_GENERATION_BACKEND_IDS:
        return AcpGenerationBackend(config, preset_id=normalized)

    raise GenerationError(
        error_code=GenerationErrorCode.BACKEND_NOT_CONFIGURED,
        stage="configuration",
        retryable=False,
        fallbackable=False,
        backend=normalized or "unknown",
        provider=normalized or "unknown",
        details={"reason": "unknown_backend", "requested_backend": normalized},
    )
