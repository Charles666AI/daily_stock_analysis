# -*- coding: utf-8 -*-
"""Agent Client Protocol (ACP) generation backend.

Spawns an ACP-compatible local CLI agent (such as ``gemini --acp``) over stdio
JSON-RPC 2.0 in an isolated temporary workspace with tools, filesystem, and
terminal capabilities disabled.
"""

from __future__ import annotations

from concurrent.futures import CancelledError
from dataclasses import dataclass
from functools import partial
import json
import os
from pathlib import Path
import queue
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import urlsplit

from src.core.stock_execution_context import get_current_stock_cancellation
from src.llm.backend_registry import GEMINI_ACP_BACKEND_ID
from src.llm.generation_backend import (
    GenerationBackend,
    GenerationCapabilities,
    GenerationError,
    GenerationErrorCode,
    GenerationResult,
)
from src.llm.local_cli_backend import (
    DEFAULT_LOCAL_CLI_MAX_OUTPUT_BYTES,
    DEFAULT_LOCAL_CLI_TIMEOUT_SECONDS,
    MAX_LOCAL_CLI_OUTPUT_BYTES,
    MAX_LOCAL_CLI_TIMEOUT_SECONDS,
    LocalCliGenerationBackend,
    _executable_summary,
    _first_unsafe_token,
    _is_cli_contract_unsupported,
    _is_command_not_executable_error,
    _local_cli_concurrency_slot,
    _popen_session_kwargs,
    _positive_int,
    _read_text_file,
    build_local_cli_env,
    effective_local_cli_concurrency,
    redact_diagnostic_text,
)

ACP_PROTOCOL_VERSION = 1
_QUEUE_POLL_INTERVAL_SECONDS = 0.05
_CLEAN_EXIT_WAIT_SECONDS = 0.3
_STDERR_PREVIEW_READ_BYTES = 3200
_PROXY_URL_ENV_NAMES = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
)
_NO_PROXY_ENV_NAMES = ("NO_PROXY", "no_proxy")
_ALLOWED_STOP_REASONS = frozenset({"end_turn", "stop", "complete", "completed", ""})
_IGNORED_SESSION_UPDATES = frozenset({
    "agent_thought_chunk",
    "user_message_chunk",
    "available_commands_update",
    "current_mode_update",
    "plan",
    "session_info_update",
    "config_option_update",
    "usage_update",
})
_ACP_STATIC_INSTRUCTION = (
    "Generate the requested DSA output from the user prompt below. "
    "Follow the output format required by that prompt. Return only the final response "
    "content. Do not use tools, do not read additional files, do not browse the web, "
    "do not edit files, do not ask questions, and do not request approval."
)


@dataclass(frozen=True)
class AcpCommandCandidate:
    """One executable + argv candidate for launching an ACP server."""

    executable: str
    acp_args: Tuple[str, ...]
    fallback_acp_args: Tuple[str, ...] = ()


@dataclass(frozen=True)
class AcpAgentPreset:
    """Safe ACP executable preset."""

    preset_id: str
    executable: str
    acp_args: Tuple[str, ...]
    display_name: str
    fallback_acp_args: Tuple[str, ...] = ()
    candidates: Tuple[AcpCommandCandidate, ...] = ()
    model_config_field: str = ""
    model_env_name: str = ""


GEMINI_ACP_PRESET = AcpAgentPreset(
    preset_id=GEMINI_ACP_BACKEND_ID,
    executable="agy",
    acp_args=("acp",),
    display_name="Antigravity / Gemini ACP",
    candidates=(
        AcpCommandCandidate(executable="agy", acp_args=("acp",)),
        AcpCommandCandidate(
            executable="gemini",
            acp_args=("--acp",),
            fallback_acp_args=("--experimental-acp",),
        ),
    ),
    model_config_field="gemini_acp_model",
    model_env_name="GEMINI_ACP_MODEL",
)

SAFE_ACP_PRESETS: Dict[str, AcpAgentPreset] = {
    GEMINI_ACP_BACKEND_ID: GEMINI_ACP_PRESET,
}


def resolve_acp_preset(preset_id: str) -> AcpAgentPreset:
    """Return a safe ACP preset or raise a structured unsafe_config error."""

    normalized = (preset_id or "").strip().lower()
    preset = SAFE_ACP_PRESETS.get(normalized)
    if preset is None:
        raise GenerationError(
            error_code=GenerationErrorCode.UNSAFE_CONFIG,
            stage="configuration",
            retryable=False,
            fallbackable=False,
            backend=preset_id or "acp",
            provider=preset_id or "acp",
            details={
                "reason": "unknown_acp_preset",
                "preset_id": preset_id,
                "allowed_presets": sorted(SAFE_ACP_PRESETS),
            },
        )
    return preset


def _is_credential_free_proxy_url(raw_value: str) -> bool:
    value = str(raw_value or "").strip()
    if not value or any(ch.isspace() for ch in value):
        return False
    try:
        parsed = urlsplit(value)
    except ValueError:
        return False
    if parsed.scheme.lower() not in {"http", "https", "socks5", "socks5h", "socks4", "socks4a"}:
        return False
    if not parsed.hostname:
        return False
    if parsed.username or parsed.password:
        return False
    return True


def build_acp_child_env(source: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
    """Build an allowlisted child environment for ACP subprocesses.

    Inherits ``build_local_cli_env`` (which strips ``GEMINI_API_KEY``,
    ``GOOGLE_*``, and other DSA secrets so ``gemini --acp`` stays on local OAuth
    subscription credentials) and passes through credential-free proxy settings.
    """

    source_env = source if source is not None else os.environ
    child_env = build_local_cli_env(source_env)
    child_env["NO_COLOR"] = "1"
    for win_dir_key in ("LOCALAPPDATA", "APPDATA", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_STATE_HOME"):
        raw_dir = source_env.get(win_dir_key)
        if raw_dir and not any(ch in raw_dir for ch in ("\r", "\n", "\x00")):
            child_env[win_dir_key] = raw_dir
    for key in _PROXY_URL_ENV_NAMES:
        raw_val = source_env.get(key)
        if raw_val and _is_credential_free_proxy_url(raw_val):
            child_env[key] = raw_val.strip()
    for key in _NO_PROXY_ENV_NAMES:
        raw_val = source_env.get(key)
        if raw_val and not any(ch in raw_val for ch in ("\r", "\n", "\x00")):
            child_env[key] = raw_val.strip()
    return child_env


def terminate_acp_process_tree(process: subprocess.Popen[bytes], *, force: bool = False) -> None:
    """Close stdin and terminate an ACP agent process tree cleanly."""

    if process.stdin is not None:
        try:
            process.stdin.close()
        except Exception:
            pass

    if not force:
        try:
            process.wait(timeout=_CLEAN_EXIT_WAIT_SECONDS)
            return
        except Exception:
            pass

    if process.poll() is not None:
        return

    if os.name == "nt":
        if not force:
            ctrl_break = getattr(signal, "CTRL_BREAK_EVENT", None)
            if ctrl_break is not None:
                try:
                    process.send_signal(ctrl_break)
                    process.wait(timeout=1)
                    return
                except Exception:
                    pass
        try:
            subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3,
                check=False,
            )
        except Exception:
            pass
        if process.poll() is None:
            try:
                process.kill()
            except Exception:
                return
        try:
            process.wait(timeout=2)
        except Exception:
            return
        return

    LocalCliGenerationBackend._terminate_process_group(process, force=force)  # type: ignore[arg-type]


@dataclass(frozen=True)
class _ModelChoice:
    wire_value: str
    selection_mode: str  # "set_model" | "set_config_option"
    config_option_id: str = "model"


@dataclass(frozen=True)
class _DiscoveredModelState:
    current_model: str = ""
    available_models: Tuple[str, ...] = ()
    choices: Tuple[Tuple[str, _ModelChoice], ...] = ()

    def match_requested_model(self, requested: str) -> Optional[_ModelChoice]:
        """Resolve an exact or case-insensitive ID/name match to its RPC selection action."""
        target = (requested or "").strip()
        if not target:
            return None
        if not self.choices:
            return _ModelChoice(wire_value=target, selection_mode="set_model")
        for key, choice in self.choices:
            if key == target:
                return choice
        lowered = target.lower()
        for key, choice in self.choices:
            if key.lower() == lowered:
                return choice
        return None


def _parse_session_model_state(session_result: Mapping[str, Any]) -> _DiscoveredModelState:
    """Extract active and available models from ``models`` and ``configOptions``."""

    current = ""
    available: List[str] = []
    choices: List[Tuple[str, _ModelChoice]] = []
    seen_keys: set[str] = set()

    def register_choice(key: str, choice: _ModelChoice, *, is_primary_id: bool) -> None:
        cleaned = key.strip()
        if not cleaned:
            return
        if is_primary_id and cleaned not in available:
            available.append(cleaned)
        if cleaned not in seen_keys:
            seen_keys.add(cleaned)
            choices.append((cleaned, choice))

    models_block = session_result.get("models")
    if isinstance(models_block, Mapping):
        current = str(models_block.get("currentModelId") or "").strip()
        raw_list = models_block.get("availableModels")
        if isinstance(raw_list, list):
            for entry in raw_list:
                if isinstance(entry, Mapping):
                    model_id = str(entry.get("modelId") or entry.get("id") or "").strip()
                    label = str(entry.get("name") or "").strip()
                    if model_id:
                        choice = _ModelChoice(wire_value=model_id, selection_mode="set_model")
                        register_choice(model_id, choice, is_primary_id=True)
                        if label:
                            register_choice(label, choice, is_primary_id=False)
                elif isinstance(entry, str) and entry.strip():
                    model_id = entry.strip()
                    register_choice(
                        model_id,
                        _ModelChoice(wire_value=model_id, selection_mode="set_model"),
                        is_primary_id=True,
                    )

    config_options = session_result.get("configOptions")
    if isinstance(config_options, list):
        for option in config_options:
            if not isinstance(option, Mapping):
                continue
            category = str(option.get("category") or "").strip().lower()
            opt_id = str(option.get("id") or "").strip()
            if category != "model" and opt_id.lower() != "model":
                continue
            if not current:
                current = str(option.get("currentValue") or "").strip()
            cfg_id = opt_id or "model"
            raw_opts = option.get("options")
            if isinstance(raw_opts, list):
                for item in raw_opts:
                    if not isinstance(item, Mapping):
                        continue
                    nested = item.get("options")
                    entries = nested if isinstance(nested, list) else [item]
                    for sub in entries:
                        if not isinstance(sub, Mapping):
                            continue
                        val = str(sub.get("value") or sub.get("id") or "").strip()
                        label = str(sub.get("name") or "").strip()
                        if val:
                            choice = _ModelChoice(
                                wire_value=val,
                                selection_mode="set_config_option",
                                config_option_id=cfg_id,
                            )
                            register_choice(val, choice, is_primary_id=True)
                            if label:
                                register_choice(label, choice, is_primary_id=False)
            break

    return _DiscoveredModelState(
        current_model=current,
        available_models=tuple(available),
        choices=tuple(choices),
    )


def _extract_chunk_text(content: Any) -> str:
    """Extract text from an ACP ``agent_message_chunk`` content payload."""

    if isinstance(content, Mapping):
        block_type = str(content.get("type") or "text").strip().lower()
        if block_type == "text" and isinstance(content.get("text"), str):
            return content["text"]
        return ""
    if isinstance(content, list):
        parts = [_extract_chunk_text(item) for item in content]
        return "".join(part for part in parts if part)
    return ""


class _AcpProtocolAttemptFallback(Exception):
    """Internal signal to retry once with fallback ACP CLI flag."""


class AcpGenerationBackend(GenerationBackend):
    """JSON-RPC 2.0 stdio ACP client implementing ``GenerationBackend``."""

    capabilities = GenerationCapabilities(
        supports_json=True,
        supports_tools=True,
        supports_stream=True,
        supports_vision=True,
        supports_health_check=False,
        supports_smoke_test=False,
    )

    def __init__(
        self,
        config: Any,
        *,
        preset_id: str = GEMINI_ACP_BACKEND_ID,
        preset: Optional[AcpAgentPreset] = None,
    ) -> None:
        self._config = config
        self._preset = preset or resolve_acp_preset(preset_id)

    @property
    def backend_id(self) -> str:
        return self._preset.preset_id

    @property
    def preset_id(self) -> str:
        return self._preset.preset_id

    @property
    def display_name(self) -> str:
        return self._preset.display_name

    @property
    def executable_name(self) -> str:
        return self._preset.executable

    def get_config_error(self) -> Optional[GenerationError]:
        """Validate ACP executable and configured model token without spawning."""

        try:
            self._resolve_executable()
            self._get_configured_model()
        except GenerationError as exc:
            return exc
        return None

    def generate(
        self,
        prompt: str,
        generation_config: Dict[str, Any],
        *,
        system_prompt: Optional[str] = None,
        stream: bool = False,
        stream_progress_callback: Optional[Callable[[int], None]] = None,
        response_validator: Optional[Callable[[str], None]] = None,
        audit_context: Optional[Dict[str, Any]] = None,
        images: Optional[Sequence[Mapping[str, str]]] = None,
    ) -> GenerationResult:
        executable, active_candidate, executable_summary = self._resolve_executable()
        configured_model = self._get_configured_model()
        default_timeout_seconds = min(
            _positive_int(
                getattr(self._config, "generation_backend_timeout_seconds", None),
                DEFAULT_LOCAL_CLI_TIMEOUT_SECONDS,
            ),
            MAX_LOCAL_CLI_TIMEOUT_SECONDS,
        )
        requested_timeout = (generation_config or {}).get("timeout") if isinstance(generation_config, Mapping) else None
        timeout_seconds = default_timeout_seconds
        if requested_timeout is not None:
            try:
                parsed_timeout = float(requested_timeout)
                if parsed_timeout > 0:
                    timeout_seconds = min(max(1, int(parsed_timeout + 0.999999)), MAX_LOCAL_CLI_TIMEOUT_SECONDS)
            except (TypeError, ValueError):
                timeout_seconds = default_timeout_seconds
        max_output_bytes = min(
            _positive_int(
                getattr(self._config, "generation_backend_max_output_bytes", None),
                DEFAULT_LOCAL_CLI_MAX_OUTPUT_BYTES,
            ),
            MAX_LOCAL_CLI_OUTPUT_BYTES,
        )
        concurrency_limit = effective_local_cli_concurrency(self._config)

        raw_images = images
        if raw_images is None and isinstance(generation_config, Mapping):
            maybe_images = generation_config.get("images")
            if isinstance(maybe_images, Sequence) and not isinstance(maybe_images, (str, bytes)):
                raw_images = maybe_images
        normalized_images: List[Dict[str, str]] = []
        for item in raw_images or ():
            if not isinstance(item, Mapping):
                continue
            b64_data = str(item.get("data") or "").strip()
            mime_type = str(item.get("mime_type") or item.get("mimeType") or "image/png").strip()
            if b64_data:
                normalized_images.append({
                    "type": "image",
                    "data": b64_data,
                    "mimeType": mime_type,
                })

        prompt_parts = [_ACP_STATIC_INSTRUCTION]
        if system_prompt and system_prompt.strip():
            prompt_parts.append(system_prompt.strip())
        prompt_parts.append(prompt)
        full_prompt_text = "\n\n".join(prompt_parts)

        diagnostics: Dict[str, Any] = {
            "preset_id": self._preset.preset_id,
            "protocol": "acp",
            "protocol_version": ACP_PROTOCOL_VERSION,
            "executable": executable_summary,
            "timeout_seconds": timeout_seconds,
            "max_output_bytes": max_output_bytes,
            "concurrency_limit": concurrency_limit,
            "model_override": bool(configured_model),
            "image_blocks": len(normalized_images),
        }

        arg_candidates: List[Tuple[str, ...]] = [active_candidate.acp_args]
        if active_candidate.fallback_acp_args:
            arg_candidates.append(active_candidate.fallback_acp_args)

        with _local_cli_concurrency_slot(concurrency_limit):
            self._emit_progress(stream_progress_callback, 0)
            text = ""
            resolved_model = ""
            for attempt_idx, acp_args in enumerate(arg_candidates):
                allow_flag_fallback = attempt_idx + 1 < len(arg_candidates)
                try:
                    text, resolved_model = self._run_acp_turn(
                        executable=executable,
                        acp_args=acp_args,
                        prompt_text=full_prompt_text,
                        image_blocks=normalized_images,
                        configured_model=configured_model,
                        timeout_seconds=timeout_seconds,
                        max_output_bytes=max_output_bytes,
                        stream_progress_callback=stream_progress_callback,
                        diagnostics=diagnostics,
                        allow_flag_fallback=allow_flag_fallback,
                    )
                    break
                except _AcpProtocolAttemptFallback:
                    continue

        if not text:
            raise self._error(
                GenerationErrorCode.EMPTY_OUTPUT,
                stage="execution",
                retryable=True,
                fallbackable=True,
                details={**diagnostics, "reason": "empty_acp_response"},
            )

        if response_validator is not None:
            try:
                response_validator(text)
            except GenerationError:
                raise
            except Exception as exc:
                raise self._error(
                    GenerationErrorCode.INVALID_JSON,
                    stage="validation",
                    retryable=True,
                    fallbackable=True,
                    details={
                        **diagnostics,
                        "reason": redact_diagnostic_text(str(exc), limit=200) or "invalid_json",
                    },
                ) from exc

        model_identity = self._preset.preset_id
        if resolved_model and resolved_model != self._preset.preset_id:
            model_identity = (
                resolved_model
                if resolved_model.startswith(f"{self._preset.preset_id}/")
                else f"{self._preset.preset_id}/{resolved_model}"
            )

        return GenerationResult(
            text=text,
            model=model_identity,
            provider=self._preset.preset_id,
            backend=self.backend_id,
            usage={
                "usage_available": False,
                "usage_source": "unavailable",
                "backend": self._preset.preset_id,
            },
            raw=None,
            diagnostics=diagnostics,
        )

    def _run_acp_turn(
        self,
        *,
        executable: str,
        acp_args: Sequence[str],
        prompt_text: str,
        image_blocks: Sequence[Mapping[str, str]] = (),
        configured_model: str,
        timeout_seconds: int,
        max_output_bytes: int,
        stream_progress_callback: Optional[Callable[[int], None]],
        diagnostics: Dict[str, Any],
        allow_flag_fallback: bool,
    ) -> Tuple[str, str]:
        diagnostics["contract_args"] = list(acp_args)
        deadline = time.monotonic() + timeout_seconds

        try:
            with tempfile.TemporaryDirectory(prefix="dsa-acp-", ignore_cleanup_errors=True) as cwd:
                cwd_path = Path(cwd)
                try:
                    cwd_path.chmod(0o700)
                except OSError:
                    pass
                self._prepare_isolated_workspace(cwd_path, diagnostics)
                child_env = build_acp_child_env()
                diagnostics["env_allowlist_names"] = sorted(child_env)
                stderr_path = cwd_path / "stderr.txt"

                with stderr_path.open("wb") as stderr_handle:
                    start_process = partial(
                        subprocess.Popen,
                        [executable, *acp_args],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=stderr_handle,
                        cwd=cwd,
                        env=child_env,
                        shell=False,
                        **_popen_session_kwargs(),
                    )
                    cancel_token = get_current_stock_cancellation()
                    if cancel_token is not None:
                        process = cancel_token.start_with_cleanup(
                            start_process,
                            partial(terminate_acp_process_tree, force=True),
                        )
                    else:
                        process = start_process()

                    event_queue: queue.Queue[Tuple[str, Any]] = queue.Queue()
                    stdout_state = {"bytes": 0}
                    reader = threading.Thread(
                        target=self._stdout_reader_worker,
                        args=(process.stdout, event_queue, stdout_state, max_output_bytes),
                        name="dsa-acp-stdout-reader",
                        daemon=True,
                    )
                    reader.start()

                    session_id = ""
                    text_chunks: List[str] = []
                    accumulated_chars = 0
                    next_rpc_id = 0

                    def send_json(payload: Mapping[str, Any]) -> None:
                        if process.stdin is None:
                            raise BrokenPipeError("ACP stdin closed")
                        encoded = (
                            json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
                        ).encode("utf-8")
                        process.stdin.write(encoded)
                        process.stdin.flush()

                    def send_cancel_best_effort() -> None:
                        if not session_id:
                            return
                        try:
                            send_json({
                                "jsonrpc": "2.0",
                                "method": "session/cancel",
                                "params": {"sessionId": session_id},
                            })
                        except Exception:
                            pass

                    def attach_stderr_preview() -> str:
                        stderr_handle.flush()
                        stderr_text = _read_text_file(stderr_path, limit_bytes=_STDERR_PREVIEW_READ_BYTES)
                        diagnostics["stderr_preview"] = redact_diagnostic_text(stderr_text)
                        return stderr_text

                    def wait_for_response(
                        expected_id: int,
                        *,
                        method_name: str,
                        initializing: bool = False,
                    ) -> Dict[str, Any]:
                        nonlocal accumulated_chars
                        while True:
                            if cancel_token is not None and cancel_token.is_cancelled():
                                send_cancel_best_effort()
                                cancel_token.cancel()
                                raise CancelledError()

                            stderr_handle.flush()
                            try:
                                stderr_bytes = stderr_path.stat().st_size
                            except OSError:
                                stderr_bytes = 0
                            total_bytes = stdout_state["bytes"] + stderr_bytes
                            if total_bytes > max_output_bytes:
                                send_cancel_best_effort()
                                terminate_acp_process_tree(process, force=True)
                                attach_stderr_preview()
                                raise self._error(
                                    GenerationErrorCode.OUTPUT_TOO_LARGE,
                                    stage="execution",
                                    retryable=False,
                                    fallbackable=True,
                                    details={
                                        **diagnostics,
                                        "reason": "output_too_large",
                                        "output_bytes": total_bytes,
                                    },
                                )

                            remaining = deadline - time.monotonic()
                            if remaining <= 0:
                                send_cancel_best_effort()
                                terminate_acp_process_tree(process, force=True)
                                attach_stderr_preview()
                                raise self._error(
                                    GenerationErrorCode.TIMEOUT,
                                    stage="execution",
                                    retryable=True,
                                    fallbackable=True,
                                    details={
                                        **diagnostics,
                                        "reason": "timeout",
                                        "acp_stage": method_name,
                                        "timeout_seconds": timeout_seconds,
                                    },
                                )

                            try:
                                kind, payload = event_queue.get(
                                    timeout=min(_QUEUE_POLL_INTERVAL_SECONDS, max(0.005, remaining))
                                )
                            except queue.Empty:
                                continue

                            if kind == "overflow":
                                send_cancel_best_effort()
                                terminate_acp_process_tree(process, force=True)
                                attach_stderr_preview()
                                raise self._error(
                                    GenerationErrorCode.OUTPUT_TOO_LARGE,
                                    stage="execution",
                                    retryable=False,
                                    fallbackable=True,
                                    details={
                                        **diagnostics,
                                        "reason": "output_too_large",
                                        "output_bytes": int(payload),
                                    },
                                )

                            if kind == "parse_error":
                                line_preview, parse_err = payload
                                send_cancel_best_effort()
                                terminate_acp_process_tree(process, force=True)
                                attach_stderr_preview()
                                raise self._error(
                                    GenerationErrorCode.INVALID_JSON,
                                    stage="execution",
                                    retryable=False,
                                    fallbackable=True,
                                    details={
                                        **diagnostics,
                                        "reason": "invalid_acp_frame",
                                        "acp_stage": method_name,
                                        "frame_preview": redact_diagnostic_text(line_preview, limit=200),
                                        "error": redact_diagnostic_text(parse_err, limit=200),
                                    },
                                )

                            if kind == "eof":
                                process.poll()
                                stderr_text = attach_stderr_preview()
                                if (
                                    initializing
                                    and allow_flag_fallback
                                    and _is_cli_contract_unsupported(stderr_text)
                                ):
                                    terminate_acp_process_tree(process, force=True)
                                    raise _AcpProtocolAttemptFallback()
                                terminate_acp_process_tree(process, force=True)
                                raise self._eof_or_exit_error(
                                    returncode=process.returncode,
                                    stderr_text=stderr_text,
                                    acp_stage=method_name,
                                    diagnostics=diagnostics,
                                )

                            msg = payload
                            if not isinstance(msg, Mapping):
                                continue

                            # Reverse request from Agent -> Client (carries both method and id)
                            if "method" in msg and "id" in msg:
                                req_method = str(msg.get("method") or "").strip()
                                req_id = msg.get("id")
                                if req_method == "session/request_permission":
                                    try:
                                        send_json({
                                            "jsonrpc": "2.0",
                                            "id": req_id,
                                            "result": {"outcome": {"outcome": "cancelled"}},
                                        })
                                    except Exception:
                                        pass
                                    send_cancel_best_effort()
                                    terminate_acp_process_tree(process, force=True)
                                    attach_stderr_preview()
                                    raise self._error(
                                        GenerationErrorCode.APPROVAL_REQUIRED,
                                        stage="execution",
                                        retryable=False,
                                        fallbackable=True,
                                        details={
                                            **diagnostics,
                                            "reason": "acp_permission_requested",
                                            "acp_method": req_method,
                                        },
                                    )
                                try:
                                    send_json({
                                        "jsonrpc": "2.0",
                                        "id": req_id,
                                        "error": {"code": -32601, "message": "Method not found"},
                                    })
                                except Exception:
                                    pass
                                send_cancel_best_effort()
                                terminate_acp_process_tree(process, force=True)
                                attach_stderr_preview()
                                raise self._error(
                                    GenerationErrorCode.CAPABILITY_UNSUPPORTED,
                                    stage="execution",
                                    retryable=False,
                                    fallbackable=True,
                                    details={
                                        **diagnostics,
                                        "reason": "unexpected_agent_request",
                                        "acp_method": redact_diagnostic_text(req_method, limit=120),
                                    },
                                )

                            # Notification from Agent -> Client
                            if "method" in msg and "id" not in msg:
                                notif_method = str(msg.get("method") or "").strip()
                                if notif_method == "session/update":
                                    params = msg.get("params")
                                    update = params.get("update") if isinstance(params, Mapping) else None
                                    if isinstance(update, Mapping):
                                        update_kind = str(
                                            update.get("sessionUpdate") or update.get("type") or ""
                                        ).strip()
                                        if update_kind == "agent_message_chunk":
                                            chunk = _extract_chunk_text(update.get("content"))
                                            if chunk:
                                                text_chunks.append(chunk)
                                                accumulated_chars += len(chunk)
                                                self._emit_progress(
                                                    stream_progress_callback,
                                                    accumulated_chars,
                                                )
                                        elif update_kind in _IGNORED_SESSION_UPDATES:
                                            continue
                                        elif "tool" in update_kind.lower():
                                            send_cancel_best_effort()
                                            terminate_acp_process_tree(process, force=True)
                                            attach_stderr_preview()
                                            raise self._error(
                                                GenerationErrorCode.UNSUPPORTED_TOOL_CALLING,
                                                stage="execution",
                                                retryable=False,
                                                fallbackable=True,
                                                details={
                                                    **diagnostics,
                                                    "reason": "unexpected_acp_tool_call",
                                                    "session_update": redact_diagnostic_text(
                                                        update_kind, limit=120
                                                    ),
                                                },
                                            )
                                continue

                            # Response matching our in-flight request
                            if msg.get("id") == expected_id:
                                if "error" in msg and msg["error"] is not None:
                                    send_cancel_best_effort()
                                    terminate_acp_process_tree(process, force=True)
                                    stderr_text = attach_stderr_preview()
                                    raise self._rpc_response_error(
                                        rpc_error=msg["error"],
                                        stderr_text=stderr_text,
                                        acp_stage=method_name,
                                        diagnostics=diagnostics,
                                    )
                                result_obj = msg.get("result")
                                if not isinstance(result_obj, Mapping):
                                    send_cancel_best_effort()
                                    terminate_acp_process_tree(process, force=True)
                                    attach_stderr_preview()
                                    raise self._error(
                                        GenerationErrorCode.SCHEMA_VALIDATION_FAILED,
                                        stage="execution",
                                        retryable=False,
                                        fallbackable=True,
                                        details={
                                            **diagnostics,
                                            "reason": "invalid_acp_result_envelope",
                                            "acp_stage": method_name,
                                        },
                                    )
                                return dict(result_obj)

                    def call_rpc(
                        method_name: str,
                        params: Mapping[str, Any],
                        *,
                        initializing: bool = False,
                    ) -> Dict[str, Any]:
                        nonlocal next_rpc_id
                        next_rpc_id += 1
                        req_id = next_rpc_id
                        try:
                            send_json({
                                "jsonrpc": "2.0",
                                "id": req_id,
                                "method": method_name,
                                "params": dict(params),
                            })
                        except (BrokenPipeError, OSError) as exc:
                            stderr_text = attach_stderr_preview()
                            if (
                                initializing
                                and allow_flag_fallback
                                and _is_cli_contract_unsupported(stderr_text)
                            ):
                                terminate_acp_process_tree(process, force=True)
                                raise _AcpProtocolAttemptFallback() from exc
                            terminate_acp_process_tree(process, force=True)
                            raise self._eof_or_exit_error(
                                returncode=process.poll(),
                                stderr_text=stderr_text,
                                acp_stage=method_name,
                                diagnostics=diagnostics,
                            ) from exc
                        return wait_for_response(
                            req_id,
                            method_name=method_name,
                            initializing=initializing,
                        )

                    try:
                        init_res = call_rpc(
                            "initialize",
                            {
                                "protocolVersion": ACP_PROTOCOL_VERSION,
                                "clientCapabilities": {
                                    "fs": {"readTextFile": False, "writeTextFile": False},
                                    "terminal": False,
                                },
                                "clientInfo": {
                                    "name": "daily_stock_analysis",
                                    "version": "1.0.0",
                                },
                            },
                            initializing=True,
                        )
                        if image_blocks:
                            agent_caps = init_res.get("agentCapabilities")
                            prompt_caps = (
                                agent_caps.get("promptCapabilities")
                                if isinstance(agent_caps, Mapping)
                                else None
                            )
                            if isinstance(prompt_caps, Mapping) and prompt_caps.get("image") is False:
                                raise self._error(
                                    GenerationErrorCode.CAPABILITY_UNSUPPORTED,
                                    stage="execution",
                                    retryable=False,
                                    fallbackable=True,
                                    details={
                                        **diagnostics,
                                        "reason": "acp_vision_not_supported",
                                        "acp_stage": "initialize",
                                    },
                                )
                        self._emit_progress(stream_progress_callback, 1)

                        session_res = call_rpc(
                            "session/new",
                            {
                                "cwd": str(cwd_path),
                                "mcpServers": [],
                            },
                        )
                        session_id = str(session_res.get("sessionId") or "").strip()
                        if not session_id:
                            raise self._error(
                                GenerationErrorCode.SCHEMA_VALIDATION_FAILED,
                                stage="execution",
                                retryable=False,
                                fallbackable=True,
                                details={
                                    **diagnostics,
                                    "reason": "missing_session_id",
                                    "acp_stage": "session/new",
                                },
                            )

                        model_state = _parse_session_model_state(session_res)
                        resolved_model = model_state.current_model
                        if model_state.available_models:
                            diagnostics["available_models_count"] = len(model_state.available_models)

                        if configured_model:
                            matched_choice = model_state.match_requested_model(configured_model)
                            if matched_choice is None:
                                raise self._error(
                                    GenerationErrorCode.CAPABILITY_UNSUPPORTED,
                                    stage="configuration",
                                    retryable=False,
                                    fallbackable=True,
                                    details={
                                        **diagnostics,
                                        "field": self._preset.model_env_name or "GEMINI_ACP_MODEL",
                                        "reason": "model_not_available_in_acp",
                                        "requested_model": configured_model,
                                        "available_models": [
                                            redact_diagnostic_text(m, limit=80)
                                            for m in model_state.available_models[:25]
                                        ],
                                    },
                                )
                            if matched_choice.selection_mode == "set_config_option":
                                call_rpc(
                                    "session/set_config_option",
                                    {
                                        "sessionId": session_id,
                                        "configId": matched_choice.config_option_id,
                                        "value": matched_choice.wire_value,
                                    },
                                )
                            else:
                                call_rpc(
                                    "session/set_model",
                                    {
                                        "sessionId": session_id,
                                        "modelId": matched_choice.wire_value,
                                    },
                                )
                            resolved_model = matched_choice.wire_value

                        prompt_payload: List[Dict[str, Any]] = [
                            {"type": "text", "text": prompt_text},
                            *[dict(block) for block in image_blocks],
                        ]
                        prompt_res = call_rpc(
                            "session/prompt",
                            {
                                "sessionId": session_id,
                                "prompt": prompt_payload,
                            },
                        )
                        stop_reason = str(
                            prompt_res.get("stopReason") or prompt_res.get("stop_reason") or "end_turn"
                        ).strip().lower()
                        diagnostics["stop_reason"] = stop_reason or "end_turn"
                        if stop_reason == "max_tokens":
                            raise self._error(
                                GenerationErrorCode.SCHEMA_VALIDATION_FAILED,
                                stage="execution",
                                retryable=True,
                                fallbackable=True,
                                details={
                                    **diagnostics,
                                    "reason": "max_tokens_truncated",
                                    "stop_reason": stop_reason,
                                },
                            )
                        if stop_reason not in _ALLOWED_STOP_REASONS:
                            raise self._error(
                                GenerationErrorCode.CAPABILITY_UNSUPPORTED,
                                stage="execution",
                                retryable=False,
                                fallbackable=True,
                                details={
                                    **diagnostics,
                                    "reason": "unexpected_stop_reason",
                                    "stop_reason": redact_diagnostic_text(stop_reason, limit=80),
                                },
                            )
                    finally:
                        terminate_acp_process_tree(process, force=True)
                        reader.join(timeout=1.0)
                        attach_stderr_preview()

                    final_text = "".join(text_chunks).strip()
                    return final_text, resolved_model
        except _AcpProtocolAttemptFallback:
            raise
        except GenerationError:
            raise
        except CancelledError as exc:
            raise self._error(
                GenerationErrorCode.TIMEOUT,
                stage="execution",
                retryable=False,
                fallbackable=False,
                details={**diagnostics, "reason": "stock_analysis_cancelled"},
            ) from exc
        except OSError as exc:
            if _is_command_not_executable_error(exc):
                raise self._error(
                    GenerationErrorCode.COMMAND_NOT_EXECUTABLE,
                    stage="execution",
                    retryable=False,
                    fallbackable=True,
                    details={
                        **diagnostics,
                        "reason": "process_start_failed",
                        "error": redact_diagnostic_text(str(exc), limit=200),
                    },
                ) from exc
            raise self._error(
                GenerationErrorCode.UNKNOWN_BACKEND_ERROR,
                stage="execution",
                retryable=False,
                fallbackable=True,
                details={
                    **diagnostics,
                    "reason": "process_start_failed",
                    "error": redact_diagnostic_text(str(exc), limit=200),
                },
            ) from exc

    @staticmethod
    def _stdout_reader_worker(
        stdout_pipe: Optional[Any],
        event_queue: "queue.Queue[Tuple[str, Any]]",
        stdout_state: Dict[str, int],
        max_output_bytes: int,
    ) -> None:
        if stdout_pipe is None:
            event_queue.put(("eof", None))
            return
        try:
            while True:
                raw_line = stdout_pipe.readline(max_output_bytes + 1)
                if not raw_line:
                    event_queue.put(("eof", None))
                    return
                stdout_state["bytes"] += len(raw_line)
                if stdout_state["bytes"] > max_output_bytes:
                    event_queue.put(("overflow", stdout_state["bytes"]))
                    return
                stripped = raw_line.strip()
                if not stripped:
                    continue
                decoded = stripped.decode("utf-8", errors="replace")
                try:
                    parsed = json.loads(decoded)
                except json.JSONDecodeError as exc:
                    event_queue.put(("parse_error", decoded[:240], str(exc)))
                    return
                event_queue.put(("message", parsed))
        except Exception as exc:
            event_queue.put(("parse_error", "", str(exc)))

    def _prepare_isolated_workspace(self, cwd_path: Path, diagnostics: Dict[str, Any]) -> None:
        diagnostics["cwd_kind"] = "temporary"
        if self._preset.preset_id != GEMINI_ACP_BACKEND_ID:
            return
        gemini_dir = cwd_path / ".gemini"
        gemini_dir.mkdir(parents=True, exist_ok=True)
        settings_path = gemini_dir / "settings.json"
        settings_payload = {
            "coreTools": [],
            "mcpServers": {},
        }
        settings_path.write_text(
            json.dumps(settings_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        try:
            settings_path.chmod(0o600)
        except OSError:
            pass
        diagnostics["gemini_project_settings_hardened"] = True

    def _candidate_list(self) -> Tuple[AcpCommandCandidate, ...]:
        if self._preset.candidates:
            return self._preset.candidates
        return (
            AcpCommandCandidate(
                executable=self._preset.executable,
                acp_args=tuple(self._preset.acp_args),
                fallback_acp_args=tuple(self._preset.fallback_acp_args),
            ),
        )

    @staticmethod
    def _locate_executable(name: str) -> Optional[str]:
        found = shutil.which(name)
        if found or name != "agy":
            return found
        extra_dirs: List[str] = []
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            extra_dirs.append(str(Path(local_app_data) / "agy" / "bin"))
        extra_dirs.append(str(Path.home() / ".local" / "bin"))
        current_path = os.environ.get("PATH", "")
        augmented_path = os.pathsep.join([p for p in [current_path, *extra_dirs] if p])
        return shutil.which(name, path=augmented_path)

    def _resolve_executable(self) -> Tuple[str, AcpCommandCandidate, Dict[str, str]]:
        candidates = self._candidate_list()
        for candidate in candidates:
            tokens = [candidate.executable, *candidate.acp_args, *candidate.fallback_acp_args]
            unsafe = _first_unsafe_token(tokens)
            if unsafe:
                raise self._error(
                    GenerationErrorCode.UNSAFE_CONFIG,
                    stage="configuration",
                    retryable=False,
                    fallbackable=False,
                    details={"reason": "shell_metachar", "token_preview": unsafe},
                )

        first_not_executable: Optional[Tuple[str, AcpCommandCandidate]] = None
        for candidate in candidates:
            resolved = self._locate_executable(candidate.executable)
            if not resolved:
                continue
            if not os.access(resolved, os.X_OK):
                if first_not_executable is None:
                    first_not_executable = (resolved, candidate)
                continue
            return resolved, candidate, _executable_summary(resolved)

        if first_not_executable is not None:
            resolved, _cand = first_not_executable
            raise self._error(
                GenerationErrorCode.COMMAND_NOT_EXECUTABLE,
                stage="configuration",
                retryable=False,
                fallbackable=True,
                details={
                    "reason": "executable_not_executable",
                    "preset_id": self._preset.preset_id,
                    "executable": _executable_summary(resolved),
                },
            )

        raise self._error(
            GenerationErrorCode.COMMAND_NOT_FOUND,
            stage="configuration",
            retryable=False,
            fallbackable=True,
            details={
                "reason": "executable_not_found",
                "preset_id": self._preset.preset_id,
                "executable_basename": Path(self._preset.executable).name,
                "accepted_executables": [Path(c.executable).name for c in candidates],
            },
        )

    def _get_configured_model(self) -> str:
        if not self._preset.model_config_field:
            return ""
        model = str(getattr(self._config, self._preset.model_config_field, "") or "").strip()
        if not model:
            return ""
        unsafe = _first_unsafe_token([model])
        if unsafe or any(ch.isspace() for ch in model) or "$" in model:
            field_name = self._preset.model_env_name or "GEMINI_ACP_MODEL"
            raise self._error(
                GenerationErrorCode.UNSAFE_CONFIG,
                stage="configuration",
                retryable=False,
                fallbackable=False,
                details={
                    "reason": f"unsafe_{self._preset.model_config_field}",
                    "field": field_name,
                    "token_preview": unsafe or redact_diagnostic_text(model, limit=120),
                },
            )
        return model

    def _rpc_response_error(
        self,
        *,
        rpc_error: Any,
        stderr_text: str,
        acp_stage: str,
        diagnostics: Dict[str, Any],
    ) -> GenerationError:
        rpc_code: Optional[int] = None
        rpc_message = ""
        if isinstance(rpc_error, Mapping):
            raw_code = rpc_error.get("code")
            if isinstance(raw_code, int) and not isinstance(raw_code, bool):
                rpc_code = raw_code
            rpc_message = str(rpc_error.get("message") or "").strip()
            data_val = rpc_error.get("data")
            if data_val is not None:
                rpc_message = f"{rpc_message} {data_val}".strip()
        else:
            rpc_message = str(rpc_error or "").strip()

        combined = f"{rpc_message}\n{stderr_text}".lower()
        code = GenerationErrorCode.UNKNOWN_BACKEND_ERROR
        reason = "acp_rpc_error"
        retryable = False

        if (
            rpc_code == -32000
            or "auth" in combined
            or "login" in combined
            or "not authenticated" in combined
            or "unauthenticated" in combined
            or "sign in" in combined
        ):
            code = GenerationErrorCode.LOGIN_REQUIRED
            reason = "login_required"
        elif "permission" in combined or "approval" in combined or "approve" in combined:
            code = GenerationErrorCode.APPROVAL_REQUIRED
            reason = "approval_required"
        elif acp_stage in {"session/set_model", "session/set_config_option"} or (
            "model" in combined and ("not found" in combined or "invalid" in combined or "unsupported" in combined)
        ):
            code = GenerationErrorCode.CAPABILITY_UNSUPPORTED
            reason = "acp_model_rejected"
        elif rpc_code == -32601:
            code = GenerationErrorCode.CAPABILITY_UNSUPPORTED
            reason = "acp_method_unsupported"
        elif "rate limit" in combined or "429" in combined or "temporarily unavailable" in combined:
            retryable = True
            reason = "acp_transient_error"

        return self._error(
            code,
            stage="execution",
            retryable=retryable,
            fallbackable=True,
            details={
                **diagnostics,
                "reason": reason,
                "acp_stage": acp_stage,
                "rpc_code": rpc_code,
                "rpc_error": redact_diagnostic_text(rpc_message, limit=300),
            },
        )

    def _eof_or_exit_error(
        self,
        *,
        returncode: Optional[int],
        stderr_text: str,
        acp_stage: str,
        diagnostics: Dict[str, Any],
    ) -> GenerationError:
        combined = (stderr_text or "").lower()
        code = GenerationErrorCode.NON_ZERO_EXIT
        reason = "acp_process_terminated"
        if _is_cli_contract_unsupported(combined):
            code = GenerationErrorCode.CAPABILITY_UNSUPPORTED
            reason = "cli_contract_unsupported"
        elif "login" in combined or "authentication" in combined or "not authenticated" in combined:
            code = GenerationErrorCode.LOGIN_REQUIRED
            reason = "login_required"
        elif "approval" in combined or "permission" in combined:
            code = GenerationErrorCode.APPROVAL_REQUIRED
            reason = "approval_required"
        elif "tty" in combined or "interactive" in combined:
            code = GenerationErrorCode.INTERACTIVE_PROMPT_REQUIRED
            reason = "interactive_prompt_required"
        return self._error(
            code,
            stage="execution",
            retryable=False,
            fallbackable=True,
            details={
                **diagnostics,
                "reason": reason,
                "acp_stage": acp_stage,
                "returncode": returncode,
            },
        )

    def _error(
        self,
        error_code: GenerationErrorCode,
        *,
        stage: str,
        retryable: bool,
        fallbackable: bool,
        details: Dict[str, Any],
    ) -> GenerationError:
        return GenerationError(
            error_code=error_code,
            stage=stage,
            retryable=retryable,
            fallbackable=fallbackable,
            backend=self.backend_id,
            provider=self._preset.preset_id,
            details=details,
        )

    @staticmethod
    def _emit_progress(callback: Optional[Callable[[int], None]], value: int) -> None:
        if callback is None:
            return
        try:
            callback(value)
        except Exception:
            return
