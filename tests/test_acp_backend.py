# -*- coding: utf-8 -*-
"""Deterministic real-subprocess tests for the ACP generation backend."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from src.llm.acp_backend import (
    AcpAgentPreset,
    AcpGenerationBackend,
    build_acp_child_env,
    resolve_acp_preset,
)
from src.llm.backend_registry import GEMINI_ACP_BACKEND_ID
from src.llm.generation_backend import GenerationError, GenerationErrorCode


def _config(**overrides):
    defaults = {
        "generation_backend": GEMINI_ACP_BACKEND_ID,
        "generation_fallback_backend": "",
        "generation_backend_timeout_seconds": 5,
        "generation_backend_max_output_bytes": 1024 * 1024,
        "generation_backend_max_concurrency": 1,
        "local_cli_backend_max_concurrency": 1,
        "gemini_acp_model": "",
        "report_language": "zh",
    }
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _write_fake_acp_server(tmp_path: Path, body: str) -> str:
    script_path = tmp_path / "fake_acp_agent.py"
    script_path.write_text(body, encoding="utf-8")
    return str(script_path)


def _make_acp_backend(
    tmp_path: Path,
    server_body: str,
    *,
    acp_args: tuple[str, ...] = ("--acp",),
    fallback_acp_args: tuple[str, ...] = (),
    **config_overrides,
) -> AcpGenerationBackend:
    script = _write_fake_acp_server(tmp_path, server_body)
    preset = AcpAgentPreset(
        preset_id=GEMINI_ACP_BACKEND_ID,
        executable=sys.executable,
        acp_args=(script, *acp_args),
        fallback_acp_args=(script, *fallback_acp_args) if fallback_acp_args else (),
        display_name="Mock Gemini ACP",
        model_config_field="gemini_acp_model",
        model_env_name="GEMINI_ACP_MODEL",
    )
    return AcpGenerationBackend(_config(**config_overrides), preset=preset)


def test_acp_handshake_set_model_and_streaming_chunks_ignore_thoughts(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSyShouldNeverLeakIntoAcpProcess12345")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:7890")
    server = """
import json, os, pathlib, sys

assert "GEMINI_API_KEY" not in os.environ, "GEMINI_API_KEY leaked into ACP child"
assert os.environ.get("HTTPS_PROXY") == "http://127.0.0.1:7890"
settings_file = pathlib.Path.cwd() / ".gemini" / "settings.json"
assert settings_file.is_file(), "missing isolated .gemini/settings.json"
settings = json.loads(settings_file.read_text(encoding="utf-8"))
assert settings == {"coreTools": [], "mcpServers": {}}

selected_model = "gemini-default"
for raw in sys.stdin:
    msg = json.loads(raw)
    req_id = msg.get("id")
    method = msg.get("method")
    params = msg.get("params") or {}
    if method == "initialize":
        assert params["clientCapabilities"]["fs"]["readTextFile"] is False
        assert params["clientCapabilities"]["terminal"] is False
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": 1}}) + "\\n")
        sys.stdout.flush()
    elif method == "session/new":
        assert params["mcpServers"] == []
        sys.stdout.write(json.dumps({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "sessionId": "sess-carbon-1",
                "models": {
                    "currentModelId": "gemini-default",
                    "availableModels": [
                        {"modelId": "gemini-default", "name": "Default"},
                        {"modelId": "gemini-4-carbon", "name": "Gemini 4 Carbon"},
                    ],
                },
            },
        }) + "\\n")
        sys.stdout.flush()
    elif method == "session/set_model":
        selected_model = params["modelId"]
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"success": True}}) + "\\n")
        sys.stdout.flush()
    elif method == "session/prompt":
        prompt_text = params["prompt"][0]["text"]
        assert "SYSTEM_GUARD" in prompt_text
        assert "ANALYZE_600519" in prompt_text
        # Emit a thought chunk that must NOT pollute JSON output
        sys.stdout.write(json.dumps({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": "sess-carbon-1",
                "update": {
                    "sessionUpdate": "agent_thought_chunk",
                    "content": {"type": "text", "text": "THINKING_SHOULD_NOT_APPEAR"},
                },
            },
        }) + "\\n")
        for chunk in ('{"ok": ', 'true, "model": "', selected_model, '"}'):
            sys.stdout.write(json.dumps({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": "sess-carbon-1",
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": chunk},
                    },
                },
            }) + "\\n")
        sys.stdout.write(json.dumps({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"stopReason": "end_turn"},
        }) + "\\n")
        sys.stdout.flush()
"""
    progress_events: list[int] = []
    backend = _make_acp_backend(
        tmp_path,
        server,
        gemini_acp_model="gemini-4-carbon",
    )
    result = backend.generate(
        "ANALYZE_600519",
        {"temperature": 0.2},
        system_prompt="SYSTEM_GUARD",
        stream=True,
        stream_progress_callback=progress_events.append,
        response_validator=lambda text: json.loads(text),
    )

    assert json.loads(result.text) == {"ok": True, "model": "gemini-4-carbon"}
    assert "THINKING_SHOULD_NOT_APPEAR" not in result.text
    assert result.backend == "gemini_acp"
    assert result.provider == "gemini_acp"
    assert result.model == "gemini_acp/gemini-4-carbon"
    assert progress_events[0] == 0
    assert progress_events[-1] == len(result.text)


def test_acp_supports_stabilized_config_options_model_switching(tmp_path) -> None:
    server = """
import json, sys

chosen = "auto"
for raw in sys.stdin:
    msg = json.loads(raw)
    req_id = msg.get("id")
    method = msg.get("method")
    params = msg.get("params") or {}
    if method == "initialize":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": 1}}) + "\\n")
        sys.stdout.flush()
    elif method == "session/new":
        sys.stdout.write(json.dumps({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "sessionId": "sess-cfg-1",
                "configOptions": [
                    {
                        "id": "model",
                        "category": "model",
                        "currentValue": "auto",
                        "options": [
                            {"value": "auto", "name": "Auto"},
                            {"value": "gemini-4-carbon", "name": "Carbon"},
                        ],
                    }
                ],
            },
        }) + "\\n")
        sys.stdout.flush()
    elif method == "session/set_config_option":
        assert params["configId"] == "model"
        chosen = params["value"]
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"configOptions": []}}) + "\\n")
        sys.stdout.flush()
    elif method == "session/prompt":
        sys.stdout.write(json.dumps({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": "sess-cfg-1",
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": f"USED:{chosen}"},
                },
            },
        }) + "\\n")
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}}) + "\\n")
        sys.stdout.flush()
"""
    backend = _make_acp_backend(tmp_path, server, gemini_acp_model="gemini-4-carbon")
    result = backend.generate("ping", {})

    assert result.text == "USED:gemini-4-carbon"
    assert result.model == "gemini_acp/gemini-4-carbon"


def test_acp_supports_dual_agy_models_and_config_options_payload(tmp_path) -> None:
    server = """
import json, sys

chosen = ""
for raw in sys.stdin:
    msg = json.loads(raw)
    req_id = msg.get("id")
    method = msg.get("method")
    params = msg.get("params") or {}
    if method == "initialize":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": 1}}) + "\\n")
        sys.stdout.flush()
    elif method == "session/new":
        sys.stdout.write(json.dumps({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "sessionId": "sess-agy-dual",
                "models": {
                    "currentModelId": "gemini-4-neon-high",
                    "availableModels": [
                        {"modelId": "gemini-4-carbon-high", "name": "Gemini 4 Carbon (High)"},
                        {"modelId": "gemini-4-carbon-medium", "name": "Gemini 4 Carbon (Medium)"},
                    ],
                },
                "configOptions": [
                    {
                        "id": "model",
                        "category": "model",
                        "currentValue": "gemini-4-neon",
                        "options": [
                            {"value": "gemini-4-carbon", "name": "Gemini 4 Carbon"},
                        ],
                    }
                ],
            },
        }) + "\\n")
        sys.stdout.flush()
    elif method == "session/set_model":
        chosen = f"set_model:{params['modelId']}"
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {}}) + "\\n")
        sys.stdout.flush()
    elif method == "session/set_config_option":
        chosen = f"set_config_option:{params['value']}"
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {}}) + "\\n")
        sys.stdout.flush()
    elif method == "session/prompt":
        sys.stdout.write(json.dumps({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": "sess-agy-dual",
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": chosen},
                },
            },
        }) + "\\n")
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}}) + "\\n")
        sys.stdout.flush()
"""
    effort_backend = _make_acp_backend(tmp_path, server, gemini_acp_model="gemini-4-carbon-high")
    assert effort_backend.generate("ping", {}).text == "set_model:gemini-4-carbon-high"

    base_backend = _make_acp_backend(tmp_path, server, gemini_acp_model="gemini-4-carbon")
    assert base_backend.generate("ping", {}).text == "set_config_option:gemini-4-carbon"


def test_acp_rejects_unavailable_explicit_model_without_silent_downgrade(tmp_path) -> None:
    server = """
import json, sys

for raw in sys.stdin:
    msg = json.loads(raw)
    req_id = msg.get("id")
    method = msg.get("method")
    if method == "initialize":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": 1}}) + "\\n")
        sys.stdout.flush()
    elif method == "session/new":
        sys.stdout.write(json.dumps({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "sessionId": "sess-no-carbon",
                "models": {
                    "currentModelId": "gemini-2.5-flash",
                    "availableModels": [{"modelId": "gemini-2.5-flash", "name": "Flash"}],
                },
            },
        }) + "\\n")
        sys.stdout.flush()
"""
    backend = _make_acp_backend(tmp_path, server, gemini_acp_model="gemini-4-carbon")

    with pytest.raises(GenerationError) as exc_info:
        backend.generate("ping", {})

    err = exc_info.value
    assert err.error_code is GenerationErrorCode.CAPABILITY_UNSUPPORTED
    assert err.fallbackable is True
    assert err.details["reason"] == "model_not_available_in_acp"
    assert err.details["requested_model"] == "gemini-4-carbon"
    assert err.details["available_models"] == ["gemini-2.5-flash"]


def test_acp_maps_auth_required_rpc_error_to_login_required(tmp_path) -> None:
    server = """
import json, sys

for raw in sys.stdin:
    msg = json.loads(raw)
    req_id = msg.get("id")
    method = msg.get("method")
    if method == "initialize":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": 1}}) + "\\n")
        sys.stdout.flush()
    elif method == "session/new":
        sys.stdout.write(json.dumps({
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32000, "message": "Authentication required"},
        }) + "\\n")
        sys.stdout.flush()
"""
    backend = _make_acp_backend(tmp_path, server)

    with pytest.raises(GenerationError) as exc_info:
        backend.generate("ping", {})

    assert exc_info.value.error_code is GenerationErrorCode.LOGIN_REQUIRED
    assert exc_info.value.fallbackable is True


def test_acp_immediately_cancels_permission_request_without_hanging(tmp_path) -> None:
    server = """
import json, sys

for raw in sys.stdin:
    msg = json.loads(raw)
    req_id = msg.get("id")
    method = msg.get("method")
    if method == "initialize":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": 1}}) + "\\n")
        sys.stdout.flush()
    elif method == "session/new":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"sessionId": "sess-perm"}}) + "\\n")
        sys.stdout.flush()
    elif method == "session/prompt":
        # Agent asks client for shell permission instead of generating text
        sys.stdout.write(json.dumps({
            "jsonrpc": "2.0",
            "id": 99,
            "method": "session/request_permission",
            "params": {"sessionId": "sess-perm", "options": []},
        }) + "\\n")
        sys.stdout.flush()
"""
    backend = _make_acp_backend(tmp_path, server, generation_backend_timeout_seconds=10)

    with pytest.raises(GenerationError) as exc_info:
        backend.generate("ping", {})

    assert exc_info.value.error_code is GenerationErrorCode.APPROVAL_REQUIRED
    assert exc_info.value.details["reason"] == "acp_permission_requested"


def test_acp_falls_back_to_experimental_flag_when_primary_flag_unsupported(tmp_path) -> None:
    server = """
import json, sys

if "--acp" in sys.argv:
    sys.stderr.write("error: unknown option '--acp'\\n")
    sys.stderr.flush()
    sys.exit(2)

assert "--experimental-acp" in sys.argv
for raw in sys.stdin:
    msg = json.loads(raw)
    req_id = msg.get("id")
    method = msg.get("method")
    if method == "initialize":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": 1}}) + "\\n")
        sys.stdout.flush()
    elif method == "session/new":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"sessionId": "sess-exp"}}) + "\\n")
        sys.stdout.flush()
    elif method == "session/prompt":
        sys.stdout.write(json.dumps({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": "sess-exp",
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": "DSA_FALLBACK_FLAG_OK"},
                },
            },
        }) + "\\n")
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}}) + "\\n")
        sys.stdout.flush()
"""
    backend = _make_acp_backend(
        tmp_path,
        server,
        acp_args=("--acp",),
        fallback_acp_args=("--experimental-acp",),
    )
    result = backend.generate("ping", {})

    assert result.text == "DSA_FALLBACK_FLAG_OK"
    assert result.diagnostics["contract_args"][-1] == "--experimental-acp"


def test_acp_enforces_max_output_bytes_and_timeout(tmp_path) -> None:
    overflow_server = """
import json, sys

for raw in sys.stdin:
    msg = json.loads(raw)
    req_id = msg.get("id")
    method = msg.get("method")
    if method == "initialize":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": 1}}) + "\\n")
        sys.stdout.flush()
    elif method == "session/new":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"sessionId": "s1"}}) + "\\n")
        sys.stdout.flush()
    elif method == "session/prompt":
        sys.stdout.write(json.dumps({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": "s1",
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": "X" * 4096},
                },
            },
        }) + "\\n")
        sys.stdout.flush()
"""
    overflow_backend = _make_acp_backend(
        tmp_path,
        overflow_server,
        generation_backend_max_output_bytes=512,
    )
    with pytest.raises(GenerationError) as exc_info:
        overflow_backend.generate("ping", {})
    assert exc_info.value.error_code is GenerationErrorCode.OUTPUT_TOO_LARGE

    hang_server = "import time\ntime.sleep(30)\n"
    hang_backend = _make_acp_backend(
        tmp_path,
        hang_server,
        generation_backend_timeout_seconds=1,
    )
    with pytest.raises(GenerationError) as timeout_exc:
        hang_backend.generate("ping", {})
    assert timeout_exc.value.error_code is GenerationErrorCode.TIMEOUT


def test_build_acp_child_env_strips_credentials_in_proxy_and_api_keys() -> None:
    env = build_acp_child_env({
        "PATH": "/usr/bin",
        "HOME": "/home/tester",
        "GEMINI_API_KEY": "AIzaSecret",
        "GOOGLE_API_KEY": "AIzaGoogleSecret",
        "HTTPS_PROXY": "http://127.0.0.1:7890",
        "HTTP_PROXY": "http://user:pass@127.0.0.1:7890",
        "NO_PROXY": "localhost,127.0.0.1",
    })
    assert env["PATH"] == "/usr/bin"
    assert env["HTTPS_PROXY"] == "http://127.0.0.1:7890"
    assert env["NO_PROXY"] == "localhost,127.0.0.1"
    assert "HTTP_PROXY" not in env
    assert "GEMINI_API_KEY" not in env
    assert "GOOGLE_API_KEY" not in env


def test_status_service_and_doctor_support_gemini_acp() -> None:
    from src.services.doctor_service import run_doctor_diagnostics
    from src.services.generation_backend_status_service import GenerationBackendStatusService

    service = GenerationBackendStatusService(
        effective_map={
            "GENERATION_BACKEND": "gemini_acp",
            "GENERATION_FALLBACK_BACKEND": "litellm",
            "GEMINI_ACP_MODEL": "gemini-4-carbon",
            "LITELLM_MODEL": "openai/gpt-6.1-sol",
            "OPENAI_API_KEY": "sk-fallback-secret",
        }
    )
    with patch("src.llm.acp_backend.shutil.which", return_value="/usr/local/bin/gemini"), \
         patch("src.llm.acp_backend.os.access", return_value=True):
        status = service.get_status()

    primary = status["primary"]
    assert primary["backend_id"] == "gemini_acp"
    assert primary["backend_type"] == "local_cli"
    assert primary["available"] is True
    assert primary["supports_stream"] is True
    assert primary["supports_tools"] is False
    assert status["fallback_backend_id"] == "litellm"

    with pytest.raises(GenerationError):
        resolve_acp_preset("unknown_preset")

    from src.config import Config

    cfg = Config(
        generation_backend="gemini_acp",
        gemini_acp_model="gemini-4-carbon",
        stock_list=["600519"],
    )
    with patch("src.llm.acp_backend.shutil.which", return_value=None):
        report = run_doctor_diagnostics(cfg)
    assert report["checks"]["llm"]["generation_backend"] == "gemini_acp"
    assert report["checks"]["llm"]["status"] == "error"
