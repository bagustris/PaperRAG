"""Tests for the llm module — backend routing logic (no live Ollama or llama-server needed)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from paperrag.config import LLMConfig
from paperrag.llm import (
    _build_messages,
    _build_prompt,
    _cleanup_llama_servers,
    _get_followup_system_prompt,
    _is_gguf_model,
    _is_hf_model,
    _is_llama_backend,
    _sanitize_stream,
    _strip_trailing_source_footers,
    _llama_server_clients,
    _llama_server_procs,
    _resolve_model_path,
    describe_llm_error,
    generate_answer,
    stream_answer,
)


# ---------------------------------------------------------------------------
# _is_gguf_model
# ---------------------------------------------------------------------------


def test_is_gguf_model_with_gguf_extension():
    assert _is_gguf_model("model.gguf") is True


def test_is_gguf_model_with_gguf_uppercase():
    assert _is_gguf_model("/path/to/Model.GGUF") is True


def test_is_gguf_model_with_ollama_name():
    assert _is_gguf_model("qwen2.5:1.5b") is False


def test_is_gguf_model_with_bare_name():
    assert _is_gguf_model("llama3") is False


# ---------------------------------------------------------------------------
# _is_hf_model
# ---------------------------------------------------------------------------


def test_is_hf_model_valid_repo():
    assert _is_hf_model("Qwen/Qwen3-1.7B-GGUF") is True


def test_is_hf_model_valid_repo_with_org():
    assert _is_hf_model("microsoft/phi-3-mini-4k-instruct-gguf") is True


def test_is_hf_model_local_absolute_path():
    assert _is_hf_model("/local/path/model.gguf") is False


def test_is_hf_model_local_relative_path():
    assert _is_hf_model("./model.gguf") is False


def test_is_hf_model_tilde_path():
    assert _is_hf_model("~/models/model.gguf") is False


def test_is_hf_model_ollama_name():
    assert _is_hf_model("qwen2.5:1.5b") is False


def test_is_hf_model_bare_name():
    assert _is_hf_model("llama3") is False


def test_is_hf_model_ollama_namespaced():
    """Ollama library/model:tag format must NOT be treated as a HF repo ID."""
    assert _is_hf_model("library/llama3:latest") is False


def test_is_hf_model_relative_parent_path():
    """Relative parent paths like ../parent/child must NOT be treated as HF repo IDs."""
    assert _is_hf_model("../parent/child") is False


# ---------------------------------------------------------------------------
# _is_llama_backend
# ---------------------------------------------------------------------------


def test_is_llama_backend_local_gguf():
    assert _is_llama_backend("/path/to/model.gguf") is True


def test_is_llama_backend_hf_repo():
    assert _is_llama_backend("Qwen/Qwen3-1.7B-GGUF") is True


def test_is_llama_backend_ollama_model():
    assert _is_llama_backend("qwen2.5:1.5b") is False


def test_is_llama_backend_bare_ollama():
    assert _is_llama_backend("llama3") is False


# ---------------------------------------------------------------------------
# _build_messages
# ---------------------------------------------------------------------------


def test_build_messages_structure():
    prompt = "You are a research assistant."
    msgs = _build_messages("What is X?", ["Some context about X."], "llama3", prompt)
    assert len(msgs) == 2
    assert msgs[0]["role"] == "system"
    assert msgs[0]["content"] == prompt
    assert msgs[1]["role"] == "user"
    assert "What is X?" in msgs[1]["content"]


def test_build_messages_qwen3_no_think():
    msgs = _build_messages("Q?", ["ctx"], "qwen3:1.7b", "System")
    assert msgs[1]["content"].endswith("/no_think")


def test_build_messages_non_qwen3_no_trailing_no_think():
    msgs = _build_messages("Q?", ["ctx"], "llama3", "System")
    assert not msgs[1]["content"].endswith("/no_think")


def test_build_messages_custom_prompt():
    custom = "You are a pirate."
    msgs = _build_messages("Q?", ["ctx"], "llama3", custom)
    assert msgs[0]["content"] == custom



# ---------------------------------------------------------------------------
# _resolve_model_path
# ---------------------------------------------------------------------------


def test_resolve_model_path_local_gguf(tmp_path):
    model = tmp_path / "model.gguf"
    model.write_bytes(b"fake gguf")
    assert _resolve_model_path(str(model)) == str(model)


def test_resolve_model_path_local_gguf_missing():
    with pytest.raises(FileNotFoundError, match="GGUF model file not found"):
        _resolve_model_path("/nonexistent/path/model.gguf")


def test_resolve_model_path_hf_model_mocked():
    """_resolve_model_path delegates to _download_hf_gguf for HF repo IDs."""
    with patch("paperrag.llm._download_hf_gguf", return_value="/cache/model.gguf") as mock_dl:
        result = _resolve_model_path("Qwen/Qwen3-1.7B-GGUF")
    assert result == "/cache/model.gguf"
    mock_dl.assert_called_once_with("Qwen/Qwen3-1.7B-GGUF")


# ---------------------------------------------------------------------------
# generate_answer — no context
# ---------------------------------------------------------------------------


def test_generate_answer_no_context():
    result = generate_answer("Q?", [])
    assert result == "No context available to answer the question."


def test_stream_answer_no_context():
    chunks = list(stream_answer("Q?", []))
    assert chunks == ["No context available to answer the question."]


def test_strip_trailing_source_footers_removes_footer_lines_only():
    text = "Answer sentence [1].\n\nSource: [1]\nSource: [2]\n"
    assert _strip_trailing_source_footers(text) == "Answer sentence [1]."


def test_strip_trailing_source_footers_keeps_inline_source_word():
    text = "The source separation method improves SER [1]."
    assert _strip_trailing_source_footers(text) == text


def test_sanitize_stream_removes_trailing_source_footer():
    chunks = ["Answer text [1].\n", "\nSource: [1]\n", "Source: [2]\n"]
    assert list(_sanitize_stream(iter(chunks))) == ["Answer text [1]."]


def test_cleanup_llama_servers_swallows_keyboard_interrupt():
    fake_proc = MagicMock()
    fake_proc.poll.side_effect = [None, None]
    fake_proc.wait.side_effect = KeyboardInterrupt()

    original_procs = dict(_llama_server_procs)
    try:
        _llama_server_procs.clear()
        _llama_server_procs[("model.gguf", 2048, 0, 4)] = fake_proc
        _cleanup_llama_servers()
    finally:
        _llama_server_procs.clear()
        _llama_server_procs.update(original_procs)

    fake_proc.terminate.assert_called_once()
    fake_proc.kill.assert_called_once()


# ---------------------------------------------------------------------------
# generate_answer — llama-server path (mocked)
# ---------------------------------------------------------------------------


def test_generate_answer_llama_server_mocked(tmp_path):
    """generate_answer routes GGUF models through _get_or_start_llama_server."""
    model_file = tmp_path / "model.gguf"
    model_file.write_bytes(b"fake gguf")

    cfg = LLMConfig(model_name=str(model_file))

    fake_response = MagicMock()
    fake_response.choices[0].message.content = "  answer text  "

    fake_client = MagicMock()
    fake_client.chat.completions.create.return_value = fake_response

    with patch("paperrag.llm._get_or_start_llama_server", return_value=fake_client) as mock_start:
        result = generate_answer("What?", ["some context"], cfg)

    assert result == "answer text"
    mock_start.assert_called_once_with(str(model_file), cfg.ctx_size, cfg.n_gpu_layers, cfg.n_threads)


def test_generate_answer_hf_model_mocked():
    """generate_answer downloads HF models then routes through llama-server."""
    cfg = LLMConfig(model_name="Qwen/Qwen3-1.7B-GGUF")

    fake_response = MagicMock()
    fake_response.choices[0].message.content = "hf answer"

    fake_client = MagicMock()
    fake_client.chat.completions.create.return_value = fake_response

    with patch("paperrag.llm._resolve_model_path", return_value="/cache/model.gguf") as mock_res:
        with patch("paperrag.llm._get_or_start_llama_server", return_value=fake_client):
            result = generate_answer("What?", ["ctx"], cfg)

    assert result == "hf answer"
    mock_res.assert_called_once_with("Qwen/Qwen3-1.7B-GGUF")


def test_stream_answer_llama_server_mocked(tmp_path):
    """stream_answer yields tokens from llama-server via OpenAI streaming."""
    model_file = tmp_path / "model.gguf"
    model_file.write_bytes(b"fake gguf")

    cfg = LLMConfig(model_name=str(model_file))

    chunk1 = MagicMock()
    chunk1.choices[0].delta.content = "Hello"
    chunk2 = MagicMock()
    chunk2.choices[0].delta.content = " world"

    fake_client = MagicMock()
    fake_client.chat.completions.create.return_value = iter([chunk1, chunk2])

    with patch("paperrag.llm._get_or_start_llama_server", return_value=fake_client):
        chunks = list(stream_answer("What?", ["ctx"], cfg))

    assert chunks == ["Hello world"]


def test_generate_answer_gguf_file_not_found():
    cfg = LLMConfig(model_name="/nonexistent/model.gguf")
    with pytest.raises(FileNotFoundError):
        generate_answer("Q?", ["context"], cfg)


def test_generate_answer_hf_missing_package():
    """ImportError for huggingface-hub is propagated clearly."""
    cfg = LLMConfig(model_name="Qwen/Qwen3-1.7B-GGUF")
    with patch(
        "paperrag.llm._resolve_model_path",
        side_effect=ImportError("huggingface-hub is required"),
    ):
        with pytest.raises(ImportError, match="huggingface-hub"):
            generate_answer("Q?", ["context"], cfg)


# ---------------------------------------------------------------------------
# describe_llm_error
# ---------------------------------------------------------------------------


def test_describe_llm_error_gguf_file_not_found():
    exc = FileNotFoundError("GGUF model file not found: /x/y.gguf")
    msg, hint = describe_llm_error(exc, "/x/y.gguf")
    assert "not found" in msg
    assert hint is None


def test_describe_llm_error_llama_server_not_found():
    exc = FileNotFoundError("llama-server not found. Install with: brew install llama-cpp")
    msg, hint = describe_llm_error(exc, "/x/y.gguf")
    assert hint == "brew install llama-cpp"


def test_describe_llm_error_hf_import_error():
    exc = ImportError("huggingface-hub is required to download HuggingFace models.")
    msg, hint = describe_llm_error(exc, "Qwen/Qwen3-1.7B-GGUF")
    assert hint == "uv pip install huggingface-hub"


def test_describe_llm_error_llama_server_runtime():
    exc = RuntimeError("llama-server failed to start on port 12345")
    msg, hint = describe_llm_error(exc, "model.gguf")
    assert hint == "brew install llama-cpp"


def test_describe_llm_error_gguf_generic():
    exc = RuntimeError("some other failure")
    msg, hint = describe_llm_error(exc, "model.gguf")
    assert "llama.cpp error" in msg
    assert hint is None


def test_describe_llm_error_ollama_generic():
    exc = RuntimeError("connection refused")
    msg, hint = describe_llm_error(exc, "qwen2.5:1.5b")
    assert "LLM error" in msg
    assert hint is None


# ---------------------------------------------------------------------------
# Conversation history support
# ---------------------------------------------------------------------------


def test_build_messages_with_conversation_history():
    """Conversation history should be inserted between system prompt and user message."""
    history = [
        {"role": "user", "content": "What is speech chain?"},
        {"role": "assistant", "content": "Speech chain is a method of voice conversion."},
    ]
    msgs = _build_messages(
        "What is the remaining problem?",
        ["ctx"],
        "llama3",
        "System",
        conversation_history=history,
    )
    assert len(msgs) == 4
    assert msgs[0]["role"] == "system"
    assert msgs[1] == history[0]
    assert msgs[2] == history[1]
    assert msgs[3]["role"] == "user"
    # Ensure the question is present in the final user message
    assert "remaining problem" in msgs[3]["content"]
    # Ensure retrieval context is still embedded when conversation history is present
    assert "ctx" in msgs[3]["content"]


def test_build_messages_without_conversation_history():
    """Without history, messages should be system + user only (backward compatible)."""
    msgs = _build_messages("Q?", ["ctx"], "llama3", "System", conversation_history=None)
    assert len(msgs) == 2
    assert msgs[0]["role"] == "system"
    assert msgs[1]["role"] == "user"


def test_build_messages_empty_conversation_history():
    """Empty history list should behave the same as None."""
    msgs = _build_messages("Q?", ["ctx"], "llama3", "System", conversation_history=[])
    assert len(msgs) == 2


def test_get_followup_system_prompt_uses_config():
    """Follow-up system prompt should derive from the user's configured system_prompt."""
    config = LLMConfig(system_prompt="You are a pirate. Respond in pirate speak.")
    prompt = _get_followup_system_prompt(config)
    # Should contain the user's custom prompt
    assert "pirate" in prompt
    # Should also contain the follow-up instruction suffix
    assert "follow-up" in prompt.lower()


def test_stream_followup_no_history():
    """stream_followup with empty history should yield a message about missing history."""
    from paperrag.llm import stream_followup
    result = list(stream_followup("follow-up question", []))
    assert len(result) == 1
    assert "No conversation history" in result[0]


def test_stream_followup_with_history_ollama():
    """stream_followup with non-empty history should build correct messages and stream via Ollama."""
    from paperrag.llm import stream_followup, _get_followup_system_prompt

    config = LLMConfig(model_name="qwen2.5:1.5b")
    history = [
        {"role": "user", "content": "What is speech chain?"},
        {"role": "assistant", "content": "Speech chain is a VC method."},
    ]

    # Mock the OpenAI client
    mock_chunk = MagicMock()
    mock_chunk.choices = [MagicMock()]
    mock_chunk.choices[0].delta.content = "The remaining problem is..."

    mock_response = [mock_chunk]
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = mock_response

    with patch("paperrag.llm._client_cache", mock_client):
        result = list(stream_followup("What is the remaining problem?", history, config=config))

    # Verify the client was called with correct message structure
    call_kwargs = mock_client.chat.completions.create.call_args
    messages = call_kwargs.kwargs["messages"] if "messages" in call_kwargs.kwargs else call_kwargs[1]["messages"]

    # Should be: system + history (2 msgs) + user question = 4 messages
    assert len(messages) == 4
    assert messages[0]["role"] == "system"
    # System prompt should derive from config's system_prompt
    assert config.system_prompt in messages[0]["content"]
    assert messages[1] == history[0]
    assert messages[2] == history[1]
    assert messages[3]["role"] == "user"
    assert "remaining problem" in messages[3]["content"]


def test_stream_followup_with_history_qwen_no_think():
    """stream_followup should append /no_think for Qwen3 models when think=False."""
    from paperrag.llm import stream_followup

    config = LLMConfig(model_name="Qwen3-1.7B:latest", think=False)
    history = [
        {"role": "user", "content": "What is X?"},
        {"role": "assistant", "content": "X is Y."},
    ]

    mock_chunk = MagicMock()
    mock_chunk.choices = [MagicMock()]
    mock_chunk.choices[0].delta.content = "Answer"
    mock_response = [mock_chunk]
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = mock_response

    with patch("paperrag.llm._client_cache", mock_client):
        list(stream_followup("Follow-up?", history, config=config))

    call_kwargs = mock_client.chat.completions.create.call_args
    messages = call_kwargs.kwargs["messages"] if "messages" in call_kwargs.kwargs else call_kwargs[1]["messages"]
    # The user message should contain /no_think
    assert "/no_think" in messages[-1]["content"]


def test_llama_server_that_exits_is_reported_at_once(tmp_path, monkeypatch):
    import time

    from paperrag import llm

    server = tmp_path / "llama-server"
    server.write_text("#!/bin/sh\nexit 3\n")
    server.chmod(0o755)
    monkeypatch.setattr(llm, "_find_llama_server_binary", lambda: str(server))
    start = time.monotonic()
    with pytest.raises(RuntimeError, match="exited with code 3"):
        llm._get_or_start_llama_server("model.gguf", 512, 0)
    assert time.monotonic() - start < 30
