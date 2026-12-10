"""No paid call nobody asked for (Flow 2b0095a2; BACKENDS.md notes 1-7). Every vendor call is stubbed: nothing here
reaches a network."""
import asyncio
import inspect
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import llm_stream as L  # noqa: E402
import mcp_cloud_chat as M  # noqa: E402


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.setattr(M, "CONFIG", {})
    monkeypatch.setattr(M, "_cache", {})
    for k in ("CCA_WARMUP", "CCA_RATE_LIMIT_FALLBACK"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(M, "add_message", lambda *a, **k: None)


# ── note 1: the warm-up is off unless asked ──
def test_warmup_is_off_by_default():
    assert M._warmup_enabled() is False


@pytest.mark.parametrize("how", ["env", "config"])
def test_warmup_on_only_when_asked(monkeypatch, how):
    if how == "env":
        monkeypatch.setenv("CCA_WARMUP", "1")
    else:
        monkeypatch.setattr(M, "CONFIG", {"warmup": True})
    assert M._warmup_enabled() is True


def test_main_starts_the_warmup_only_behind_the_switch():
    src = inspect.getsource(M.main)
    assert "if _warmup_enabled():" in src and src.index("if _warmup_enabled():") < src.index("asyncio.create_task(_warmup())")


# ── note 3: no automatic second paid call on a 429 ──
def _fake_llm(calls):
    async def call_llm(client, messages, progress_token, model_override=None, model_type_override=None):
        calls.append(model_override)
        if model_override is None:
            return "Rate Limit hit, please wait", {}, 0
        return "answer from the fallback", {}, 1
    return call_llm


def test_a_429_is_returned_not_retried_on_another_paid_model(monkeypatch):
    calls = []
    monkeypatch.setattr(M, "call_llm", _fake_llm(calls))
    resp, _, _ = asyncio.run(M.chat(None, "hi", cached_history=[]))
    assert calls == [None] and "Rate Limit hit" in resp


def test_a_named_fallback_is_used_only_when_configured(monkeypatch):
    calls = []
    monkeypatch.setattr(M, "call_llm", _fake_llm(calls))
    monkeypatch.setattr(M, "CONFIG", {"rate_limit_fallback": "Some-Model"})
    resp, _, _ = asyncio.run(M.chat(None, "hi", cached_history=[]))
    assert calls == [None, "Some-Model"] and "answer from the fallback" in resp


# ── note 2: scan probes only on probe=true ──
def _scan_stubs(monkeypatch, probes):
    monkeypatch.setattr(M, "_get_all_azure_endpoints", lambda: [{"endpoint": "https://x.example", "api_key": "k"}])
    monkeypatch.setattr(M, "_cli_available", lambda name: False)

    async def fake_test(client, name, mtype, *a, **k):
        probes.append((name, mtype))
        return "ok", {}, 1
    monkeypatch.setattr(M, "_test_model", fake_test)


def test_scan_calls_no_model_by_default(monkeypatch):
    probes = []
    _scan_stubs(monkeypatch, probes)
    out = asyncio.run(M._handle_scan(None, None))
    assert probes == [] and "Probes off: no model was called" in out


def test_scan_probes_only_with_probe_true(monkeypatch):
    probes = []
    _scan_stubs(monkeypatch, probes)
    asyncio.run(M._handle_scan(None, None, probe=True))
    assert len(probes) >= len(M.AZURE_SERVERLESS)


def test_the_scan_tool_passes_probe_through():
    assert '"probe": {"type": "boolean", "default": False}' in inspect.getsource(M) and \
        'probe=bool(args.get("probe", False))' in inspect.getsource(M._run_tool)


# ── note 4: Claude is never probed off Foundry ──
@pytest.mark.parametrize("mtype", ["bedrock", "digitalocean", "puter"])
def test_claude_is_never_probed_off_foundry(monkeypatch, mtype):
    async def boom(*a, **k):
        raise AssertionError("a vendor was called")
    monkeypatch.setattr(M, "call_bedrock", boom)
    resp, _, _ = asyncio.run(M._test_model(None, "claude-opus-4.6", mtype))
    assert resp.startswith("Skipped: Claude runs on Foundry only")


# ── note 5: a library provider never borrows the shared api_key (the Azure key) ──
MSGS = [{"role": "user", "content": "hi"}]


@pytest.mark.parametrize("provider", ["anthropic", "openai", "digitalocean"])
def test_the_azure_key_is_never_sent_to_another_vendor(provider):
    with pytest.raises(L.LLMStreamError):
        L._build_request(provider, "m", MSGS, None, {"api_key": "AZURE-KEY"})


@pytest.mark.parametrize("provider,own", [("anthropic", "anthropic_api_key"), ("openai", "openai_api_key"),
                                          ("digitalocean", "do_api_key")])
def test_each_vendor_uses_its_own_key(provider, own):
    url, headers, _ = L._build_request(provider, "m", MSGS, None, {"api_key": "AZURE-KEY", own: "OWN-KEY"})
    assert "AZURE-KEY" not in str(headers) and "OWN-KEY" in str(headers)


# ── note 6: the Gemini key never travels in the URL ──
def test_the_gemini_key_is_a_header_not_a_query_parameter():
    url, headers, _ = L._build_request("google", "gemini-x", MSGS, None, {"google_api_key": "G-KEY"})
    assert "G-KEY" not in url and "key=" not in url and headers.get("x-goog-api-key") == "G-KEY"
