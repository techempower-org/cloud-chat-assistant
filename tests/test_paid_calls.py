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


class FakeResp:
    status_code = 200
    text = ""

    def json(self):
        return {"choices": [{"message": {"content": "hi"}}], "usage": {}}


class FakeClient:
    """Records every request a probe or warm-up would send; nothing reaches a network."""
    def __init__(self):
        self.posts = []

    async def post(self, url, json=None, headers=None, timeout=None, **k):
        self.posts.append((url, (json or {}).get("model", "")))
        return FakeResp()


def _warm(monkeypatch, config, env=None):
    monkeypatch.setattr(M, "CONFIG", config)
    if env:
        monkeypatch.setenv("CCA_WARMUP", env)
    client = FakeClient()

    async def run():
        task = M._start_warmup(client)
        if task:
            await task
        return task
    return asyncio.run(run()), client


def test_startup_sends_no_warmup_by_default(monkeypatch):
    task, client = _warm(monkeypatch, {"api_key": "k", "endpoint": "https://x.example", "deployment": "d"})
    assert task is None and client.posts == []


def test_startup_sends_one_warmup_when_asked(monkeypatch):
    task, client = _warm(monkeypatch, {"api_key": "k", "endpoint": "https://x.example", "deployment": "d"}, env="1")
    assert task is not None and len(client.posts) == 1


def test_main_uses_the_warmup_seam():
    src = inspect.getsource(M.main)
    assert "_start_warmup(client)" in src and "create_task(_warmup())" not in src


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


def test_the_env_names_a_fallback_too(monkeypatch):
    calls = []
    monkeypatch.setattr(M, "call_llm", _fake_llm(calls))
    monkeypatch.setenv("CCA_RATE_LIMIT_FALLBACK", "Env-Model")
    asyncio.run(M.chat(None, "hi", cached_history=[]))
    assert calls == [None, "Env-Model"]


def test_an_explicit_model_override_is_never_followed_by_a_fallback(monkeypatch):
    calls = []

    async def call_llm(client, messages, progress_token, model_override=None, model_type_override=None):
        calls.append(model_override)
        return "Rate Limit hit, please wait", {}, 0
    monkeypatch.setattr(M, "call_llm", call_llm)
    monkeypatch.setattr(M, "CONFIG", {"rate_limit_fallback": "Some-Model"})
    asyncio.run(M.chat(None, "hi", model_override="Chosen", cached_history=[]))
    assert calls == ["Chosen"]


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


@pytest.mark.parametrize("value,probes", [(None, False), (False, False), ("false", False), ("0", False), (1, False),
                                          ("true", False), (True, True)])
def test_the_scan_tool_probes_only_on_a_real_true(monkeypatch, value, probes):
    seen = []
    _scan_stubs(monkeypatch, seen)
    monkeypatch.setattr(M, "_write_response", lambda *a, **k: asyncio.sleep(0))
    args = {} if value is None else {"probe": value}
    asyncio.run(M._run_tool(None, 1, "scan", args, None))
    assert bool(seen) is probes, (value, len(seen))


# ── models: listing calls nothing; test=true (a real true) probes ──
def _models_cfg(monkeypatch):
    monkeypatch.setattr(M, "CONFIG", {"api_key": "k", "endpoint": "https://x.example", "do_api_key": "d",
                                      "aws_access_key": "a", "aws_secret_key": "s"})


@pytest.mark.parametrize("value", [None, False, "false", "true", 1])
def test_models_calls_no_model_unless_test_is_a_real_true(monkeypatch, value):
    _models_cfg(monkeypatch)
    probes = []

    async def fake_test(client, name, mtype, *a, **k):
        probes.append(name)
        return "ok", {}, 1
    monkeypatch.setattr(M, "_test_model", fake_test)
    args = {} if value is None else {"test": value}
    asyncio.run(M._handle_models(None, args, None))
    assert probes == []


def test_models_probes_on_a_real_true_and_never_sends_claude_off_foundry(monkeypatch):
    _models_cfg(monkeypatch)
    sent_bedrock = []

    async def fake_bedrock(client, messages, token, name, *a, **k):
        sent_bedrock.append(name)
        return "ok", {}, 1
    monkeypatch.setattr(M, "call_bedrock", fake_bedrock)
    client = FakeClient()
    asyncio.run(M._handle_models(client, {"test": True}, None))
    do_models = [mdl for url, mdl in client.posts if "do-ai.run" in url]
    assert client.posts and do_models                                   # it did probe
    assert not [mdl for mdl in do_models if M._is_claude(mdl)]          # no anthropic-claude-* to DigitalOcean
    assert sent_bedrock and not [n for n in sent_bedrock if M._is_claude(n)]   # no Claude to Bedrock


def test_scan_probe_true_never_sends_claude_off_foundry(monkeypatch):
    monkeypatch.setattr(M, "CONFIG", {"api_key": "k", "endpoint": "https://x.example", "do_api_key": "d",
                                      "aws_access_key": "a", "aws_secret_key": "s"})
    monkeypatch.setattr(M, "_get_all_azure_endpoints", lambda: [{"endpoint": "https://x.example", "api_key": "k"}])
    monkeypatch.setattr(M, "_cli_available", lambda name: False)
    sent_bedrock = []

    async def fake_bedrock(client, messages, token, name, *a, **k):
        sent_bedrock.append(name)
        return "ok", {}, 1
    monkeypatch.setattr(M, "call_bedrock", fake_bedrock)
    client = FakeClient()
    asyncio.run(M._handle_scan(client, None, probe=True))
    assert not [mdl for url, mdl in client.posts if "do-ai.run" in url and M._is_claude(mdl)]
    assert sent_bedrock and not [n for n in sent_bedrock if M._is_claude(n)]


# ── note 4: Claude is never probed off Foundry ──
@pytest.mark.parametrize("name", ["claude-opus-4.6", "anthropic-claude-opus-4.6", "anthropic-claude-haiku-4.5"])
@pytest.mark.parametrize("mtype", ["bedrock", "digitalocean", "puter"])
def test_claude_is_never_probed_off_foundry(monkeypatch, mtype, name):
    async def boom(*a, **k):
        raise AssertionError("a vendor was called")
    monkeypatch.setattr(M, "call_bedrock", boom)
    resp, _, _ = asyncio.run(M._test_model(FakeClient(), name, mtype))
    assert resp.startswith("Skipped: Claude runs on Foundry only")


# ── note 5: a library provider never borrows the shared api_key (the Azure key) ──
MSGS = [{"role": "user", "content": "hi"}]


@pytest.mark.parametrize("provider", ["anthropic", "openai", "digitalocean", "google", "puter"])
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


@pytest.mark.parametrize("provider", ["anthropic", "openai", "digitalocean"])
def test_llm_api_key_is_the_fallback_not_api_key(provider):
    url, headers, _ = L._build_request(provider, "m", MSGS, None, {"api_key": "AZURE-KEY", "llm_api_key": "LLM-KEY"})
    assert "AZURE-KEY" not in str(headers) and "LLM-KEY" in str(headers)


@pytest.mark.parametrize("provider", ["anthropic", "openai", "digitalocean", "google"])
def test_the_merged_default_config_never_leaks_the_azure_key(monkeypatch, tmp_path, provider):
    # the real entry path: ~/.config/cloud-chat-assistant + speech-to-cli merged by _load_default_config
    import json
    (tmp_path / ".config/cloud-chat-assistant").mkdir(parents=True)
    (tmp_path / ".config/speech-to-cli").mkdir(parents=True)
    (tmp_path / ".config/cloud-chat-assistant/config.json").write_text(json.dumps({"api_key": "AZURE-KEY"}))
    (tmp_path / ".config/speech-to-cli/config.json").write_text(json.dumps({"llm_provider": "local"}))
    monkeypatch.setenv("HOME", str(tmp_path))
    cfg = L._cfg(None)
    assert cfg.get("api_key") == "AZURE-KEY"   # the merge really carries it (positive control)
    with pytest.raises(L.LLMStreamError):
        L._build_request(provider, "m", MSGS, None, cfg)


# ── CodeRabbit on #5 ─────────────────────────────────────────────────────────────────────────────────────────────────
def test_the_fallback_takes_its_own_provider_route(monkeypatch):
    seen = []

    async def call_llm(client, messages, progress_token, model_override=None, model_type_override=None):
        seen.append((model_override, model_type_override))
        return ("Rate Limit hit", {}, 0) if model_override is None else ("ok", {}, 1)
    monkeypatch.setattr(M, "call_llm", call_llm)
    do_model = next(x for x in M.DO_MODELS if not M._is_claude(x))
    monkeypatch.setattr(M, "CONFIG", {"rate_limit_fallback": do_model})
    asyncio.run(M.chat(None, "hi", cached_history=[]))
    assert seen[1] == (do_model, "digitalocean")


def test_a_skipped_claude_probe_is_not_reported_as_working(monkeypatch):
    monkeypatch.setattr(M, "CONFIG", {"api_key": "k", "endpoint": "https://x.example", "do_api_key": "d"})
    out = asyncio.run(M._handle_models(FakeClient(), {"test": True}, None))
    claude = next(x for x in M.DO_MODELS if M._is_claude(x))
    line = next(ln for ln in out.splitlines() if ln.strip().startswith(claude + ":"))
    assert "skipped" in line and "✓" not in line


def test_the_default_scan_lists_names_without_probing(monkeypatch):
    probes = []
    _scan_stubs(monkeypatch, probes)
    out = asyncio.run(M._handle_scan(None, None))
    assert probes == [] and M.AZURE_SERVERLESS[0] in out
