"""Every tool that calls a model or changes state takes "dry_run": true and changes nothing (cloud-chat-assistant#3,
lexicon#54 no_dry_run). Nothing here reaches a network: the client records any request, and the session store is a
temporary SQLite file."""
import asyncio
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mcp_cloud_chat as M  # noqa: E402


class RecordingClient:
    def __init__(self):
        self.posts = []

    async def post(self, *a, **k):
        self.posts.append((a, k))
        raise AssertionError("a dry run sent a request")


@pytest.fixture(autouse=True)
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "DB_PATH", str(tmp_path / "sessions.db"))
    M.init_db()
    monkeypatch.setattr(M, "CONFIG", {"model": "m-main", "default_models": ["m-a", "m-b", "m-c"]})
    monkeypatch.setattr(M, "_cache", {})
    monkeypatch.setattr(M, "CURRENT_SESSION", "default")
    monkeypatch.delenv("CCA_RATE_LIMIT_FALLBACK", raising=False)
    saves = []
    monkeypatch.setattr(M, "save_config", lambda *a, **k: saves.append(1))
    out = []

    async def capture(resp):
        out.append(resp)
    monkeypatch.setattr(M, "_write_response", capture)
    return {"saves": saves, "out": out}


def run(env, name, args):
    client = RecordingClient()
    env["out"].clear()
    asyncio.run(M._run_tool(client, 1, name, args, None))
    assert not client.posts
    resp = env["out"][-1]
    return resp["result"]["content"][0]["text"] if "result" in resp else resp


def db_state():
    with sqlite3.connect(M.DB_PATH) as c:
        return (sorted(r[0] for r in c.execute("SELECT name FROM sessions")),
                c.execute("SELECT count(*) FROM messages").fetchone()[0])


def seed():
    with sqlite3.connect(M.DB_PATH) as c:
        c.execute("INSERT INTO sessions (name) VALUES ('work')")
        for s, role, text in (("default", "user", "hi"), ("default", "assistant", "hello"), ("work", "user", "x")):
            c.execute("INSERT INTO messages (session_name, role, content) VALUES (?, ?, ?)", (s, role, text))


def test_every_mutating_tool_declares_dry_run():
    declared = {t["name"] for t in M.TOOLS if "dry_run" in t["inputSchema"].get("properties", {})}
    assert declared == set(M.MUTATING_TOOLS)


def test_chat_dry_run_calls_no_model_and_writes_no_history(env):
    seed()
    before = db_state()
    text = run(env, "chat", {"message": "ping", "dry_run": True})
    assert "DRY RUN" in text and "1 model call(s) (m-main)" in text and "2 earlier message(s)" in text
    assert db_state() == before and env["out"]


def test_chat_dry_run_sees_a_cache_hit(env):
    msgs = M._chat_messages("ping", M.get_history("default"))
    M._cache[M._chat_cache_key("m-main", msgs)] = ("pong", {}, 0.1)
    assert "No model call" in run(env, "chat", {"message": "ping", "dry_run": True})


def test_chat_dry_run_names_a_rate_limit_fallback(env, monkeypatch):
    monkeypatch.setattr(M, "_rate_limit_fallback", lambda: "m-fallback")
    assert "one call to 'm-fallback'" in run(env, "chat", {"message": "ping", "dry_run": True})


def test_multi_chat_dry_run_counts_the_calls(env):
    text = run(env, "multi_chat", {"message": "ping", "models": ["x1", "x2"], "dry_run": True})
    assert "2 model call(s) (x1, x2)" in text
    assert "3 model call(s) (m-a, m-b, m-c)" in run(env, "multi_chat", {"message": "ping", "dry_run": True})


def test_configure_dry_run_changes_and_saves_nothing(env):
    before = dict(M.CONFIG)
    secret = "sk-" + "z" * 20 + "WXYZ"
    text = run(env, "configure", {"model": "m-new", "api_key": secret, "dry_run": True})
    assert "would update: " in text and "model=m-new" in text and "api_key=***WXYZ" in text
    assert secret not in text
    assert M.CONFIG == before and not env["saves"]


def test_reset_and_clear_cache_dry_runs_change_nothing(env):
    seed()
    M._cache["k"] = ("v", {}, 0)
    before = db_state()
    assert "would delete 2 message(s) of session 'default'" in run(env, "reset", {"dry_run": True})
    assert "would remove 1 cached response(s)" in run(env, "clear_cache", {"dry_run": True})
    assert db_state() == before and "k" in M._cache


def test_session_dry_runs_change_nothing_and_preview_the_errors(env):
    seed()
    before = db_state()
    assert "would create session 'new'" in run(env, "create_session", {"name": "new", "dry_run": True})
    assert "already exists" in run(env, "create_session", {"name": "work", "dry_run": True})
    assert "would switch from 'default' to 'work'" in run(env, "switch_session", {"name": "work", "dry_run": True})
    assert "does not exist" in run(env, "switch_session", {"name": "nope", "dry_run": True})
    assert "would delete session 'work' and its 1 message(s)" in run(env, "delete_session", {"name": "work", "dry_run": True})
    assert "Cannot delete the 'default'" in run(env, "delete_session", {"name": "default", "dry_run": True})
    assert "'message' is required" in run(env, "chat", {"dry_run": True})
    assert db_state() == before and M.CURRENT_SESSION == "default"


@pytest.mark.parametrize("flag", ["yes", 1, "true"])
def test_only_the_json_true_is_a_dry_run(env, flag):
    # positive control: anything but true runs the real tool (here reset, which does clear)
    seed()
    text = run(env, "reset", {"dry_run": flag})
    assert "DRY RUN" not in text and db_state()[1] == 1   # default's 2 messages gone, work's 1 left


@pytest.mark.parametrize("tool,args", [
    ("create_session", {"name": "x"}), ("switch_session", {"name": "x"}), ("delete_session", {"name": "x"}),
    ("reset", {}), ("chat", {"message": "m"}),
])
def test_a_missing_store_stays_missing(env, tmp_path, monkeypatch, tool, args):
    # xreview r1 on #6: a plain sqlite3.connect would create the file; the dry run opens it read-only
    gone = tmp_path / "absent" / "sessions.db"
    gone.parent.mkdir()               # the directory exists, so a plain connect WOULD create the file
    monkeypatch.setattr(M, "DB_PATH", str(gone))
    run(env, tool, dict(args, dry_run=True))
    assert not gone.exists()


def test_multi_chat_preview_matches_the_real_dispatch(env):
    # parity with multi_chat: defaults when no list, one call per entry (duplicates too), an empty name is the
    # configured model (chat's own fallback), cache hits counted per entry
    msgs = M._chat_messages("ping", [])
    M._cache[M._chat_cache_key("m-b", msgs)] = ("cached", {}, 0.1)
    text = run(env, "multi_chat", {"message": "ping", "dry_run": True})
    assert "3 model(s): m-a, m-b, m-c" in text and "2 model call(s) (m-a, m-c)" in text and "1 answered" in text
    text = run(env, "multi_chat", {"message": "ping", "models": ["", "x", "x"], "dry_run": True})
    assert "3 model(s): m-main, x, x" in text and "3 model call(s)" in text


def test_the_fallback_is_previewed_only_where_chat_would_take_it(env, monkeypatch):
    # xreview r2 on #6: an EMPTY multi_chat entry reaches chat() as a falsy override, so it can take the
    # rate-limit fallback; a named entry cannot. A cached entry makes no call, so no fallback either.
    monkeypatch.setattr(M, "_rate_limit_fallback", lambda: "m-fb")
    msgs = M._chat_messages("ping", [])
    text = run(env, "multi_chat", {"message": "ping", "models": ["x", "y"], "dry_run": True})
    assert "m-fb" not in text                                   # named overrides: no fallback
    text = run(env, "multi_chat", {"message": "ping", "models": ["", "x"], "dry_run": True})
    assert "2 model call(s) (m-main, x)" in text and "one call to 'm-fb'." in text
    text = run(env, "multi_chat", {"message": "ping", "models": ["", "", "x"], "dry_run": True})
    assert "one call to 'm-fb' (up to 2)." in text
    M._cache[M._chat_cache_key("m-main", msgs)] = ("cached", {}, 0.1)  # the empty entry's effective model is cached
    text = run(env, "multi_chat", {"message": "ping", "models": ["", "x"], "dry_run": True})
    assert "1 model call(s) (x)" in text and "1 answered" in text and "m-fb" not in text


@pytest.mark.parametrize("tool,flag", [("models", "test"), ("scan", "probe")])
def test_billed_probes_are_previewed_not_sent(env, monkeypatch, tool, flag):
    called = []
    monkeypatch.setattr(M, "_handle_models", lambda *a, **k: called.append("models"))
    monkeypatch.setattr(M, "_handle_scan", lambda *a, **k: called.append("scan"))
    assert "BILLED request" in run(env, tool, {flag: True, "dry_run": True})
    assert "no billed request" in run(env, tool, {"dry_run": True})
    assert not called


def test_the_real_tools_still_change_state(env):
    run(env, "create_session", {"name": "made"})
    assert "made" in db_state()[0]
    run(env, "configure", {"model": "m-set"})
    assert M.CONFIG["model"] == "m-set" and env["saves"]
