"""Web sign-in through the MCP connector (app/services/web_login.py, /web/login/*)."""
from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api import web_api
from app.services import web_login


def test_safe_return_path_allows_only_site_paths():
    assert web_login.safe_return_path("/lesen/abc/11#p1") == "/lesen/abc/11#p1"
    for bad in ("https://evil.example/", "//evil.example", "lesen/abc", "/\\evil", "", None, "/" + "x" * 600):
        assert web_login.safe_return_path(bad) is None


def test_login_url_quotes_code_and_path():
    url = web_login.login_url("http://localhost:5173/", "ab-c_1", "/lesen/x/2#p")
    assert url == "http://localhost:5173/anmelden/link?c=ab-c_1&r=%2Flesen%2Fx%2F2%23p"
    assert web_login.login_url("http://w", "c", "https://evil") == "http://w/anmelden/link?c=c"


def test_client_display_name():
    assert web_login.client_display_name("Claude", None) == "Claude"
    assert web_login.client_display_name(None, "claude_ai") == "Claude"
    assert web_login.client_display_name("ChatGPT", None) == "ChatGPT"
    assert web_login.client_display_name("Cursor", "other") == "Cursor"
    assert web_login.client_display_name(None, None) == "Claude"


def _client() -> TestClient:
    app = FastAPI()
    app.include_router(web_api.router)
    return TestClient(app)


def test_exchange_unknown_code_is_gone(monkeypatch):
    monkeypatch.setattr(web_login, "exchange_code", lambda engine, code: None)
    monkeypatch.setattr(web_api, "get_engine", lambda: None)
    res = _client().post("/web/login/exchange", json={"code": "nope"})
    assert res.status_code == 410


def test_session_token_authenticates_web_routes(monkeypatch):
    seen = {}

    def fake_session_user(engine, token):
        seen["token"] = token
        return {"user_id": "u-1", "email": "a@example.org", "client_name": "Claude"} if token == "good" else None

    monkeypatch.setattr(web_login, "session_user", fake_session_user)
    monkeypatch.setattr(web_api, "get_engine", lambda: None)
    c = _client()
    ok = c.get("/web/me", headers={"Authorization": "Bearer good"})
    assert ok.status_code == 200 and ok.json() == {"user_id": "u-1", "email": "a@example.org", "client_name": "Claude"}
    assert c.get("/web/me", headers={"Authorization": "Bearer bad"}).status_code == 401
    assert c.get("/web/me").status_code == 401


def test_logout_revokes_the_session(monkeypatch):
    revoked = []
    monkeypatch.setattr(web_login, "session_user", lambda e, t: {"user_id": "u", "email": None, "client_name": None})
    monkeypatch.setattr(web_login, "revoke_session", lambda e, t: revoked.append(t))
    monkeypatch.setattr(web_api, "get_engine", lambda: None)
    assert _client().post("/web/logout", headers={"Authorization": "Bearer tok"}).status_code == 204
    assert revoked == ["tok"]
