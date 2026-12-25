"""API contract with TestClient: health, same-origin guard, path confinement, upload validation (T24)."""
import io
import json

import pytest
from fastapi.testclient import TestClient

from backend.api.app import create_app, local_host, same_origin


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app(), base_url="http://127.0.0.1:8790") as c:
        yield c


def test_same_origin_rules():
    assert same_origin(None, "127.0.0.1:8790")
    assert same_origin("http://127.0.0.1:8790", "127.0.0.1:8790")
    assert not same_origin("http://evil.example", "127.0.0.1:8790")
    assert not same_origin("http://127.0.0.1:9999", "127.0.0.1:8790")


def test_foreign_host_refused(client):
    """DNS rebinding: a page on evil.example resolving to 127.0.0.1 sends Host: evil.example."""
    assert local_host("127.0.0.1:8790") and local_host("localhost:8790") and local_host("[::1]:8790")
    assert not local_host("evil.example:8790") and not local_host(None) and not local_host("127.0.0.1.evil.example")
    r = client.get("/api/sessions", headers={"Host": "evil.example:8790"})
    assert r.status_code == 403


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["ok"] and r.json()["service"] == "phantom"


def test_cross_origin_refused(client):
    r = client.get("/api/sessions", headers={"Origin": "http://evil.example"})
    assert r.status_code == 403


def test_traversal_refused(client):
    for url in ["/api/sessions/..%2F..%2Fetc/file/passwd", "/api/sessions/x/file/..%2F..%2Fsession.json"]:
        assert client.get(url).status_code in (400, 404)


def test_upload_rejects_bad_type(client):
    r = client.post("/api/sessions", files={"file": ("notes.txt", io.BytesIO(b"hello"), "text/plain")})
    assert r.status_code in (400, 415)


def test_upload_rejects_corrupted_video(client):
    r = client.post("/api/sessions", files={"file": ("broken.mp4", io.BytesIO(b"\x00" * 4096), "video/mp4")})
    assert r.status_code in (400, 422) and "detail" in r.json()


def test_unknown_session_404(client):
    assert client.get("/api/sessions/20990101-000000-abcdef").status_code == 404


def test_command_endpoint(client):
    r = client.post("/api/command", json={"text": "solo speaker two", "n_speakers": 3})
    assert r.json()["action"] == "solo" and r.json()["speaker"] == 2


def test_benchmark_audio_confined(client):
    for url in ["/api/benchmarks/audio/S01/..%2F..%2F..%2Fconfigs%2Fmodel_registry.json",
                "/api/benchmarks/audio/../../backend/config.py"]:
        assert client.get(url).status_code == 404


def test_live_studio_is_refused_while_fusion_holds_the_engine():
    """Fusion Studio refuses to start while Live Studio runs; Live Studio must likewise not take over the
    engine while a Fusion session holds it (it would restart it under Fusion and stop it on disconnect)."""
    import asyncio

    from starlette.websockets import WebSocketDisconnect

    app = create_app()
    with TestClient(app, base_url="http://127.0.0.1:8790") as c:
        lock = app.state.live_holder.setdefault("fusion_lock", asyncio.Lock())
        asyncio.run(lock.acquire())   # what an active /ws/fusion connection holds
        try:
            with pytest.raises(WebSocketDisconnect) as exc:
                with c.websocket_connect("/ws/live", headers={"host": "127.0.0.1:8790", "origin": "http://127.0.0.1:8790"}) as ws:
                    ws.send_text(json.dumps({"type": "ping"}))
                    ws.receive_text()   # without the guard this is the server's pong, and no disconnect is raised
            assert exc.value.code == 1013
        finally:
            lock.release()
        with c.websocket_connect("/ws/live", headers={"host": "127.0.0.1:8790", "origin": "http://127.0.0.1:8790"}) as ws:
            ws.send_text(json.dumps({"type": "ping"}))   # accepted again once Fusion lets go
