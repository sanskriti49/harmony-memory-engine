from fastapi.testclient import TestClient

from app.main import app
from tests.conftest import extraction, prop


def test_api_end_to_end(make_services):
    svc = make_services()
    app.state.services = svc
    try:
        c = TestClient(app)
        tid = c.post("/threads", json={"user_id": "alice"}).json()["thread_id"]
        svc.llm.add("extraction", extraction(prop(key="units", value="Prefers kilometres",
                                                  evidence="use kilometres", kind="preference")))
        r = c.post("/chat", json={"user_id": "alice", "thread_id": tid, "message": "Please always use kilometres"}).json()
        assert r["status"] == "ok" and r["trace_id"]
        mems = c.get("/users/alice/memories").json()
        assert [m["value"] for m in mems] == ["Prefers kilometres"]
        assert c.get("/users/bob/memories").json() == []
        assert c.delete(f"/users/bob/memories/{mems[0]['memory_id']}").status_code == 404
        assert c.post("/chat", json={"user_id": "bob", "thread_id": tid, "message": "hi"}).status_code == 404
        tr = c.get(f"/users/alice/traces/{r['trace_id']}").json()
        assert "write" in tr and c.get(f"/users/bob/traces/{r['trace_id']}").status_code == 404
        assert c.delete(f"/users/alice/memories/{mems[0]['memory_id']}").json()["deleted"]
        assert c.get("/users/alice/memories").json() == []
        assert c.delete("/users/alice/memories").json()["deleted_count"] == 0
    finally:
        app.state.services = None
        svc.engine.shutdown()
