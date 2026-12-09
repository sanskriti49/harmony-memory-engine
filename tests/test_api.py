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


def test_opt_out_and_background_trace_contract(make_services):
    svc = make_services(mode="background")
    app.state.services = svc
    try:
        c = TestClient(app)
        svc.llm.add("extraction", extraction(
            prop(key="preference.tea", value="Drinks oolong", evidence="drink oolong"),
        ))
        chat = c.post("/chat", json={"user_id": "demo", "message": "I drink oolong"}).json()
        tid = chat["thread_id"]
        assert c.get("/config").json()["scripted"]
        assert chat["message_id"]
        assert c.post("/admin/flush").status_code == 200
        trace = c.get(f"/users/demo/traces/{chat['trace_id']}").json()
        assert trace["usage"]["response"]["calls"] == 1
        assert trace["job"]["result"]["committed"][0]["op"] == "ADD"
        route = f"/threads/{tid}/memory-opt-out"
        assert c.post(route, json={"user_id": "another-user"}).status_code == 404
        assert c.post(route, json={"user_id": "demo"}).json() == {
            "thread_id": tid, "memory_enabled": False, "deleted_count": 1,
        }
        assert c.get("/users/demo/memories").json() == []
        assert c.post("/chat", json={"user_id": "demo", "thread_id": tid,
                                     "message": "Remember that I drink pu-erh."}).status_code == 200
        c.post("/admin/flush")
        assert not c.get("/users/demo/memories").json()
    finally:
        app.state.services = None
        svc.close()
