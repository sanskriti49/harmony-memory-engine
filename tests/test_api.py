from fastapi.testclient import TestClient

from app.config import Settings
from app.main import app, create_app
from app.service import build_services
from tests.conftest import database_url, extraction, prop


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
        opted_out = c.post("/chat", json={"user_id": "demo", "thread_id": tid,
                                          "message": "Remember that I drink pu-erh."}).json()
        assert opted_out["saving_enabled"] is False and opted_out["guest"] is False
        c.post("/admin/flush")
        assert not c.get("/users/demo/memories").json()
    finally:
        app.state.services = None
        svc.close()


def test_chat_reports_guest_and_history_changes(make_services):
    svc = make_services()
    with TestClient(create_app(svc)) as client:
        def chat(message, thread_id=None, guest=False):
            return client.post("/chat", json={"user_id": "alice", "message": message,
                                              "thread_id": thread_id, "guest": guest}).json()

        first = chat("Hello")
        assert first["saving_enabled"] and not first["history_retired"]
        forgotten = chat("Forget everything about me.", first["thread_id"])
        assert forgotten["history_retired"] and forgotten["saving_enabled"]

        opted_out = chat("Don't save anything from this chat.", first["thread_id"])
        assert opted_out["history_retired"] and not opted_out["saving_enabled"]

        entered = chat("Hello", guest=True)
        assert entered["guest"] and not entered["saving_enabled"]
        continued = chat("What do you remember about me?", entered["thread_id"])
        assert continued["guest"] and not continued["saving_enabled"]


def test_default_mock_api_learns_across_threads(tmp_path):
    cfg = Settings(database_url=database_url(tmp_path / 'demo.db'), embedding_model="hashing",
                   llm_provider="mock", llm_allow_inference=False, extraction_mode="background")
    svc = build_services(cfg, in_memory_checkpoints=True)
    with TestClient(create_app(svc)) as client:
        client.post("/chat", json={"user_id": "alice", "message": "How many miles should I run today?"})
        client.post("/chat", json={"user_id": "alice", "message": "Suggest a vegetarian dinner."})
        assert client.post("/admin/flush").json()["jobs_failed"] == 0
        assert client.get("/users/alice/memories").json() == []

        first = client.post("/chat", json={"user_id": "alice", "message": "I prefer kilometres for running distances."})
        assert first.status_code == 200
        assert client.post("/admin/flush").json()["jobs_failed"] == 0
        second = client.post("/chat", json={"user_id": "alice", "message": "How far should I run today?"})
        assert second.json()["thread_id"] != first.json()["thread_id"]
        assert " km " in second.json()["reply"]
