from pathlib import Path
import importlib
import sys

from ui.client import BackendClient, UserSessionState
from ui.offline_demo import create_offline_demo_backend


def test_streamlit_entrypoint_does_not_shadow_app_package():
    ui_dir = str(Path(__file__).resolve().parent.parent / "ui")
    orig_path = list(sys.path)
    try:
        sys.path.insert(0, ui_dir)
        mod = importlib.import_module("ui.streamlit_app")
        importlib.reload(mod)
        from app.config import Settings

        assert Settings is not None
    finally:
        sys.path[:] = orig_path


def test_user_switch_clears_session_state():
    sess = UserSessionState(
        user_id="alice",
        thread_id="t_123",
        guest_mode=True,
        messages=[{"role": "user", "content": "hi"}],
        pending_clarification={"question": "Which?", "options": []},
        selected_trace_id="tr_1",
        trace_ids=["tr_1"],
    )
    sess.switch_user("bob")
    assert sess.user_id == "bob"
    assert sess.thread_id is None
    assert sess.guest_mode is False
    assert sess.messages == []
    assert sess.pending_clarification is None
    assert sess.selected_trace_id is None
    assert sess.trace_ids == []


def test_offline_demo_ui_backend_end_to_end(tmp_path: Path):
    test_client, svc = create_offline_demo_backend(tmp_path)
    client = BackendClient(test_client)
    try:
        cfg = client.get_config()
        assert cfg["provider"] == "mock"
        assert cfg["scripted"] is True

        r1 = client.chat("alice", None, "I live in Bengaluru and prefer kilometres for running distances.")
        assert r1["status"] == "ok"
        t1 = r1["thread_id"]

        mems1 = {m["key"]: m for m in client.list_memories("alice")}
        assert mems1["residence.city"]["value"] == "Lives in Bengaluru"
        assert mems1["preference.units.distance"]["value"] == "Prefers kilometres for distances"

        t2 = client.new_thread("alice")
        r2 = client.chat("alice", t2, "How far should I run today?")
        assert "km" in r2["reply"].lower()

        r3 = client.chat("alice", t2, "Actually I moved to Pune last week.")
        assert r3["status"] == "ok"
        mems2 = {m["key"]: m for m in client.list_memories("alice")}
        assert mems2["residence.city"]["value"] == "Lives in Pune"
        assert mems2["residence.city"]["revision"] == 2

        tr = client.get_trace("alice", r3["trace_id"])
        assert "write" in tr

        assert client.list_memories("bob") == []
        del_res = client.delete_memory("alice", mems2["residence.city"]["memory_id"])
        assert del_res["deleted"] == [mems2["residence.city"]["memory_id"]]

        r_guest = client.chat("alice", None, "I live in Tokyo", guest=True)
        assert r_guest["status"] == "ok"
        assert "residence.city" not in {m["key"] for m in client.list_memories("alice")}
    finally:
        svc.close()


def test_two_offline_backends_do_not_share_profiles(tmp_path: Path):
    first, first_svc = create_offline_demo_backend(tmp_path / "first")
    second, second_svc = create_offline_demo_backend(tmp_path / "second")
    try:
        alice = BackendClient(first)
        other_alice = BackendClient(second)
        alice.chat("Alice #1", None, "I live in Bengaluru.")
        assert alice.list_memories("Alice #1")[0]["value"] == "Lives in Bengaluru"
        assert other_alice.list_memories("Alice #1") == []
    finally:
        first_svc.close()
        second_svc.close()


def test_connection_switch_discards_the_previous_backend_thread():
    sess = UserSessionState(connection="offline", thread_id="t_123", guest_mode=True,
                            saving_enabled=False, messages=[{"role": "user", "content": "hi"}])
    sess.switch_connection("offline")
    assert sess.thread_id == "t_123"
    sess.switch_connection("http://127.0.0.1:8000")
    assert sess.thread_id is None and not sess.messages
    assert not sess.guest_mode and sess.saving_enabled
