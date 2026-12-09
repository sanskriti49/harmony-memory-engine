"""Minimal Streamlit UI for Harmony Memory Engine.

Supports:
1. Offline Demo Mode (embedded FastAPI TestClient + OfflineDemoLLM, zero credentials).
2. Live Backend Mode (HTTP calls to `uvicorn app.main:app`).

Run:
    .venv/Scripts/python.exe -m streamlit run ui/streamlit_app.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Any

# Ensure repository root precedes the `ui/` directory that Streamlit prepends to sys.path.
_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
elif sys.path[0] != _ROOT:
    sys.path.remove(_ROOT)
    sys.path.insert(0, _ROOT)

import httpx
import streamlit as st

from ui.client import BackendClient, UserSessionState
from ui.offline_demo import create_offline_demo_backend

st.set_page_config(page_title="Harmony Memory Engine", layout="wide")


@st.cache_resource
def _get_offline_backend() -> tuple[BackendClient, Path]:
    tmp_dir = Path(tempfile.mkdtemp(prefix="harmony-ui-offline-"))
    test_client, _svc = create_offline_demo_backend(tmp_dir)
    return BackendClient(test_client), tmp_dir


def _get_client(mode: str, backend_url: str) -> tuple[BackendClient, dict[str, Any] | None, str | None]:
    if mode == "Offline Demo (Local Scripted)":
        client, _ = _get_offline_backend()
        try:
            cfg = client.get_config()
            return client, cfg, None
        except Exception as exc:  # pragma: no cover - defensive UI guard
            return client, None, str(exc)

    client = BackendClient.from_url(backend_url)
    try:
        cfg = client.get_config()
        return client, cfg, None
    except httpx.HTTPError as exc:
        return client, None, f"Cannot reach backend at {backend_url}: {exc}"


def _init_session() -> UserSessionState:
    if "harmony_session" not in st.session_state:
        st.session_state.harmony_session = UserSessionState()
    return st.session_state.harmony_session


def _refresh_clarification(client: BackendClient, sess: UserSessionState) -> None:
    if sess.thread_id and not sess.guest_mode:
        try:
            sess.pending_clarification = client.pending_clarification(sess.user_id, sess.thread_id)
        except httpx.HTTPError:
            sess.pending_clarification = None
    else:
        sess.pending_clarification = None


def _send_turn(client: BackendClient, sess: UserSessionState, text: str) -> None:
    sess.messages.append({"role": "user", "content": text})
    res = client.chat(sess.user_id, sess.thread_id, text, guest=sess.guest_mode)
    sess.thread_id = res["thread_id"]
    if res.get("trace_id"):
        sess.trace_ids.append(res["trace_id"])
        sess.selected_trace_id = res["trace_id"]
    sess.pending_clarification = res.get("clarification")
    reply = res.get("reply") or f"[{res.get('status', 'ok')}]"
    sess.messages.append({
        "role": "assistant",
        "content": reply,
        "status": res.get("status", "ok"),
        "trace_id": res.get("trace_id"),
    })


def main() -> None:
    sess = _init_session()

    st.title("Harmony Memory Engine")

    with st.sidebar:
        st.header("Connection & Mode")
        mode = st.radio(
            "Runtime Mode",
            ["Offline Demo (Local Scripted)", "Live FastAPI Backend (HTTP)"],
            index=0,
        )
        backend_url = st.text_input(
            "Backend URL",
            value="http://127.0.0.1:8000",
            disabled=(mode == "Offline Demo (Local Scripted)"),
        )
        client, cfg, conn_err = _get_client(mode, backend_url)

        st.divider()
        st.header("User & Thread Isolation")
        selected_user = st.selectbox(
            "Active User",
            ["alice", "bob", "custom"],
            index=0 if sess.user_id in ("alice", "bob") else 2,
        )
        if selected_user == "custom":
            user_input = st.text_input("Custom user_id", value=sess.user_id)
        else:
            user_input = selected_user

        if user_input.strip() and user_input.strip() != sess.user_id:
            sess.switch_user(user_input.strip())
            st.rerun()

        if st.button("New Conversation Thread", use_container_width=True):
            if conn_err is None:
                tid = client.new_thread(sess.user_id)
                sess.start_new_thread(tid)
                st.rerun()

        sess.guest_mode = st.toggle(
            "Guest Mode (no memory read/write)",
            value=sess.guest_mode,
            help="Sets guest=true on /chat for this thread.",
        )

        if sess.thread_id and not sess.guest_mode and conn_err is None:
            if st.button("Opt Out Thread Memory", use_container_width=True):
                res = client.opt_out_thread(sess.user_id, sess.thread_id)
                st.toast(f"Opted out; deleted {res.get('deleted_count', 0)} thread memories.")
                st.rerun()

        if cfg and cfg.get("mode") == "background" and conn_err is None:
            if st.button("Flush Background Jobs", use_container_width=True):
                client.flush()
                st.rerun()

        st.divider()
        st.subheader("Backend Configuration")
        if cfg:
            st.json(cfg)
        elif conn_err:
            st.error(conn_err)

    # Clear mode banner
    if mode == "Offline Demo (Local Scripted)":
        st.warning(
            "OFFLINE DEMO MODE (Scripted Mock) — Running locally in-process with rule-based mock extraction/replies. "
            "No real LLM inference or external API calls are occurring."
        )
    elif cfg and cfg.get("scripted"):
        st.warning(
            "BACKEND SCRIPTED MODE (`LLM_PROVIDER=mock`) — Connected via HTTP, but the server is using scripted/canned mock replies."
        )
    elif cfg:
        models = cfg.get("models", {})
        st.success(
            f"LIVE BACKEND — provider=`{cfg.get('provider')}` | extraction=`{models.get('extraction')}` | "
            f"response=`{models.get('response')}` | mode=`{cfg.get('mode')}`"
        )

    if conn_err:
        st.info("Start the backend with `.venv/Scripts/python.exe -m uvicorn app.main:app --reload` or switch to Offline Demo Mode.")
        return

    _refresh_clarification(client, sess)

    col_chat, col_inspector = st.columns([1.2, 1.0], gap="large")

    with col_chat:
        st.subheader(f"Chat — user `{sess.user_id}` | thread `{sess.thread_id or 'new'}`")
        for m in sess.messages:
            with st.chat_message(m["role"]):
                st.write(m["content"])
                if m["role"] == "assistant" and m.get("status"):
                    st.caption(f"status={m['status']} | trace_id={m.get('trace_id') or '-'}")

        if sess.pending_clarification:
            with st.container(border=True):
                st.markdown(f"**Clarification needed:** {sess.pending_clarification.get('question', '')}")
                opts = sess.pending_clarification.get("options", [])
                btn_cols = st.columns(min(4, len(opts) + 2))
                for idx, opt in enumerate(opts[:2]):
                    if btn_cols[idx].button(f"Forget ({idx + 1})", key=f"clar_{idx}"):
                        _send_turn(client, sess, str(idx + 1))
                        st.rerun()
                if btn_cols[min(2, len(opts))].button("All", key="clar_all"):
                    _send_turn(client, sess, "all")
                    st.rerun()
                if btn_cols[min(3, len(opts) + 1)].button("None", key="clar_none"):
                    _send_turn(client, sess, "none")
                    st.rerun()

        prompt = st.chat_input("Type a message (e.g. 'I live in Pune', 'forget that', 'What do you remember about me?')")
        if prompt:
            try:
                _send_turn(client, sess, prompt)
            except httpx.HTTPError as exc:
                st.error(f"Request failed: {exc}")
            st.rerun()

    with col_inspector:
        tab_mem, tab_trace, tab_jobs = st.tabs(["Memories", "Turn Trace", "Background Jobs"])

        with tab_mem:
            memories = client.list_memories(sess.user_id)
            hdr_left, hdr_right = st.columns([2, 1])
            hdr_left.markdown(f"**Stored Memories ({len(memories)})**")
            if memories and hdr_right.button("Forget All", type="secondary", use_container_width=True):
                res = client.delete_all_memories(sess.user_id)
                st.toast(f"Deleted {res.get('deleted_count', 0)} memories.")
                st.rerun()

            if not memories:
                st.info("No memories stored for this user.")
            else:
                for mem in memories:
                    with st.container(border=True):
                        c1, c2 = st.columns([4, 1])
                        c1.markdown(f"**`{mem['key']}`** — {mem['value']}")
                        c1.caption(
                            f"kind={mem['kind']} | rev={mem['revision']} | "
                            f"applies_when={mem.get('applies_when') or '-'} | "
                            f"expires={mem.get('expires_at') or 'never'}"
                        )
                        if c2.button("Forget", key=f"del_{mem['memory_id']}"):
                            client.delete_memory(sess.user_id, mem["memory_id"])
                            st.rerun()

        with tab_trace:
            if not sess.trace_ids:
                st.info("Send a message to inspect retrieval, write, and latency traces.")
            else:
                chosen_trace = st.selectbox(
                    "Turn Trace",
                    options=list(reversed(sess.trace_ids)),
                    index=0,
                )
                try:
                    trace = client.get_trace(sess.user_id, chosen_trace)
                    st.json(trace)
                except httpx.HTTPError as exc:
                    st.error(f"Could not fetch trace: {exc}")

        with tab_jobs:
            jobs = client.list_jobs(sess.user_id)
            if st.button("Retry Failed Jobs"):
                res = client.retry_failed()
                st.toast(f"Requeued {res.get('requeued', 0)} job(s).")
                st.rerun()
            if not jobs:
                st.info("No extraction jobs recorded for this user.")
            else:
                st.json(jobs)


if __name__ == "__main__":
    main()
