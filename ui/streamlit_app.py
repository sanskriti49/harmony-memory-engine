"""Local Streamlit reviewer demo and optional FastAPI client."""

from __future__ import annotations

import sys
import tempfile
import weakref
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Callable, TypeVar

# Prepend repository root because streamlit run adds ui/ ahead of it on sys.path.
_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT in sys.path:
    sys.path.remove(_ROOT)
sys.path.insert(0, _ROOT)

import httpx
import streamlit as st

from ui.client import BackendClient, UserSessionState
from ui.offline_demo import create_offline_demo_backend

st.set_page_config(page_title="Harmony Memory Engine", layout="wide")

OFFLINE = "Offline demo"
LIVE = "FastAPI backend"
T = TypeVar("T")


def _offline_backend() -> BackendClient:
    if "offline_backend" not in st.session_state:
        folder = tempfile.TemporaryDirectory(prefix="harmony-ui-")
        try:
            test_client, svc = create_offline_demo_backend(Path(folder.name))
        except Exception:
            folder.cleanup()
            raise
        client = BackendClient(test_client)

        def close() -> None:
            try:
                test_client.close()
                svc.close()
            finally:
                folder.cleanup()

        weakref.finalize(client, close)
        st.session_state.offline_backend = client
    return st.session_state.offline_backend


def _attempt(action: str, call: Callable[..., T], *args: Any, **kwargs: Any) -> T | None:
    try:
        return call(*args, **kwargs)
    except httpx.HTTPStatusError as exc:
        code = exc.response.status_code
        if code == 404:
            st.error(f"Couldn't {action}. This item is no longer available. Start a new conversation if the backend restarted.")
        elif code == 422:
            st.error(f"Couldn't {action}. Check the profile name or message and try again.")
        else:
            st.error(f"Couldn't {action}. The backend returned HTTP {code}.")
    except httpx.TimeoutException:
        st.error(f"Timed out waiting to {action}. Check the conversation or saved memories before trying again.")
    except (httpx.HTTPError, ValueError):
        st.error(f"Couldn't {action}. Check the backend connection and try again.")
    return None


def _send_turn(client: BackendClient, sess: UserSessionState, text: str) -> None:
    text = text.strip()
    if not text:
        st.warning("Enter a message first.")
        return
    with st.spinner("Waiting for Harmony…"):
        res = _attempt("send the message", client.chat, sess.user_id, sess.thread_id, text, guest=sess.guest_mode)
    if res is None:
        return

    guest = res.get("guest", sess.guest_mode)
    if res.get("history_retired"):
        sess.clear_history()
    if not res.get("history_retired") or guest:
        sess.messages.append({"role": "user", "content": text})

    sess.thread_id = res["thread_id"]
    sess.guest_mode = guest
    sess.saving_enabled = res.get("saving_enabled", sess.saving_enabled and not sess.guest_mode)
    if res.get("trace_id"):
        sess.trace_ids.append(res["trace_id"])
        sess.selected_trace_id = res["trace_id"]
    sess.pending_clarification = res.get("clarification")
    reply = res.get("reply") or "Harmony returned no reply."
    if sess.pending_clarification:
        reply = "Harmony asked which saved memory to forget."
    sess.messages.append({"role": "assistant", "content": reply, "status": res.get("status")})
    st.rerun()


def _conversation(client: BackendClient, sess: UserSessionState) -> None:
    if sess.guest_mode:
        st.info("Guest conversation. Profile memory is off.")
    elif not sess.saving_enabled:
        st.info("Saving is off for this conversation.")
    if not sess.messages:
        st.subheader("Start a conversation")
        if not sess.guest_mode and sess.saving_enabled:
            st.write("Share a preference, then start a new conversation to try it out.")
            if st.button("Try a running preference"):
                _send_turn(client, sess, "Remember that I prefer kilometres for running distances.")

    for message in sess.messages:
        with st.chat_message(message["role"]):
            if message["role"] == "user":
                st.text(message["content"])
            else:
                st.write(message["content"])

    if sess.pending_clarification and sess.thread_id and not sess.guest_mode:
        pending = _attempt("refresh the memory question", client.pending_clarification, sess.user_id, sess.thread_id)
        if pending:
            with st.container(border=True):
                st.subheader("Which memory should Harmony forget?")
                options = {opt["option"]: opt["label"] for opt in pending["options"] if opt.get("memory_id")}
                if options:
                    choice = st.radio("Memory to forget", list(options), format_func=options.__getitem__)
                    selected, listed, keep = st.columns(3)
                    if selected.button("Forget selected"):
                        _send_turn(client, sess, str(choice))
                    if listed.button("Forget listed", disabled=len(options) != len(pending["options"])):
                        _send_turn(client, sess, "all")
                    if keep.button("Keep memories"):
                        _send_turn(client, sess, "none")
                else:
                    st.caption("The listed memories changed.")
                    if st.button("Review memory question"):
                        _send_turn(client, sess, "none")

    prompt = st.chat_input("Message Harmony", max_chars=8000)
    if prompt:
        _send_turn(client, sess, prompt)


def _saved_memories(client: BackendClient, sess: UserSessionState, *, background: bool) -> None:
    if sess.guest_mode:
        st.info("Saved memories are hidden in guest mode.")
        return

    if background:
        st.button("Refresh memories")
        st.caption("The backend saves new memories in the background.")
    memories = _attempt("load saved memories", client.list_memories, sess.user_id)
    if memories is None:
        return
    st.subheader(f"Saved memories ({len(memories)})")
    if not memories:
        st.info("Share a durable preference or fact in Conversation to build your profile.")
        return

    search = st.text_input("Search memories", key=f"search_{sess.connection}_{sess.user_id}").strip().casefold()
    with st.expander("Clear this profile's memories"):
        revisions = tuple((mem["memory_id"], mem["revision"]) for mem in memories)
        confirmation_key = f"clear_{sess.connection}_{sess.user_id}_{hash(revisions)}"
        confirmed = st.checkbox("Confirm deletion of all saved memories", key=confirmation_key)
        if st.button("Forget all memories", disabled=not confirmed):
            result = _attempt("forget all memories", client.delete_all_memories, sess.user_id)
            if result is not None:
                sess.clear_history()
                st.session_state.notice = f"Forgot {result['deleted_count']} saved memories."
                st.rerun()

    matching = [
        mem for mem in memories
        if any(search in mem.get(field, "").casefold() for field in ("value", "key", "applies_when"))
    ]
    if not matching:
        st.info("No memories match your search.")
    for mem in matching:
        with st.container(border=True):
            st.text(mem["value"])
            st.caption(mem["kind"].replace("_", " ").capitalize())
            if mem.get("applies_when"):
                st.text(f"Applies when {mem['applies_when']}")
            with st.expander("Details"):
                st.text(f"{mem['key']} · Revision {mem['revision']}")
                if mem.get("expires_at"):
                    st.text(f"Expires {mem['expires_at']}")
            if st.button("Forget", key=f"forget_{mem['memory_id']}",
                         help=f"Forget {mem['value']}"):
                result = _attempt("forget this memory", client.delete_memory, sess.user_id, mem["memory_id"])
                if result is not None:
                    sess.clear_history()
                    st.session_state.notice = "Memory forgotten."
                    st.rerun()


def _diagnostics(client: BackendClient, sess: UserSessionState, *, background: bool) -> None:
    if not st.toggle("Show diagnostics"):
        return
    if sess.trace_ids:
        chosen_trace = st.selectbox("Turn trace", options=list(reversed(sess.trace_ids)))
        trace = _attempt("load the turn trace", client.get_trace, sess.user_id, chosen_trace)
        if trace is not None:
            st.json(trace)
    else:
        st.caption("Send a message to inspect its turn trace.")

    if background and st.button("Wait for background jobs"):
        if _attempt("finish background jobs", client.flush) is not None:
            st.rerun()
    jobs = _attempt("load extraction jobs", client.list_jobs, sess.user_id)
    if jobs:
        if any(j["status"] == "failed" for j in jobs) and st.button("Retry failed jobs"):
            if _attempt("retry failed jobs", client.retry_failed) is not None:
                st.rerun()
        st.json(jobs)
    elif jobs == []:
        st.caption("No extraction jobs for this profile.")


def _profile_controls(sess: UserSessionState) -> bool:
    selected = st.selectbox("Profile", ["alice", "bob", "Custom"], key="profile_choice")
    profile = st.text_input("Profile name", max_chars=128, key="custom_profile") if selected == "Custom" else selected
    profile = profile.strip()
    if not profile or profile in (".", "..") or any(ch in "/\\" or ord(ch) < 32 for ch in profile):
        st.info("Enter a profile name without slashes or control characters.")
        return False

    sess.switch_user(profile)
    if st.button("New conversation", type="primary", use_container_width=True):
        sess.start_new_thread()
    if sess.thread_id is None:
        sess.guest_mode = st.toggle("Guest mode", key=f"guest_{sess.conversation_generation}",
                                    help="Turn off profile memory for this conversation.")
    elif not sess.guest_mode:
        st.caption("Guest mode is available in a new conversation.")
    return True


def main() -> None:
    if "harmony_session" not in st.session_state:
        st.session_state.harmony_session = UserSessionState()
    sess = st.session_state.harmony_session
    st.title("Harmony Memory Engine")

    with ExitStack() as connections:
        with st.sidebar:
            st.header("Workspace")
            with st.expander("Connection settings"):
                mode = st.radio("Runtime mode", [OFFLINE, LIVE])
                url = st.text_input("Backend URL", value="http://127.0.0.1:8000", disabled=mode == OFFLINE).strip()
            sess.switch_connection(mode if mode == OFFLINE else f"{mode}:{url.rstrip('/')}")
            if not _profile_controls(sess):
                return

        if mode == OFFLINE:
            client = _offline_backend()
        else:
            try:
                client = BackendClient.from_url(url)
            except (ValueError, httpx.InvalidURL):
                st.error("Enter a valid HTTP or HTTPS backend URL in Connection settings.")
                return
            connections.callback(client.close)

        cfg = _attempt("connect to Harmony", client.get_config)
        if not isinstance(cfg, dict) or "scripted" not in cfg:
            st.info("For HTTP mode, start FastAPI on the configured address. You can also switch to the offline demo.")
            return
        if mode == OFFLINE:
            st.caption("Offline demo · scripted replies · private to this browser session")
        else:
            label = "Scripted replies" if cfg["scripted"] else f"Provider {cfg['provider']}"
            st.caption(f"FastAPI backend · {label}")
        notice = st.session_state.pop("notice", None)
        if notice:
            st.toast(notice)

        with st.sidebar:
            if sess.thread_id and not sess.guest_mode and sess.saving_enabled:
                with st.expander("Conversation memory"):
                    st.caption("Turning off saving removes memories learned from this conversation.")
                    if st.button("Turn off saving"):
                        result = _attempt("turn off saving", client.opt_out_thread, sess.user_id, sess.thread_id)
                        if result is not None:
                            sess.saving_enabled = False
                            sess.clear_history()
                            st.session_state.notice = f"Saving is off. Removed {result['deleted_count']} saved memories."
                            st.rerun()
            with st.expander("Backend details"):
                st.json(cfg)

        background = cfg.get("mode") == "background"
        conversation, memories = st.tabs(["Conversation", "Saved memories"])
        with conversation:
            _conversation(client, sess)
        with memories:
            _saved_memories(client, sess, background=background)
            if not sess.guest_mode:
                _diagnostics(client, sess, background=background)


if __name__ == "__main__":
    main()
