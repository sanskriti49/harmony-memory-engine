"""Tools, the tool-calling loop, the built-in engine and the curator."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone

import httpx
import pytest

from app.agent.curator import Curator
from app.agent.dates import find_date, strip_date
from app.agent.loop import MAX_ROUNDS, run_agent
from app.agent.tools import TOOLS, ToolContext, ToolError, available_tools
from app.llm.base import LLMInvalidOutputError, LLMUnavailableError, ToolTurn
from app.llm.local import LocalBrain, second_person
from app.llm.local_extract import extract_facts
from app.llm.openai_compat import OpenAICompatibleProvider
from app.memory import manual

NOW = datetime(2026, 7, 15, 9, tzinfo=timezone.utc)  # a Wednesday
TODAY = NOW.date()


@pytest.fixture
def ctx(svc):
    return ToolContext(engine=svc.engine, user_id="u", thread_id="t", now=NOW, today=TODAY)


# --- dates --------------------------------------------------------------------

@pytest.mark.parametrize(("text", "expected"), [
    ("call mum tomorrow", date(2026, 7, 16)),
    ("pay rent today", TODAY),
    ("dentist on 2026-08-02", date(2026, 8, 2)),
    ("in 3 days", date(2026, 7, 18)),
    ("send it on Friday", date(2026, 7, 17)),
    ("send it next Friday", date(2026, 7, 24)),
    ("flight on 15 January", date(2027, 1, 15)),
])
def test_dates_are_found_relative_to_today(text, expected):
    assert find_date(text, TODAY).day == expected


def test_impossible_dates_are_ignored_and_dates_can_be_cut_out():
    assert find_date("on 31 February", TODAY) is None
    assert find_date("no date here", TODAY) is None
    text = "call the plumber next Friday"
    assert strip_date(text, find_date(text, TODAY)) == "call the plumber"


# --- tools --------------------------------------------------------------------

@pytest.mark.parametrize(("expression", "value"), [
    ("2 + 3 * 4", 14), ("0.1 + 0.2", 0.3), ("2^10", 1024), ("1,200 / 4", 300), ("sqrt(81)", 9), ("-7 % 3", 2),
])
def test_calculator(ctx, expression, value):
    assert TOOLS["calculate"].run(ctx, {"expression": expression})["result"] == value


@pytest.mark.parametrize("expression", [
    "__import__('os').system('id')", "().__class__", "9**9**9", "10**100", "1/0", "x + 1", "'a' * 9", "[1][0]",
    "(-8) ** 0.5", "", "1" * 300, "open('x')", "(" * 150 + "1" + ")" * 150, "sqrt(-1)",
])
def test_calculator_refuses_anything_but_small_arithmetic(ctx, expression):
    with pytest.raises(ToolError):
        TOOLS["calculate"].run(ctx, {"expression": expression})


def test_unit_conversion(ctx):
    run = TOOLS["convert_units"].run
    assert run(ctx, {"value": 10, "from_unit": "miles", "to_unit": "km"})["result"] == pytest.approx(16.09, abs=0.01)
    assert run(ctx, {"value": 100, "from_unit": "c", "to_unit": "f"})["result"] == pytest.approx(212)
    with pytest.raises(ToolError):
        run(ctx, {"value": 1, "from_unit": "kg", "to_unit": "km"})


def test_task_tools(ctx):
    added = TOOLS["add_task"].run(ctx, {"title": "Call the plumber", "due": "tomorrow"})["added"]
    assert added["due_on"] == "2026-07-16" and not added["overdue"]
    TOOLS["add_task"].run(ctx, {"title": "Buy milk"})
    assert len(TOOLS["list_tasks"].run(ctx, {})["tasks"]) == 2
    assert TOOLS["complete_task"].run(ctx, {"title": "the plumber"})["completed"]["status"] == "done"
    assert [t["title"] for t in TOOLS["list_tasks"].run(ctx, {})["tasks"]] == ["Buy milk"]
    with pytest.raises(ToolError):
        TOOLS["complete_task"].run(ctx, {"title": "walk the dog"})
    with pytest.raises(ToolError, match="sensitive"):
        TOOLS["add_task"].run(ctx, {"title": "Refill my insulin prescription for diabetes"})


def test_tools_only_see_their_own_user(ctx, svc):
    manual.add_memory(svc.engine, "other", "Lives in Oslo", key="residence.city")
    svc.repo.add_task("other", "Secret plan")
    assert TOOLS["search_memory"].run(ctx, {"query": "where do I live"}) == {"matches": []}
    assert TOOLS["list_tasks"].run(ctx, {}) == {"tasks": []}


def test_tools_offered_follow_permissions(ctx):
    def names():
        return {t.name for t in available_tools(ctx)}

    assert {"search_memory", "add_task", "calculate"} <= names()
    ctx.can_write = False
    assert "add_task" not in names() and "complete_task" not in names() and "search_memory" in names()
    ctx.can_read = False
    assert names() == {"calculate", "convert_units", "look_up_date"}


# --- loop ---------------------------------------------------------------------

def call(name, args, cid="c1"):
    return ToolTurn(tool_calls=[{"id": cid, "type": "function", "function": {"name": name, "arguments": args}}])


class ScriptedAgent:
    def __init__(self, *turns):
        self.turns, self.seen, self.plain = list(turns), [], 0

    def tool_turn(self, messages, *, tools, **options):
        self.seen.append((list(messages), [t["function"]["name"] for t in tools]))
        turn = self.turns.pop(0)
        if isinstance(turn, Exception):
            raise turn
        return turn

    def complete(self, messages, **options):
        self.plain += 1
        return "plain answer"


PROMPT = [{"role": "system", "content": "s"}, {"role": "user", "content": "hi"}]


def test_loop_feeds_results_back_and_reports_steps(ctx):
    llm, events = ScriptedAgent(call("calculate", '{"expression":"6*7"}'), ToolTurn("It is 42.")), []
    result = run_agent(llm, PROMPT, ctx, emit=events.append)
    assert result.text == "It is 42." and result.steps == [{"tool": "calculate", "ok": True}]
    assert json.loads(llm.seen[1][0][-1]["content"])["result"] == 42
    assert [e["status"] for e in events] == ["running", "done"]


def test_loop_survives_unknown_tools_and_bad_arguments(ctx):
    llm = ScriptedAgent(call("delete_everything", "{}"), call("calculate", "not json"), ToolTurn("ok"))
    result = run_agent(llm, PROMPT, ctx)
    assert result.text == "ok" and [s["ok"] for s in result.steps] == [False, False]


def test_a_model_cannot_use_a_tool_it_was_not_offered(ctx, svc):
    ctx.can_write = False
    run_agent(ScriptedAgent(call("add_task", '{"title":"sneaky"}'), ToolTurn("ok")), PROMPT, ctx)
    assert svc.repo.list_tasks("u") == []


def test_last_round_offers_no_tools(ctx):
    llm = ScriptedAgent(*[call("calculate", '{"expression":"1"}')] * MAX_ROUNDS, ToolTurn("done"))
    assert run_agent(llm, PROMPT, ctx).text == "done"
    assert llm.seen[-1][1] == []


def test_models_without_tool_support_still_answer(ctx):
    for error in (LLMUnavailableError("http_400"), LLMInvalidOutputError("bad")):
        assert run_agent(ScriptedAgent(error), PROMPT, ctx).text == "plain answer"
    with pytest.raises(LLMUnavailableError):
        run_agent(ScriptedAgent(LLMUnavailableError("http_429")), PROMPT, ctx)


def test_a_saved_task_is_acknowledged_even_if_the_model_then_fails(ctx, svc):
    result = run_agent(ScriptedAgent(call("add_task", '{"title":"Buy milk"}'), LLMUnavailableError("timeout")), PROMPT, ctx)
    assert result.text.startswith("That's done")
    assert len(svc.repo.list_tasks("u")) == 1


def test_provider_sends_tools_and_reads_calls():
    def handler(request):
        body = json.loads(request.content)
        assert body["tools"][0]["function"]["name"] == "calculate"
        return httpx.Response(200, json={"choices": [{"finish_reason": "tool_calls", "message": {"content": None, "tool_calls": [
            {"id": "x", "type": "function", "function": {"name": "calculate", "arguments": '{"expression":"1+1"}'}}]}}]})

    llm = OpenAICompatibleProvider(base_url="https://provider.invalid/v1", api_key="k", model="m", name="openai_compatible",
                                   transport=httpx.MockTransport(handler))
    try:
        turn = llm.tool_turn(PROMPT, tools=[TOOLS["calculate"].spec()], purpose="response")
        assert turn.tool_calls[0]["function"]["name"] == "calculate"
    finally:
        llm.close()


# --- built-in engine ----------------------------------------------------------

def facts(text, existing=()):
    return {f["value"] for f in extract_facts(text, list(existing), TODAY)}


@pytest.mark.parametrize(("text", "expected"), [
    ("Hi, my name is Priya and I live in Pune.", {"Name is Priya", "Lives in Pune"}),
    ("I have a dog named Bruno", {"Has a dog named Bruno"}),
    ("I hate loud restaurants", {"Dislikes loud restaurants"}),
])
def test_built_in_extraction(text, expected):
    assert expected <= facts(text)


@pytest.mark.parametrize("text", ["What is the capital of France?", "ok thanks", "Can you suggest a film?", "How far is 10 miles in km?"])
def test_built_in_extraction_ignores_questions_and_small_talk(text):
    assert facts(text) == set()


def test_built_in_tool_choice():
    offered = [t.spec() for t in TOOLS.values()]

    def chosen(text):
        turn = LocalBrain().tool_turn([{"role": "system", "content": "Today is Wednesday, 2026-07-15."},
                                       {"role": "user", "content": text}], tools=offered, purpose="response")
        return turn.tool_calls[0]["function"]["name"] if turn.tool_calls else None

    assert chosen("How far is a 10 mile run in km?") == "convert_units"
    assert chosen("What's 18% of 2400?") == "calculate"
    assert chosen("Remind me to call the plumber tomorrow") == "add_task"
    assert chosen("Plan my day") == "briefing"
    assert chosen("How many days until 25 December?") == "look_up_date"
    assert chosen("Where do I live?") == "search_memory"
    assert chosen("Write me a poem about the sea") is None


def test_second_person():
    assert second_person("Lives in Pune") == "You live in Pune"
    assert second_person("Has a dog named Bruno") == "You have a dog named Bruno"


# --- curator ------------------------------------------------------------------

def test_curator_proposes_but_never_changes_anything(svc):
    add = lambda value, **kw: manual.add_memory(svc.engine, "u", value, **kw)  # noqa: E731
    add("Likes coriander", kind="preference")
    add("Dislikes coriander", kind="preference")
    add("Conference pass", kind="event", expires_at=datetime.now(timezone.utc) + timedelta(days=2))
    before = [(r.memory_id, r.revision) for r in svc.repo.list_memories("u")]
    report = Curator(svc.engine).run("u", datetime.now(timezone.utc))
    assert {s["type"] for s in report["suggestions"]} == {"conflict", "expiring"}
    assert report["used_model"] is False and {g["id"] for g in report["gaps"]} >= {"identity.name", "residence"}
    assert [(r.memory_id, r.revision) for r in svc.repo.list_memories("u")] == before


def test_only_what_is_still_unknown_is_asked(svc):
    asked = lambda: {g["id"] for g in Curator(svc.engine).run("u", datetime.now(timezone.utc))["gaps"]}  # noqa: E731
    assert {"work", "likes", "people", "date"} <= asked()
    manual.add_memory(svc.engine, "u", "Is a 4th-year student at a university", kind="fact")
    manual.add_memory(svc.engine, "u", "Likes masala chai", kind="preference")
    assert not {"work", "likes"} & asked() and {"people", "date"} <= asked()


class Reviewer:
    generative = True

    def __init__(self, relation, merged=""):
        self.reply = json.dumps({"verdicts": [{"pair": 1, "relation": relation, "merged": merged}]})

    def complete(self, messages, **options):
        return self.reply


@pytest.mark.parametrize(("merged", "used"), [
    ("Likes long trail running", True),
    ("Likes long trail running and owns a yacht", False),
])
def test_model_merges_may_not_invent_details(svc, merged, used):
    manual.add_memory(svc.engine, "u", "Likes trail running", kind="preference")
    manual.add_memory(svc.engine, "u", "Likes long trail running", kind="preference")
    report = Curator(svc.engine, Reviewer("duplicate", merged)).run("u", NOW)
    assert ("yacht" in json.dumps(report["suggestions"])) is False
    assert (report["suggestions"][0]["actions"][0]["value"] == merged) is used


def test_model_can_clear_a_false_alarm(svc):
    manual.add_memory(svc.engine, "u", "Likes trail running", kind="preference")
    manual.add_memory(svc.engine, "u", "Likes long trail running", kind="preference")
    assert Curator(svc.engine, Reviewer("distinct")).run("u", NOW)["suggestions"] == []
