"""Tests for the V2 structured planner prompt and parser."""

from __future__ import annotations

import json

import pytest

from experiments.robotwin_v2.planner import (
    SYSTEM_PROMPT,
    build_plan_messages,
    extract_json_object,
    parse_plan_output,
)
from experiments.robotwin_v2.schema import PlanParseError


RAW_PLAN = {
    "version": "roll_jepa.v2.task_plan.v1",
    "goal": "hand the red block from the left arm to the right arm and place it on the blue pad",
    "steps": [
        {"skill": "pick", "arm": "left", "source": "red block", "gripper": "close"},
        {
            "skill": "handover",
            "arm": "both",
            "source": "red block",
            "from_arm": "left",
            "to_arm": "right",
        },
        {
            "skill": "place",
            "arm": "right",
            "source": "red block",
            "target": "blue pad",
            "relation": "on",
            "gripper": "open",
        },
    ],
}


def test_build_plan_messages_includes_schema_and_instruction():
    messages = build_plan_messages("put the cup on the plate")
    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert "handover" in messages[0]["content"]
    assert "press" in messages[0]["content"]
    assert messages[1]["role"] == "user"
    assert "put the cup on the plate" in messages[1]["content"]
    with pytest.raises(ValueError):
        build_plan_messages("  ")
    assert "JSON" in SYSTEM_PROMPT and "arm" in SYSTEM_PROMPT


def test_parse_plan_output_strips_code_fence_and_surrounding_text():
    raw = "Here is the plan:\n```json\n" + json.dumps(RAW_PLAN) + "\n```\nDone."
    plan = parse_plan_output(raw)
    assert plan.goal.startswith("hand the red block")
    assert [step.skill for step in plan.steps] == ["pick", "handover", "place"]
    assert plan.steps[1].from_arm == "left" and plan.steps[1].to_arm == "right"
    assert plan.steps[2].relation == "on"
    assert extract_json_object(raw)["goal"] == RAW_PLAN["goal"]


def test_parse_plan_output_reports_invalid_json_and_schema_errors():
    with pytest.raises(PlanParseError):
        parse_plan_output("I cannot produce a plan.")
    with pytest.raises(PlanParseError):
        parse_plan_output('{"goal": "x", "steps": []}')
    bad = dict(RAW_PLAN, steps=[{"skill": "pick", "arm": "left"}])
    with pytest.raises(PlanParseError):
        parse_plan_output(json.dumps(bad))
    unknown = dict(RAW_PLAN, steps=[{"skill": "pick", "arm": "left", "source": "block", "reason": "x"}])
    with pytest.raises(PlanParseError):
        parse_plan_output(json.dumps(unknown))
