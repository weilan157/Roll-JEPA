import json

import pytest

from ..labels import (
    load_condition_labels,
    load_label_entries,
    task_name_to_instruction,
    write_condition_labels,
)
from ..schema import (
    ConditionParseError,
    SemanticStep,
    StructuredCondition,
    align_condition_to_instruction,
    build_parser_prompt,
    parse_condition_output,
)


def test_prompt_contains_closed_sets_and_instruction():
    prompt = build_parser_prompt("put the red mug on the plate")
    assert '"pick"' in prompt and '"counterclockwise"' in prompt
    assert "put the red mug on the plate" in prompt
    assert "JSON object" in prompt
    with pytest.raises(ValueError):
        build_parser_prompt("  ")


def test_parse_tolerates_reasoning_and_code_fence():
    payload = {
        "steps": [
            {
                "skill": "pick_up", "source": "Red_Bowl", "target": "none",
                "relation": "none", "direction": "none", "gripper": "closed",
                "speed": 0.4, "extra": "ignored",
            },
            {
                "skill": "put", "source": "red bowl", "target": "plate",
                "relation": "onto", "direction": "none", "gripper": "release",
                "speed": None,
            },
        ]
    }
    raw = "Let me parse this.\n```json\n" + json.dumps(payload) + "\n```\nDone."
    condition = parse_condition_output(raw)
    assert len(condition.steps) == 2
    first, second = condition.steps
    assert first.skill == "pick"
    assert first.source == "red bowl"
    assert first.gripper == "close"
    assert first.speed == 0.4
    assert second.skill == "place"
    assert second.relation == "on"
    assert second.gripper == "open"
    assert second.speed is None


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "no json here",
        '{"steps": []}',
        '{"steps": [{"skill": "teleport"}]}',
        '{"steps": [{"skill": "pick", "speed": 1.5}]}',
        json.dumps({"steps": [{"skill": "pick"}] * 5}),
        '{"steps": "pick"}',
    ],
)
def test_invalid_outputs_raise_condition_parse_error(raw):
    with pytest.raises(ConditionParseError):
        parse_condition_output(raw)


def test_condition_enforces_step_limit_and_roundtrips():
    step = SemanticStep(skill="open", source="top drawer", gripper="open")
    condition = StructuredCondition((step,))
    roundtrip = StructuredCondition.from_dict(condition.to_dict())
    assert roundtrip == condition
    assert condition.to_dict()["steps"][0]["relation"] == "none"
    with pytest.raises(ValueError):
        StructuredCondition(())
    with pytest.raises(ValueError):
        StructuredCondition((step,) * 5)
    with pytest.raises(ValueError):
        StructuredCondition.from_dict({"steps": [{"skill": "pick"}] * 5})


def test_instruction_guardrails_fix_in_relation_and_close_pronoun():
    raw = json.dumps({"steps": [
        {"skill": "pick", "source": "milk", "gripper": "close"},
        {"skill": "place", "source": "milk", "target": "basket",
         "relation": "on", "gripper": "open"},
    ]})
    parsed = parse_condition_output(
        raw, instruction="pick up the milk and place it in the basket"
    )
    assert parsed.steps[1].relation == "in"
    # "on" stays "on" when the instruction uses on.
    on_condition = StructuredCondition.from_dict({"steps": [
        {"skill": "pick", "source": "milk", "gripper": "close"},
        {"skill": "place", "source": "milk", "target": "basket",
         "relation": "on", "gripper": "open"},
    ]})
    still_on = align_condition_to_instruction(on_condition, "put the milk on the basket")
    assert still_on.steps[1].relation == "on"

    raw_close = json.dumps({"steps": [
        {"skill": "pick", "source": "black bowl", "gripper": "close"},
        {"skill": "place", "source": "black bowl",
         "target": "bottom drawer of the cabinet", "relation": "in", "gripper": "open"},
        {"skill": "close", "source": "cabinet", "gripper": "none"},
    ]})
    fixed = parse_condition_output(
        raw_close,
        instruction=(
            "put the black bowl in the bottom drawer of the cabinet and close it"
        ),
    )
    assert fixed.steps[2].source == "bottom drawer of the cabinet"
    # A different instruction without an explicit pronoun must not rewrite it.
    untouched = parse_condition_output(raw_close, instruction="close the cabinet")
    assert untouched.steps[2].source == "cabinet"


def test_instruction_guardrails_remove_spurious_pick_and_add_missing_pick():
    push_raw = json.dumps({"steps": [
        {"skill": "pick", "source": "plate", "gripper": "close"},
        {"skill": "push", "source": "plate", "direction": "forward", "gripper": "none"},
    ]})
    push = parse_condition_output(
        push_raw, instruction="push the plate to the front of the stove"
    )
    assert [step.skill for step in push.steps] == ["push"]

    put_raw = json.dumps({"steps": [
        {"skill": "turn_on", "source": "stove", "gripper": "none"},
        {"skill": "place", "source": "moka pot", "target": "stove",
         "relation": "on", "gripper": "open"},
    ]})
    put = parse_condition_output(
        put_raw,
        instruction="turn on the stove and put the moka pot on it",
    )
    assert [step.skill for step in put.steps] == ["turn_on", "pick", "place"]
    assert put.steps[1].source == "moka pot" and put.steps[1].gripper == "close"


def test_guardrail_drops_open_when_instruction_only_asks_to_close():
    raw = json.dumps({"steps": [
        {"skill": "open", "source": "top drawer of the cabinet", "gripper": "none"},
        {"skill": "close", "source": "top drawer of the cabinet", "gripper": "none"},
    ]})
    closed = parse_condition_output(
        raw, instruction="close the top drawer of the cabinet"
    )
    assert [step.skill for step in closed.steps] == ["close"]
    # An explicit open request must keep both steps.
    both = parse_condition_output(
        raw, instruction="open the top drawer of the cabinet and close it"
    )
    assert [step.skill for step in both.steps] == ["open", "close"]


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        (
            "KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it",
            "turn on the stove and put the moka pot on it",
        ),
        (
            "LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate",
            "put the white mug on the left plate",
        ),
        (
            "STUDY_SCENE1_pick_up_the_book",
            "pick up the book",
        ),
        ("open_the_top_drawer", "open the top drawer"),
    ],
)
def test_task_name_to_instruction(name, expected):
    assert task_name_to_instruction(name) == expected


def test_label_file_roundtrip(tmp_path):
    conditions = {
        "task_a": StructuredCondition.from_dict({
            "steps": [{"skill": "pick", "source": "mug", "gripper": "close"}]
        }),
        "task_b": StructuredCondition.from_dict({
            "steps": [{"skill": "open", "source": "drawer", "gripper": "none"}]
        }),
    }
    path = write_condition_labels(
        tmp_path / "labels.json", conditions,
        instructions={"task_a": "pick up the mug"},
        raw_outputs={"task_a": '{"steps": [...]}'},
        latencies_ms={"task_a": 12.3456},
        generator={"model_id": "Qwen/Qwen3.5-2B"},
    )
    loaded = load_condition_labels(path)
    assert loaded == conditions
    entries = load_label_entries(path)
    assert entries["task_a"]["instruction"] == "pick up the mug"
    assert entries["task_a"]["latency_ms"] == 12.346
    assert entries["task_b"]["instruction"] == "task b"
    payload = json.loads(path.read_text())
    assert payload["format"] == "roll_jepa_qwen35_condition_labels"


def test_label_file_rejects_wrong_format(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"format": "other", "version": 1}))
    with pytest.raises(ValueError):
        load_condition_labels(path)
