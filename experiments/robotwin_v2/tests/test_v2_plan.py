"""CPU tests for V2 structured plans, semantic phrases and progress management."""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path

import pytest
import torch

from experiments.robotwin_v2.progress import (
    FAILED,
    RUNNING,
    SUCCEEDED,
    ProgressEvent,
    ProgressHead,
    ProgressOutput,
    SubtaskManager,
    progress_loss,
    progress_targets_from_segments,
)
from experiments.robotwin_v2.schema import (
    PlanParseError,
    Subtask,
    TaskPlan,
    load_plan_table,
)
from experiments.robotwin_v2.text import (
    FIELD_VOCABS,
    TASK_FIELDS,
    TARGET_FIELDS,
    build_role_phrases,
    collate_field_ids,
    field_ids_for_step,
    plan_step_features,
    tokenize_role_phrases,
)
from experiments.robotwin_v2.policy import plan_semantic_inputs


HANDOVER = {
    "version": "roll_jepa.v2.task_plan.v1",
    "goal": "hand the red block from the left arm to the right arm and place it on the blue target",
    "steps": [
        {"skill": "pick", "arm": "left", "source": "red block", "gripper": "close"},
        {"skill": "handover", "arm": "both", "source": "red block", "from_arm": "left", "to_arm": "right"},
        {"skill": "place", "arm": "right", "source": "red block", "target": "blue target", "relation": "on", "gripper": "open"},
    ],
}


def test_task_plan_parses_handover_and_roundtrips_json():
    plan = TaskPlan.from_dict(HANDOVER)
    assert len(plan) == 3
    assert plan.skills == ("pick", "handover", "place")
    handover = plan.task_at(1)
    assert handover.arm == "both"
    assert handover.from_arm == "left" and handover.to_arm == "right"
    assert plan.task_at(2).target == "blue target"
    assert plan.task_at(2).relation == "on"
    restored = TaskPlan.from_json(plan.to_json())
    assert restored.to_dict() == plan.to_dict()
    assert plan.task_at(0).index == 0 and plan.task_at(2).index == 2


def test_task_plan_normalizes_aliases_and_phrases():
    plan = TaskPlan.from_dict(
        {
            "goal": "  put the  red block on the blue target  ",
            "steps": [
                {"skill": "pick_up", "arm": "left", "source": "Red_Block"},
                {"skill": "put", "arm": "right", "source": "red block", "target": "blue target", "relation": "on_top_of"},
            ],
        }
    )
    assert plan.goal == "put the red block on the blue target"
    assert plan.task_at(0).skill == "pick"
    assert plan.task_at(0).source == "red block"
    assert plan.task_at(1).skill == "place"
    assert plan.task_at(1).relation == "on"


@pytest.mark.parametrize(
    "payload, fragment",
    [
        ({"goal": "x", "steps": []}, "steps"),
        ({"goal": "x", "steps": [{"arm": "left"}]}, "skill"),
        ({"goal": "x", "steps": [{"skill": "pick", "arm": "left"}]}, "source"),
        ({"goal": "x", "steps": [{"skill": "handover", "arm": "both", "source": "block", "from_arm": "left"}]}, "from_arm"),
        ({"goal": "x", "steps": [{"skill": "place", "arm": "right", "source": "block"}]}, "target"),
        ({"goal": "x", "steps": [{"skill": "pick", "arm": "left", "source": "block", "extra": 1}]}, "Unknown"),
        ({"goal": "", "steps": [{"skill": "pick", "arm": "left", "source": "block"}]}, "goal"),
    ],
)
def test_task_plan_rejects_invalid_plans(payload, fragment):
    with pytest.raises(PlanParseError) as error:
        TaskPlan.from_dict(payload)
    assert fragment.lower() in str(error.value).lower()


def test_handover_arm_validation_and_speed():
    with pytest.raises(PlanParseError):
        Subtask.from_dict({"skill": "handover", "source": "block", "from_arm": "left", "to_arm": "left"})
    step = Subtask.from_dict({"skill": "move", "arm": "right", "source": "block", "target": "tray", "speed": 0.5})
    assert step.speed == 0.5
    with pytest.raises(PlanParseError):
        Subtask.from_dict({"skill": "move", "arm": "right", "source": "block", "speed": 2.0})


def test_role_phrases_and_field_ids_cover_handover():
    plan = TaskPlan.from_dict(HANDOVER)
    for index in range(len(plan)):
        phrases, fields = plan_step_features(plan, index)
        assert set(phrases) == {"source", "target", "task"}
        assert all(isinstance(value, str) and value for value in phrases.values())
        assert set(fields) == set(FIELD_VOCABS)
        assert 0 <= fields["skill"] < len(FIELD_VOCABS["skill"])
        assert 0 <= fields["arm"] < len(FIELD_VOCABS["arm"])
    handover_phrases = build_role_phrases(plan, 1)
    assert "from arm: left" in handover_phrases["task"]
    assert "to arm: right" in handover_phrases["task"]
    assert "handover" in handover_phrases["task"]
    assert "goal:" in handover_phrases["task"]
    assert "relation:" in build_role_phrases(plan, 2)["target"]
    assert set(TARGET_FIELDS) == {"relation", "direction"}
    assert "skill" in TASK_FIELDS and "arm" in TASK_FIELDS


class _FakeTokenizer:
    def __call__(
        self, texts, padding=True, truncation=True, max_length=64,
        return_tensors="pt", return_attention_mask=True,
    ):
        self.last_texts = list(texts)
        encoded = []
        for text in texts:
            tokens = [1 + (ord(char) % 120) for char in text[:max_length]]
            encoded.append(tokens or [1])
        width = max(len(tokens) for tokens in encoded)
        ids = torch.zeros(len(encoded), width, dtype=torch.long)
        mask = torch.zeros(len(encoded), width, dtype=torch.long)
        for row, tokens in enumerate(encoded):
            ids[row, : len(tokens)] = torch.tensor(tokens)
            mask[row, : len(tokens)] = 1
        return {"input_ids": ids, "attention_mask": mask}


def test_tokenize_role_phrases_and_plan_semantic_inputs():
    plan = TaskPlan.from_dict(HANDOVER)
    tokenizer = _FakeTokenizer()
    phrases = [build_role_phrases(plan, index) for index in range(3)]
    encoded = tokenize_role_phrases(tokenizer, phrases)
    assert encoded["input_ids"].shape[:2] == (3, 3)
    assert encoded["attention_mask"].shape == encoded["input_ids"].shape
    assert len(tokenizer.last_texts) == 9
    fields = collate_field_ids([field_ids_for_step(plan.task_at(index)) for index in range(3)])
    assert fields["skill"].tolist() == [0, 10, 1]
    prepared = plan_semantic_inputs([plan, plan], [0, 2], tokenizer=tokenizer)
    assert prepared["input_ids"].shape[:2] == (2, 3)
    assert prepared["field_ids"]["skill"].tolist() == [0, 1]
    assert len(prepared["role_phrases"]) == 2


def test_load_plan_table_validates_all_entries(tmp_path):
    path = tmp_path / "plans.json"
    path.write_text('{"task_a": ' + TaskPlan.from_dict(HANDOVER).to_json() + "}")
    table = load_plan_table(path)
    assert table["task_a"].goal == TaskPlan.from_dict(HANDOVER).goal
    path.write_text('{"task_a": {"goal": "x", "steps": []}}')
    with pytest.raises(PlanParseError):
        load_plan_table(path)


def test_progress_head_shapes_and_loss_ignores_masked_labels():
    head = ProgressHead(input_dim=16, hidden_dim=8, dropout=0.0).eval()
    features = torch.randn(2, 16)
    output = head(features)
    assert output.logits.shape == (2, 3)
    assert output.completion_logits.shape == (2, 1)
    assert output.probabilities.shape == (2, 3)
    assert torch.allclose(output.probabilities.sum(-1), torch.ones(2), atol=1e-6)
    labels = torch.tensor([SUCCEEDED, -100], dtype=torch.long)
    losses = progress_loss(output, labels)
    assert torch.isfinite(losses["loss"])
    assert losses["completion"].ndim == 0
    # When all labels are masked the losses are finite zeros.
    masked = progress_loss(output, torch.tensor([-100, -100]))
    assert float(masked["loss"].detach()) == 0.0


def test_progress_targets_from_segments_and_failure_override():
    labels = progress_targets_from_segments(total_frames=10, segment_ends=[5, 10], success_window=1)
    assert labels.tolist() == [RUNNING, RUNNING, RUNNING, RUNNING, SUCCEEDED,
                               RUNNING, RUNNING, RUNNING, RUNNING, SUCCEEDED]
    failed = progress_targets_from_segments(
        total_frames=10, segment_ends=[5, 10], success_window=1, failure_at=7
    )
    assert failed[6] == RUNNING and failed[7] == FAILED and failed[9] == FAILED
    with pytest.raises(ValueError):
        progress_targets_from_segments(total_frames=10, segment_ends=[4, 9])


def test_subtask_manager_advances_and_drops_stale_action_queue():
    plan = TaskPlan.from_dict(HANDOVER)
    manager = SubtaskManager(plan=plan, success_patience=1)
    queue = deque([0, 1, 2, 3])
    event = manager.update({"probabilities": [0.1, 0.8, 0.1]}, queue)
    assert event is ProgressEvent.ADVANCE
    assert manager.step_index == 1
    assert len(queue) == 0
    assert manager.current_subtask.skill == "handover"
    assert manager.current_role_phrases["task"].find("from arm") >= 0
    queue.extend([4, 5])
    event = manager.update({"probabilities": [0.1, 0.2, 0.7]}, queue)
    assert event is ProgressEvent.RETRY
    assert manager.step_index == 1  # retry keeps the same subtask
    assert len(queue) == 0
    manager.update({"probabilities": [0.1, 0.2, 0.7]}, queue)
    # max_retries=1 -> second failure requests replanning.
    assert manager.event_history[-1] == ProgressEvent.REPLAN.value
    assert manager.step_index == 1
    manager.update({"probabilities": [0.1, 0.9, 0.0]}, queue)
    assert manager.step_index == 2
    event = manager.update({"probabilities": [0.0, 1.0, 0.0]}, queue)
    assert event is ProgressEvent.DONE and manager.done
    assert manager.current_subtask is None
    assert manager.current_role_phrases is None
    manager.reset(queue)
    assert manager.step_index == 0 and not manager.done


def test_subtask_manager_patience_and_logits_input():
    plan = TaskPlan.from_dict(HANDOVER)
    manager = SubtaskManager(plan=plan, success_patience=2)
    queue = deque([9, 9])
    event = manager.update({"logits": torch.tensor([0.0, 3.0, 0.0])}, queue)
    assert event is ProgressEvent.CONTINUE
    assert manager.step_index == 0 and len(queue) == 2  # no switch yet, keep executing
    event = manager.update({"logits": torch.tensor([0.0, 3.0, 0.0])}, queue)
    assert event is ProgressEvent.ADVANCE
    assert manager.step_index == 1 and len(queue) == 0
    output = ProgressOutput(
        logits=torch.tensor([[0.0, 4.0, 0.0]]),
        completion_logits=torch.tensor([[4.0]]),
    )
    manager2 = SubtaskManager(plan=plan)
    event = manager2.update(output, deque())
    assert event is ProgressEvent.ADVANCE
    assert float(output.completion_probability) > 0.9


def test_robotwin_b_split_is_a_disjoint_partition_and_pairs_are_consistent():
    path = Path(__file__).resolve().parents[1] / "robotwin_b_split.json"
    split = json.loads(path.read_text())
    assert split["status"] == "UNVERIFIED_PROPOSAL"
    train = set(split["train"])
    validation = set(split["validation"])
    blind = set(split["blind_test"])
    assert len(train) == 35 and len(validation) == 5 and len(blind) == 10
    assert len(train | validation | blind) == 50
    assert not (train & validation) and not (train & blind) and not (validation & blind)
    held_out = validation | blind
    for source, target in split["pairs"]:
        assert source in train, source
        assert target in held_out, target
    assert "handover_mic" in blind and "click_alarmclock" in blind
    assert "place_a2b_right" in blind and "turn_switch" in validation


def test_mini_benchmark_and_blind_plan_tables_are_valid_and_disjoint():
    base = Path(__file__).resolve().parents[1]
    train = load_plan_table(base / "plans/robotwin_task_plans_train_mini.json")
    val = load_plan_table(base / "plans/robotwin_task_plans_val.json")
    blind = load_plan_table(base / "plans/robotwin_task_plans_blind_draft.json")
    assert set(train) == {"click_bell", "handover_block", "place_a2b_left"}
    assert set(val) == {"turn_switch"}
    assert set(blind) == {"click_alarmclock", "handover_mic", "place_a2b_right"}
    assert not (set(train) & set(val))
    assert not (set(train) & set(blind))
    assert not (set(val) & set(blind))
    assert train["handover_block"].skills == ("pick", "handover", "place")
    assert val["turn_switch"].skills == ("press",)
    assert blind["click_alarmclock"].skills == ("press",)
    # Evidence-faithful blind plan: receiver keeps holding; no invented place step.
    assert blind["handover_mic"].skills == ("pick", "handover")
    assert blind["handover_mic"].goal == "pick up the microphone and hand it over to the other arm"
    assert blind["handover_mic"].task_at(1).from_arm == "right"
    assert blind["handover_mic"].task_at(1).to_arm == "left"
    assert blind["place_a2b_right"].skills == ("pick", "place")
    assert blind["place_a2b_right"].task_at(1).relation == "right_of"
    audit = json.loads((base / "results/blind_task_audit.json").read_text())
    assert audit["verification"]["cache_verification"]["all_checks_pass"] is True
    assert audit["verification"]["plan_table_verification"]["dataset_integration"]["ok"] is True
    assert audit["summary"]["retained_frames_total"] == 19832
