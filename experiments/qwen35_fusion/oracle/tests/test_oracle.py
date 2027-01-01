"""CPU tests for the frozen blind suite, oracle geometry and adapter utilities."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.qwen35_fusion.arch.tasks import COMPLEX_TASKS, ORIGINAL_UNSEEN_TASKS
from experiments.qwen35_fusion.labels import load_condition_labels
from experiments.qwen35_fusion.oracle.blind_suite import (
    ORACLE_LABELS_PATH,
    V2_LABELS_PATH,
    load_suite,
    task_names,
)
from experiments.qwen35_fusion.oracle.geometry import (
    geometry_vector,
    goal_predicates,
    goal_spec,
    gripper_is_closed,
    map_target,
    single_step_condition,
    step_bodies,
    update_phase,
)
from experiments.qwen35_fusion.oracle.geometry_policy import (
    GeometryResidualAdapter,
    load_geometry_adapter,
    save_geometry_adapter,
)
from experiments.qwen35_fusion.oracle.train_geometry_adapter import (
    _batch,
    _make_split,
    _masked_l1,
    _task_subset,
)
from experiments.qwen35_fusion.schema import StructuredCondition


# ---------------------------------------------------------------------------
# Fake simulator plumbing
# ---------------------------------------------------------------------------


def _fake_env(
    bodies: list[str],
    positions: dict[str, list[float]],
    *,
    objects: list[str] | None = None,
    fixtures: list[str] | None = None,
    goal_state: list[list[str]] | None = None,
    predicate_values: dict[tuple, bool] | None = None,
):
    xpos = np.zeros((len(bodies), 3), dtype=np.float64)
    for index, name in enumerate(bodies):
        xpos[index] = positions.get(name, [0.0, 0.0, 0.0])
    body_index = {name: index for index, name in enumerate(bodies)}
    predicate_values = predicate_values or {}

    def eval_predicate(state):
        return predicate_values.get(tuple(state), False)

    inner = SimpleNamespace(
        sim=SimpleNamespace(
            model=SimpleNamespace(body_names=list(bodies)),
            data=SimpleNamespace(body_xpos=xpos),
        ),
        objects_dict={name: object() for name in (objects or [])},
        fixtures_dict={name: object() for name in (fixtures or [])},
        parsed_problem={"goal_state": list(goal_state or [])},
        _eval_predicate=eval_predicate,
    )
    return SimpleNamespace(env=inner)


# ---------------------------------------------------------------------------
# Frozen blind suite
# ---------------------------------------------------------------------------


def test_blind_suite_is_frozen_and_disjoint():
    suite = load_suite()
    assert suite["name"] == "adapter-centric-blind-libero90-v1"
    assert suite["version"] == 1
    assert suite["protocol"]["target_demonstrations"] == 0
    tasks = suite["tasks"]
    assert len(tasks) == 12
    names = [entry["task_name"] for entry in tasks]
    ids = [entry["id"] for entry in tasks]
    assert len(set(names)) == len(names)
    assert len(set(ids)) == len(ids)

    train = set(load_condition_labels("experiments/qwen35_fusion/runs/condition_labels.json"))
    v2 = set(load_condition_labels(V2_LABELS_PATH))
    previous = set(COMPLEX_TASKS.values()) | set(ORIGINAL_UNSEEN_TASKS.values())
    assert not (set(names) & train)
    assert not (set(names) & previous)
    assert set(names) <= v2
    assert all(entry["phase_mode"] in {"pick_place", "first_goal_then_grip", "grip_then_goal"} for entry in tasks)
    assert all(entry["steps"] == len(load_condition_labels(ORACLE_LABELS_PATH)[entry["task_name"]].steps) for entry in tasks)


def test_oracle_labels_differ_only_on_documented_tasks():
    v2 = load_condition_labels(V2_LABELS_PATH)
    oracle = load_condition_labels(ORACLE_LABELS_PATH)
    mapping = task_names()
    changed = []
    for task_id, task_name in mapping.items():
        if v2[task_name].to_dict() != oracle[task_name].to_dict():
            changed.append(task_id)
    assert changed == ["b5_drawer_bowl_top", "b6_butter_back_drawer"]
    # b5: place on top of the cabinet, not inside the top drawer.
    b5 = oracle[mapping["b5_drawer_bowl_top"]]
    assert b5.steps[-1].skill == "place"
    assert b5.steps[-1].target == "cabinet"
    assert b5.steps[-1].relation == "on"
    # b6: the spatial qualifier "at the back" is restored.
    b6 = oracle[mapping["b6_butter_back_drawer"]]
    assert b6.steps[1].direction == "backward"


# ---------------------------------------------------------------------------
# Geometry mapping and vectors
# ---------------------------------------------------------------------------


def test_map_target_region_and_fixture_mapping():
    env = _fake_env(
        bodies=[
            "gripper0_eef",
            "plate_1_main",
            "wooden_cabinet_1_cabinet_top",
            "wooden_two_layer_shelf_1_main",
            "desk_caddy_1_main",
        ],
        positions={},
        objects=["plate_1", "white_bowl_1"],
        fixtures=["wooden_cabinet_1", "wooden_two_layer_shelf_1", "desk_caddy_1"],
    )
    assert map_target("kitchen_table_plate_right_region", env) == "plate_1_main"
    assert map_target("wooden_cabinet_1_top_region", env) == "wooden_cabinet_1_cabinet_top"
    assert map_target("cabinet shelf", env) == "wooden_two_layer_shelf_1_main"
    assert map_target("study_table_desk_caddy_right_region", env) == "desk_caddy_1_main"
    assert map_target("does_not_exist", env) is None


def test_goal_spec_and_geometry_vector_use_ground_truth_positions():
    env = _fake_env(
        bodies=["gripper0_eef", "mug_1_main", "plate_1_main"],
        positions={
            "gripper0_eef": [0.0, 0.0, 1.0],
            "mug_1_main": [0.1, 0.2, 1.1],
            "plate_1_main": [0.3, -0.1, 1.02],
        },
        objects=["mug_1", "plate_1"],
        fixtures=[],
        goal_state=[["on", "mug_1", "plate_1"]],
    )
    spec = goal_spec(env)
    assert spec["primary_object"] == "mug_1_main"
    assert spec["target_body"] == "plate_1_main"
    assert spec["fixture_body"] == "plate_1_main"
    assert spec["movable_objects"] == ["mug_1"]
    assert spec["multi_object"] is False
    vector = geometry_vector(env, spec, [0.04, -0.04])
    assert vector.shape == (14,)
    np.testing.assert_allclose(vector[0:3], [0.1, 0.2, 0.1], atol=1e-6)
    np.testing.assert_allclose(vector[3:6], [0.3, -0.1, 0.02], atol=1e-6)
    np.testing.assert_allclose(vector[6:9], [0.2, -0.3, -0.08], atol=1e-6)
    np.testing.assert_allclose(vector[9:11], [0.04, -0.04], atol=1e-6)
    np.testing.assert_allclose(
        vector[11:14],
        [
            np.linalg.norm([0.1, 0.2, 0.1]),
            np.linalg.norm([0.3, -0.1, 0.02]),
            np.linalg.norm([0.2, -0.3, -0.08]),
        ],
        atol=1e-6,
    )


def test_gripper_is_closed_uses_minimum_finger_opening():
    assert gripper_is_closed({"robot0_gripper_qpos": np.array([0.02, -0.02])}) is False
    assert gripper_is_closed({"robot0_gripper_qpos": np.array([0.01, -0.04])}) is True
    assert gripper_is_closed({"robot0_gripper_qpos": np.array([0.04, -0.01])}) is True
    assert gripper_is_closed({"robot0_gripper_qpos": np.array([0.04, -0.04])}) is False


# ---------------------------------------------------------------------------
# Phase machine
# ---------------------------------------------------------------------------


def _phase_entry(mode: str):
    return {"phase_mode": mode}


def _obs(qpos: float) -> dict:
    return {"robot0_gripper_qpos": np.array([qpos, -qpos], dtype=np.float64)}


def test_update_phase_pick_place_latches_after_grasp():
    env = _fake_env(bodies=["gripper0_eef"], positions={})
    state = {"phase": 0}
    update_phase(_phase_entry("pick_place"), env, _obs(0.04), state)
    assert state["phase"] == 0
    update_phase(_phase_entry("pick_place"), env, _obs(0.01), state)
    assert state["phase"] == 1
    # Opening the gripper to place must not move the phase backwards.
    update_phase(_phase_entry("pick_place"), env, _obs(0.04), state)
    assert state["phase"] == 1


def test_update_phase_first_goal_then_grip_requires_pick_after_goal():
    predicate = ("close", "drawer")
    env = _fake_env(
        bodies=["gripper0_eef"],
        positions={},
        goal_state=[list(predicate)],
        predicate_values={predicate: True},
    )
    state = {"phase": 0}
    # The drawer is already closed and the gripper is closed from that action.
    update_phase(_phase_entry("first_goal_then_grip"), env, _obs(0.01), state)
    assert state["phase"] == 1
    assert state["open_since_phase1"] is False
    # Still closed: must NOT skip the pick phase.
    update_phase(_phase_entry("first_goal_then_grip"), env, _obs(0.01), state)
    assert state["phase"] == 1
    # Open the gripper to pick the object, then close it on the object.
    update_phase(_phase_entry("first_goal_then_grip"), env, _obs(0.04), state)
    assert state["phase"] == 1
    assert state["open_since_phase1"] is True
    update_phase(_phase_entry("first_goal_then_grip"), env, _obs(0.01), state)
    assert state["phase"] == 2


def test_update_phase_grip_then_goal_waits_for_placement_predicate():
    predicate = ("in", "butter", "drawer")
    env = _fake_env(
        bodies=["gripper0_eef"],
        positions={},
        goal_state=[list(predicate)],
        predicate_values={predicate: False},
    )
    state = {"phase": 0}
    update_phase(_phase_entry("grip_then_goal"), env, _obs(0.04), state)
    assert state["phase"] == 0
    update_phase(_phase_entry("grip_then_goal"), env, _obs(0.01), state)
    assert state["phase"] == 1
    # Still in the air / not placed yet.
    update_phase(_phase_entry("grip_then_goal"), env, _obs(0.01), state)
    assert state["phase"] == 1
    env.env._eval_predicate = lambda item: True
    update_phase(_phase_entry("grip_then_goal"), env, _obs(0.01), state)
    assert state["phase"] == 2


def test_goal_predicates_returns_one_bool_per_goal_state():
    env = _fake_env(
        bodies=["gripper0_eef"],
        positions={},
        goal_state=[["close", "drawer"], ["on", "bowl", "top"]],
        predicate_values={("close", "drawer"): True, ("on", "bowl", "top"): False},
    )
    assert goal_predicates(env) == [True, False]


def test_single_step_condition_and_step_bodies():
    condition = StructuredCondition.from_dict(
        {
            "steps": [
                {"skill": "close", "source": "top drawer", "gripper": "none"},
                {"skill": "pick", "source": "bowl", "gripper": "close"},
                {"skill": "place", "source": "bowl", "target": "cabinet", "relation": "on", "gripper": "open"},
            ]
        }
    )
    assert len(single_step_condition(condition, 0).steps) == 1
    assert single_step_condition(condition, 0).steps[0].skill == "close"
    # Out-of-range phases are clamped to the last subtask.
    assert single_step_condition(condition, 99).steps[0].skill == "place"
    spec = {
        "primary_object": "bowl_main",
        "target_body": "cabinet_top",
        "fixture_body": "cabinet_top",
    }
    assert step_bodies(spec, condition, 0) == ("cabinet_top", "cabinet_top")
    assert step_bodies(spec, condition, 1) == ("bowl_main", "cabinet_top")
    assert step_bodies(spec, condition, 2) == ("bowl_main", "cabinet_top")


# ---------------------------------------------------------------------------
# Geometry residual adapter
# ---------------------------------------------------------------------------


def _adapter_inputs(batch: int = 4, geometry_dim: int = 14, task_dim: int = 384, action_dim: int = 112):
    torch.manual_seed(0)
    return (
        torch.randn(batch, geometry_dim),
        torch.randn(batch, task_dim),
        torch.randn(batch, action_dim),
    )


def test_geometry_adapter_is_exact_identity_at_initialization():
    adapter = GeometryResidualAdapter().eval()
    geometry, task_embedding, base_action = _adapter_inputs()
    with torch.inference_mode():
        residual = adapter(geometry, task_embedding, base_action)
    assert residual.shape == (4, 112)
    assert torch.count_nonzero(residual) == 0
    assert float(adapter.gate.detach()) == 1.0


def test_geometry_adapter_gate_scales_residual_and_checks_dimensions():
    adapter = GeometryResidualAdapter().eval()
    geometry, task_embedding, base_action = _adapter_inputs(batch=2)
    with torch.no_grad():
        adapter.fc3.weight.normal_(0.0, 0.01)
        adapter.fc3.bias.normal_(0.0, 0.01)
    with torch.inference_mode():
        residual_1 = adapter(geometry, task_embedding, base_action)
        adapter.gate.fill_(2.0)
        residual_2 = adapter(geometry, task_embedding, base_action)
    assert torch.count_nonzero(residual_1) > 0
    torch.testing.assert_close(residual_2, 2.0 * residual_1)
    with pytest.raises(ValueError):
        adapter(torch.zeros(2, 13), task_embedding, base_action)


def test_geometry_adapter_can_disable_task_embedding():
    adapter = GeometryResidualAdapter(task_embedding_dim=0).eval()
    geometry, _, base_action = _adapter_inputs(batch=2)
    with torch.no_grad():
        adapter.fc3.weight.normal_(0.0, 0.01)
        adapter.fc3.bias.normal_(0.0, 0.01)
    with torch.inference_mode():
        empty_embedding = adapter(geometry, torch.empty(2, 0), base_action)
        ignored_embedding = adapter(geometry, torch.randn(2, 384), base_action)
    assert torch.count_nonzero(empty_embedding) > 0
    # When task_embedding_dim=0 the argument is ignored, matching the final D2/D3
    # geometry-only adapter configuration.
    torch.testing.assert_close(empty_embedding, ignored_embedding)


def test_geometry_adapter_save_load_roundtrip(tmp_path: Path):
    adapter = GeometryResidualAdapter(hidden_dim=32, dropout=0.1).eval()
    with torch.no_grad():
        adapter.fc3.weight.normal_(0.0, 0.01)
        adapter.fc3.bias.normal_(0.0, 0.01)
        adapter.gate.fill_(0.5)
    geometry, task_embedding, base_action = _adapter_inputs(batch=3)
    with torch.inference_mode():
        expected = adapter(geometry, task_embedding, base_action)
    path = tmp_path / "adapter.pt"
    save_geometry_adapter(path, adapter, {"note": "unit-test"})
    loaded, metadata = load_geometry_adapter(path, device="cpu")
    assert metadata["note"] == "unit-test"
    assert loaded.training is False
    with torch.inference_mode():
        actual = loaded(geometry, task_embedding, base_action)
    torch.testing.assert_close(actual, expected)


# ---------------------------------------------------------------------------
# Source-cache training data pipeline
# ---------------------------------------------------------------------------


def test_task_split_is_deterministic_and_disjoint():
    ids = list(range(12))
    train_a, val_a = _make_split(ids, 3, seed=8)
    train_b, val_b = _make_split(ids, 3, seed=8)
    assert train_a == train_b and val_a == val_b
    assert len(val_a) == 3 and len(train_a) == 9
    assert not set(train_a) & set(val_a)
    assert sorted(train_a + val_a) == ids


def test_task_subset_and_batch_align_task_condition_embeddings():
    payload = {
        "geometry": torch.arange(3 * 2, dtype=torch.float32).reshape(3, 2),
        "base_action": torch.zeros(3, 4),
        "target_action": torch.ones(3, 4),
        "action_mask": torch.ones(3, 16, dtype=torch.bool),
        "task_index": torch.tensor([0, 0, 1]),
        "tasks": [
            {"task_id": 0, "condition_embedding": torch.full((1, 5), 1.0)},
            {"task_id": 1, "condition_embedding": torch.full((1, 5), 2.0)},
        ],
    }
    subset = _task_subset(payload, [0, 1])
    assert subset["task_ids"] == [0, 1]
    geometry, embedding, base, target, mask = _batch(
        subset, torch.tensor([0, 2]), torch.device("cpu")
    )
    assert geometry.shape == (2, 2)
    assert embedding.shape == (2, 5)
    assert torch.equal(embedding[0], torch.ones(5))
    assert torch.equal(embedding[1], torch.full((5,), 2.0))
    assert base.shape == (2, 4) and target.shape == (2, 4) and mask.shape == (2, 16)


def test_masked_l1_ignores_padded_action_steps():
    prediction = torch.zeros(1, 2, 2)
    target = torch.ones(1, 2, 2)
    mask = torch.tensor([[True, False]])
    loss = _masked_l1(prediction, target, mask)
    assert float(loss) == pytest.approx(1.0)
    mask_all = torch.tensor([[True, True]])
    assert float(_masked_l1(prediction, target, mask_all)) == pytest.approx(1.0)


def test_runner_is_importable_without_libero():
    # The orchestration process runs in the non-LIBERO venv; importing the
    # runner must not drag in eval_oracle/libero at module import time.
    import experiments.qwen35_fusion.oracle.run_oracle as runner

    assert not hasattr(runner, "eval_oracle")
    assert runner.DEFAULT_GEOMETRY_CHECKPOINT.name == "adapter.pt"


def test_benchmark_module_is_importable_without_libero():
    import experiments.qwen35_fusion.oracle.benchmark_latency as benchmark

    assert benchmark.PY_LIBERO.name == "python"
    assert benchmark.EVAL_ENV["MUJOCO_GL"] == "osmesa"
