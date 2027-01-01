"""Ground-truth geometry and phase extraction for D0-D3 diagnostics.

The functions in this file read simulator state only.  They are used by the
oracle diagnostics and must never be used by a deployable policy.
"""

from __future__ import annotations

import re
from typing import Any, Mapping

import numpy as np

from experiments.qwen35_fusion.schema import StructuredCondition

_EFF_BODY = "gripper0_eef"


def _body_names(env) -> list[str]:
    return [str(name) for name in env.env.sim.model.body_names]


def _has_body(env, name: str) -> bool:
    return name in _body_names(env)


def _object_body(env, name: str) -> str | None:
    bodies = _body_names(env)
    for candidate in (f"{name}_main", name):
        if candidate in bodies:
            return candidate
    return None


def map_target(target: str, env) -> str | None:
    """Map a LIBERO goal target/region string to a simulator body name."""
    target = str(target)
    objects = [str(o) for o in env.env.objects_dict.keys()]
    fixtures = [str(f) for f in getattr(env.env, "fixtures_dict", {}).keys()]
    bodies = _body_names(env)

    # Exact object or region attached to a movable object, e.g.
    # kitchen_table_porcelain_mug_front_region.
    for obj in sorted(objects, key=len, reverse=True):
        if target == obj or target.startswith(obj + "_") or obj in target:
            body = _object_body(env, obj)
            if body:
                return body
        base = re.sub(r"_\d+$", "", obj)
        if base and base in target and any(
            key in target for key in ("region", "side", "front", "right", "left", "contain")
        ):
            body = _object_body(env, obj)
            if body:
                return body

    # Fixtures and their parts.
    for fixture in sorted(fixtures, key=len, reverse=True):
        if fixture in target or re.sub(r"_\d+$", "", fixture) in target:
            for part in ("top", "middle", "bottom"):
                candidate = f"{fixture}_cabinet_{part}"
                if part in target and candidate in bodies:
                    return candidate
            for candidate in (
                f"{fixture}_burner",
                f"{fixture}_main",
                fixture,
            ):
                if candidate in bodies:
                    return candidate

    # Relative regions refer to a fixture by a generic word.
    generic = (
        ("stove", ("stove",)),
        ("shelf", ("shelf",)),
        ("caddy", ("caddy",)),
        ("microwave", ("microwave",)),
        ("rack", ("rack",)),
        ("cabinet", ("cabinet",)),
    )
    for word, need in generic:
        if not all(item in target for item in need):
            continue
        for fixture in fixtures:
            if word in fixture:
                for part in ("top", "middle", "bottom"):
                    candidate = f"{fixture}_cabinet_{part}"
                    if part in target and candidate in bodies:
                        return candidate
                for candidate in (f"{fixture}_burner", f"{fixture}_main", fixture):
                    if candidate in bodies:
                        return candidate

    for obj in sorted(objects, key=len, reverse=True):
        base = re.sub(r"_\d+$", "", obj)
        if base and base in target:
            body = _object_body(env, obj)
            if body:
                return body
    return None


def goal_spec(env) -> dict[str, Any]:
    """Return movable object and goal target bodies for the current task."""
    goal_state = env.env.parsed_problem.get("goal_state", [])
    objects = set(str(o) for o in env.env.objects_dict.keys())
    movable: list[str] = []
    targets: list[tuple[str, str | None]] = []
    unary_bodies: list[str] = []
    for state in goal_state:
        if len(state) >= 3 and state[0] in ("on", "in") and str(state[1]) in objects:
            movable.append(str(state[1]))
            targets.append((str(state[2]), map_target(state[2], env)))
        elif len(state) == 2:
            body = map_target(state[1], env)
            if body:
                unary_bodies.append(body)
    primary = _object_body(env, movable[0]) if movable else None
    target_body = targets[0][1] if targets else (unary_bodies[0] if unary_bodies else None)
    if primary is None:
        primary = target_body
    fixture_body = unary_bodies[0] if unary_bodies else target_body
    return {
        "primary_object": primary,
        "target_body": target_body,
        "fixture_body": fixture_body,
        "movable_objects": movable,
        "targets": targets,
        "unary_bodies": unary_bodies,
        "goal_state": goal_state,
        "multi_object": len(set(movable)) > 1,
    }


def geometry_vector(
    env,
    spec: Mapping[str, Any],
    gripper_qpos,
    *,
    source_body: str | None = None,
    target_body: str | None = None,
) -> np.ndarray:
    """Return 14-d GT geometry: source/target relative to EEF plus gripper state."""
    names = _body_names(env)
    index = {name: i for i, name in enumerate(names)}
    eef_index = index.get(_EFF_BODY)
    if eef_index is None:
        raise ValueError(f"Missing end-effector body {_EFF_BODY!r}")
    source_name = source_body or spec["primary_object"]
    target_name = target_body or spec["target_body"]
    if source_name not in index:
        raise ValueError(f"Missing source body {source_name!r}")
    if target_name not in index:
        raise ValueError(f"Missing target body {target_name!r}")
    xpos = np.asarray(env.env.sim.data.body_xpos, dtype=np.float64)
    eef = xpos[eef_index]
    src = xpos[index[source_name]]
    tgt = xpos[index[target_name]]
    src_rel = src - eef
    tgt_rel = tgt - eef
    src_tgt = tgt - src
    grip = np.asarray(gripper_qpos, dtype=np.float64).reshape(2)
    vector = np.concatenate(
        [
            src_rel,
            tgt_rel,
            src_tgt,
            grip,
            [np.linalg.norm(src_rel), np.linalg.norm(tgt_rel), np.linalg.norm(src_tgt)],
        ]
    )
    return vector.astype(np.float32)


def gripper_is_closed(obs, threshold: float = 0.02) -> bool:
    q = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float64).reshape(-1)
    if q.size < 2:
        return False
    return float(min(q[0], -q[1])) < float(threshold)


def goal_predicates(env) -> list[bool]:
    goal_state = env.env.parsed_problem.get("goal_state", [])
    return [bool(env.env._eval_predicate(state)) for state in goal_state]


def update_phase(entry: Mapping[str, Any], env, obs, state: dict[str, Any]) -> dict[str, Any]:
    """Latch the gold phase from partial goal predicates and gripper state.

    ``state`` is a per-episode mutable dict.  ``phase_mode`` is recorded in
    the frozen blind-suite manifest; this is an oracle diagnostic signal.
    """
    phase = int(state.get("phase", 0))
    mode = str(entry["phase_mode"])
    preds = goal_predicates(env)
    grip = gripper_is_closed(obs)
    if mode == "pick_place":
        if phase == 0 and grip:
            phase = 1
    elif mode == "first_goal_then_grip":
        if phase == 0 and preds and preds[0]:
            phase = 1
            # Entering the pick phase must not immediately latch to place if the
            # gripper happened to be closed while completing the first goal
            # (e.g. closing a drawer).  Require an observed open state first.
            state["open_since_phase1"] = not grip
        elif phase == 1:
            if not grip:
                state["open_since_phase1"] = True
            if state.get("open_since_phase1", False) and grip:
                phase = 2
    elif mode == "grip_then_goal":
        if phase == 0 and grip:
            phase = 1
        elif phase == 1 and preds and preds[0]:
            phase = 2
    else:
        raise ValueError(f"Unknown phase_mode {mode!r}")
    state["phase"] = phase
    state["predicates"] = preds
    state["gripper_closed"] = grip
    return state


def step_bodies(
    spec: Mapping[str, Any], condition: StructuredCondition, phase: int
) -> tuple[str, str]:
    """Bodies used by D3's phase-specific geometry."""
    phase = min(int(phase), len(condition.steps) - 1)
    skill = condition.steps[phase].skill
    if skill in ("open", "close", "turn_on", "turn_off"):
        body = spec["fixture_body"] or spec["target_body"]
        return body, body
    if spec["primary_object"] is None or spec["target_body"] is None:
        raise ValueError("D3 step geometry requires a movable object and target body")
    return spec["primary_object"], spec["target_body"]


def single_step_condition(condition: StructuredCondition, phase: int) -> StructuredCondition:
    phase = min(int(phase), len(condition.steps) - 1)
    return StructuredCondition.from_dict({"steps": [condition.steps[phase].to_dict()]})


__all__ = [
    "geometry_vector",
    "goal_predicates",
    "goal_spec",
    "gripper_is_closed",
    "map_target",
    "single_step_condition",
    "step_bodies",
    "update_phase",
]
