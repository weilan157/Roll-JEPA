"""Structured task-plan schema for Roll-JEPA V2 (bimanual RoboTwin).

The planner emits an ordered list of subtasks with explicit arm assignment and
open-vocabulary object phrases.  The policy never receives a learned task ID;
it receives the current subtask through the SigLIP 2 text encoder and the
structured field embeddings.

The schema deliberately stays small for the first V2 release.  Parallel steps,
preconditions and a full task graph are future extensions; the subtask manager
in :mod:`experiments.robotwin_v2.progress` currently consumes an ordered plan.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

SCHEMA_VERSION = "roll_jepa.v2.task_plan.v1"
MAX_STEPS = 8

SKILLS = (
    "pick",
    "place",
    "move",
    "open",
    "close",
    "push",
    "press",
    "rotate",
    "insert",
    "pour",
    "handover",
    "lift",
    "hold",
    "release",
)
ARMS = ("left", "right", "both")
# ``none`` is only valid for handover's from/to arms and for optional fields.
HAND_ARMS = ("none", "left", "right", "both")
RELATIONS = (
    "none",
    "on",
    "in",
    "left_of",
    "right_of",
    "front_of",
    "behind",
    "above",
    "below",
    "between",
    "next_to",
    "near",
)
DIRECTIONS = (
    "none",
    "left",
    "right",
    "forward",
    "backward",
    "up",
    "down",
    "clockwise",
    "counterclockwise",
    "horizontal",
    "vertical",
)
GRIPPERS = ("none", "open", "close")

SKILL_ALIASES = {
    "pick_up": "pick",
    "pickup": "pick",
    "grasp": "pick",
    "grab": "pick",
    "put": "place",
    "put_down": "place",
    "place_down": "place",
    "move_to": "move",
    "hand_over": "handover",
    "pass": "handover",
    "raise": "lift",
    "turn_on": "press",
    "turn_off": "press",
    "rotate_clockwise": "rotate",
    "rotate_counterclockwise": "rotate",
}
RELATION_ALIASES = {
    "to_the_left_of": "left_of",
    "to_the_right_of": "right_of",
    "in_front_of": "front_of",
    "at_the_back": "behind",
    "on_top_of": "on",
    "inside": "in",
    "next": "next_to",
}
DIRECTION_ALIASES = {
    "backwards": "backward",
    "leftwards": "left",
    "rightwards": "right",
    "upwards": "up",
    "downwards": "down",
}

_STEP_FIELDS = (
    "skill",
    "arm",
    "source",
    "target",
    "relation",
    "direction",
    "from_arm",
    "to_arm",
    "gripper",
    "speed",
)


class PlanParseError(ValueError):
    """A structured plan could not be parsed or failed validation."""


def _norm_text(value: Any, *, default: str = "none") -> str:
    if value is None:
        return default
    if not isinstance(value, str):
        raise PlanParseError(f"Expected a string phrase, got {type(value).__name__}")
    cleaned = " ".join(value.strip().lower().replace("_", " ").split())
    return cleaned or default


def _choice(
    value: Any,
    field_name: str,
    allowed: Sequence[str],
    aliases: Mapping[str, str] | None = None,
) -> str:
    if value is None:
        return "none" if "none" in allowed else allowed[0]
    if not isinstance(value, str):
        raise PlanParseError(f"{field_name} must be a string")
    key = value.strip().lower().replace("-", "_").replace(" ", "_")
    if aliases and key in aliases:
        key = aliases[key]
    if key not in allowed:
        raise PlanParseError(f"{field_name}={value!r} is not one of {tuple(allowed)}")
    return key


@dataclass(frozen=True)
class Subtask:
    """One primitive skill in a bimanual task plan."""

    skill: str
    arm: str = "both"
    source: str = "none"
    target: str = "none"
    relation: str = "none"
    direction: str = "none"
    from_arm: str = "none"
    to_arm: str = "none"
    gripper: str = "none"
    speed: float | None = None
    index: int = 0

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any], *, index: int = 0) -> "Subtask":
        if not isinstance(payload, Mapping):
            raise PlanParseError("Each plan step must be a JSON object")
        unknown = sorted(set(payload) - set(_STEP_FIELDS))
        if unknown:
            raise PlanParseError(f"Unknown subtask fields: {unknown}")
        skill_raw = payload.get("skill")
        if skill_raw is None:
            raise PlanParseError("Subtask is missing required field 'skill'")
        skill = _choice(skill_raw, "skill", SKILLS, SKILL_ALIASES)
        arm = _choice(payload.get("arm"), "arm", ARMS)
        from_arm = _choice(payload.get("from_arm"), "from_arm", HAND_ARMS)
        to_arm = _choice(payload.get("to_arm"), "to_arm", HAND_ARMS)
        if skill == "handover":
            if from_arm == "none" or to_arm == "none":
                raise PlanParseError("handover requires from_arm and to_arm")
            if from_arm == to_arm:
                raise PlanParseError("handover requires different from_arm and to_arm")
            if arm == "both":
                # Handover itself involves both arms by definition.
                arm = "both"
        else:
            if from_arm != "none" or to_arm != "none":
                raise PlanParseError("from_arm/to_arm are only valid for skill='handover'")
        speed = payload.get("speed")
        if speed is not None:
            if isinstance(speed, bool) or not isinstance(speed, (int, float)):
                raise PlanParseError("speed must be null or a number")
            speed = float(speed)
            if not 0.0 <= speed <= 1.0:
                raise PlanParseError("speed must be in [0, 1]")
        return cls(
            skill=skill,
            arm=arm,
            source=_norm_text(payload.get("source")),
            target=_norm_text(payload.get("target")),
            relation=_choice(payload.get("relation"), "relation", RELATIONS, RELATION_ALIASES),
            direction=_choice(
                payload.get("direction"), "direction", DIRECTIONS, DIRECTION_ALIASES
            ),
            from_arm=from_arm,
            to_arm=to_arm,
            gripper=_choice(payload.get("gripper"), "gripper", GRIPPERS),
            speed=speed,
            index=int(index),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill": self.skill,
            "arm": self.arm,
            "source": self.source,
            "target": self.target,
            "relation": self.relation,
            "direction": self.direction,
            "from_arm": self.from_arm,
            "to_arm": self.to_arm,
            "gripper": self.gripper,
            "speed": self.speed,
        }

    def validate(self, *, strict: bool = True) -> None:
        """Check field combinations required for a meaningful executable step.

        ``strict=False`` is useful when auditing raw planner output before
        human review; the policy and manager only consume strictly valid plans.
        """
        if self.skill in {
            "pick", "lift", "hold", "release", "press", "rotate", "insert", "pour", "push",
        }:
            if self.source == "none" and strict:
                raise PlanParseError(f"{self.skill} requires a source object")
        if self.skill == "place":
            if self.source == "none" and strict:
                raise PlanParseError("place requires a source object")
            if self.target == "none" and strict:
                raise PlanParseError("place requires a target")
        if self.skill == "move" and self.source == "none" and self.target == "none" and strict:
            raise PlanParseError("move requires a source or target")
        if self.skill == "handover" and (self.from_arm == "none" or self.to_arm == "none") and strict:
            raise PlanParseError("handover requires from_arm and to_arm")


@dataclass(frozen=True)
class TaskPlan:
    """A structured long-horizon plan: global goal plus ordered subtasks."""

    goal: str
    steps: tuple[Subtask, ...]
    version: str = SCHEMA_VERSION
    metadata: Mapping[str, Any] = field(default_factory=dict, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.goal, str) or not self.goal.strip():
            raise PlanParseError("TaskPlan.goal must be a non-empty string")
        if not self.steps:
            raise PlanParseError("TaskPlan.steps must not be empty")
        if len(self.steps) > MAX_STEPS:
            raise PlanParseError(
                f"TaskPlan supports at most {MAX_STEPS} steps, got {len(self.steps)}"
            )
        normalized = []
        for index, step in enumerate(self.steps):
            if not isinstance(step, Subtask):
                raise PlanParseError("TaskPlan.steps must contain Subtask instances")
            normalized.append(Subtask(**{**step.to_dict(), "index": index}))
        object.__setattr__(self, "steps", tuple(normalized))
        if not isinstance(self.metadata, Mapping):
            raise PlanParseError("TaskPlan.metadata must be a mapping")
        object.__setattr__(self, "metadata", dict(self.metadata))

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any], *, strict: bool = True) -> "TaskPlan":
        if not isinstance(payload, Mapping):
            raise PlanParseError("Task plan must be a JSON object")
        allowed = {"version", "goal", "steps", "metadata"}
        unknown = sorted(set(payload) - allowed)
        if unknown:
            raise PlanParseError(f"Unknown task-plan fields: {unknown}")
        goal = payload.get("goal")
        if not isinstance(goal, str) or not goal.strip():
            raise PlanParseError("Task plan requires a non-empty 'goal'")
        raw_steps = payload.get("steps")
        if not isinstance(raw_steps, list) or not raw_steps:
            raise PlanParseError("Task plan requires a non-empty 'steps' list")
        steps = tuple(
            Subtask.from_dict(item, index=index) for index, item in enumerate(raw_steps)
        )
        plan = cls(
            goal=" ".join(goal.strip().split()),
            steps=steps,
            version=str(payload.get("version", SCHEMA_VERSION)),
            metadata=dict(payload.get("metadata") or {}),
        )
        if strict:
            plan.validate()
        return plan

    @classmethod
    def from_json(cls, text: str, *, strict: bool = True) -> "TaskPlan":
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as error:
            raise PlanParseError(f"Invalid task-plan JSON: {error}") from error
        return cls.from_dict(payload, strict=strict)

    def validate(self, *, strict: bool = True) -> None:
        for step in self.steps:
            step.validate(strict=strict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "goal": self.goal,
            "steps": [step.to_dict() for step in self.steps],
            **({"metadata": dict(self.metadata)} if self.metadata else {}),
        }

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    def __len__(self) -> int:
        return len(self.steps)

    def task_at(self, step_index: int) -> Subtask:
        if not 0 <= int(step_index) < len(self.steps):
            raise IndexError(
                f"step_index {step_index} outside plan of length {len(self.steps)}"
            )
        return self.steps[int(step_index)]

    @property
    def skills(self) -> tuple[str, ...]:
        return tuple(step.skill for step in self.steps)


def load_plan_table(path: str) -> dict[str, TaskPlan]:
    """Load a JSON mapping of task name -> TaskPlan and validate every entry."""
    with open(path, "r", encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, dict):
        raise PlanParseError("Plan table must be a mapping from task name to plan")
    table: dict[str, TaskPlan] = {}
    for task_name, payload in raw.items():
        if not isinstance(task_name, str) or not task_name.strip():
            raise PlanParseError("Plan table task names must be non-empty strings")
        table[task_name] = TaskPlan.from_dict(payload)
    return table


__all__ = [
    "ARMS",
    "DIRECTIONS",
    "GRIPPERS",
    "HAND_ARMS",
    "MAX_STEPS",
    "RELATIONS",
    "SCHEMA_VERSION",
    "SKILLS",
    "SKILL_ALIASES",
    "PlanParseError",
    "Subtask",
    "TaskPlan",
    "load_plan_table",
]
