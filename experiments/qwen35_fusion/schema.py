"""Structured semantic-condition schema shared by the Qwen labeler and policy.

The LLM never emits an embedding. It emits a small JSON plan whose categorical
fields can be embedded by a learnable interface module and whose optional speed
values remain continuous.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, replace
from typing import Any, Iterable, Sequence


SCHEMA_VERSION = "roll_jepa.semantic_condition.v1"
MAX_STEPS = 4

SKILLS = (
    "pick", "place", "open", "close", "push", "pull", "turn_on", "turn_off",
    "stack", "pour", "insert", "remove", "move", "wipe", "unknown",
)
RELATIONS = (
    "none", "on", "in", "left_of", "right_of", "front_of", "behind", "above",
    "below", "between", "next_to", "near",
)
DIRECTIONS = (
    "none", "left", "right", "forward", "backward", "up", "down", "clockwise",
    "counterclockwise",
)
GRIPPERS = ("none", "open", "close")
STEP_FIELDS = ("skill", "source", "target", "relation", "direction", "gripper")


class ConditionParseError(ValueError):
    """The LLM output could not be converted into a valid condition."""


_SKILL_ALIASES = {
    "pick_up": "pick", "grasp": "pick", "grab": "pick",
    "put": "place", "place_down": "place",
    "turn_on_light": "turn_on", "turn_off_light": "turn_off",
    "press": "push", "pull_open": "pull",
}
_RELATION_ALIASES = {
    "onto": "on", "on_top_of": "on", "atop": "on",
    "into": "in", "inside": "in",
    "left": "left_of", "to_the_left_of": "left_of",
    "right": "right_of", "to_the_right_of": "right_of",
    "front": "front_of", "in_front_of": "front_of",
    "back": "behind", "under": "below", "underneath": "below",
    "beside": "next_to", "adjacent_to": "next_to", "close_to": "near",
}
_DIRECTION_ALIASES = {
    "front": "forward", "back": "backward", "ccw": "counterclockwise",
    "counter_clockwise": "counterclockwise", "cw": "clockwise",
}
_GRIPPER_ALIASES = {
    "closed": "close", "grasp": "close", "release": "open", "opened": "open",
}


SYSTEM_PROMPT = (
    "You are a precise robot-task parser. Convert one manipulation instruction "
    "into an ordered structured plan. Return exactly one JSON object and nothing "
    "else: no markdown, no explanation, no analysis."
)


def _normalize_phrase(value: Any, default: str = "none") -> str:
    if value is None:
        return default
    if not isinstance(value, str):
        raise ValueError(f"Expected a string phrase, got {type(value).__name__}")
    text = " ".join(value.strip().lower().replace("_", " ").split())
    return text or default


def _normalize_choice(value: Any, field: str, allowed: Sequence[str], aliases: dict) -> str:
    if value is None:
        value = "none"
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a string, got {type(value).__name__}")
    token = re.sub(r"[\s\-]+", "_", value.strip().lower()).strip("_")
    token = aliases.get(token, token)
    if token not in allowed:
        raise ValueError(f"Unsupported {field}={value!r}; allowed values are {list(allowed)}")
    return token


def _normalize_speed(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, str):
        if value.strip().lower() in ("", "none", "null"):
            return None
        value = float(value)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"speed must be null or a number in [0, 1], got {value!r}")
    speed = float(value)
    if not math.isfinite(speed) or not 0.0 <= speed <= 1.0:
        raise ValueError(f"speed must be in [0, 1], got {value!r}")
    return speed


@dataclass(frozen=True)
class SemanticStep:
    """One primitive action in a structured condition."""

    skill: str = "unknown"
    source: str = "none"
    target: str = "none"
    relation: str = "none"
    direction: str = "none"
    gripper: str = "none"
    speed: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "skill", _normalize_choice(self.skill, "skill", SKILLS, _SKILL_ALIASES)
        )
        object.__setattr__(self, "source", _normalize_phrase(self.source))
        object.__setattr__(self, "target", _normalize_phrase(self.target))
        object.__setattr__(
            self, "relation",
            _normalize_choice(self.relation, "relation", RELATIONS, _RELATION_ALIASES),
        )
        object.__setattr__(
            self, "direction",
            _normalize_choice(self.direction, "direction", DIRECTIONS, _DIRECTION_ALIASES),
        )
        object.__setattr__(
            self, "gripper",
            _normalize_choice(self.gripper, "gripper", GRIPPERS, _GRIPPER_ALIASES),
        )
        object.__setattr__(self, "speed", _normalize_speed(self.speed))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SemanticStep":
        if not isinstance(data, dict):
            raise ValueError(f"Each step must be an object, got {type(data).__name__}")
        return cls(
            skill=data.get("skill", "unknown"),
            source=data.get("source", "none"),
            target=data.get("target", "none"),
            relation=data.get("relation", "none"),
            direction=data.get("direction", "none"),
            gripper=data.get("gripper", "none"),
            speed=data.get("speed"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill": self.skill,
            "source": self.source,
            "target": self.target,
            "relation": self.relation,
            "direction": self.direction,
            "gripper": self.gripper,
            "speed": self.speed,
        }


@dataclass(frozen=True)
class StructuredCondition:
    """An ordered plan of one to ``MAX_STEPS`` primitive semantic steps."""

    steps: tuple[SemanticStep, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.steps, tuple):
            object.__setattr__(self, "steps", tuple(self.steps))
        if not self.steps:
            raise ValueError("A structured condition needs at least one step")
        if len(self.steps) > MAX_STEPS:
            raise ValueError(
                f"A structured condition supports at most {MAX_STEPS} steps, "
                f"got {len(self.steps)}"
            )
        if not all(isinstance(step, SemanticStep) for step in self.steps):
            raise TypeError("steps must contain SemanticStep instances")

    @classmethod
    def from_dict(cls, data: Any) -> "StructuredCondition":
        if isinstance(data, list):
            data = {"steps": data}
        if not isinstance(data, dict) or "steps" not in data:
            raise ValueError("A structured condition must be an object with a 'steps' list")
        steps = data["steps"]
        if not isinstance(steps, list):
            raise ValueError("'steps' must be a list")
        try:
            return cls(tuple(SemanticStep.from_dict(step) for step in steps))
        except ValueError as error:
            raise ValueError(str(error)) from error

    def to_dict(self) -> dict[str, Any]:
        return {"steps": [step.to_dict() for step in self.steps]}


def _allowed_line(label: str, values: Iterable[str]) -> str:
    return f"- {label}: " + ", ".join(f'"{value}"' for value in values)


def build_parser_prompt(instruction: str, max_steps: int = MAX_STEPS) -> str:
    """Build the user prompt for a closed-set, JSON-only structured label."""
    instruction = " ".join(str(instruction).strip().split())
    if not instruction:
        raise ValueError("instruction must not be empty")
    if not 1 <= max_steps <= MAX_STEPS:
        raise ValueError(f"max_steps must be in [1, {MAX_STEPS}]")
    pick_place_example = (
        '{"steps":[{"skill":"pick","source":"black bowl","target":"none",'
        '"relation":"none","direction":"none","gripper":"close","speed":null},'
        '{"skill":"place","source":"black bowl","target":"plate","relation":"on",'
        '"direction":"none","gripper":"open","speed":null}]}'
    )
    open_example = (
        '{"steps":[{"skill":"open","source":"middle drawer of the cabinet",'
        '"target":"none","relation":"none","direction":"none","gripper":"none",'
        '"speed":null}]}'
    )
    basket_example = (
        '{"steps":[{"skill":"pick","source":"milk","target":"none",'
        '"relation":"none","direction":"none","gripper":"close","speed":null},'
        '{"skill":"place","source":"milk","target":"basket","relation":"in",'
        '"direction":"none","gripper":"open","speed":null}]}'
    )
    lines = [
        "Convert the robot instruction below into 1 to "
        f"{max_steps} ordered primitive steps.",
        "Allowed values:",
        _allowed_line("skill", SKILLS),
        _allowed_line("relation", RELATIONS),
        _allowed_line("direction", DIRECTIONS),
        _allowed_line("gripper", GRIPPERS),
        "Rules:",
        "- Keep the chronological order of the instruction.",
        "- 'put X on/in Y', 'put X ...', and 'pick up X and place it ...' must "
        "produce a pick step followed by a place step. Each pick must be followed "
        "by its matching place before the next pick.",
        '- source and target are short lowercase English noun phrases copied from the '
        'instruction with all modifiers, or "none" when absent. Keep disambiguating '
        "locations and colors.",
        "- For pick: include the object's location qualifier in source, for example "
        '"black bowl on the stove", "black bowl next to the cookie box", or '
        '"black bowl in the top drawer of the wooden cabinet". Set relation to '
        '"none" on pick steps.',
        "- For place/stack/pour/insert/remove/move/wipe: source is the object being "
        "moved and target is the destination. For a spatial placement such as "
        '"to the right of the plate", target is the reference object ("plate") and '
        "relation is right_of.",
        '- For a place step, relation is "in" when the instruction says in/into/inside, '
        '"on" when it says on/onto/on top of, and left_of/right_of/front_of/behind '
        "for relative placement. Never use on for in/into/inside. If the target noun "
        'itself contains left/right (such as "left plate"), the relation is still '
        'the preposition, for example "on".',
        "- For open/close/push/pull/turn_on/turn_off: put the affected object or "
        'mechanism with its part and modifiers in source (for example '
        '"middle drawer of the cabinet", "bottom drawer of the cabinet", or "stove"); '
        'target is "none" unless a destination is explicit. Resolve pronouns such as '
        '"it" from the instruction.',
        "- Every step must name the relevant object, part and modifiers (top, bottom, "
        "middle, left, right, color) in source or target.",
        '- skill "pick" means grasp/lift the source; "place" means move the source to '
        'the target.',
        "- relation describes source relative to target for a place/stack/insert step, "
        'otherwise "none".',
        "- direction is only for directional actions, otherwise \"none\".",
        '- gripper is the parallel-jaw state: "close" for pick/grasp, "open" for '
        'place/release. Use "none" for open/close/push/pull/turn_on/turn_off and '
        "other non-grasping skills.",
        "- speed is null unless the instruction explicitly specifies speed or force; "
        "if specified, use a number in [0, 1].",
        "Output one JSON object. Example for a two-step pick-and-place instruction:",
        pick_place_example,
        "Example for placing inside a container:",
        basket_example,
        "Example for a non-grasping instruction:",
        open_example,
        "Instruction: " + json.dumps(instruction, ensure_ascii=False),
    ]
    return "\n".join(lines)


def build_messages(
    instruction: str, image: Any | None = None, max_steps: int = MAX_STEPS
) -> list[dict[str, Any]]:
    """Build Hugging Face chat messages; ``image`` is a PIL image when present."""
    content: list[dict[str, Any]] = []
    if image is not None:
        content.append({"type": "image", "image": image})
    content.append({"type": "text", "text": build_parser_prompt(instruction, max_steps)})
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


def align_condition_to_instruction(
    condition: StructuredCondition, instruction: str, max_steps: int = MAX_STEPS
) -> StructuredCondition:
    """Apply small deterministic guardrails for known Qwen3.5-2B failure modes.

    - A place step targeting the object of an explicit "in/into/inside the X"
      phrase gets relation ``in`` even if the model wrote ``on``.
    - For "... and close/open it", a generic container source (for example
      "cabinet") is replaced by the preceding place target (for example
      "bottom drawer of the cabinet").
    - A spurious pick directly before a non-grasping step of the same object is
      dropped when the instruction never asks to pick/grasp.
    - A missing pick before a place/stack step is inserted when the instruction
      uses "put" and the step budget allows it (for example "turn on ... and put
      the pot on it").
    - If the instruction never mentions opening and the model emits an
      ``open(X)`` immediately followed by ``close(X)``, the spurious ``open`` is
      dropped. Closing a drawer/microwave does not require opening it first.
    """
    text = " ".join(str(instruction).strip().lower().split())
    steps = list(condition.steps)
    last_place_target: str | None = None
    for index, step in enumerate(steps):
        if step.skill in ("place", "stack", "insert", "pour") and step.target != "none":
            target = re.escape(step.target)
            if step.relation != "in" and re.search(
                r"\b(?:in|into|inside)\s+(?:the\s+|a\s+|an\s+)?" + target + r"\b",
                text,
            ):
                step = replace(step, relation="in")
        if (
            step.skill in ("open", "close")
            and last_place_target
            and re.search(r"\b" + step.skill + r"\s+(?:it|them)\b", text)
            and (step.source in last_place_target or last_place_target.endswith(step.source))
        ):
            step = replace(step, source=last_place_target)
        if step.skill in ("place", "stack", "insert", "pour") and step.target != "none":
            last_place_target = step.target
        steps[index] = step
    if not re.search(r"\b(?:pick|grasp|grab)\b", text):
        steps = [
            step for index, step in enumerate(steps)
            if not (
                step.skill == "pick"
                and index + 1 < len(steps)
                and steps[index + 1].skill in (
                    "push", "pull", "open", "close", "turn_on", "turn_off",
                )
                and steps[index + 1].source == step.source
            )
        ]
    if re.search(r"\bput\b", text):
        with_picks: list[SemanticStep] = []
        for step in steps:
            needs_pick = (
                step.skill in ("place", "stack")
                and not (
                    with_picks
                    and with_picks[-1].skill == "pick"
                    and with_picks[-1].source == step.source
                )
            )
            if needs_pick:
                with_picks.append(
                    SemanticStep(skill="pick", source=step.source, gripper="close")
                )
            with_picks.append(step)
        if len(with_picks) <= max_steps:
            steps = with_picks
    if not re.search(r"\bopen(?:s|ing|ed)?\b", text):
        without_spurious_open = []
        for index, step in enumerate(steps):
            if (
                step.skill == "open"
                and index + 1 < len(steps)
                and steps[index + 1].skill == "close"
                and steps[index + 1].source == step.source
            ):
                continue
            without_spurious_open.append(step)
        steps = without_spurious_open
    return StructuredCondition(tuple(steps))


def _extract_json_object(text: str) -> dict[str, Any]:
    if not isinstance(text, str) or not text.strip():
        raise ConditionParseError("Empty model output")
    decoder = json.JSONDecoder()
    saw_json = False
    for index, character in enumerate(text):
        if character != "{":
            continue
        try:
            candidate, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        saw_json = True
        if isinstance(candidate, dict) and "steps" in candidate:
            return candidate
    detail = "JSON object without steps" if saw_json else "no valid JSON object"
    snippet = " ".join(text.strip().split())[:400]
    raise ConditionParseError(f"Could not parse condition: {detail}; output={snippet!r}")


def parse_condition_output(
    text: str, max_steps: int = MAX_STEPS, instruction: str | None = None
) -> StructuredCondition:
    """Parse a strict JSON plan from raw LLM text (reasoning/code fences tolerated)."""
    try:
        payload = _extract_json_object(text)
        condition = StructuredCondition.from_dict(payload)
    except ConditionParseError:
        raise
    except (TypeError, ValueError) as error:
        raise ConditionParseError(f"Invalid condition: {error}") from error
    if len(condition.steps) > max_steps:
        raise ConditionParseError(
            f"Model returned {len(condition.steps)} steps, limit is {max_steps}"
        )
    if instruction is not None:
        condition = align_condition_to_instruction(condition, instruction, max_steps)
    return condition


__all__ = [
    "ConditionParseError",
    "DIRECTIONS",
    "GRIPPERS",
    "MAX_STEPS",
    "RELATIONS",
    "SCHEMA_VERSION",
    "SKILLS",
    "STEP_FIELDS",
    "SemanticStep",
    "StructuredCondition",
    "SYSTEM_PROMPT",
    "align_condition_to_instruction",
    "build_messages",
    "build_parser_prompt",
    "parse_condition_output",
]
