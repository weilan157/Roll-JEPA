"""Structured task planner interface for Roll-JEPA V2.

Qwen3.5-2B remains an offline discrete planner: it produces a ``TaskPlan`` JSON
and never receives gradients from the action loss.  This module contains the
prompt contract, robust JSON extraction and an optional local Qwen generator
that reuses the existing ``QwenSemanticGenerator`` model-loading code.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any

from .schema import (
    ARMS,
    DIRECTIONS,
    GRIPPERS,
    MAX_STEPS,
    RELATIONS,
    SCHEMA_VERSION,
    SKILLS,
    PlanParseError,
    TaskPlan,
)

SYSTEM_PROMPT = f"""You are the structured task planner for a bimanual robot (ALOHA-AgileX, RoboTwin 2.0).
Return ONLY one JSON object with keys "goal" and "steps"; no markdown, comments or explanation.

Each step is an object with these fields (use "none" when not applicable):
  skill: one of {list(SKILLS)}
  arm: one of {list(ARMS)}
  source, target: open-vocabulary object or location phrases
  relation: one of {list(RELATIONS)}
  direction: one of {list(DIRECTIONS)}
  gripper: one of {list(GRIPPERS)}
  from_arm, to_arm: only for handover; must differ and be left/right

Rules:
- Do NOT invent extra actions. Output the minimum steps needed to satisfy the instruction.
- Clicking/pressing a bell, button, switch or alarm clock is ONE "press" step. Never add pick, move or rotate for these tasks.
- Use skill "press" for clicking a bell, button or switch; "pick" for grasping an object; "place" for putting an object down; "handover" for passing between arms.
- Use arm "both" when either arm may perform the action, or when both arms cooperate.
- pick and place require "source"; place also requires "target". handover requires source, from_arm and to_arm.
- For handover, output exactly three steps: pick with from_arm, handover, place with to_arm. Do not add a move step and do not pick the target.
- Prefer open text for objects (e.g. "red block", "blue pad", "bell", "switch"); do not invent numeric IDs.
- Order steps as they should be executed; at most {MAX_STEPS} steps.
Examples:
1) Instruction: "Click the bell's top center on the table."
{{"version": "{SCHEMA_VERSION}", "goal": "click the bell", "steps": [{{"skill": "press", "arm": "both", "source": "bell", "gripper": "close"}}]}}
2) Instruction: "Hand the red block from the left arm to the right arm and place it on the blue pad."
{{"version": "{SCHEMA_VERSION}", "goal": "hand the red block from the left arm to the right arm and place it on the blue pad", "steps": [{{"skill": "pick", "arm": "left", "source": "red block", "gripper": "close"}}, {{"skill": "handover", "arm": "both", "source": "red block", "from_arm": "left", "to_arm": "right"}}, {{"skill": "place", "arm": "right", "source": "red block", "target": "blue pad", "relation": "on", "gripper": "open"}}]}}
"""


def build_plan_messages(instruction: str, *, extra_context: str | None = None) -> list[dict[str, str]]:
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("instruction must be a non-empty string")
    user = f"Instruction: {instruction.strip()}"
    if extra_context:
        user += f"\nScene/task notes: {extra_context.strip()}"
    user += "\nReturn the JSON task plan only."
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract the first balanced JSON object from a model response."""
    if not isinstance(text, str) or not text.strip():
        raise PlanParseError("Empty planner output")
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    decoder = json.JSONDecoder()
    for index, char in enumerate(cleaned):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(cleaned[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise PlanParseError(f"No valid JSON object found in planner output: {text[:300]!r}")


def parse_plan_output(raw_output: str) -> TaskPlan:
    payload = extract_json_object(raw_output)
    return TaskPlan.from_dict(payload)


@dataclass(frozen=True)
class PlanGeneration:
    plan: TaskPlan
    raw_output: str
    latency_ms: float
    prompt_tokens: int
    generated_tokens: int


class QwenPlanGenerator:
    """Optional offline Qwen3.5-2B generator returning ``TaskPlan`` objects.

    Reuses ``experiments.qwen35_fusion.qwen_backend.QwenSemanticGenerator`` for
    local model/processor loading, but uses the V2 bimanual prompt and parser.
    The action loss never flows into Qwen.
    """

    def __init__(
        self,
        model_id: str = "Qwen/Qwen3.5-2B",
        *,
        device: str | None = None,
        dtype: str | None = None,
        max_new_tokens: int = 320,
        local_files_only: bool = False,
        trust_remote_code: bool = False,
    ) -> None:
        if int(max_new_tokens) <= 0:
            raise ValueError("max_new_tokens must be positive")
        from experiments.qwen35_fusion.qwen_backend import QwenSemanticGenerator

        self.max_new_tokens = int(max_new_tokens)
        # The legacy loader enforces its own max_steps <= 4; only loading and
        # chat-template helpers are reused, never its old-schema parser.
        self._backend = QwenSemanticGenerator(
            model_id,
            device=device,
            dtype=dtype,
            max_new_tokens=self.max_new_tokens,
            local_files_only=local_files_only,
            trust_remote_code=trust_remote_code,
        )
        self.model = self._backend.model
        self.processor = self._backend.processor
        self.device = self._backend.device
        self.torch_dtype = self._backend.torch_dtype

    def generate(self, instruction: str, *, extra_context: str | None = None) -> PlanGeneration:
        import torch

        messages = build_plan_messages(instruction, extra_context=extra_context)
        inputs = self._backend._apply_chat_template(messages).to(self.device)
        prompt_tokens = int(inputs["input_ids"].shape[1])
        autocast_enabled = self.device.type == "cuda" and self.torch_dtype in (
            torch.bfloat16,
            torch.float16,
        )
        started = time.perf_counter()
        with torch.inference_mode():
            with torch.autocast(
                device_type=self.device.type,
                dtype=self.torch_dtype,
                enabled=autocast_enabled,
            ):
                generated = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        latency_ms = (time.perf_counter() - started) * 1000.0
        new_tokens = generated[:, prompt_tokens:]
        raw_output = self.processor.batch_decode(
            new_tokens, skip_special_tokens=True
        )[0].strip()
        try:
            plan = parse_plan_output(raw_output)
        except PlanParseError as error:
            raise PlanParseError(
                f"{error} (instruction={instruction!r}, raw_output={raw_output!r})"
            ) from error
        return PlanGeneration(
            plan=plan,
            raw_output=raw_output,
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            generated_tokens=int(new_tokens.shape[1]),
        )


__all__ = [
    "PlanGeneration",
    "QwenPlanGenerator",
    "SYSTEM_PROMPT",
    "build_plan_messages",
    "extract_json_object",
    "parse_plan_output",
]
