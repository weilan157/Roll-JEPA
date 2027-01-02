"""V2 RoboTwin inference adapter (plan-conditioned, no task IDs).

Mirrors the small public surface of ``benchmarks.robotwin.policy.RobotWinInference``
(``reset``, ``set_task``-like plan selection, ``predict_chunk``, ``step``) so a
future V2 evaluation script can reuse the same action-queue/horizon protocol.
Unlike the legacy policy, a task is selected by a structured plan registry and
unseen task names are allowed as long as a plan is provided.  The learned
progress head is off by default because the first V2 release has no progress
labels yet; enable it explicitly once a progress checkpoint exists.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from .checkpoint import load_v2_checkpoint
from .image import prepare_siglip_batch
from .policy import RollJEPAV2Policy
from .progress import ProgressEvent, SubtaskManager
from .schema import TaskPlan, load_plan_table
from .text import (
    build_role_phrases,
    collate_field_ids,
    field_ids_for_step,
    tokenize_role_phrases,
)
from utils.robotwin_inputs import observation_pose, rgb_chw


def _cfg(config: Any, dotted: str, default: Any = None) -> Any:
    current = config
    for part in dotted.split("."):
        if current is None:
            return default
        if hasattr(current, "get"):
            current = current.get(part, None)
        else:
            current = getattr(current, part, None)
    return default if current is None else current


class V2Inference:
    """Plan-conditioned closed-loop policy wrapper for RoboTwin evaluation.

    ``plans`` may be a mapping ``{task_name: TaskPlan}`` or a JSON path.  A V2
    checkpoint stores its tokenizer/processor via the local SigLIP path; pass
    ``policy``/``backbone`` explicitly for tests or custom deployments.
    """

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        *,
        policy: RollJEPAV2Policy | None = None,
        backbone: Any | None = None,
        config: Any | None = None,
        plans: Mapping[str, TaskPlan] | str | Path | None = None,
        task_name: str | None = None,
        device: str | torch.device | None = None,
        execution_horizon: int | None = None,
        progress_enabled: bool = False,
        manager_options: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.metadata = dict(metadata or {})
        if policy is None:
            if checkpoint_path is None:
                raise ValueError("Provide checkpoint_path or an explicit policy")
            policy, payload = load_v2_checkpoint(
                checkpoint_path,
                backbone=backbone,
                config=config,
                device=self.device,
            )
            self.config = payload.get("config") or config
            self.metadata = {**self.metadata, **dict(payload.get("metadata") or {})}
        else:
            self.config = config if config is not None else {}
        self.policy = policy.to(self.device).eval()
        self.backbone = backbone if backbone is not None else policy.backbone
        self.camera_names = list(_cfg(self.config, "dataset.camera_names", ["head_camera"]))
        if len(self.camera_names) != 1:
            raise ValueError("V2Inference supports exactly one head camera")
        self.image_size = tuple(_cfg(self.config, "dataset.image_size", [320, 240]))
        self.role_max_length = int(_cfg(self.config, "dataset.role_max_length", 64))
        horizon = (
            int(execution_horizon)
            if execution_horizon is not None
            else int(_cfg(self.config, "inference.action_execution_horizon", 16))
        )
        if not 1 <= horizon <= self.policy.action_chunk_size:
            raise ValueError(
                f"execution_horizon must be in [1, {self.policy.action_chunk_size}], got {horizon}"
            )
        self.execution_horizon = horizon
        self.progress_enabled = bool(progress_enabled)
        progress_cfg = _cfg(self.config, "inference.progress", {}) or {}
        options = {
            "max_retries": int(progress_cfg.get("max_retries", 1)),
            "success_threshold": float(progress_cfg.get("success_threshold", 0.5)),
            "failure_threshold": float(progress_cfg.get("failure_threshold", 0.5)),
            "success_patience": int(progress_cfg.get("success_patience", 2)),
            "failure_patience": int(progress_cfg.get("failure_patience", 2)),
        }
        options.update(dict(manager_options or {}))
        self.manager_options = options
        self.plans: dict[str, TaskPlan] = self._load_plans(plans)
        self.task_name: str | None = None
        self.plan: TaskPlan | None = None
        self.manager: SubtaskManager | None = None
        self.queue: deque = deque()
        self._last_action: np.ndarray | None = None
        self._previous_action: np.ndarray | None = None
        # Causal raw-frame checkpoints (dataset.action_shift=1) are trained with
        # the last active command a_t as history at every row, including t=0
        # where a_0 is the home drive target.  Seed that from the observation's
        # current drive targets on the first decision of an episode.
        self.history_at_start = int(_cfg(self.config, "dataset.action_shift", 0)) == 1
        if task_name is not None:
            self.set_task(task_name)

    @staticmethod
    def _load_plans(plans: Mapping[str, TaskPlan] | str | Path | None) -> dict[str, TaskPlan]:
        if plans is None:
            return {}
        if isinstance(plans, (str, Path)):
            path = Path(plans)
            if not path.exists():
                raise FileNotFoundError(f"Plan table not found: {path}")
            return load_plan_table(str(path))
        return {str(name): plan for name, plan in plans.items()}

    def set_task(self, task_name: str) -> None:
        """Select a plan by task name; unseen names are allowed if a plan exists."""
        if task_name not in self.plans:
            raise KeyError(
                f"No structured plan registered for task {task_name!r}. "
                "Add it to the plan registry or call set_plan(plan)."
            )
        self.set_plan(self.plans[task_name], task_name=task_name)

    def set_plan(self, plan: TaskPlan, *, task_name: str | None = None) -> None:
        self.plan = plan
        self.task_name = task_name
        self.manager = SubtaskManager(plan=plan, **self.manager_options)
        self.queue.clear()
        self._previous_action = None
        self._last_action = None

    def reset(self) -> None:
        self.queue.clear()
        self._previous_action = None
        self._last_action = None
        if self.manager is not None:
            self.manager.reset(self.queue)

    @property
    def done(self) -> bool:
        return bool(self.manager is not None and self.manager.done)

    @property
    def current_subtask(self):
        return None if self.manager is None else self.manager.current_subtask

    # ------------------------------------------------------------------
    def _initial_previous_action(
        self, observation: Mapping[str, Any]
    ) -> torch.Tensor | None:
        """Return the current drive target for the causal first decision, if known."""
        if not self.history_at_start:
            return None
        raw = None
        if "previous_action" in observation:
            raw = observation["previous_action"]
        else:
            joint_action = observation.get("joint_action")
            if isinstance(joint_action, Mapping):
                raw = joint_action.get("vector")
        if raw is None:
            return None
        vector = np.asarray(raw, dtype=np.float32).reshape(-1)
        if vector.size != 14 or not np.isfinite(vector).all():
            return None
        return torch.from_numpy(np.ascontiguousarray(vector, dtype=np.float32)).reshape(1, -1)

    # ------------------------------------------------------------------
    @staticmethod
    def _qpos_vector(observation: Mapping[str, Any]) -> torch.Tensor | None:
        """Read a 14D measured qpos vector from an observation, if provided."""
        raw = observation.get("qpos")
        if raw is None:
            return None
        if isinstance(raw, Mapping):
            try:
                left = np.asarray(raw["left_arm"], dtype=np.float32).reshape(-1)
                right = np.asarray(raw["right_arm"], dtype=np.float32).reshape(-1)
                left_grip = float(np.asarray(raw["left_gripper_norm"]).reshape(-1)[0])
                right_grip = float(np.asarray(raw["right_gripper_norm"]).reshape(-1)[0])
            except KeyError as exc:
                raise ValueError(
                    "observation['qpos'] mapping requires left_arm(6), right_arm(6), "
                    "left_gripper_norm and right_gripper_norm"
                ) from exc
            if left.size != 6 or right.size != 6:
                raise ValueError("observation['qpos'] arms must each contain 6 joints")
            vector = np.concatenate([left, [left_grip], right, [right_grip]])
        else:
            vector = np.asarray(raw, dtype=np.float32).reshape(-1)
        if vector.size != 14:
            raise ValueError(
                "observation['qpos'] must be 14D measured [left_arm(6), left_gripper_norm(1), "
                f"right_arm(6), right_gripper_norm(1)], got {vector.size}"
            )
        if not np.isfinite(vector).all():
            raise ValueError("observation['qpos'] contains non-finite values")
        return torch.from_numpy(np.ascontiguousarray(vector, dtype=np.float32)).reshape(1, -1)

    def robot_state_and_qpos(
        self, observation: Mapping[str, Any]
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Build the policy state and the measured 14D qpos reference.

        Legacy 16D policies use the raw endpose state and ignore qpos.  A2/A3
        policies (``per_arm_dim=15``, 30D) require either a prebuilt
        ``observation["state30"]`` in the per-arm layout
        ``[endpose(7), gripper command(1), arm qpos(6), measured gripper norm(1)]``
        or ``observation["qpos"]`` (14D measured, or a mapping).  The 30D state
        is assembled as ``[left endpose7, left cmd, left qpos7, right
        endpose7, right cmd, right qpos7]`` to match the training cache.
        """
        endpose = torch.from_numpy(observation_pose(observation["endpose"])).reshape(1, -1)
        per_arm = int(getattr(self.policy.state_encoder, "per_arm_dim", 8))
        num_arms = int(getattr(self.policy.state_encoder, "num_arms", 2))
        if per_arm == 8:
            return endpose, None
        if per_arm != 15 or num_arms != 2:
            raise ValueError(
                f"Unsupported state layout per_arm_dim={per_arm}, num_arms={num_arms}"
            )
        state30_raw = observation.get("state30") if hasattr(observation, "get") else None
        if state30_raw is not None:
            state30 = torch.as_tensor(
                np.asarray(state30_raw, dtype=np.float32).reshape(1, -1)
            )
            if state30.shape[1] != 30:
                raise ValueError(
                    f"observation['state30'] must be 30D, got {state30.shape[1]}"
                )
            if not torch.isfinite(state30).all():
                raise ValueError("observation['state30'] contains non-finite values")
            qpos = torch.cat([state30[:, 8:15], state30[:, 23:30]], dim=-1)
            return state30, qpos
        qpos = self._qpos_vector(observation)
        if qpos is None:
            raise ValueError(
                "This checkpoint expects a 30D A2/A3 state. Provide "
                "observation['state30'] (per-arm [endpose7, gripper_cmd, arm_qpos6, "
                "measured_gripper_norm]) or observation['qpos'] (14D measured "
                "[left_arm6, left_gripper_norm, right_arm6, right_gripper_norm])."
            )
        state30 = torch.cat(
            [endpose[:, :8], qpos[:, :7], endpose[:, 8:], qpos[:, 7:]], dim=-1
        )
        return state30, qpos

    # ------------------------------------------------------------------
    def _model_inputs(self, observation: Mapping[str, Any], step_index: int) -> dict[str, Any]:
        if self.plan is None:
            raise ValueError("Select a plan with set_task/set_plan first")
        camera = self.camera_names[0]
        rgb = observation["observation"][camera]["rgb"]
        frame = torch.from_numpy(rgb_chw(rgb, self.image_size)).unsqueeze(0).unsqueeze(0)
        visual = prepare_siglip_batch(self.backbone, frame)
        state, current_qpos = self.robot_state_and_qpos(observation)
        history: dict[str, Any] = {}
        if self.policy.uses_action_history:
            # Teacher forcing at offline evaluation uses the expert previous
            # command; at deployment this is the last command returned by
            # ``step``.  Causal checkpoints were trained with the current drive
            # target a_t as history, so the first decision of an episode is
            # seeded from the observation's current drive targets when present;
            # legacy checkpoints keep the no-history mask at step 0.
            if self._previous_action is None:
                seeded = self._initial_previous_action(observation)
                if seeded is not None:
                    previous = seeded
                    previous_mask = torch.tensor([True], dtype=torch.bool)
                else:
                    previous = torch.zeros(1, self.policy.action_dim, dtype=torch.float32)
                    previous_mask = torch.tensor([False], dtype=torch.bool)
            else:
                previous = torch.from_numpy(
                    np.asarray(self._previous_action, dtype=np.float32).reshape(1, -1)
                )
                previous_mask = torch.tensor([True], dtype=torch.bool)
            history = {
                "previous_action": previous.to(self.device),
                "previous_action_mask": previous_mask.to(self.device),
            }
        phrases = build_role_phrases(self.plan, step_index)
        tokenizer = getattr(self.backbone, "tokenizer", None)
        if tokenizer is None:
            raise ValueError("SigLIP tokenizer is required for V2 inference")
        tokenized = tokenize_role_phrases(
            tokenizer, [phrases], max_length=self.role_max_length
        )
        fields = collate_field_ids([field_ids_for_step(self.plan.task_at(step_index))])
        inputs: dict[str, Any] = {
            "pixel_values": visual["pixel_values"],
            "state": state.to(self.device, non_blocking=True),
            "role_input_ids": tokenized["input_ids"].to(self.device),
            "role_attention_mask": tokenized["attention_mask"].to(self.device),
            "field_ids": {key: value.to(self.device) for key, value in fields.items()},
            **history,
        }
        for key in ("pixel_attention_mask", "spatial_shapes"):
            if key in visual:
                inputs[key] = visual[key]
        if current_qpos is not None:
            inputs["current_qpos"] = current_qpos.to(self.device)
        return inputs

    @torch.inference_mode()
    def _predict(self, observation: Mapping[str, Any], step_index: int) -> dict[str, Any]:
        return self.policy.predict(**self._model_inputs(observation, step_index))

    def predict_chunk(self, observation: Mapping[str, Any]) -> np.ndarray:
        """Return a denormalized [chunk, 14] action chunk for the current subtask.

        When the checkpoint enables action history, the chunk is conditioned on
        the last action returned by ``step`` (or a no-history flag on the first
        call of an episode).  ``predict_chunk`` itself does not execute actions.
        """
        if self.plan is None or self.manager is None:
            raise ValueError("Select a plan with set_task/set_plan first")
        if self.manager.done:
            # Evaluation success should already have fired; keep a safe finite
            # chunk rather than switching plans or crashing the worker.
            if self._last_action is not None:
                return self._last_action.copy()
            return np.zeros(
                (self.policy.action_chunk_size, self.policy.action_dim), dtype=np.float32
            )
        step_index = self.manager.current_step_index
        output = self._predict(observation, step_index)
        if self.progress_enabled and output.get("progress") is not None:
            event = self.manager.update(output["progress"], self.queue)
            if event in (ProgressEvent.ADVANCE, ProgressEvent.RETRY, ProgressEvent.REPLAN):
                if self.manager.done:
                    action = output["action"]
                else:
                    output = self._predict(observation, self.manager.current_step_index)
                    action = output["action"]
            else:
                action = output["action"]
        else:
            action = output["action"]
        actions = self.policy.denormalize_action(action)[0].float().cpu().numpy()
        if not np.isfinite(actions).all():
            raise ValueError("V2 policy produced non-finite qpos commands")
        self._last_action = actions
        return actions

    def step(
        self,
        observation: Mapping[str, Any] | None,
        instruction: str | None = None,
    ) -> np.ndarray:
        """Execute one action; replans when the queue is empty (16-step default)."""
        del instruction  # the structured plan registry is the condition
        if not self.queue:
            if observation is None:
                raise ValueError("observation is required when the action queue is empty")
            actions = self.predict_chunk(observation)
            self.queue.extend(actions[: self.execution_horizon])
        action = self.queue.popleft().copy()
        self._previous_action = action.copy()
        return action


__all__ = ["V2Inference"]
