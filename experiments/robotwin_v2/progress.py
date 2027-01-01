"""Learned progress head and subtask manager for Roll-JEPA V2.

Replaces the hand-written phase machine.  ``ProgressHead`` predicts whether the
current subtask is still running, has succeeded, or has failed.  The
``SubtaskManager`` consumes those predictions, advances or retries the plan,
and drops any remaining action chunk of the old subtask so stale actions are not
executed after a stage switch.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import nn

PROGRESS_CLASSES = ("running", "succeeded", "failed")
RUNNING, SUCCEEDED, FAILED = 0, 1, 2


@dataclass(frozen=True)
class ProgressOutput:
    logits: torch.Tensor
    completion_logits: torch.Tensor

    @property
    def probabilities(self) -> torch.Tensor:
        return torch.softmax(self.logits, dim=-1)

    @property
    def predicted_class(self) -> torch.Tensor:
        return self.logits.argmax(dim=-1)

    @property
    def completion_probability(self) -> torch.Tensor:
        return torch.sigmoid(self.completion_logits.squeeze(-1))


class ProgressHead(nn.Module):
    """Predict RUNNING / SUCCEEDED / FAILED from the joint policy latent."""

    def __init__(
        self,
        *,
        input_dim: int = 1792,
        hidden_dim: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if input_dim <= 0 or hidden_dim <= 0:
            raise ValueError("input_dim and hidden_dim must be positive")
        if not 0.0 <= float(dropout) < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.trunk = nn.Sequential(
            nn.LayerNorm(self.input_dim),
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
        )
        self.classifier = nn.Linear(self.hidden_dim, len(PROGRESS_CLASSES))
        self.completion = nn.Linear(self.hidden_dim, 1)

    def forward(self, features: torch.Tensor) -> ProgressOutput:
        if features.ndim != 2 or features.shape[1] != self.input_dim:
            raise ValueError(
                f"Expected features [B, {self.input_dim}], got {tuple(features.shape)}"
            )
        hidden = self.trunk(features)
        return ProgressOutput(
            logits=self.classifier(hidden),
            completion_logits=self.completion(hidden),
        )


class ProgressEvent(str, Enum):
    CONTINUE = "continue"
    ADVANCE = "advance"
    DONE = "done"
    RETRY = "retry"
    REPLAN = "replan"


@dataclass
class SubtaskManager:
    """Stateful ordered-plan executor with stale-action protection.

    The manager consumes progress probabilities/logits and returns an event.
    Whenever the step advances, retries, completes or replans, the remaining
    action chunk queue is cleared.  A conservative ``success_patience`` /
    ``failure_patience`` avoids switching on a single noisy prediction.
    """

    plan: Any
    max_retries: int = 1
    success_threshold: float = 0.5
    failure_threshold: float = 0.5
    success_patience: int = 1
    failure_patience: int = 1
    step_index: int = 0
    retry_count: int = 0
    success_streak: int = 0
    failure_streak: int = 0
    done: bool = False
    event_history: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        if not 0.0 < self.success_threshold <= 1.0:
            raise ValueError("success_threshold must be in (0, 1]")
        if not 0.0 < self.failure_threshold <= 1.0:
            raise ValueError("failure_threshold must be in (0, 1]")
        if self.success_patience < 1 or self.failure_patience < 1:
            raise ValueError("patience values must be >= 1")
        if len(self.plan.steps) == 0:
            raise ValueError("plan has no steps")

    @property
    def current_step_index(self) -> int:
        return int(self.step_index)

    @property
    def current_subtask(self):
        if self.done:
            return None
        return self.plan.task_at(self.step_index)

    @property
    def current_role_phrases(self) -> dict[str, str] | None:
        if self.done:
            return None
        from .text import build_role_phrases

        return build_role_phrases(self.plan, self.step_index)

    def _record(self, event: ProgressEvent) -> ProgressEvent:
        self.event_history.append(event.value)
        return event

    @staticmethod
    def _clear_queue(queue: Any) -> None:
        if queue is None:
            return
        if hasattr(queue, "clear"):
            queue.clear()
            return
        del queue[:]

    @staticmethod
    def _probabilities(progress: Any) -> tuple[float, float]:
        if isinstance(progress, ProgressOutput):
            if progress.probabilities.shape[0] != 1:
                raise ValueError("SubtaskManager expects a single sample")
            values = progress.probabilities[0].detach().cpu()
            return float(values[SUCCEEDED]), float(values[FAILED])
        if isinstance(progress, Mapping):
            if "probabilities" in progress:
                values = torch.as_tensor(progress["probabilities"]).float().flatten()
                if values.numel() != len(PROGRESS_CLASSES):
                    raise ValueError("probabilities must have three entries")
                return float(values[SUCCEEDED]), float(values[FAILED])
            if "logits" in progress:
                values = torch.softmax(
                    torch.as_tensor(progress["logits"]).float().flatten(), dim=-1
                )
                if values.numel() != len(PROGRESS_CLASSES):
                    raise ValueError("logits must have three entries")
                return float(values[SUCCEEDED]), float(values[FAILED])
            if "success_probability" in progress or "failure_probability" in progress:
                return (
                    float(progress.get("success_probability", 0.0)),
                    float(progress.get("failure_probability", 0.0)),
                )
        values = torch.as_tensor(progress).float().flatten()
        if values.numel() != len(PROGRESS_CLASSES):
            raise ValueError("Unrecognised progress representation")
        return float(values[SUCCEEDED]), float(values[FAILED])

    def update(self, progress: Any, queue: Any = None) -> ProgressEvent:
        """Consume progress evidence and update the plan state.

        ``queue`` is the mutable action queue (e.g. ``collections.deque``); it is
        cleared whenever the current subtask or its plan changes.
        """
        if self.done:
            return ProgressEvent.DONE
        success_probability, failure_probability = self._probabilities(progress)
        if success_probability >= self.success_threshold and success_probability >= failure_probability:
            self.success_streak += 1
            self.failure_streak = 0
            if self.success_streak >= self.success_patience:
                return self._advance(queue)
            return self._record(ProgressEvent.CONTINUE)
        if failure_probability >= self.failure_threshold and failure_probability > success_probability:
            self.failure_streak += 1
            self.success_streak = 0
            if self.failure_streak >= self.failure_patience:
                return self._fail(queue)
            return self._record(ProgressEvent.CONTINUE)
        self.success_streak = 0
        self.failure_streak = 0
        return self._record(ProgressEvent.CONTINUE)

    def _advance(self, queue: Any) -> ProgressEvent:
        self.success_streak = 0
        self.failure_streak = 0
        self.retry_count = 0
        self._clear_queue(queue)
        if self.step_index + 1 >= len(self.plan.steps):
            self.done = True
            return self._record(ProgressEvent.DONE)
        self.step_index += 1
        return self._record(ProgressEvent.ADVANCE)

    def _fail(self, queue: Any) -> ProgressEvent:
        self.success_streak = 0
        self.failure_streak = 0
        self.retry_count += 1
        self._clear_queue(queue)
        if self.retry_count > self.max_retries:
            self.retry_count = 0
            return self._record(ProgressEvent.REPLAN)
        return self._record(ProgressEvent.RETRY)

    def reset(self, queue: Any = None) -> None:
        self.step_index = 0
        self.retry_count = 0
        self.success_streak = 0
        self.failure_streak = 0
        self.done = False
        self.event_history.clear()
        self._clear_queue(queue)

    def replan(self, plan: Any, queue: Any = None) -> None:
        """Replace the plan and start from its first subtask."""
        self.plan = plan
        self.reset(queue)


def progress_targets_from_segments(
    *,
    total_frames: int,
    segment_ends: Sequence[int],
    success_window: int = 1,
    failure_at: int | None = None,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Heuristic per-frame progress targets from expert subtask boundaries.

    Frames are ``RUNNING`` except the last ``success_window`` frames of each
    subtask segment, which are labelled ``SUCCEEDED``.  If ``failure_at`` is
    given, frames from that index onward are labelled ``FAILED``.  This is a
    label-generation helper only; ensure boundaries are audited before use.
    """
    if total_frames <= 0:
        raise ValueError("total_frames must be positive")
    if not segment_ends:
        raise ValueError("segment_ends must not be empty")
    if success_window < 1:
        raise ValueError("success_window must be >= 1")
    ends = [int(value) for value in segment_ends]
    if ends != sorted(ends) or ends[-1] != total_frames:
        raise ValueError("segment_ends must be sorted and end at total_frames")
    labels = torch.full((total_frames,), RUNNING, dtype=torch.long)
    start = 0
    for end in ends:
        if end <= start:
            raise ValueError("segment_ends must be strictly increasing")
        labels[max(start, end - success_window): end] = SUCCEEDED
        start = end
    if failure_at is not None:
        failure_at = max(0, int(failure_at))
        if failure_at < total_frames:
            labels[failure_at:] = FAILED
    return labels


def progress_loss(
    output: ProgressOutput,
    labels: torch.Tensor,
    *,
    completion_targets: torch.Tensor | None = None,
    ignore_index: int = -100,
) -> dict[str, torch.Tensor]:
    """Cross-entropy for the three-class head plus optional completion BCE."""
    labels = labels.to(device=output.logits.device, dtype=torch.long)
    if labels.shape != output.logits.shape[:1]:
        raise ValueError("labels must match batch size")
    valid = labels != ignore_index
    completion_logits = output.completion_logits.squeeze(-1)
    if completion_logits.shape != output.logits.shape[:1]:
        raise ValueError("completion logits must match batch size")
    if valid.any():
        classification = F.cross_entropy(output.logits[valid], labels[valid])
    else:
        classification = output.logits.sum() * 0.0
    if completion_targets is None:
        completion_targets = (labels == SUCCEEDED).float()
    else:
        completion_targets = completion_targets.to(
            device=output.logits.device, dtype=torch.float32
        ).reshape(-1)
        if completion_targets.shape != labels.shape:
            raise ValueError("completion_targets must match batch size")
    completion_valid = valid & torch.isfinite(completion_targets)
    if completion_valid.any():
        completion = F.binary_cross_entropy_with_logits(
            completion_logits[completion_valid],
            completion_targets[completion_valid],
        )
    else:
        completion = completion_logits.sum() * 0.0
    return {
        "classification": classification,
        "completion": completion,
        "loss": classification + 0.5 * completion,
    }


__all__ = [
    "FAILED",
    "PROGRESS_CLASSES",
    "ProgressEvent",
    "ProgressHead",
    "ProgressOutput",
    "RUNNING",
    "SUCCEEDED",
    "SubtaskManager",
    "progress_loss",
    "progress_targets_from_segments",
]
