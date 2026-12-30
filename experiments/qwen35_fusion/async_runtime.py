"""Asynchronous slow/fast fusion glue.

The slow language model runs in a single background worker and never blocks a
fast control step. Results are latest-wins: an obsolete in-flight result is
dropped instead of replacing a newer valid condition.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from .schema import StructuredCondition


SlowGenerator = Callable[[str, Any | None], StructuredCondition]
FastPlanner = Callable[[Any, StructuredCondition], Sequence[Any]]


@dataclass(frozen=True)
class ConditionSnapshot:
    """Immutable state published by the slow worker."""

    condition: StructuredCondition
    version: int
    instruction: str
    created_at: float
    latency_ms: float | None = None
    request_id: int = 0


class AsyncSemanticConditioner:
    """Single-flight latest-wins Qwen worker.

    Args:
        generate_fn: Blocking ``(instruction, image) -> StructuredCondition``.
        fallback: Optional condition available before the first LLM result.
        clock: Injectable monotonic clock for tests.
    """

    def __init__(
        self,
        generate_fn: SlowGenerator,
        fallback: StructuredCondition | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._generate = generate_fn
        self._clock = clock
        self._condition = threading.Condition()
        self._published: ConditionSnapshot | None = None
        if fallback is not None:
            if not isinstance(fallback, StructuredCondition):
                raise TypeError("fallback must be a StructuredCondition")
            self._published = ConditionSnapshot(
                condition=fallback,
                version=0,
                instruction="",
                created_at=clock(),
            )
        self._pending: tuple[int, str, Any | None] | None = None
        self._generating_request_id: int | None = None
        self._latest_request_id = 0
        self._published_requests = 0
        self._stale_results = 0
        self._errors = 0
        self._last_error: BaseException | None = None
        self._closed = False
        self._worker: threading.Thread | None = None

    def submit(self, instruction: str, image: Any | None = None) -> int:
        """Queue/replace the latest request and lazily start the worker."""
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("instruction must be a non-empty string")
        with self._condition:
            if self._closed:
                raise RuntimeError("conditioner is closed")
            self._latest_request_id += 1
            request_id = self._latest_request_id
            self._pending = (request_id, instruction, image)
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(
                    target=self._run,
                    name="qwen35-semantic-conditioner",
                    daemon=True,
                )
                self._worker.start()
            self._condition.notify_all()
        return request_id

    def _run(self) -> None:
        while True:
            with self._condition:
                while not self._closed and self._pending is None:
                    self._condition.wait()
                if self._closed:
                    self._generating_request_id = None
                    return
                request_id, instruction, image = self._pending
                self._pending = None
                self._generating_request_id = request_id
            started = self._clock()
            try:
                condition = self._generate(instruction, image)
                if not isinstance(condition, StructuredCondition):
                    raise TypeError(
                        "slow generator must return StructuredCondition, got "
                        f"{type(condition).__name__}"
                    )
            except BaseException as error:  # keep the previous valid condition
                with self._condition:
                    self._errors += 1
                    self._last_error = error
                    self._generating_request_id = None
                    if self._closed:
                        return
                    self._condition.notify_all()
                continue
            finished = self._clock()
            with self._condition:
                self._generating_request_id = None
                if self._closed:
                    return
                if request_id != self._latest_request_id:
                    self._stale_results += 1
                    self._condition.notify_all()
                    continue
                previous_version = self._published.version if self._published else 0
                self._published = ConditionSnapshot(
                    condition=condition,
                    version=previous_version + 1,
                    instruction=instruction,
                    created_at=finished,
                    latency_ms=(finished - started) * 1000.0,
                    request_id=request_id,
                )
                self._published_requests += 1
                self._last_error = None
                self._condition.notify_all()

    def snapshot(self) -> ConditionSnapshot | None:
        """Return the latest valid condition without blocking."""
        with self._condition:
            return self._published

    def wait_for_version(
        self, previous_version: int, timeout: float | None = None
    ) -> ConditionSnapshot | None:
        """Wait until a snapshot newer than ``previous_version`` is published."""
        deadline = None if timeout is None else time.monotonic() + timeout

        def ready() -> bool:
            return (
                (self._published is not None and self._published.version > previous_version)
                or self._closed
            )

        with self._condition:
            while not ready():
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return None
                self._condition.wait(remaining)
            return self._published

    def wait_until_settled(self, timeout: float | None = None) -> ConditionSnapshot | None:
        """Wait until no request is pending or generating, returning the snapshot."""
        deadline = None if timeout is None else time.monotonic() + timeout

        def settled() -> bool:
            return self._closed or (
                self._pending is None and self._generating_request_id is None
            )

        with self._condition:
            while not settled():
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return self._published
                self._condition.wait(remaining)
            return self._published

    def close(self, timeout: float = 5.0) -> None:
        """Stop accepting work and join the worker (bounded wait)."""
        with self._condition:
            self._closed = True
            self._pending = None
            worker = self._worker
            self._condition.notify_all()
        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout)

    def stats(self) -> dict[str, int | float | str | None]:
        with self._condition:
            published = self._published
            return {
                "version": published.version if published else None,
                "accepted_requests": self._latest_request_id,
                "published_requests": self._published_requests,
                "dropped_stale_results": self._stale_results,
                "errors": self._errors,
                "last_latency_ms": (
                    round(published.latency_ms, 3)
                    if published and published.latency_ms is not None else None
                ),
                "last_error": (
                    f"{type(self._last_error).__name__}: {self._last_error}"
                    if self._last_error is not None else None
                ),
            }

    def __enter__(self) -> "AsyncSemanticConditioner":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


class ChunkedActionExecutor:
    """Execute action chunks while preserving committed actions.

    A new condition may replace only the uncommitted tail: the first
    ``commit_horizon`` actions still in the queue are copied unchanged, and the
    new plan supplies the actions after that prefix. At the next observation the
    committed window advances naturally as actions are consumed.
    """

    def __init__(self, plan_fn: FastPlanner, commit_horizon: int = 1) -> None:
        if not isinstance(commit_horizon, int) or commit_horizon < 1:
            raise ValueError("commit_horizon must be a positive integer")
        self.plan_fn = plan_fn
        self.commit_horizon = commit_horizon
        self._queue: list[Any] = []
        self._planned_version: int | None = None
        self._plan_count = 0
        self._splice_count = 0
        self._last_plan_length = 0

    def reset(self) -> None:
        self._queue.clear()
        self._planned_version = None
        self._plan_count = 0
        self._splice_count = 0
        self._last_plan_length = 0

    @property
    def queued_actions(self) -> tuple[Any, ...]:
        return tuple(self._queue)

    @property
    def planned_condition_version(self) -> int | None:
        return self._planned_version

    def stats(self) -> dict[str, int | None]:
        return {
            "plan_count": self._plan_count,
            "splice_count": self._splice_count,
            "queued": len(self._queue),
            "planned_condition_version": self._planned_version,
            "last_plan_length": self._last_plan_length,
        }

    def act(self, observation: Any, condition: ConditionSnapshot) -> Any:
        """Return the next action, re-planning only when required."""
        if not isinstance(condition, ConditionSnapshot):
            raise TypeError("condition must be a ConditionSnapshot")
        if not self._queue:
            new_plan = list(self.plan_fn(observation, condition.condition))
            if len(new_plan) < self.commit_horizon:
                raise ValueError(
                    f"Fast planner returned {len(new_plan)} actions; commit_horizon "
                    f"requires at least {self.commit_horizon}"
                )
            self._queue = new_plan
            self._planned_version = condition.version
            self._plan_count += 1
            self._last_plan_length = len(new_plan)
        elif (
            condition.version != self._planned_version
            and len(self._queue) > self.commit_horizon
        ):
            locked_prefix = self._queue[: self.commit_horizon]
            new_plan = list(self.plan_fn(observation, condition.condition))
            if len(new_plan) < self.commit_horizon:
                raise ValueError(
                    f"Fast planner returned {len(new_plan)} actions; commit_horizon "
                    f"requires at least {self.commit_horizon}"
                )
            # The new plan's first commit_horizon slots correspond to actions
            # that stay committed from the old plan. Keep them, replace the tail.
            self._queue = locked_prefix + new_plan[self.commit_horizon:]
            self._planned_version = condition.version
            self._plan_count += 1
            self._splice_count += 1
        return self._queue.pop(0)


__all__ = [
    "AsyncSemanticConditioner",
    "ChunkedActionExecutor",
    "ConditionSnapshot",
]
