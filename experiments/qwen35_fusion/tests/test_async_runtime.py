import threading

import pytest

from ..async_runtime import (
    AsyncSemanticConditioner,
    ChunkedActionExecutor,
    ConditionSnapshot,
)
from ..schema import StructuredCondition


def _condition(source: str, skill: str = "pick") -> StructuredCondition:
    return StructuredCondition.from_dict({
        "steps": [{"skill": skill, "source": source, "gripper": "close"}]
    })


FALLBACK = _condition("fallback")
SLOW = _condition("slow")
FAST = _condition("fast")


class ControlledGenerator:
    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()

    def __call__(self, instruction, image):
        del image
        if instruction == "bad":
            raise RuntimeError("boom")
        if instruction == "slow":
            self.started.set()
            if not self.release.wait(5):
                raise RuntimeError("timed out waiting for release")
            return SLOW
        return FAST


def test_latest_wins_drops_obsolete_slow_result():
    generator = ControlledGenerator()
    client = AsyncSemanticConditioner(generator, fallback=FALLBACK)
    try:
        first = client.submit("slow")
        assert generator.started.wait(2)
        assert client.snapshot().version == 0
        second = client.submit("fast")
        assert second > first
        generator.release.set()
        snapshot = client.wait_until_settled(timeout=5)
        assert snapshot is not None
        assert snapshot.condition == FAST
        assert snapshot.version == 1
        assert snapshot.instruction == "fast"
        assert snapshot.request_id == second
        stats = client.stats()
        assert stats["dropped_stale_results"] == 1
        assert stats["accepted_requests"] == 2
        assert stats["published_requests"] == 1
    finally:
        generator.release.set()
        client.close()


def test_generation_error_keeps_previous_valid_condition_and_recovers():
    generator = ControlledGenerator()
    client = AsyncSemanticConditioner(generator, fallback=FALLBACK)
    try:
        client.submit("fast")
        first = client.wait_for_version(0, timeout=5)
        assert first is not None and first.version == 1 and first.condition == FAST

        client.submit("bad")
        settled = client.wait_until_settled(timeout=5)
        assert settled is not None
        assert settled.version == 1 and settled.condition == FAST
        stats = client.stats()
        assert stats["errors"] == 1
        assert "boom" in stats["last_error"]

        client.submit("slow")
        assert generator.started.wait(2)
        assert client.snapshot().version == 1
        generator.release.set()
        recovered = client.wait_for_version(1, timeout=5)
        assert recovered is not None
        assert recovered.version == 2 and recovered.condition == SLOW
        assert recovered.latency_ms is not None and recovered.latency_ms >= 0
    finally:
        generator.release.set()
        client.close()


def test_submit_validation_and_close():
    client = AsyncSemanticConditioner(lambda instruction, image: FAST)
    with pytest.raises(ValueError):
        client.submit("  ")
    client.close()
    with pytest.raises(RuntimeError, match="closed"):
        client.submit("late")
    assert client.snapshot() is None


def test_executor_replaces_only_uncommitted_tail():
    def planner(observation, condition):
        del observation
        tag = condition.steps[0].source
        return [f"{tag}:{index}" for index in range(5)]

    executor = ChunkedActionExecutor(planner, commit_horizon=2)
    old = ConditionSnapshot(_condition("old"), version=0, instruction="", created_at=0)
    new = ConditionSnapshot(_condition("new"), version=1, instruction="", created_at=0)
    assert executor.act("obs", old) == "old:0"
    assert executor.act("obs", new) == "old:1"
    # The first two actions still queued at the splice stayed untouched.
    tail = [executor.act("obs", new) for _ in range(4)]
    assert tail == ["old:2", "new:2", "new:3", "new:4"]
    assert executor.stats()["splice_count"] == 1
    assert executor.stats()["plan_count"] == 2
    # Once the spliced queue drains, the latest condition creates a fresh plan.
    assert executor.act("obs", new) == "new:0"
    assert executor.stats()["plan_count"] == 3


def test_executor_keeps_whole_short_queue_then_replans():
    def planner(observation, condition):
        del observation
        tag = condition.steps[0].source
        return [f"{tag}:{index}" for index in range(3)]

    executor = ChunkedActionExecutor(planner, commit_horizon=2)
    old = ConditionSnapshot(_condition("old"), version=0, instruction="", created_at=0)
    new = ConditionSnapshot(_condition("new"), version=1, instruction="", created_at=0)
    assert executor.act("obs", old) == "old:0"
    assert executor.act("obs", new) == "old:1"
    assert executor.act("obs", new) == "old:2"
    assert executor.stats()["splice_count"] == 0
    assert executor.act("obs", new) == "new:0"
    assert executor.stats()["plan_count"] == 2


def test_executor_validates_planner_length_and_snapshot():
    executor = ChunkedActionExecutor(lambda obs, condition: ["only"], commit_horizon=2)
    snapshot = ConditionSnapshot(_condition("x"), version=0, instruction="", created_at=0)
    with pytest.raises(ValueError, match="commit_horizon"):
        executor.act("obs", snapshot)
    with pytest.raises(TypeError):
        executor.act("obs", _condition("not a snapshot"))
