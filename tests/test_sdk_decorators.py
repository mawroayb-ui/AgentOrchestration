import asyncio
import math

import pytest

from src.sdk.decorators import task


@pytest.mark.parametrize(
    "timeout",
    [
        0,
        -1,
        -0.1,
        False,
        True,
        "30",
        None,
        object(),
        math.inf,
        -math.inf,
        math.nan,
    ],
)
def test_task_rejects_invalid_timeout_when_decorator_is_created(timeout):
    with pytest.raises(ValueError, match="positive finite number"):
        task(timeout=timeout)


@pytest.mark.parametrize("timeout", [1, 0.1, 2.5])
def test_task_accepts_positive_finite_timeout_values(timeout):
    @task(timeout=timeout)
    async def handler():
        return "ok"

    assert handler.__task_config__["timeout"] == timeout


def test_task_preserves_metadata_for_valid_timeout():
    @task(name="quick-task", retries=2, timeout=0.5)
    async def handler():
        return "ok"

    assert handler.__task_config__ == {
        "name": "quick-task",
        "retries": 2,
        "timeout": 0.5,
    }
    assert asyncio.run(handler()) == "ok"


def test_task_validated_timeout_still_limits_runtime_execution():
    @task(timeout=0.01)
    async def slow_handler():
        await asyncio.sleep(0.05)

    with pytest.raises(TimeoutError, match="timed out after 0.01s"):
        asyncio.run(slow_handler())
