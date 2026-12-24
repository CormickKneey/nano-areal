from __future__ import annotations

import asyncio

import pytest

from skydive.base import AgentBase


def test_agent_base_cannot_be_instantiated_without_run():
    with pytest.raises(TypeError):
        AgentBase()

    class Incomplete(AgentBase):
        pass

    with pytest.raises(TypeError):
        Incomplete()


@pytest.mark.parametrize("result", [0.5, {"reward": 1.0, "placement": 2.0}])
def test_agent_base_subclass_run_contract_returns_float_or_metric_dict(result):
    class Echo(AgentBase):
        async def run(self, data, **extra_kwargs):
            assert data == {"seed": 1}
            assert extra_kwargs == {"mode": "eval"}
            return result

    assert asyncio.run(Echo().run({"seed": 1}, mode="eval")) == result
