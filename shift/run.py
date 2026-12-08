"""Run an agent on an example scenario and grade it.

    python -m shift.run m1_blk_001

An agent is a function `agent(observation, last_result)` that returns `(tool_name, arguments)`
for its next action, or `None` to stop. Tool schemas for LLM APIs are in `shift.m1.tools`.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import Any

from shift.m1.grader import grade_m1_episode
from shift.m1.runtime import ShiftM1Env
from shift.m1.scenarios import get_m1_reference, get_m1_scenario, list_m1_scenarios

Agent = Callable[[dict[str, Any], Any], "tuple[str, dict[str, Any]] | None"]


def do_nothing(observation: dict[str, Any], last_result: Any) -> None:
    return None


def run_episode(episode_id: str, agent: Agent = do_nothing, max_actions: int = 200):
    scenario = get_m1_scenario(episode_id)
    with ShiftM1Env() as env:
        observation = env.reset(scenario)
        result = None
        for _ in range(max_actions):
            if env.is_done:
                break
            action = agent(observation, result)
            if action is None:
                break
            result = env.call_tool(*action)
        finish_unattended(env)
        trace = env.get_trace()
    return grade_m1_episode(trace, scenario, oracle_ref=get_m1_reference(episode_id))


def finish_unattended(env: ShiftM1Env) -> None:
    """If the agent stopped early, let the building controls run out the shift."""
    if env.is_done:
        return
    remaining_s = max(0.0, float(env._horizon_s) - float(env._t_ep_s))
    if remaining_s > 1e-6:
        env._advance_time(remaining_s, phase="episode", interrupt_on_events=False)
    if not env.is_done:
        env.done = True
        env._timed_out = True


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(f"usage: python -m shift.run <scenario>; one of {list_m1_scenarios()}")
    grade = run_episode(sys.argv[1])
    print(f"score {grade.final_score:.3f}  safety gate passed: {grade.safety_gate.passed}")
