import pytest

from replay import replay
from shift.m1.retrofit import (
    RetrofitProposal,
    evaluate_retrofit_proposal,
    get_m1_retrofit_scenarios,
)
from shift.m1.scenarios import list_m1_scenarios
from shift.run import run_episode


@pytest.mark.parametrize("episode_id", list_m1_scenarios())
def test_example_runs_and_grades(episode_id):
    assert 0.0 <= run_episode(episode_id).final_score <= 1.0


@pytest.mark.parametrize("name", ["blackout_gpt-6.2-astra", "blackout_gemini-4-neon"])
def test_recorded_run_reproduces(name):
    record, grade = replay(f"runs/{name}.json")
    assert grade.final_score == pytest.approx(record["final_score"], abs=1e-3)


def test_retrofit_rejects_an_empty_design():
    (spec,) = get_m1_retrofit_scenarios()
    design = RetrofitProposal(equipment_additions={}, memo="Nothing added to the plant.")
    assert evaluate_retrofit_proposal(spec, design).G == 0
