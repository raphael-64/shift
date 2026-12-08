"""Replay a recorded run through the simulator and re-grade it.

    python replay.py runs/blackout_gpt-6.2-astra.json
"""

import json
import sys
from pathlib import Path

from shift.run import run_episode


def replay(path: str):
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    actions = iter(record["actions"])

    def agent(observation, last_result):
        step = next(actions, None)
        return None if step is None else (step["tool"], step["arguments"])

    return record, run_episode(record["scenario"], agent)


if __name__ == "__main__":
    record, grade = replay(sys.argv[1])
    print(f"{record['model']}: recorded {record['final_score']:.3f}, replayed {grade.final_score:.3f}")
