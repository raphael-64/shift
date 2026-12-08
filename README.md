# SHIFT

SHIFT tests whether AI agents can run and upgrade a data center. The agent works inside a
simulated 3.2 MW facility with generators, batteries, chillers and liquid-cooled GPUs, and is
scored on what the simulated physics does. Breaking a safety limit scores zero.

![Leaderboard](docs/leaderboard.png)

| Task | What the agent does |
|---|---|
| Blackout | Restores power after both grid feeds fail |
| Commissioning | Runs acceptance tests and finds planted defects |
| Maintenance | Takes equipment out of service safely while the plant keeps running |
| Energy cost | Operates for 24 hours to cut power and water cost |
| Retrofit | Picks new equipment for an expansion, within budget |

## What's here

This is a cut-down version: the simulator, the graders, **one example scenario per task**, and
the two blackout runs from the launch video. The leaderboard was scored on more scenarios than
are published here, so you can't reproduce the table from this repo alone.

## Try it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

```bash
python replay.py runs/blackout_gpt-6.2-astra.json
```

```bash
python -m shift.run m1_blk_001
```

To test your own agent, pass a function to `shift.run.run_episode`. Tool schemas for common LLM
APIs are in `shift/m1/tools.py`. The retrofit example is graded with
`shift.m1.retrofit.evaluate_retrofit_proposal`; the interactive version used for the leaderboard
isn't included.

## Limits

- The physics is simplified. It is not an engineering model of any real facility.
- Each task has only a few scenarios, so small score differences mean little.
- Gemini's operating-task averages cover fewer runs, because its API spending cap was reached.
- Claude Fable 5.2 scored zero on retrofit because it hit the per-reply length limit before
  submitting a design.
- Retrofit cost is compared with the best design our search found, not a proven optimum.

## License

[PolyForm Noncommercial 1.0.0](LICENSE): source-available, free for noncommercial use.
For commercial use or the full scenario set, open an issue.
