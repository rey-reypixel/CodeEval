# CodeEval

A benchmark harness for AI coding agents. It grades code written for ML
tasks on three separate axes, **correctness**, **edge-case handling** and
**efficiency**, so a fast-but-wrong or correct-but-quadratic solution can't
hide behind a single pass/fail score.

## Status

| Part | Status |
|---|---|
| Grading engine (`codeeval/grading`) | ✅ Built |
| Task spec + JSON Schema (`tasks/_schema`) | ✅ Built |
| First task: `topk-cosine-neighbors` | ✅ Built, with buggy and correct example submissions |
| Sending tasks to Claude and GPT (`codeeval/dispatch`) | 🔜 Planned |
| Docker sandbox (`codeeval/sandbox`) | 🔜 Planned |
| FastAPI service and results store (`codeeval/api`, `codeeval/store`) | 🔜 Planned |
| Side-by-side model reports (`codeeval/report`) | 🔜 Planned |

## How grading works

- **Correctness and edge cases:** a pytest plugin runs each task's hidden
  tests against a submission. Every test declares the kind of mistake it
  catches (`@pytest.mark.failure_mode(...)`), so each run produces a
  model × failure-mode matrix, not just a leaderboard.
- **Efficiency:** the submission and a reference solution are timed back to
  back at growing input sizes. Fitting `log(time) ~ exponent · log(n)` recovers
  the empirical complexity exponent, which catches "quadratic where the
  reference is linearithmic". Using ratios cancels most machine noise.
- **Tasks are data:** each task is a `task.yaml` validated against the JSON
  Schema. Every behaviour the edge-case tests check is stated in the prompt,
  so the benchmark measures skill, not guessing.

## Run it

Needs Python 3.11+.

```bash
pip install -e .
python -m codeeval.grading.run_local \
    --task tasks/topk-cosine-neighbors \
    --submission examples/submissions/vectorized_correct.py
```

Harness tests: `pytest`.

## License

[Business Source License 1.1](LICENSE) — source-available, **not** open source.

Free for non-production use: personal projects, evaluation, research, and teaching.
**Any production or commercial use requires a paid commercial license.**
On **2030-08-19** this version converts automatically to Apache License 2.0.

Commercial and production licensing: **mahashreyaa@gmail.com**
