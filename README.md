# CodeEval

A benchmark harness for AI coding agents. It grades code written for ML
tasks on three separate axes, **correctness**, **edge-case handling** and
**efficiency**, so a fast-but-wrong or correct-but-quadratic solution can't
hide behind a single pass/fail score.

> **Want your AI agent to do the grading for you?**
> [Get CodeEval on Agensi](https://agensi.io/skills/codeeval-grade-ai-written-ml-code),
> a paid skill for Claude, Cursor, Codex and other agents. Commercial use included.

## What's included

- Grading engine (`codeeval/grading`)
- `codeeval` command for side-by-side scorecards
- Task format with a JSON Schema (`tasks/_schema`)
- Two tasks, `topk-cosine-neighbors` and `roc-auc`, with example submissions

**Roadmap:** sending tasks to models automatically, a Docker sandbox, an API with
a results store, and hosted model reports.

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

## Example

This function passes every obvious AUC test:

```python
def roc_auc(y_true, scores):
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    return float((pos[:, None] > neg[None, :]).mean())
```

| Submission | Correctness | Edge cases | Efficiency |
|---|---|---|---|
| roc_auc_pairwise.py | 1.00 (5/5) | 0.29 (2/7) | FAIL (34.9x ref, exp +0.74) |

It ignores ties, breaks when only one class is present, and does quadratic work.
Timings vary by machine; the verdicts should not.

## Run it

Needs Python 3.11+.

```bash
git clone https://github.com/rey-reypixel/CodeEval && cd CodeEval
pip install -e .
codeeval --task tasks/roc-auc --submission examples/submissions/roc_auc_pairwise.py
```

Pass several files to `--submission` to compare them, or use `--check` to
confirm that a task's own reference solution passes.

Submissions run on your machine with a timeout but **no sandbox**. Don't grade
code you don't trust.

Harness tests: `pytest`.

## This repo or the Agensi skill?

| | This repo | [Agensi skill](https://agensi.io/skills/codeeval-grade-ai-written-ml-code) |
|---|---|---|
| Price | Free | Paid, one-time |
| Grading engine | ✅ | ✅ |
| Agent writes the task and tests for your function | You write them | ✅ |
| Agent explains each failure and offers a fix | – | ✅ |
| Commercial use | Needs a license (see below) | ✅ Included |

## License

[Business Source License 1.1](LICENSE) — source-available, **not** open source.

Free for non-production use: personal projects, evaluation, research, and teaching.
**Any production or commercial use of this repository requires a paid commercial license.**
On **2030-08-19** this version converts automatically to Apache License 2.0.

Commercial and production licensing: **mahashreyaa@gmail.com**
