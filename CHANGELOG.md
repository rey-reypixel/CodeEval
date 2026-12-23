# Changelog

## 1.1.0 - 2026-12-23

First tagged release.

### Added
- `codeeval` command: grades one or more submissions side by side and prints a
  Markdown scorecard, with optional JSON output.
- `--check`, which confirms that a task's reference solution passes its own bar.
- `roc-auc` task, with an example submission that looks right and is not.
- Hard timeout per submission in the `codeeval` command, using the task's
  `timeout_seconds`.

### Fixed
- A submission that crashed while being timed took the whole report down. It now
  scores zero on efficiency with a `runtime_error` failure mode.
- pytest settings and `conftest.py` files in a surrounding project could change
  a grade. Grading now ignores them.
