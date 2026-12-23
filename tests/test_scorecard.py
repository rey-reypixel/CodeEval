"""The scorecard must survive submissions that are broken in every way."""

from __future__ import annotations

import pathlib
import shutil

import pytest
import yaml

from codeeval.grading.scorecard import clean, grade

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
TASK = REPO_ROOT / "tasks" / "roc-auc"
AXES = ["correctness", "edge_case", "efficiency"]


def write(tmp_path: pathlib.Path, source: str) -> pathlib.Path:
    path = tmp_path / "submission.py"
    path.write_text(source, encoding="utf-8")
    return path


def test_pairwise_auc_is_right_on_easy_cases_only():
    report = grade(TASK, REPO_ROOT / "examples" / "submissions" / "roc_auc_pairwise.py", 180)
    assert report["summary"]["axes"]["correctness"]["score"] == 1.0
    assert report["summary"]["axes"]["edge_case"]["score"] < 1.0
    assert {"tie_handling", "single_class"} <= set(report["summary"]["failure_modes"])
    assert not report["efficiency"]["passed"]


@pytest.mark.parametrize(
    "source",
    ["import no_such_module", "x = (", "def roc_auc(y, s):\n    raise ValueError('boom')", "raise SystemExit"],
    ids=["import-error", "syntax-error", "raises", "exits"],
)
def test_broken_submission_scores_zero_without_crashing(tmp_path, source):
    report = grade(TASK, write(tmp_path, source), 60)
    assert not clean(report, AXES)
    assert not report["efficiency"]["passed"]


def test_infinite_loop_is_stopped(tmp_path):
    report = grade(TASK, write(tmp_path, "def roc_auc(y, s):\n    while True: pass"), 5)
    assert report["died"] == "timeout"
    assert "timeout" in report["summary"]["failure_modes"]


def test_surrounding_pytest_config_cannot_change_a_grade(tmp_path, monkeypatch):
    (tmp_path / "pytest.ini").write_text("[pytest]\naddopts = -k nothing_matches\n")
    (tmp_path / "conftest.py").write_text("raise RuntimeError('loaded the wrong conftest')\n")
    monkeypatch.setenv("PYTEST_ADDOPTS", "--no-such-option")
    task = tmp_path / "roc-auc"
    shutil.copytree(TASK, task)
    report = grade(task, task / "reference.py", 180)
    total = report["summary"]["axes"]
    assert total["correctness"]["score"] == total["edge_case"]["score"] == 1.0
    assert total["correctness"]["total"] > 0


def test_every_task_reference_passes_its_tests():
    for task in sorted((REPO_ROOT / "tasks").glob("[!_]*")):
        spec = yaml.safe_load((task / "task.yaml").read_text(encoding="utf-8"))
        assert clean(grade(task, task / "reference.py", 180), spec["axes"]), task.name
