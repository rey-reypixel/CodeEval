"""Grade one or more submissions against a task and print a scorecard.

    codeeval --task tasks/roc-auc --submission a.py b.py --out scorecard.md
    codeeval --task tasks/roc-auc --check

--check grades the task's own reference.py. It must pass every axis before any
other score from that task means anything.

Each submission runs in its own subprocess with a hard timeout, so an infinite
loop costs a zero, not your afternoon. This is NOT a security sandbox: the
submitted code runs with your permissions.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import tempfile

import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
AXES = ("correctness", "edge_case", "efficiency")


def grade(task: pathlib.Path, submission: pathlib.Path, timeout: float) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        out = pathlib.Path(tmp) / "report.json"
        env = {k: v for k, v in os.environ.items() if k != "PYTEST_ADDOPTS"}
        env.update(
            PYTHONPATH=str(REPO_ROOT),
            PYTHONDONTWRITEBYTECODE="1",
            PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        )
        cmd = [sys.executable, "-m", "codeeval.grading.run_local",
               "--task", str(task), "--submission", str(submission), "--out", str(out)]
        log, timed_out = "", False
        try:
            proc = subprocess.run(cmd, env=env, timeout=timeout, stdin=subprocess.DEVNULL,
                                  capture_output=True, text=True, errors="replace")
            log = proc.stdout + proc.stderr
        except subprocess.TimeoutExpired:
            timed_out = True
        if out.exists():
            return json.loads(out.read_text(encoding="utf-8"))

        # The run died. Keep whatever the test phase managed to record.
        partial = out.with_suffix(".tests.json")
        base = json.loads(partial.read_text(encoding="utf-8")) if partial.exists() else {}
        summary = base.get("summary", {"axes": {}, "failure_modes": []})
        mode = "timeout" if timed_out else "harness_error"
        summary["failure_modes"] = sorted({*summary["failure_modes"], mode})
        note = f"no result within {timeout:g}s" if timed_out else log.strip()[-1500:]
        return {"tests": base.get("tests", []), "summary": summary, "died": mode,
                "efficiency": {"passed": False, "notes": [note]}}


def cell(report: dict, axis: str, declared: list[str]) -> str:
    if axis not in declared:
        return "n/a"
    if axis == "efficiency":
        eff = report.get("efficiency") or {}
        word = "pass" if eff.get("passed") else "FAIL"
        ratio, delta = eff.get("median_ratio"), eff.get("exponent_delta")
        return word if ratio is None else f"{word} ({ratio:.1f}x ref, exp {delta:+.2f})" if delta is not None else f"{word} ({ratio:.1f}x ref)"
    info = report["summary"]["axes"].get(axis)
    return "not run" if info is None else f"{info['score']:.2f} ({info['passed']}/{info['total']})"


def clean(report: dict, declared: list[str]) -> bool:
    axes = report["summary"]["axes"]
    tests_ok = all(axes.get(a, {}).get("score") == 1.0 for a in declared if a != "efficiency")
    eff_ok = "efficiency" not in declared or bool((report.get("efficiency") or {}).get("passed"))
    return tests_ok and eff_ok and "died" not in report


def why(message: str | None) -> str:
    lines = [l[1:].strip() for l in (message or "").splitlines() if l.startswith("E ")]
    return (lines[0] if lines else (message or "").strip().splitlines()[-1] if message else "")[:200]


def render(spec: dict, results: list[tuple[str, dict]]) -> str:
    declared = spec["axes"]
    md = [f"# {spec['title']} (v{spec['version']})", "",
          "| Submission | Correctness | Edge cases | Efficiency |", "|---|---|---|---|"]
    md += [f"| {n} | " + " | ".join(cell(r, a, declared) for a in AXES) + " |" for n, r in results]
    for name, rep in results:
        md += ["", f"## {name}", ""]
        if clean(rep, declared):
            md.append("No failures.")
            continue
        md.append("Failure modes: " + (", ".join(f"`{m}`" for m in rep["summary"]["failure_modes"]) or "(untagged)"))
        md.append("")
        for t in rep["tests"]:
            if t["outcome"] != "passed":
                md.append(f"- `{t['test_id'].split('::')[-1]}`: {why(t.get('message')) or t['outcome']}")
        for note in (rep.get("efficiency") or {}).get("notes", []):
            md.append(f"- efficiency: {note}")
    return "\n".join(md) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, type=pathlib.Path)
    ap.add_argument("--submission", nargs="+", type=pathlib.Path, default=[])
    ap.add_argument("--check", action="store_true", help="grade the task's own reference.py")
    ap.add_argument("--out", type=pathlib.Path, help="also write the scorecard here (Markdown)")
    ap.add_argument("--json", type=pathlib.Path, help="also write full results here")
    args = ap.parse_args()
    if not args.check and not args.submission:
        ap.error("give --submission FILE... or --check")

    task = args.task.resolve()
    spec = yaml.safe_load((task / "task.yaml").read_text(encoding="utf-8"))
    subs = [task / "reference.py"] if args.check else [s.resolve() for s in args.submission]
    for s in subs:
        if not s.is_file():
            ap.error(f"no such file: {s}")

    timeout = float(spec.get("timeout_seconds", 60))
    names = [s.name for s in subs]
    labels = [s.name if names.count(s.name) == 1 else f"{s.parent.name}/{s.name}" for s in subs]
    results = [(label, grade(task, s, timeout)) for label, s in zip(labels, subs)]
    text = render(spec, results)
    print(text)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    if args.json:
        args.json.write_text(json.dumps(dict(results), indent=2), encoding="utf-8")
    ok = all(clean(r, spec["axes"]) for _, r in results)
    if args.check:
        print("Task is ready." if ok else "Fix the task first: its own reference does not pass.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
