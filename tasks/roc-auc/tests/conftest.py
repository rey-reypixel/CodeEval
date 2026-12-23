import importlib.util
import pathlib

import pytest

TASK = pathlib.Path(__file__).resolve().parent.parent
ENTRYPOINT = "roc_auc"


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def solution(pytestconfig):
    """The function being graded."""
    fn = getattr(_load(pytestconfig.getoption("--submission"), "submission"), ENTRYPOINT, None)
    assert fn is not None, f"submission does not define {ENTRYPOINT}()"
    return fn


@pytest.fixture(scope="session")
def make_args():
    return _load(TASK / "data" / "generate.py", "generate").make_args
