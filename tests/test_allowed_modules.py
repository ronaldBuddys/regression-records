"""``RecordStore(allowed_modules=...)``: which modules a record may import."""

import sys

import pytest

from regression_records import (
    ImportRefusedError,
    RecordStore,
    ReplayStatus,
    record_func,
    replay,
)

from . import _replay_targets as targets
from ._models import Quote

TARGETS = targets.__name__


def recorded(tmp_path, value=(1.0, 2.0)):
    """Record one call of ``targets.total`` and return the store's root."""
    root = tmp_path / "records"
    record_func(RecordStore(root))(targets.total.__wrapped__)(value)
    return root


def only_case(report):
    assert len(report.cases) == 1
    return report.cases[0]


@pytest.mark.parametrize("allowed", [None, [TARGETS], ["tests"]])
def test_an_allowed_module_replays(tmp_path, allowed):
    store = RecordStore(recorded(tmp_path), allowed_modules=allowed)
    assert only_case(replay(store)).status is ReplayStatus.PASSED


@pytest.mark.parametrize("allowed", [[], ["test"], [f"{TARGETS}.inner"]])
def test_a_refused_function_module_is_not_imported(tmp_path, monkeypatch, allowed):
    store = RecordStore(recorded(tmp_path), allowed_modules=allowed)
    monkeypatch.delitem(sys.modules, TARGETS)

    case = only_case(replay(store))

    assert case.status is ReplayStatus.NOT_IMPORTABLE
    assert "allowed_modules" in case.error
    assert TARGETS not in sys.modules


def test_a_refused_class_in_a_value_fails_the_load(tmp_path):
    # The function's module is allowed, the recorded argument's class is not.
    root = tmp_path / "records"
    quote = Quote(1.0, 2.0)
    record_func(RecordStore(root))(targets.spread_of.__wrapped__)(quote)

    case = only_case(replay(RecordStore(root, allowed_modules=[TARGETS])))

    assert case.status is ReplayStatus.NOT_LOADABLE
    assert "ImportRefusedError" in case.error


def test_a_class_reached_through_an_allowed_module_is_refused(tmp_path):
    # "allowed.Name" may lead to a class that the allowed module merely imports.
    store = RecordStore(tmp_path, allowed_modules=[TARGETS])
    from regression_records._attributes import import_class

    with pytest.raises(ImportRefusedError, match="pathlib"):
        import_class({"module": TARGETS, "qualname": "Path"}, store.allowed_modules)


def test_a_string_is_not_a_list_of_modules(tmp_path):
    with pytest.raises(TypeError, match="list of names"):
        RecordStore(tmp_path, allowed_modules="tests")
