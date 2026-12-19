"""The chapter catalog and command-line interface should agree."""

import json

import pytest

from experiments.arithmetic_tensor_geometry import run_atg


def test_all_chapters():
    records = run_atg.collect()
    assert json.loads(json.dumps(records, allow_nan=False)) == records
    assert {entry["chapter"] for entry in records.values()} == set(range(18))
    assert all(entry["description"] and entry["pages"] and entry["result"]
               for entry in records.values())


def test_selection(capsys):
    run_atg.main(["--chapter", "17", "--chapter", "10", "--json"])
    records = json.loads(capsys.readouterr().out)
    assert [r["chapter"] for r in records.values()] == [10, 10, 17, 17]
    run_atg.main(["--chapter", "16"])
    text = capsys.readouterr().out
    assert "Chapter 16" in text and "digits" in text and "Chapter 17" not in text
    with pytest.raises(ValueError):
        run_atg.collect([-1])
