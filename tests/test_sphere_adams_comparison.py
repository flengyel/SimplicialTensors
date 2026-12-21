"""Regression cases for the chart comparisons, without downloading charts in CI."""
from collections import defaultdict

import pytest

from experiments.sphere_adams_comparison import bidegree, check_s16_extension


def example_chart():
    """Relevant columns with simple suspension paths in the stable layers."""
    rows = {}

    def row(key, **values):
        rows[key] = dict.fromkeys(("E", "H", "h0target", "nulldif", "drtarget"), "")
        rows[key].update(values)

    row("16_33_3", H="31_18_2", h0target="16_33_4_0;16_33_4_1")
    row("16_33_11", H="31_18_10")
    for i in (0, 1):
        row(f"15_33_4_{i}", E=f"16_33_4_{i + 1}")
        row(f"15_33_5_{i}", E=f"16_33_5_{i + 1}")
        row(f"16_33_4_{i}", h0target=f"16_33_5_{i}")
        row(f"16_33_5_{i}", h0target="16_33_6")
    row("15_33_6", E="16_33_6")
    row("15_33_12", E="16_33_12", H="29_19_11")
    row("16_33_12")
    for f in (7, 16, 17):
        for n in range(15, 36):
            row(f"{n}_33_{f}", E=f"{n + 1}_33_{f}")
    for f in (3, 4, 7, 16, 17):
        row(f"36_33_{f}")
    row("31_18_2", h0target="31_18_3")
    row("31_18_3", h0target="31_18_4")
    row("31_18_4")
    row("31_18_10")
    grades = defaultdict(list)
    for key in rows:
        grades[bidegree(key)[:2]].append(key)
    return {8: rows}, grades


def test_s16_graded_cancellation():
    charts, grades = example_chart()
    check_s16_extension(charts, grades)


@pytest.mark.parametrize(("name", "column", "value"), [
    ("15_33_4_1", "E", "16_33_4_1"),  # collapse the filtration-four pair
    ("16_33_3", "h0target", "16_33_4_0"),  # omit one branch
    ("16_33_5_1", "h0target", ""),  # lose the cancellation
    ("16_33_11", "h0target", "16_33_12"),
    ("31_18_3", "h0target", ""),
    ("16_33_11", "H", ""),
    ("15_33_12", "H", ""),  # lose detection of the possible eightfold multiple
    ("25_33_16", "E", ""),
    ("31_18_10", "nulldif", "31_17_13"),
])
def test_s16_rejects_changed_chart_input(name, column, value):
    charts, grades = example_chart()
    charts[8][name][column] = value
    with pytest.raises(AssertionError):
        check_s16_extension(charts, grades)
