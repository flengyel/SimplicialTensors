# Worked examples in arithmetic tensor geometry

The [runner](../../../experiments/arithmetic_tensor_geometry/run_atg.py) computes
32 finite examples from the prologue and Chapters 1–17 of
[*Arithmetic Tensor Geometry Done Right*](https://perelmanai.github.io/atg/book.pdf)
by @perelman020306. A separate experiment on the two tensors of Problem 2.5
computes how their simplicial boundaries change with the orders of their bases.
The 33 records cover selected examples and exercises. Chapter 0 denotes the prologue.

## Run a chapter

Use Python 3.10 or later with NumPy, SciPy and SymPy. From the root of an installed
checkout, run the following commands. To install from source, use
`python -m pip install -e .` first.

~~~sh
python -m experiments.arithmetic_tensor_geometry.run_atg --chapter 2
python -m experiments.arithmetic_tensor_geometry.run_atg --chapter 8 --chapter 12
python -m experiments.arithmetic_tensor_geometry.run_atg --json
~~~

Omit the chapter option to compute all examples. The default display groups
the answers by chapter. The JSON output is keyed by example name. It gives
the printed book pages, the calculation and its results. Parameters are
fixed in the five modules below. The program uses no random input, reads
no data files and writes to standard output. The source PDF is unnecessary
at run time.

| Chapters | Guide | Calculation to try |
| --- | --- | --- |
| 0, 4, 6, 7 | [Plane geometry](plane.md) | Integrate the widths of a triangle and the triangle of its midpoints. |
| 1–3, 5 | [Tensors and cuts](tensors.md) | Compare the cut ranks, supports and simplicial boundaries in Problem 2.5. |
| 8–10 | [Two errors](errors.md) | Change the denominators in a rank-one approximation of the identity. |
| 11–13 | [Traces and places](places.md) | Check the product formula and compare local matrix prices. |
| 14–17 | [Finite parts of the applications](applications.md) | Delete the position register, or reduce an evaluation matrix modulo a prime. |

The ranks refer to the stated field. A cut rank is the rank of the matrix
formed by putting the tensor indices on one side of a cut into a row index
and the rest into a column index. It can be strictly smaller than tensor
rank. A local map is a linear map on the factor at one site. In a tensor
with a shared label, summing over that label puts the same basis index
at all the sites that read it. A wire shares a label between two sites.
Lengths and base-two logarithms enter the cost formulas. The guides
distinguish exact identities, numerical evaluations and consequences
of inequalities taken from the book.

To run the regression tests, install pytest and use
`python -m pytest -q tests/test_atg_*.py`. The [geometry API](../../api/tensor_geometry.md)
documents the reused rank, valuation and cost functions.
