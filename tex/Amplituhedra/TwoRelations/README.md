# Two external relations and the form of the eight-label amplituhedron

This companion to [Simplicial face observations of the amplituhedron](https://github.com/flengyel/SimplicialTensors/tree/542b4cd7c6594e4700d6c41434f93c1e1a5ab251/tex/Amplituhedra) proves triangulation independence for the eight-label amplituhedron with two external relations. The source [forms.tex](https://github.com/flengyel/SimplicialTensors/blob/542b4cd7c6594e4700d6c41434f93c1e1a5ab251/tex/Amplituhedra/forms.tex) has Git blob `66a2253beacee7073ad5bd2a5d82881a29c3fedd`.

[TwoRelations.pdf](TwoRelations.pdf) and [TwoRelations.tex](TwoRelations.tex) give the argument. Theorem 1.1 compares arbitrary degree-one triangulations at fixed positive external data. Its proof includes the finite calculation in Lemma 6.1. For every positive external matrix the 103 membership observations determine the weighted form. A separate modular lower bound proves that 103 scalar linear observations are necessary for generic data. Neither calculation assumes the recursive boundary axioms for the amplituhedron.

## Reproduction

Run from this directory with Python 3.10 or later and SymPy. The recorded run used Python 3.12.16 and SymPy 1.14.0. No SageMath installation is required. Leave assertions enabled. The verification reads the distributed text files and writes only to standard output.

```sh
sha256sum -c SHA256SUMS
python -B check.py > replay.txt && diff -u results.txt replay.txt
```

For a fresh build use `tectonic TwoRelations.tex` or `latexmk -pdf -interaction=nonstopmode -halt-on-error TwoRelations.tex`. PDF metadata, fonts and pagination can vary. Check the manifest before rebuilding.

## What to inspect

- [quadratic.py](quadratic.py) expands all 28 minors, checks all ordered minors at two strict endpoints and their midpoint, and verifies simple roots for the four-pair systems.
- [verify.py](verify.py) enumerates cyclic blocks, computes signed boundaries and gives the rational inverse by cofactors. It uses zero-based indices. Printed block labels begin at one.
- [forms.py](forms.py) constructs the standard BCFW collection recursively, computes the orientations, compares independent fiber and matrix Jacobians, checks the boundary combinations and evaluates eight rotations at each of two target planes. [results.txt](results.txt) includes every standard summand. A minus sign is possible when evaluating a term outside its own tile.
- [certify.py](certify.py) proves the integer identities and modular rank bounds of Lemma 6.1 using [probes.txt](probes.txt). The 103 pairs of a cell and an exponent vector use 79 distinct cells. The first entry of a line indexes the ordered list of 176 cells starting at zero. The next eight entries are column exponents. Each membership is proved by a polynomial sign calculation with seven positive indeterminates. No finite cutoff on the external data is used.
- [matrix.txt](matrix.txt) has a header of 176 block patterns, 110 space-separated rows of the signed relation matrix R, and 103 binary strings giving the membership matrix A. The script recomputes and compares every entry.
- [check.py](check.py) tests the sixth power of the basis determinant in (4) on every degree-one cell. On each of the 28 six-label supports it also makes the supported external submatrix the identity. The second supported column of the normalized lift is then vertical. The test compares (4) in a basis with finite slopes against (5) in the normalized basis, up to the residue sign.
- The same script checks ranks directly over the rationals with SymPy and recomputes all 18,128 membership entries by a different formula at one integral specialization. The latter is a consistency check.
- [rank.py](rank.py) proves Corollary 6.2 using 103 independent rows of rational-form evaluations reduced modulo 1,000,000,007. It uses seed 811. A nonzero minor in the prime field lifts to a nonzero rational minor. This sharpness calculation is separate from Theorem 1.1.

The original paper's checks can be run separately from the parent directory with `python -B check.py | diff -u results.txt -`.
