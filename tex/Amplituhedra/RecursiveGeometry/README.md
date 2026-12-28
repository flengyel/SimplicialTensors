# The eight-label amplituhedron as a positive geometry

[RecursiveGeometry.pdf](RecursiveGeometry.pdf) and [RecursiveGeometry.tex](RecursiveGeometry.tex) give a computer-assisted proof of the recursive positive-geometry axioms for the eight-label amplituhedron with $k=2$ and $m=4$. The hypothesis is positivity of all ordered maximal minors of the real $8\times6$ external matrix. Theorem 1.1 identifies the canonical form of every degree-one triangulation and its twenty polar divisors.

The argument starts with the standard BCFW triangulation and uses [triangulation independence](../TwoRelations/TwoRelations.pdf). Sections 2–5 relate signed source facets both to residues and to the oriented real boundary. Section 6 checks the finite list of cases down to oriented points. Its table counts signed sums up to reversal and complex varieties separately. Different paths to the same variety need not give the same signed sum.

[Vertices.md](Vertices.md) proves a further consequence. Membership at the 28 planes spanned by pairs of external rows distinguishes all 2,852 proper real regions, up to orientation. It also gives two residue flags with different positive parts on one complex variety.

## Reproduction

Run from this directory with Python 3.10 or later, SymPy and assertions enabled. The recorded run used Python 3.12.16 and SymPy 1.14.0. The checks run offline without SageMath. The manifest includes the two imported files from [the preceding companion](https://github.com/flengyel/SimplicialTensors/tree/d2bce465d6a6c5860bea4682a25cf7769c6f2424/tex/Amplituhedra/TwoRelations).

```sh
set -eu
sha256sum -c SHA256SUMS
python -B descent.py > replay.txt
diff -u descent.txt replay.txt
python -B audit.py > signs.txt
diff -u audit.txt signs.txt
python -B vertices.py > regions.txt
diff -u vertices.txt regions.txt
```

- [descent.py](descent.py) implements the enumeration of Lemma 6.1. It adds facets with signs before grouping terms by projected variety. It checks the twenty divisors, the incidence descriptions, the simplex decompositions in each gap and their orientations. See [descent.txt](descent.txt).
- [audit.py](audit.py) computes the signs a second way by permuting the differentials. It checks all 20,384 incidences on 3,649 source cells and verifies that the second boundary vanishes on the source, before omitting facets whose images have smaller dimension. See [audit.txt](audit.txt).
- [vertices.py](vertices.py) compares vertex sets, verifies equality of the hulls for repeated sets and computes the transitive closure of the boundary relation. See [vertices.txt](vertices.txt).

To repeat the earlier triangulation-independence checks as well, run

```sh
(cd ../TwoRelations && sha256sum -c SHA256SUMS && python -B check.py > ../RecursiveGeometry/prior.txt)
diff -u ../TwoRelations/results.txt prior.txt
```

Build with `tectonic RecursiveGeometry.tex` after checking the manifest. The supplied PDF was compiled with Tectonic 0.17.0. The engine and build date may affect PDF metadata.
