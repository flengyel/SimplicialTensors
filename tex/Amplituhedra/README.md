# Simplicial face observations of the amplituhedron

The [paper](Amplituhedra.pdf) uses the degree-zero kernel map of
[Corollary A.2](../generated_section.tex) of *Computations with diagonal
simplicial tensor modules*. It keeps the labels and the common ambient
space of all projected faces. Each report gives only a row space.

- [Observations](observations.tex) defines the projection and proves the sharp number of single deletions needed to recover a lift for fixed external data.
- [Reconstruction](reconstruction.tex) recovers the external lines from one strictly positive sample and its single and double deletions. Single deletions can leave boundary divisors undetermined.
- [Deletion images](deletions.tex) gives a point missed by every deletion image and proves the obstruction to a constant linear combination of deletion forms.
- [Triangulation](triangulation.tex) uses Galashin–Lam parity duality to locate the point in open tile 16. [Figure 1](fiber.tex) shows the two-dimensional fiber.
- [Forms](forms.tex) gives the selected terms and orientations in the Mohammadi–Monin–Parisi formula, the rank-one canonical form and a membership test for prescribed BCFW tiles.

The order on cyclic minors is extra input. The one-relation result
concerns the triangulation-independent amplituhedron form. The paper
does not establish the recursive positive-geometry axioms in general.

## Reproduce

Run these commands from this directory with Python 3.10 or later,
SymPy and a TeX installation with latexmk, pdfLaTeX, BibTeX and TikZ.

```sh
python check.py | diff -u results.txt -
latexmk -pdf -interaction=nonstopmode -halt-on-error Amplituhedra.tex
```

The [checks](check.py) use exact arithmetic. They recover the external
lines in six examples, construct perturbations preserving the single
reports, check the seven-label fiber, and compare the forward and
reverse sums for ranks 1 to 4 with four extra target dimensions.
The inputs are explicit in the script. The [output](results.txt)
records the checks. These finite computations supplement the proofs.

The [driver](Amplituhedra.tex) inputs the [abstract](abstract.tex),
the sections above and the [bibliography](references.bib). The
[checksums](SHA256SUMS) identify the distributed files. A local PDF
rebuild may differ in metadata or fonts.
