# Simplicial face observations of the amplituhedron

The [paper](Amplituhedra.pdf) uses the degree-zero kernel map of
[Corollary A.2](../generated_section.tex) of *Computations with diagonal
simplicial tensor modules*. It keeps the labels and the common ambient
space of all projected faces. Each report gives only a row space.

- [Observations](observations.tex) defines the projection and proves the sharp number of single deletions needed to recover a lift for fixed external data.
- [Reconstruction](reconstruction.tex) recovers the external lines from one strictly positive sample and its single and double deletions. Single deletions can leave boundary divisors undetermined.
- [Deletion images](deletions.tex) gives a point missed by every deletion image and proves the obstruction to a constant linear combination of deletion forms.
- [Triangulation](triangulation.tex) uses Galashin–Lam parity duality to locate the point in open tile 16. [Figure 2](fiber.tex) shows the two-dimensional fiber.
- [Forms](forms.tex) gives the selected terms and orientations in the Mohammadi–Monin–Parisi formula, the rank-one canonical form and a membership test for prescribed BCFW tiles.

The order on cyclic minors is extra input. The one-relation result
concerns the triangulation-independent amplituhedron form. The paper
does not establish the recursive positive-geometry axioms in general.

## Illustrated examples

[Three vector diagrams](figures/plates.pdf) accompany the [paper](Amplituhedra.pdf).
The figures below use the same TikZ sources as the manuscript.

### A triangular prism in the seven-label amplituhedron

[Proposition 4.3](prism-section.tex) cuts the eight-dimensional amplituhedron
by a projective three-space. The resulting prism has three tetrahedra, with
interiors in tiles 14, 16 and 36. All seven deletion images together meet
the prism precisely on the face $a=b$. The red diagonal shows that face
in the section $c=1/2$. The marked point has $(a,b,c)=(1/3,2/3,1/2)$.

![The prism and its triangular cross section. The point Y star is inside the green square of tile 16.](figures/prism.png)

### Reconstructing an external vertex

[Example 2.5](rhombi.tex) gives two rank-one amplituhedra with the
same projected point and all four single-deletion reports. The line
through the second single report and the double report for labels 1 and
2 meets the horizontal line at the first vertex of the corresponding
rhombus. The vertical scale is enlarged in the right panel.

![Two rhombi with shared single reports. The two constructions recover the distinct vertices (2,0) and (5,0).](figures/reports.png)

### The fiber over the marked point

[Example 4.2](triangulation.tex) fixes the point and varies its lift.
The seven red points are the unique candidates for making each column
zero. All are outside the nonnegative fiber. Minimizing the first two
cyclic minors in order selects the orange endpoint, where minors 1
and 6 vanish.

![Seven excluded column deletions beside an enlargement of the fiber, with the minimizing edge and vertex marked.](figures/lifts.png)

## Reproduce

Run these commands from this directory with Python 3.10 or later,
SymPy and a TeX installation with latexmk, pdfLaTeX, BibTeX and TikZ.

```sh
python check.py | diff -u results.txt -
latexmk -pdf -interaction=nonstopmode -halt-on-error Amplituhedra.tex
```

The [checks](check.py) use exact arithmetic. They recover the external
lines in six examples, construct perturbations preserving the single
reports, check the seven-label fiber and prism, and compare the forward and
reverse sums for ranks 1 to 4 with four extra target dimensions.
The inputs are explicit in the script. The [output](results.txt)
records the checks. These finite computations supplement the proofs.

The manuscript reads the TikZ drawings directly. To rebuild the separate
plates and PNGs, use the standalone class and Poppler in the same shell.

```sh
cd figures
latexmk -pdf -interaction=nonstopmode -halt-on-error plates.tex
pdftoppm -f 1 -l 1 -singlefile -scale-to 1800 -png plates.pdf prism
pdftoppm -f 2 -l 2 -singlefile -scale-to 1800 -png plates.pdf reports
pdftoppm -f 3 -l 3 -singlefile -scale-to 1800 -png plates.pdf lifts
```

The [driver](Amplituhedra.tex) inputs the [abstract](abstract.tex),
the sections above and the [bibliography](references.bib). The
[checksums](SHA256SUMS) identify the distributed files. A local PDF
rebuild may differ in metadata or fonts.
