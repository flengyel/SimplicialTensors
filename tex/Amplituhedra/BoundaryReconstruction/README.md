# Boundary reconstruction for the amplituhedron in rank two

[BoundaryReconstruction.pdf](BoundaryReconstruction.pdf) and [BoundaryReconstruction.tex](BoundaryReconstruction.tex) treat the closed, unoriented real parts obtained by successive boundary operations on $\mathcal A_{n,2,4}(Z)$. All ordered maximal minors of the real external matrix are assumed positive.

The [eight-label vertex theorem](../RecursiveGeometry/Vertices.md) holds through eight labels. From nine labels on, the two flags in equation (1) give distinct real parts on one complex variety with the same vertices. Recording the vertices of each connected component closure of the smooth interior recovers the pair for every $n$. Theorem 1.1 counts all ambiguities in the ordinary vertex set. Proposition 4.1 shows that the vertices and one-dimensional descendants together suffice, and gives supplementary membership tests. The theorem concerns the recursive real boundary operation. Existence of canonical forms for arbitrary $n$ is a separate question.

## Reproduction

Run here in the repository with Python 3.10 or later and assertions enabled. The enumeration and edge checks use only the standard library. The eight-label comparison uses SymPy and the preceding companions. Recorded versions were Python 3.12.16, SymPy 1.14.0 and Tectonic 0.17.0.

```sh
set -eu
sha256sum -c SHA256SUMS
python -B boundaries.py > replay.txt
diff -u boundaries.txt replay.txt
python -B edges.py > edge-replay.txt
diff -u edges.txt edge-replay.txt
python -B compare_eight.py > comparison.txt
diff -u compare_eight.txt comparison.txt
```

- [boundaries.py](boundaries.py) implements the wall and fiber operations of Section 3 for six through ten labels. It checks reconstruction of every component pattern, agreement on immediate children, all multiplicities in Theorem 1.1 and the two flags. The graph of membership in the complex variety can differ from the graph of the real part, even for a cell on six supported labels. See [boundaries.txt](boundaries.txt).
- [edges.py](edges.py) compares the edges reached by boundary descent with the adjacency used in Proposition 4.1. It checks both possible choices of the center label for adjacent pairs. See [edges.txt](edges.txt).
- [compare_eight.py](compare_eight.py) compares the geometric recursion with [the signed descent](../RecursiveGeometry/descent.py) at eight labels. It checks the entire immediate boundary relation, including the initial pair. See [compare_eight.txt](compare_eight.txt).
- [The eight-label companion](../RecursiveGeometry/README.md) gives commands for replaying the original checks. The comparison imports the sibling modules pinned in this manifest at [ce4711e](https://github.com/flengyel/SimplicialTensors/tree/ce4711e915c3b753ee6f9f924af9786803bcc569/tex/Amplituhedra).

To rebuild after verifying the supplied files, run `tectonic BoundaryReconstruction.tex`. PDF metadata can vary with the engine and build date.
