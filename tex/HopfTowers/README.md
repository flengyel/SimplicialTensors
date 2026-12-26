# Hopf quotients and infinite towers

[Paper](HopfTowers.pdf) · [LaTeX](HopfTowers.tex) · [Checks](check.py) · [Recorded output](results.txt) · [Checksums](SHA256SUMS)

The Hopf image on algebraic mod-two $E_2$ has an infinite right tower exactly for even $N$. In stem $N-1$ that tower admits a section commuting with both actions except at $N=2^a$ for $a\ge 2$. Theorem 7 gives the sharp uniform stable range $f\ge s+1$. Theorem 8 computes the obstruction on the birth of the tower.

Sections 1 and 2.1 specify the observation datum and its two adjunctions. Sections 6.1–6.3 compare the right extension with the measurements that decide whether it splits. Proposition C restricts the comparison to classes realized in a fixed Hopf source. Sections 7.4–7.5 give examples on the three-, four- and eight-sphere. In the last example two submodules with the same kernel and image have different answers about right splitting. One top value decides which occurs.

## Replay

Run the following in a POSIX shell with GNU coreutils, starting at the repository root. The script requires Python 3.10 or later and only the standard library. It takes no arguments and uses no random choices, network access, chart data or installed copy of the package. The recorded run used Python 3.12.16.

```sh
set -eu
cd tex/HopfTowers
sha256sum -c SHA256SUMS
work=$(mktemp -d)
python3 -I check.py > "$work/replay.txt"
diff -u results.txt "$work/replay.txt"
```

The final line of the recorded output is `PASS`. A successful comparison prints no differences. The manifest covers the five other files in this directory.

## Build the PDF

Continue in the same shell. Use pdfLaTeX with Latin Modern, AMS, microtype, booktabs, geometry, xcolor, fancyhdr, tikz-cd and hyperref.

```sh
cp HopfTowers.tex "$work/"
(
  cd "$work"
  pdflatex -interaction=nonstopmode -halt-on-error -file-line-error HopfTowers.tex > pass1.log
  pdflatex -interaction=nonstopmode -halt-on-error -file-line-error HopfTowers.tex > pass2.log
)
cmp HopfTowers.pdf "$work/HopfTowers.pdf"
```

The final command compares bytes. The paper suppresses timestamps and trailer identifiers. Font, engine or package changes may still affect the bytes. The recorded build used pdfTeX 1.40.26, TeX Live 2025/dev/Debian.

## Reading the checks

- Sections 1–6. The first calculation runs over all 256 pairs of binary two-dimensional operators, including nonnilpotent ones. Columns are integers with row $i$ in bit $i$. Compositions act on the rightmost argument first. The middle space orders $K$ before $I$. In `mixed`, bits 0 through 3 name the target intervals in the order of §10. A free interval is specified by its initial lift and translation rule. In `flags`, length zero denotes an infinite target.
- Sections 6.1–6.3. The one-step example tests the decoder correspondence. In the mixed example 22 distinct nonzero scalar forms give 2,180 distinct intersections of kernels, of which 16 decide right splitting. The two minimum test counts are four for separate top and socle tests and three for arbitrary linear forms.
- Section 7. The script checks the chain identities on 1,205 source words and 1,355 target words. It compares the realization criterion with explicit lift searches in 2,112 abstract cases. The sphere checks use actual words, products and boundaries. For the eight-sphere they also verify both functionals, the four displayed primitives and the augmented ranks.
- Sections 8–10. The stable-range check covers 300 groups. For the 100 groups at $f=s+1$, the 90 additional incoming words at the next filtration all have zero differential. The last table treats every even $N$ from 2 through 32. Its third entry is one exactly when the birth obstruction is nonzero.

The proofs of the infinite assertions are in the paper. A finite root search alone cannot decide compatibility at all depths. No calculation addresses later differentials or convergence to homotopy groups.

## Source revisions

- [Batch 13 report](https://github.com/flengyel/SimplicialTensors/blob/3f17b6bd98d751ddb7b5b4d29bf35339d6d107f2/docs/development/Gemini4-Nano-Batch13-Report.md)
- [Sphere guide at the same revision](https://github.com/flengyel/SimplicialTensors/blob/3f17b6bd98d751ddb7b5b4d29bf35339d6d107f2/docs/experiments/sphere_adams_comparison.md)
- [Review, Section 2](https://github.com/flengyel/SimplicialTensors/blob/ad7bb32ae870fd2a28540cecb57b883d384bd4f9/docs/development/Gemini4-Nano-Batch13-Review.md)
- [Finite flag problem](https://github.com/flengyel/SimplicialTensors/blob/ad7bb32ae870fd2a28540cecb57b883d384bd4f9/docs/development/Gemini4-Nano-Batch14.md)
- [Crawley-Boevey, Theorem 1.1](https://arxiv.org/pdf/1210.0819)
