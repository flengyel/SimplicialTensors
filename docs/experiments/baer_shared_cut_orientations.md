# An integral boundary on 36 coordinates and its first residual

In the weight-256 example the last four cuts of the degree-44 shuffle lift $y$ each occur once. Fix all other cuts of the selected parent and permute cuts 41 through 44 among slots 64, 128, 192 and 256. This gives 24 ordered words. Merging adjacent singleton cuts gives 36 degree-43 words, each with two parents from this list. For any of the 36 words, an inverse face from pair count $70{,}186$ has to split its unique doubleton. Thus these are all parents that contribute to $z=\partial y/2$ or to the comparison boundary below. [Shuffle coefficients](baer_species_higher_targets.md)

For a parent word $v=(x_1,\ldots,x_{256})$ let $R_v=[x_1,[x_2,\ldots,[x_{255},x_{256}]\ldots]]$. On the 24 parent coordinates the integer coefficient matrix of these 24 brackets is the identity. The program checks all 576 entries recursively: the outer commutator contributes the coefficient after removal of a matching first letter minus the coefficient after removal of a matching last letter.

Write $y_v$ for the signed shuffle coefficient and $\epsilon_v$ for the sign of the permutation obtained by reading the four cut indices in order of tensor slot. Swapping the two cuts of a doubleton reverses $\epsilon_v$, so their sum under that face is zero. Since each $y_v$ and $\epsilon_v$ is $+1$ or $-1$, the chain

$$
b=\sum_v \frac{y_v-\epsilon_v}{2}\,R_v
$$

is integral. It has six coefficients $+1$, six $-1$, and twelve zero. Permuting letters preserves their pair count. Consequently the identity matrix on the parents gives $\partial b=z$ on all 36 coordinates, eight of which have odd coefficient in $z$.

The 36 rows are the edges of the graph on the 24 permutations obtained by adjacent transpositions of cut indices. The mod-two boundary matrix on these rows and the 24 brackets is the transpose of its incidence matrix. This graph is connected, so the matrix has rank 23. Adjoining the column of $z$ leaves the rank at 23.

There is a specific coordinate where equality fails. In the selected degree-43 target, move the first two tensor factors, in order, to the end. Direct evaluation gives $(z-\partial b)(W)=+1$ there. Thus $b$ fills the projection and leaves an odd residual in the full chain. The [integral Bockstein calculation](baer_full_bockstein.md) rules out any integral Lie filling of the full cycle. [Necessary lower pair counts for detection](baer_shared_cut_boundary.md)

Run the [calculation](../../experiments/baer_shared_cut_orientations.py) from the repository root with

~~~sh
PYTHONPATH=src python3 experiments/baer_shared_cut_orientations.py
~~~
