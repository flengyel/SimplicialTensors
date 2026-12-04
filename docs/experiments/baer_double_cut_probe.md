# A weight-16 Bockstein coefficient at the first possible cutoff

In the cut filtration of the 2-primary group $\pi_{43}(S^{10})$, the unique nonzero double vanishes through $Q_{195}$. Of the 51 Bocksteins used to represent its possible leading Lie class, only the one indexed by $(18,5,2)$ can have a term in $Q_{196}$. There is a coefficient of $-1$ at count 195. [Admissible triples and the bound for the double](two_primary_cut_bounds.md#the-order-four-summand-in-baers-33-stem-example)

To specify the coefficient, orient each lifted complementary bracket with the least cut in its left half and use its shuffle sign. Take the outer pair after merging cut positions 40 and 41, with local cut sets $(1,2)$ and $(1,3)$. For each of the two corresponding sets $\{32,\ldots,39,40,41\}$ and $\{32,\ldots,39,40,42\}$, split its ten entries into consecutive halves. Prepend $1,\ldots,31$ to each half, split each resulting set of 36 in half, and split each half again. This gives an ordered word of sixteen letters of nine cuts each.

The program enumerates all inverse faces of this word in degree 43 with the tensor library. For each preimage it reconstructs the shuffle tree from successive pairs of letters and multiplies the bracket signs. Only two preimages contribute, both under $d_{40}$, each with coefficient $-1$. Dividing their signed sum by two gives the integral Bockstein coefficient.

For comparison, form a Lie bracket from the letters of the first contributing preimage by bracketing consecutive pairs repeatedly. The boundary of this bracket has coefficient $+1$ at the same word. Evaluation at the single word therefore fails to annihilate boundaries, even modulo two. Determining survival requires a test on more than this coefficient.

Run from the repository root with Python.

~~~sh
PYTHONPATH=src python3 experiments/baer_double_cut_probe.py
~~~
