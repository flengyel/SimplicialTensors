# Traces, slice rank and local prices

Chapters 11–13 of *Arithmetic Tensor Geometry Done Right* compare three ways to measure a tensor. The examples in [places.py](../../../experiments/arithmetic_tensor_geometry/places.py) compute a trace using all embeddings, separate two contributions to a slice rank bound, and compare the same matrix at different primes.

After the [setup in the main guide](run_atg.md), run the following from the checkout root.

~~~sh
python -m experiments.arithmetic_tensor_geometry.run_atg --chapter 11
~~~

Use 12 or 13 in place of 11 for the other chapters. The inputs are fixed. Fractions in the output are exact strings. Logarithms and the size of the quadratic approximation error are floating-point values. All logarithms below are to base two.

## Chapter 11. What the trace cancels

### Quadratic transfer

Theorem 11.2 and Problem 11.1, pp. 67–68, 71 and 117. The field trace sums the images of an element under all embeddings into the complex numbers. For a tensor, take the trace entry by entry.

In the example `quadratic_transfer`, write

$$
(1+\sqrt 2)^{10}=a+b\sqrt 2,\qquad (a,b)=(3363,2378).
$$

Multiplication by $3+2\sqrt 2$ sends $(a,b)$ to $(3a+4b,2a+3b)$. Starting at $(1,0)$ gives the displayed pair after five steps. Since $a^2-2b^2=1$, the smaller conjugate is $\delta=a-b\sqrt 2=1/(a+b\sqrt 2)$. Evaluating the reciprocal avoids subtracting two nearly equal numbers.

Fix a nonzero diagonal tensor $Y$ with ones on the diagonal. Take $T=(1+a-b\sqrt 2)Y$ and $V=(1+2a)Y$. The two real embeddings send $\sqrt 2$ to $\sqrt 2$ and $-\sqrt 2$, respectively. Their errors are

$$
Y-T^+=-\delta Y,\qquad V-T^-=\delta Y.
$$

Both error norms divided by $\lVert Y\rVert_F$ are about $0.000148677$, where the Frobenius norm is the square root of the sum of squared entry magnitudes. The errors cancel exactly. The unit has trace $6726$, while $T$ has trace $6728Y$. Subtracting $V=6727Y$ recovers $Y$. This is one finite instance of the decomposition in the theorem.

### Cubic trace

Problem 11.5, pp. 71 and 117. Put $u=\sqrt[3]{2}$. Multiplication by $A+Bu+Cu^2$ on the rational basis $1,u,u^2$ has matrix

$$
\begin{pmatrix}
 A & 2C & 2B\\
 B & A & 2C\\
 C & B & A
\end{pmatrix}.
$$

Its trace is $3A$. The same sum follows from the three images of $u$ since the cube roots of unity sum to zero. For integers $A,B,C$, divisibility of the trace by $2^q$ is equivalent to divisibility of $A$ by $2^q$. The two triples in `cubic_trace`, $(1,2,3)$ and $(4,-3,1)$, give residues $3$ and $0$ modulo $4$.

## Chapter 12. The cost of denominators

A slice of a three-index tensor is a product of a vector in one index and a matrix in the other two. Slice rank is the least number of slices whose sum is the tensor, allowing the singled-out index to vary.

### Evaluating the lower bound

Theorem 12.2 and Problem 12.1, pp. 73–74, 76 and 118. Let $Y$ have side length $d$ and entries $1$ for $i=j=k$ and $0$ otherwise. Suppose $Y=Z+G+L$, where the entries of $Z$ lie in $2^{-b}\mathbb Z$ and those of $G$ in $2^q\mathbb Z$, for integers $b\geq 0$ and $q\geq 1$. Put

$$
t=\log_2(1+3\lVert L\rVert_F/\sqrt d)+\frac{b}{b+q}.
$$

For $t<1$ the theorem gives $\operatorname{sr}(Z)\geq d^{(1-9t)/2}/27$. The example `slice_bounds` evaluates the right side for $d=2^{40}$ without allocating the array. At $t=1/18$ the exponent is $1/4$, forcing at least $\lceil 1024/27\rceil=38$ slices. At $t=1/8$ the exponent is $-1/16$ and the integer lower bound is only $1$.

### One simple tensor

Problem 12.4, pp. 76 and 118. The example `single_slice` takes $d=3$, $q=4$, $M=2^q$ and indices from $0$ to $d-1$. Define

$$
Z_{ijk}=M^i M^{dj} M^{-(d+1)k}.
$$

This is a product of three vectors. All three flattenings have rank one. Equality $i+dj=k+dk$ holds exactly on the diagonal by uniqueness of base-$d$ digits. At positive exponents put $G_{ijk}=-Z_{ijk}$. At negative exponents put $L_{ijk}=-Z_{ijk}$. Set every other correction entry to zero. This gives $Y=Z+G+L$ with $G$ divisible by $16$ and $\lVert L\rVert_F/\sqrt{3}\approx0.051131$.

The smallest exponent is $-8$, so the denominator needs $b=32$ bits. The fraction $b/(b+q)=8/9$ alone exceeds the threshold $1/9$ for a positive exponent in the lower bound. In this example the full $t$ even exceeds $1$, outside the theorem's hypothesis.

## Chapter 13. How places contribute to height

### Scalar and vector checks

Problems 13.1–2, pp. 77–78, 84 and 119. For a nonzero rational $x$, let $v_p(x)$ count the factors of the prime $p$ in its numerator minus those in its denominator. The corresponding absolute value is $|x|_p=p^{-v_p(x)}$. At infinity use the ordinary absolute value. These choices of absolute value are called places.

For $x=-45/28$, the example `product_formula` gives the factors at infinity, $2,3,5,7$ in that order. Every other factor is $1$.

$$
\frac{45}{28}\cdot4\cdot\frac19\cdot\frac15\cdot7=1.
$$

For a nonzero rational array $X$, use $F_\infty(X)=\lVert X\rVert_F$ and $F_p(X)=\max_i |X_i|_p$. Its height $h(X)=\sum_v\log_2 F_v(X)$ is invariant under nonzero rational scaling by the product formula. The example `rational_height` scales $(6,9,12)/7$ to $(2,3,4)$. No prime divides all three entries of the latter, so every finite place contributes zero to its height. For the original vector the three nonzero contributions give

$$
\log_2(3\sqrt{29}/7)+\log_2(1/3)+\log_2 7
=\tfrac12\log_2 29\approx2.4289905.
$$

### The same matrix at every place

Problem 13.3, pp. 79–81, 84 and 119. The example `diagonal_prices` places the two indices of $T=\operatorname{diag}(1,4)$ one unit apart over $\mathbb Q(i)$ and sets the scale parameter $\lambda=1$. The global price is $H=\log_2 2=1$. At a place $v$ the two diagonal entries give the local price

$$
P_v=a_v\log_2(1+|4|_v^{1/a_v}),\qquad
a_v=\begin{cases}3/2 & v\text{ above infinity},\\1 & v\text{ finite}.\end{cases}
$$

The entries are rational. All places above the same rational place give the same price, and their normalized local degree weights sum to one. The code therefore needs only the following three cases.

| Rational place | Local price in bits |
| --- | ---: |
| Infinity | $\tfrac32\log_2(1+2^{4/3})\approx2.723266$ |
| $2$ | $\log_2(5/4)\approx0.321928$ |
| Every odd prime | $1$ |

The gap at $v$ is $H+\log_2 F_v(T)-P_v$. Each odd prime contributes zero both to the gap and to $P_v-H$. The weighted differences $P_v-H$ sum to approximately $1.045194$ bits. The weighted gaps sum to approximately $0.998537$ bits. Together they give $h(T)=\tfrac12\log_2 17\approx2.043731$ bits.
