"""Independent exact checks for HopfTowers. Python >= 3.10, standard library."""
from functools import lru_cache
from itertools import product
from math import comb


def check(condition, *data):
    if not condition:
        raise AssertionError(data)


def xor(xs):
    t = 0
    for x in xs:
        t ^= x
    return t


def act(matrix, x):
    return xor(a for j, a in enumerate(matrix) if x >> j & 1)


def compose(a, b):
    return tuple(act(a, x) for x in b)


def add(a, b):
    return tuple(i ^ j for i, j in zip(a, b, strict=True))


def span(a):
    return {act(a, x) for x in range(1 << len(a))}


def exhaustive():
    # Matrices on two-dimensional ungraded spaces. No nilpotence filter.
    ms = list(product(range(4), repeat=2))
    z = (0, 0)
    pairs = classes = left = right = common = functor = sums = 0
    for d, r in product(ms, repeat=2):
        soc = [i for i in range(4) if act(d, i) == 0]
        image = span(r)

        def invariant(b, c):
            return (tuple(min(v ^ k for k in image) for v in b),
                    tuple(act(c, x) for x in soc))

        # Return equality with the two induced maps on all input vectors.
        def equal_maps(b, c, u, v):
            return (all(x in image for x in add(b, u)) and
                    all(act(c, i) == act(v, i) for i in soc))

        fibers = {}
        for b, c in product(ms, repeat=2):
            a = add(b, c)
            ell = r + b
            rv = r + tuple(x | (y << 2) for x, y in zip(a, d))
            # Check defining relations directly on 4 x 4 matrices.
            if not (compose(ell, ell) == compose(ell, rv) == compose(rv, ell)):
                continue
            pairs += 1
            key = invariant(b, c)
            fibers.setdefault(key, set()).add((b, c))
        n_sections = (4 // len(image)) ** (len(soc).bit_length() - 1)
        check(len(fibers) == n_sections**2)
        linear = [g for g in ms if compose(g, d) == compose(r, g)]
        reps = [min(f) for f in fibers.values()]
        # Forget ell. An S-extension is an arbitrary off-diagonal a for r.
        # Compute pushout by r_K and both sides of the exact sequence.
        coboundaries = {add(compose(r, h), compose(h, d)) for h in ms}

        def right_class(a):
            return min(add(a, h) for h in coboundaries)

        killed = {right_class(a) for a in ms if compose(r, a) in coboundaries}
        underlying = {right_class(add(b, c)) for b, c in reps}
        check(underlying == killed)
        diagonal = {invariant(g, g) for g in linear}
        check(diagonal == {invariant(b, c) for b, c in reps
                           if right_class(add(b, c)) == z})
        multiples = {compose(r, h) for h in linear}
        check(multiples == {g for g in linear if invariant(g, g) == invariant(z, z)})
        check(len(diagonal) * len(killed) == len(fibers))
        for b, c in reps:
            classes += 1
            orbit = {(add(b, compose(r, h)), add(c, compose(h, d))) for h in ms}
            check(orbit == fibers[invariant(b, c)])
            a = add(b, c)
            ell = r + b
            rv = r + tuple(x | (y << 2) for x, y in zip(a, d))
            ls = rs = both = 0
            for h in ms:
                sec = (h[0] | 4, h[1] | 8)
                l = compose(ell, sec) == z
                t = compose(rv, sec) == compose(sec, d)
                ls += l
                rs += t
                both += l and t
            check(bool(ls) == equal_maps(b, z, z, z))
            check(bool(rs) == any(equal_maps(b, c, g, g) for g in linear))
            check(both == (n_sections if equal_maps(b, c, z, z) else 0))
            left += bool(ls)
            right += bool(rs)
            common += bool(both)
            for u, v in reps:
                # Reduce the Baer sum to its orbit representative.
                p, q = min(fibers[invariant(add(b, u), add(c, v))])
                b1, c1 = invariant(b, c)
                b2, c2 = invariant(u, v)
                check(invariant(p, q) == (add(b1, b2), add(c1, c2)))
                sums += 1
            # All pullbacks and pushouts separately, allowing the new
            # operator to change. Check independence across the entire orbit.
            for m, g in product(ms, repeat=2):
                if compose(d, g) == compose(g, m):
                    for u, v in orbit:
                        bg, cg = compose(u, g), compose(v, g)
                        check(compose(r, cg) == compose(bg, m))
                        for x in range(4):
                            gx = act(g, x)
                            check((act(bg, x) ^ act(b, gx)) in image)
                            if not act(m, x):
                                check(not act(d, gx) and act(cg, x) == act(c, gx))
                    functor += 1
                if compose(m, g) == compose(g, r):
                    im = span(m)
                    for u, v in orbit:
                        gb, gc = compose(g, u), compose(g, v)
                        check(compose(m, gc) == compose(gb, d))
                        for x in range(4):
                            check((act(gb, x) ^ act(g, act(b, x))) in im)
                        check(all(act(gc, i) == act(g, act(c, i)) for i in soc))
                    functor += 1
    print("2x2 ungraded: operator pairs, extensions, orbits, left, right, common, "
          "base changes, sums")
    print(len(ms)**2, pairs, classes, left, right, common, functor, sums)
    print("forgetting the left action: exactness checked on all operator pairs")


def mixed():
    # I = free + length 2 born at 0. K has one free birth at 0, and
    # births at 1 of lengths 2, 3, infinity. Coordinates keep their bits.
    # Thus K_1=K_2=F^4, r:K_2->K_3 deletes bit 1, r:K_0->K_1 includes bit 0.
    fibers = {}
    for u, b, a in product(range(16), repeat=3):
        if (a ^ b) & 13:  # r a != r^2 b
            continue
        key = (u >> 1, b >> 1, a ^ b)
        fibers.setdefault(key, set()).add((u, b, a))
    check(len(fibers) == 128)
    left = right = both = 0
    split = set()
    for key, fiber in fibers.items():
        u, b, a = min(fiber)
        check(fiber == {(u ^ h, b ^ k, a ^ k) for h, k in product(range(2), repeat=2)})
        # Independent corrections h,k in K0, t in K1 at the second finite vector.
        # For a left-only section free translates can be corrected separately:
        # u must lie in rK0, then the translates of the corrected lift work.
        L, R = set(), set()
        for h, k, t in product(range(2), range(2), range(16)):
            if u == h and b == k and b == t:
                L.add((h, k, t))
            if k == t and a == t:
                R.add((h, k, t))
        x, y, g = key
        check(bool(L) == (x == y == 0))
        check(bool(R) == (y == (g >> 1)))
        check(bool(L & R) == (x == y == g == 0))
        if R:
            # Two top columns use bits 0..2 and 3..5. The only possible
            # endpoint coefficient is bit 1 of g, shifted into position 6.
            split.add(x | (y << 3) | ((g >> 1) << 6))
        left += bool(L)
        right += bool(R)
        both += bool(L & R)
    print("mixed: presentations, orbits, left, right, common")
    print(sum(map(len, fibers.values())), len(fibers), left, right, both)
    return split


def decoder_checks():
    # I=[0,1), K=[1,2). Retain the two nonconstant tests. Include
    # nonsurjective reports and all choices on unused report values.
    comparisons = 0
    for j in product(range(2), repeat=4):
        for mask in range(4):
            probe = [t for t in range(2) if mask >> t & 1]
            rows = [w & mask for w in range(4)]
            values = sorted(set(rows))
            decoders = {d for d in product(values, repeat=2)
                        if all(d[q] == row for q, row in zip(j, rows, strict=True))}
            columns = {t: [h for h in product(range(2), repeat=2)
                           if all(h[q] == (w >> t & 1) for w, q in enumerate(j))]
                       for t in range(2)}
            lifts = {tuple(sum(h[q] << t for t, h in zip(probe, choice, strict=True))
                           for q in range(2))
                     for choice in product(*(columns[t] for t in probe))}
            check(decoders == lifts)
            if len(set(j)) == 2:
                check(len(decoders) == int(all(columns[t] for t in probe)))
                check(all(set(d) == set(rows) for d in decoders))
            if j == (0, 1, 1, 0):  # beta + gamma
                check(not any(columns.values()) and bool(decoders) == (mask == 0))
            comparisons += 1
    print("one-step example: report/probe pairs, nonconstant tests from beta+gamma")
    print(comparisons, 0)


def observation_checks(split):
    # A form on seven bits has a zero set encoded as a 128-bit bitmap.
    worlds = range(128)
    full = (1 << 128) - 1

    def zero_set(form):
        return sum(1 << w for w in worlds if (w & form).bit_count() % 2 == 0)

    def meet(forms):
        result = full
        for form in forms:
            result &= zero_set(form)
        return result

    # Use the same functional on both top columns if their sum is selected.
    # The socle contributes one nonzero test.
    pure = {64}
    for h in range(1, 8):
        pure.update((h, h << 3, h | (h << 3)))
    costs = {full: 0}
    for form in sorted(pure):
        kernel = zero_set(form)
        for old, cost in list(costs.items()):
            new = old & kernel
            costs[new] = min(costs.get(new, 128), cost + 1)

    r = sum(1 << w for w in split)
    check(len(split) == 16 and r == meet([16, 32, 8 ^ 64]))
    # Test invariance of the direct section calculation under translation.
    translations = sum(1 << x for x in worlds if {w ^ x for w in split} == split)
    sufficient = {k for k in costs if k & ~translations == 0}
    strict = meet([8, 16, 32, 64])
    check(strict in sufficient and all(k & ~strict == 0 for k in sufficient))
    check(min(costs[k] for k in sufficient) == costs[strict] == 4)
    descending = {a for a in pure if r & ~zero_set(a) == 0}
    weak = meet(descending)
    check(descending == {16, 32, 48} and weak.bit_count() == 32)
    check(all(weak & ~k == 0 for k in costs if r & ~k == 0))
    check(r not in costs)
    check(len(worlds) == 8 * len(split))  # Three arbitrary linear tests.
    print("mixed: pure forms, kernels, sufficient kernels, |U|, |R|, |V|, "
          "minimum pure and linear tests")
    print(len(pure), len(costs), len(sufficient), strict.bit_count(),
          len(split), weak.bit_count(), costs[strict], 3)



def realizations():
    # Abstract graded extensions. I has a single generator of length 1
    # in degree 0. The ambient kernel has r : F^2 -> F^3 including the
    # two low bits. Enumerate all graded submodules A -> B of this kernel.
    def subspaces(n):
        return {frozenset(span(cols)) for cols in product(range(1 << n), repeat=n)}

    low, high = subspaces(2), subspaces(3)
    ambient_r = frozenset(range(4))
    totals = [0, 0, 0, 0]  # empty family, then costs 0, 1, 2
    for a, b in product(low, high):
        if not a <= b:
            continue

        def residue(x):
            return min(x ^ y for y in a)

        directions = {residue(x) for x in b & ambient_r}
        tests = [t for t in range(1, 8) if all((t & x).bit_count() % 2 == 0 for x in a)]
        for left, twist in product(range(8), repeat=2):
            # Direct construction: try every lift of the generator.
            actual = {}
            for h in range(4):
                ell = left ^ h
                r = ell ^ twist
                if ell in b and r in b:
                    actual[residue(ell), twist] = any((r ^ v) == 0 for v in a)
            # Independent comparison on tops and socles.
            predicted = {(residue(x), y) for x, y in product(b, repeat=2)
                         if x ^ left in ambient_r and y == twist}
            check(set(actual) == predicted)
            if not actual:
                totals[0] += 1
                continue
            origin, gamma = min(actual)
            check(predicted == {(origin ^ t, gamma) for t in directions})
            # Gamma is fixed. Enumerate all subsets of ambient linear
            # functionals killing A, restricted to B/A.
            cost = len(tests)+1
            for mask in range(1 << len(tests)):
                if mask.bit_count() >= cost:
                    continue
                readings = {}
                for (x, _), status in actual.items():
                    row = tuple((t & x).bit_count() % 2
                                for j, t in enumerate(tests) if mask >> j & 1)
                    readings.setdefault(row, set()).add(status)
                if all(len(statuses) == 1 for statuses in readings.values()):
                    cost = mask.bit_count()
            expected = len(directions).bit_length()-1 if any(actual.values()) else 0
            check(cost == expected and cost <= 2)
            totals[cost+1] += 1
    check(sum(totals) == 2112)
    print("fixed ambient kernel: cases, empty families, costs 0, 1, 2")
    print(sum(totals), *totals)


def flags():
    # Source length d starts at degree 0. Allow one kernel interval of
    # length e (0 means free) born at p. All computations use homogeneous
    # components. a and b are the coefficients in (4). Compute r powers
    # by testing membership of the target degree in the interval.
    total = right = 0
    for d, e, p in product(range(1, 9), range(10), range(-9, 11)):
        def live(j):
            return p <= j and (not e or j < p+e)

        for a, b in product(range(2), repeat=2):
            if (a and not live(d)) or (b and not live(1)):
                continue
            if a*live(d+1) != b*live(d+1):
                continue
            total += 1
            beta = b * (p == 1)
            gamma = a ^ (b * live(d))
            check(not gamma or (e and p+e-1 == d))
            # Right linearity recursively forces every correction after h.
            possible = False
            for h in range(1 + int(live(0))):
                correction = h
                for j in range(1, d+1):
                    correction *= live(j)
                possible |= correction == a
            top_ok = not beta or (0 < e <= d)
            soc_ok = not gamma or e >= d
            agree = e != d or beta == gamma
            check(possible == (top_ok and soc_ok and agree), d, e, p, a, b)
            right += possible
    print("graded cyclic flag tests: compatible presentations, right split")
    print(total, right)


def branches():
    # In degree -j, basis at depth j+1 indexed by branch length >= j+1.
    # A preimage of y at depth 1 has odd support. Depth 2 and higher
    # map injectively. Count extendible first roots by direct enumeration.
    for n in range(1, 13):
        roots = {x for x in range(1 << n) if x.bit_count() % 2}
        for depth in range(1, n + 2):
            candidates = {x << (depth - 1) for x in range(1 << (n + 1 - depth))}
            check(len(roots & candidates) == (2**(n-depth) if depth <= n else 0))
    print("branch cutoffs 1..12: every root count passed")


@lru_cache(None)
def words(n, s, f):
    if f < 0 or s < 0:
        return ()
    if not f:
        return ((),) if not s else ()
    return tuple((i,) + w for i in range(min(s+1, n))
                 for w in words(2*i+1, s-i, f-1))


@lru_cache(None)
def reduce_word(w):
    for i, (a, b) in enumerate(zip(w, w[1:])):
        e = b - 2*a - 1
        if e >= 0:
            out = set()
            for k in range((e+1)//2):
                if comb(e-k-1, k) % 2:
                    out ^= reduce_word(w[:i] + (a+e-k, 2*a+1+k) + w[i+2:])
            return frozenset(out)
    return frozenset([w])


@lru_cache(None)
def diff(w):
    out = set()
    for i, a in enumerate(w):
        for j in range(1, a//2+1):
            if comb(a-j, j) % 2:
                out ^= reduce_word(w[:i] + (a-j, j-1) + w[i+1:])
    return frozenset(out)


def pivots(columns):
    p = {}
    for x in columns:
        while x:
            i = x.bit_length() - 1
            if i not in p:
                p[i] = x
                break
            x ^= p[i]
    return len(p)


@lru_cache(None)
def differential(n, s, f):
    idx = {w: i for i, w in enumerate(words(n, s-1, f+1))}
    return tuple(xor(1 << idx[y] for y in diff(w)) for w in words(n, s, f))


def linear_map(fn, chain):
    result = set()
    for w in chain:
        result.symmetric_difference_update(fn(w))
    return result


def raise_index(word):
    return linear_map(reduce_word, (word[:i]+(a+1,)+word[i+1:]
                                    for i, a in enumerate(word)))


def hopf(n, chain):
    return {w[1:] for w in chain if w and w[0] == n-1}


def three_sphere():
    # The first two nonzero filtrations in stem 3. Check complete word
    # lists and boundary subspaces, not just the two selected cycles.
    check(all(not words(3, 3, f) for f in (0, 1)))
    check(not words(3, 4, 1) and words(3, 4, 2) == ((2, 2),))
    v, k = (2, 1), (1, 1, 1)
    check(words(3, 3, 2) == ((1, 2), v))
    check(words(3, 3, 3) == (k, (1, 2, 0), v+(0,)))
    check(diff((1, 2)) == {(1, 1, 0)} and not diff(v))
    check(not diff(k) and not diff(v+(0,)) and diff((1, 2, 0)) == {(1, 1, 0, 0)})
    check(hopf(3, [v]) == {(1,)} and not diff((1,)) and not words(5, 2, 0))
    check(not hopf(3, [k]))
    left, right = set(reduce_word((0,)+v)), {v+(0,)}
    check(left == {k} and diff((2, 2)) == left ^ right)
    boundaries = [set(), set(diff((2, 2)))]
    beta = int(left not in boundaries)
    gamma = int((left ^ right) not in boundaries)
    check((beta, gamma) == (1, 0))
    print("S^3 stem 3: birth, kernel degree, beta, gamma")
    print(len(v), len(k), beta, gamma)


def four_sphere():
    # k = (1,1,1) and (2,1,0) represent the same nonzero class.
    c, k, w = (2, 1), (1, 1, 1), (3, 0)
    check(not diff((3,)) and reduce_word((0, 3)) == {c})
    check(words(4, 4, 2) == ((2, 2), (3, 1)))
    check(not diff((3, 1)) and diff((2, 2)) == {k, c+(0,)})
    check(diff((1, 1, 2)) == {k+(0,)})
    check(not reduce_word((0,)+k))
    beta = []
    boundaries = [set(), set(diff((2, 2)))]
    for lift in [{w}, {w, c}]:
        check(not linear_map(diff, lift))
        check(hopf(4, lift) == {(0,)})
        left = linear_map(lambda x: reduce_word((0,)+x), lift)
        check(left in boundaries or left ^ {k} in boundaries)
        beta.append(int(left not in boundaries))
    check(beta == [1, 0])
    check((reduce_word((0,)+w) ^ {c+(0,)}) in boundaries)
    print("S^4 stem 3: beta for the two lifts with reduced kernel")
    print(*beta)


def eight_sphere():
    # A pair of realized classes in one fixed source. Verify explicit
    # primitives, the two separating functionals and augmented ranks.
    a, c = (7, 1, 1, 1), (2, 2, 3, 3)
    v, z = (1, 1, 1), c+(0,)
    check({a, c} <= set(words(8, 10, 4)))
    check(hopf(8, [a]) == {v} and not hopf(8, [c]))
    check(not any(diff(w) for w in (a, c, v, z)))
    left_a, left_c = (reduce_word((0,)+x) for x in (a, c))
    check(left_a == {(6, 1, 1, 1, 1), (4, 3, 1, 1, 1)})
    for primitive, boundary in [
        ([(7, 1, 1, 2)], {a+(0,)}),
        ([(4, 3, 2, 2), (4, 4, 3, 0), (6, 1, 2, 2), (6, 2, 3, 0)], left_a ^ {z}),
        ([(2, 2, 3, 4), (2, 2, 4, 3)], left_c ^ {z}),
        ([(1, 1, 2, 3, 4), (1, 1, 2, 4, 3), (2, 2, 3, 4, 0), (2, 2, 4, 3, 0)],
         {z+(0,)})
    ]:
        check(set(primitive) <= set(words(8, 11, len(primitive[0]))))
        check(linear_map(diff, primitive) == boundary)
    supports = [
        {(1, 1, 1), (2, 1, 0), (3, 0, 0)},
        {(1, 1, 2, 2, 4), (1, 1, 2, 3, 3), (1, 2, 3, 3, 1), (2, 2, 2, 3, 1),
         (2, 2, 3, 2, 1), (2, 2, 3, 3, 0), (2, 3, 3, 1, 1), (2, 3, 4, 1, 0),
         (4, 3, 1, 1, 1), (4, 3, 2, 1, 0), (4, 3, 3, 0, 0)}
    ]
    for n, w, support in [(15, v, supports[0]), (8, z, supports[1])]:
        check(w in support and support <= set(words(n, sum(w), len(w))))
        for x in words(n, sum(w)+1, len(w)-1):
            check(len(diff(x) & support) % 2 == 0)
    print("S^8 stem 10: N, stem, filtration, incoming rank, augmented rank")
    for n, s, f, column, before, after in [
        (15, 3, 3, {v}, 2, 3), (8, 10, 5, {z}, 45, 46),
        (8, 10, 5, left_a ^ {z}, 45, 45), (8, 10, 6, {z+(0,)}, 81, 81)
    ]:
        idx = {x: j for j, x in enumerate(words(n, s, f))}
        augmented = sum(1 << idx[x] for x in column)
        incoming = differential(n, s+1, f-1)
        pair = pivots(incoming), pivots(incoming+(augmented,))
        check(pair == (before, after))
        print(n, s, f, *pair)
    print("S^8 stem 10: beta, gamma, right split for the two lifts")
    for lift, expected in [({a}, (1, 1, 1)), ({a, c}, (0, 1, 0))]:
        check(hopf(8, lift) == {v})
        left = linear_map(lambda x: reduce_word((0,)+x), lift)
        right = {x+(0,) for x in lift}
        beta = len(left & supports[1]) % 2
        gamma = len((left ^ right) & supports[1]) % 2
        split = 1 - len(right & supports[1]) % 2
        check((beta, gamma, split) == expected)
        print(beta, gamma, split)



def chain_checks():
    source = target = 0
    for n, s, f in product(range(2, 16), range(9), range(4)):
        for w in words(n, s, f):
            left = reduce_word((0,)+w)
            right = {w+(0,)}
            raised = raise_index(w)
            check(left <= set(words(n-1, s, f+1)))
            check(raised <= set(words(n+1, s+1, f)))
            hw = hopf(n, [w])
            check(hopf(n, diff(w)) == linear_map(diff, hw))
            check(hopf(n, right) == {u+(0,) for u in hw})
            check(hopf(n+1, raised) == hw)
            check(linear_map(diff, raised) ^ linear_map(raise_index, diff(w))
                  == left ^ right)
            source += 1
        # Compute the connecting operator on arbitrary words. For a
        # noncycle the prefix times d(w) cancels in the commutator.
        for w in words(2*n-1, s, f):
            theta = diff((n,)+w) ^ {(n,)+u for u in diff(w)}
            check(theta == linear_map(lambda pair: reduce_word(pair+w), diff((n,))))
            check(all(t[0] < n for t in theta))
            check(hopf(n, theta) == (reduce_word((0,)+w) if n % 2 == 0 else set()))
            target += 1
    print("chain identities: source words, target words")
    print(source, target)


def sharper_bound():
    groups = cols = special = 0
    for n, s in product(range(1, 11), range(10)):
        f = s + 1
        lower = words(n, s+1, f-1)
        upper = words(n, s+1, f)
        appended = {w+(0,) for w in lower}
        missing = set(upper) - appended
        check(appended <= set(upper))
        check(missing == ({(1,)*(s+1)} if n >= 2 else set()))
        inc = differential(n, s+1, f-1)
        higher = dict(zip(upper, differential(n, s+1, f), strict=True))
        check(all(higher[w+(0,)] == x for w, x in zip(lower, inc, strict=True)))
        check(all(higher[w] == 0 for w in missing))
        for a, b in [(s, f), (s-1, f+1)]:
            check(tuple(w+(0,) for w in words(n, a, b)) == words(n, a, b+1))
        out = differential(n, s, f)
        check(out == differential(n, s, f+1))
        check(all(act(out, x) == 0 for x in inc))
        check(len(out)-pivots(inc)-pivots(out) == int(s == 0 or (n % 2 == 0 and s == n-1)))
        groups += 1
        cols += len(inc)
        special += len(missing)
    check(not diff((1,)) and words(3, 1, 1) == ((1,),) and not words(3, 2, 0))
    check(diff((2,)) == {(1, 0)} and (2,) in words(3, 2, 1))
    print("f = s+1: groups, incoming columns, omitted zero columns at next filtration")
    print(groups, cols, special)


def lambda_tests():
    groups = cols = 0
    for n in range(1, 11):
        for s in range(10):
            for f in (s+2, s+3):
                inc = differential(n, s+1, f-1)
                out = differential(n, s, f)
                check(all(act(out, x) == 0 for x in inc), n, s, f)
                dim = len(out) - pivots(inc) - pivots(out)
                check(dim == int(s == 0 or (n % 2 == 0 and s == n-1)), n, s, f, dim)
                # The ambient quotient complexes have fixed bases under R here.
                for a, b in [(s+1, f-1), (s, f), (s-1, f+1)]:
                    check(tuple(w+(0,) for w in words(n, a, b)) == words(n, a, b+1))
                    check(differential(n, a, b) == differential(n, a, b+1))
                groups += 1
                cols += len(inc)
    print("lambda stable range: groups, incoming columns with d^2 checked")
    print(groups, cols)
    print("even N, first source filtration, beta, number of terms in lift and L(lift)")
    for n in range(2, 33, 2):
        m = n-1
        power = n & (n-1) == 0
        check((not diff((m,))) == power)
        w = {(m,)} if power else diff((n,))
        f = 1 if power else 2
        check(w <= set(words(n, m, f)))
        check({x[1:] for x in w if x[0] == m} == {(0,)*(f-1)})
        dw, lw = set(), set()
        for x in w:
            dw ^= diff(x)
            lw ^= reduce_word((0,) + x)
        check(not dw and lw <= set(words(n-1, m, f+1)))
        if power:
            check(not words(n, n, 1) and not words(n-1, m, 1))
            check(bool(lw) == (n > 2))
        else:
            primitive = reduce_word((0, n))
            check(primitive <= set(words(n, n, 2)))
            dl = set()
            for x in primitive:
                dl ^= diff(x)
            check(dl == lw)
        print(n, f, int(power and n > 2), len(w), len(lw))


def main():
    exhaustive()
    split = mixed()
    decoder_checks()
    observation_checks(split)
    realizations()
    flags()
    branches()
    chain_checks()
    three_sphere()
    four_sphere()
    eight_sphere()
    sharper_bound()
    lambda_tests()
    print("PASS")


if __name__ == "__main__":
    main()
