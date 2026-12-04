"""A nonzero coordinate of the full weight-125 one-cut quotient, and a filling of it.

Run with PYTHONPATH=src from the repository root. Indices of slots start at zero.
The input is the corrected Curtis cycle before the optional support-39 prism.
The ring used in the batch coefficient oracle is F_5[z]/(z^5-1).
"""
from collections import Counter, defaultdict
from functools import cache
from curtis_weight125_reduced_unit import left_comb_coefficient
from simplicial_tensors.sphere_cuts import cut_word_face
from itertools import product
from math import factorial
import numpy as np
from curtis_weight125_terminal_faces import monotone_image, moore_mask, lifted_partitions, inverse_gray
from curtis_stem38_source_fibers import shuffle_coefficient
from curtis_weight125_outer_masks import outer_combs, outer_mask_pullbacks, target_coefficients
from curtis_weight125_reduced_unit import marked_reduced_word
from curtis_first_cut_reduction import native_image
I = np.zeros((5, 26, 26), dtype=np.int64)
I[0] = np.eye(26, dtype=np.int64)

def mm(a, b):
    """Matrix product in F5[z]/(z^5-1); the layer records carrier multiplicity modulo five."""
    out = np.zeros_like(I)
    for i, ai in enumerate(a):
        if ai.any():
            for j, bj in enumerate(b):
                if bj.any():
                    out[(i + j) % 5] += ai @ bj
    return out % 5

def inv(a):
    """Inverse of an upper unitriangular matrix by repeated squaring."""
    x = (a - I) % 5
    z = (I - x) % 5
    x = mm(x, x)
    while x.any():
        z = mm(z, (I + x) % 5)
        x = mm(x, x)
    return z

def collect(opts):
    """Sum full corrected Curtis coefficients for all allowable choices in each slot.

    This follows the scalar target_coefficients calculation on the 26 block
    endpoints. Five-letter intervals choose their available cut letters
    independently. Each first-cut letter contributes a factor z. Products
    concatenate disjoint intervals. Six-letter windows cannot repeat any
    allowed name, and no name may occur in more than four positions.
    """
    for j in range(120):
        window = opts[j:j + 6]
        assert len(set().union(*window)) == sum(map(len, window))
    assert max(Counter(x for choices in opts for x in choices).values()) <= 4
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))
    blocks = set()
    for b in range(25):
        for block in product(*opts[5 * b:5 * b + 5]):
            names = frozenset().union(*block)
            assert set(range(11, 47)) <= names and len(names) > 32
            blocks.add(names)
            weight = sum((c[0] == 1 for c in block)) % 5
            gamma = monotone_image(k for c in block for k in c)
            for part in lifted_partitions(block):
                groups[gamma][part][b][weight] += 1
    raw = {}
    for gamma, parts in groups.items():
        a = I.copy()
        for part, starts in sorted(parts.items()):
            assert all((b + 1 not in starts for b in starts))
            sign = shuffle_coefficient(part, 8)
            for b, counts in starts.items():
                for weight, amount in counts.items():
                    a[:, :, b + 1] = (a[:, :, b + 1] + sign * amount * np.roll(a[:, :, b], weight, axis=0)) % 5
        raw[gamma] = (a, inv(a))
    matrices = [I]
    keys = {I.tobytes(): 0}

    @cache
    def support(cuts):
        """Gray-ordered Moore corrections for a rank-39 or rank-40 pullback."""
        if not any((block.issubset(cuts) for block in blocks)):
            return 0
        beta = monotone_image(cuts)
        factors = []
        for gamma, (forward, backward) in raw.items():
            mask = moore_mask(beta, gamma)
            if mask is not None:
                factors.append((inverse_gray(mask), backward if mask.bit_count() % 2 else forward))
        a = I
        for _, f in sorted(factors, key=lambda item: item[0]):
            a = mm(a, f)
        key = a.tobytes()
        if key not in keys:
            keys[key] = len(matrices)
            matrices.append(a)
        return keys[key]
    active = [{} for _ in range(2048)]
    for mask, pair, cuts in outer_mask_pullbacks(10):
        m = support(cuts)
        if m:
            active[mask][pair] = m

    @cache
    def comm(seq):
        if len(seq) == 1:
            return matrices[seq[0]]
        a = comm(seq[:-1])
        b = matrices[seq[-1]]
        if a is I or b is I:
            return I
        f = mm(a, b)
        if np.array_equal(f, mm(b, a)):
            return I
        return mm(mm(inv(a), inv(b)), f)

    @cache
    def outer(t):
        """The integral Bockstein representative evaluated in its recorded order."""
        mats = dict(t)
        a = I
        for basis, p in outer_combs(tuple(mats)):
            f = comm(tuple((mats[b] for b in basis)))
            if f is I:
                continue
            if p < 0:
                f = inv(f)
            for _ in range(abs(p)):
                a = mm(a, f)
        return a
    terms = []
    for mask, m in enumerate(active):
        if len(m) < 5:
            continue
        a = outer(tuple(sorted(m.items())))
        if np.array_equal(a, I):
            continue
        expanded = mask & 1023
        if mask >> 10:
            expanded |= (1 << 47) - (1 << 10)
        if expanded.bit_count() % 2:
            a = inv(a)
        terms.append((inverse_gray(expanded), a))
    a = I
    for _, f in sorted(terms, key=lambda v: v[0]):
        a = mm(a, f)
    a = inv(a)
    for width in range(6, 25):
        j = np.arange(26 - width)
        corr = I.copy() * 0
        corr[:, j, j + width] = -a[:, j, j + width] % 5
        if not corr.any():
            continue
        power = I
        total = I.copy()
        for k in range(1, 25 // width + 1):
            power = mm(power, corr)
            total = (total + pow(factorial(k), -1, 5) * power) % 5
        a = mm(a, total)
    return tuple(map(int, a[:, 0, -1]))

def words(i):
    """Variants of the marked 35-generator sector after side face i."""
    w = marked_reduced_word()
    c = next((a for a in w if 1 in a and 2 in a))
    p = w.index(c)
    output = tuple((native_image(a, 46, j == p, i) for j, a in enumerate(w)))
    opts = []
    for a in output:
        if a[0] <= 2:
            assert a[1] > 2
            opts.append(((1,) + a[1:], (2,) + a[1:]))
        else:
            opts.append((a,))
    return (output, opts, p)

def folded_key(options):
    return tuple(sorted(Counter((o[-1] for o in options)).items()))

def margin(options, position):
    """All normalized terms with this slot carrying cut 1, weighted by 1/m."""
    fixed = options.copy()
    fixed[position] = (fixed[position][0],)
    sums = collect(fixed)
    return sum((pow(m, -1, 5) * sums[m] for m in range(1, 5))) % 5

def disjoint_word():
    rename = (0, 1, 3, 4, 2, *range(5, 47))
    word = tuple((tuple(sorted((rename[k] for k in c))) for c in marked_reduced_word()))
    assert not any((1 in c and 2 in c for c in word))
    return word

def verify():
    """Evaluate 33 differences and check the two Lie corrections on all faces."""
    word = disjoint_word()
    options = [((1,) + a[1:], (2,) + a[1:]) if a[0] < 3 else (a,) for a in word]
    assert sum((len(o) == 2 for o in options)) == 32
    assert target_coefficients(word)[1] == 1
    control = [(a,) for a in word]
    variable = [j for j, o in enumerate(options) if len(o) == 2][:3]
    for j in variable:
        control[j] = options[j]
    independent = Counter()
    for probe in product(*control):
        independent[sum((a[0] == 1 for a in probe)) % 5] += target_coefficients(probe)[1]
    assert collect(control) == tuple((independent[k] % 5 for k in range(5)))
    assert any((independent[k] % 5 for k in range(5)))
    keys = set()
    for i in (3, 4, 6, 8, 10, 11, 23, 31, 34, 38):
        _, side, p = words(i)
        key = folded_key(side)
        assert key not in keys
        keys.add(key)
        positions = [j for j, o in enumerate(side) if o == side[p]]
        assert len(positions) == 4
        assert sum((len(o) == 2 for o in side)) == 16
        values = [margin(side, j) for j in positions]
        assert values == [0, 0, 0, 0]
        assert sum(2 in o[-1] for o in side) == 16
    print('All 30 differences vanish across the ten 16-carrier families.')
    assert folded_key(options) not in keys
    positions = [j for j, o in enumerate(options) if o == options[30]]
    assert positions == [30, 36, 90, 96]
    values = [margin(options, j) for j in positions]
    assert values == [2, 2, 1, 1]
    print('32-carrier family: margins 2, 2, 1, 1; positions 30 minus 90 give 1.')

    probes = [tuple(o[0] if k == j else o[-1] for k, o in enumerate(options))
              for j in positions]
    assert all(sum(2 in c for c in w) == 31 for w in probes)

    def lifted_order(first, second):
        result = []
        for slot, letter in enumerate(word):
            rest = tuple(v + 1 for v in letter if v > 2)
            if letter[0] <= 2:
                level = 1 if slot == first else 2 if slot == second else 3
                rest = (level,) + rest
            result.append(rest)
        return tuple(result)

    columns = []
    for i, j in ((30, 90), (36, 96)):
        ab = lifted_order(i, j)
        ba = lifted_order(j, i)
        # Take left comb(ab) - left comb(ba). Its first face cancels exactly.
        assert cut_word_face(ab, 47, 1) == cut_word_face(ba, 47, 1)
        for upper in (ab, ba):
            assert cut_word_face(upper, 47, 0) is None
            for face in range(3, 48):
                y = cut_word_face(upper, 47, face, normalized=True)
                # Earlier differences have 15 second-cut occurrences.
                if y is not None:
                    assert sum(2 in c for c in y) == 1
        plus = cut_word_face(ab, 47, 2, normalized=True)
        minus = cut_word_face(ba, 47, 2, normalized=True)
        column = [(left_comb_coefficient(plus, w) - left_comb_coefficient(minus, w)) % 5
                  for w in probes]
        columns.append(column)
    assert columns == [[1, 0, 4, 0], [0, 1, 0, 4]]
    residual = [(v - 3 * (x + y)) % 5 for v, x, y in zip(values, *columns, strict=True)]
    assert residual == [4, 4, 4, 4]
    print("Both antisymmetric columns lie in ker(d_1); all 33 residual differences vanish.")


if __name__ == "__main__":
    verify()
