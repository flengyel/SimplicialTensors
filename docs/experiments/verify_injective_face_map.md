# Coordinate-basis bijection of diagonal faces

[Source](../../experiments/verify_injective_face_map.py) verifies the
prescribed action of the diagonal face operator `face` from
`simplicial_tensors.tensor_ops` on every coordinate basis unit.

For a nonempty positive shape $a=(a_1,\ldots,a_k)$ with degree
$n=\min_r a_r-1$ and face index $0\le i\le n$, coordinate unit $E_u$ is killed
by $d_i$ whenever $i\in u$ and survives precisely when $i\notin u$. On the
surviving coordinate units, $d_i(E_u)=E_v$ where
$v_r=u_r-\mathbf{1}_{\{u_r>i\}}$, with inverse
$u_r=v_r+\mathbf{1}_{\{v_r\ge i\}}$. Checking this exact coordinate-unit
bijection establishes that $d_i$ restricts to an isomorphism from the
surviving coordinate span onto the target tensor space over any coefficient
ring—strictly stronger than checking that images are distinct.

## Commands

Run from the checkout root either as a file or as a module (requires only core
dependencies):

```sh
python experiments/verify_injective_face_map.py
python -m experiments.verify_injective_face_map
```

Importing the module performs no filesystem I/O, produces no console output,
and leaves the root logger unchanged. Running the script executes a bounded
default sweep (`(3, 3)`, `(3, 4, 5)`, `(2, 3, 4)`), writes a local run log to
`experiments/results/verify_injective_face_map/runs/injectivity_verification.log`
(creating parent directories automatically), and exits with status `0` on
success or `1` on failure. Pass `--log-file PATH` to choose a different log
destination or `--full` to run the larger historical sweep up to six axes.

## Programmatic check

```python
from experiments.verify_injective_face_map import (
    verify_face_map_coordinate_bijection,
    verify_face_map_injectivity,
)

assert verify_face_map_coordinate_bijection((3, 4, 5), 1)
assert verify_face_map_injectivity((3, 4, 5), 1)
```

`verify_face_map_coordinate_bijection` validates positive exact-integer shapes
and $0\le i\le \min a - 1$ before any shortcut (rejecting zero lengths,
Booleans, nonintegers, and out-of-range indices with `ValueError`). The
retained `verify_face_map_injectivity` entry point delegates to this stronger
check.

- On `(3, 4, 5)` deleting label `1`, all 36 killed units vanish and all 24
  survivors match the prescribed coordinate units of shape `(2, 3, 4)` without
  storing flattened images of every unit.
- On `(1, 3)` deleting label `0`, all 3 killed units vanish with target shape
  `(0, 2)` and the surviving domain is genuinely empty.
- Dropped survivors, collisions, all-zero substitutes on nonempty surviving
  domains, wrong target permutations, and distinct but linearly dependent
  images (such as `(1, 0)` and `(2, 0)` on `(2, 3), i=0`) all return `False`.
