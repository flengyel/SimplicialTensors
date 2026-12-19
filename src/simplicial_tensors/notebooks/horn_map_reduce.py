"""Exact counts and Dask-backed coordinate sets killed by included horn faces.

For a positive shape ``a = (a_1, ..., a_k)`` with simplicial degree
``n = min(a) - 1`` and omitted face ``0 <= horn_j <= n``, a coordinate tuple
``u`` is killed by every included face ``d_r`` (``r != horn_j``) precisely when
every label in ``{0, ..., n} - {horn_j}`` occurs in ``u``.

Use :func:`count_missing_indices` for exact arbitrary-precision Python integer
counts without enumerating tuples or requiring Dask.  Use
:func:`compute_missing_indices_dask` when the explicit set of coordinate tuples
is needed; materializing the returned set requires memory proportional to
``count_missing_indices(shape, horn_j)`` (and Dask for nontrivial cases with
``k >= n >= 1``).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, MappingView, Set as AbstractSet
import itertools
import math
import operator
from typing import SupportsIndex

__all__ = [
    "count_missing_indices",
    "compute_missing_indices_dask",
    "main",
]


def _exact_int(value: object, message: str) -> int:
    if isinstance(value, bool) or getattr(getattr(value, "dtype", None), "kind", None) == "b":
        raise ValueError(message)
    if not isinstance(value, SupportsIndex):
        raise ValueError(message)
    return operator.index(value)


def _validate_shape(shape: object) -> tuple[int, ...]:
    if isinstance(shape, (str, bytes, bytearray, Mapping, AbstractSet, MappingView)):
        raise ValueError("shape must be an ordered sequence of positive integer axis lengths")
    if not isinstance(shape, Iterable):
        raise ValueError("shape must be an ordered sequence of positive integer axis lengths")
    axes: list[int] = []
    for size in shape:
        axis = _exact_int(size, "shape must have positive integer axis lengths")
        if axis <= 0:
            raise ValueError("shape must have positive integer axis lengths")
        axes.append(axis)
    return tuple(axes)


def _validate_horn_j(horn_j: object, dim_n: int | None) -> int:
    j = _exact_int(horn_j, "horn_j must be an exact integer")
    if dim_n is not None and not (0 <= j <= dim_n):
        raise ValueError(f"horn_j must be between 0 and {dim_n}, but got {j}")
    return j


def count_missing_indices(shape: Iterable[int], horn_j: int = 0) -> int:
    """Return the exact count of coordinates killed by all included horn faces.

    Uses exact Python-integer inclusion-exclusion without enumerating tuples or
    importing Dask.  Empty shapes return ``0``.  Nonempty shapes require
    positive exact integer axis lengths and ``0 <= horn_j <= min(shape) - 1``.
    """
    validated_shape = _validate_shape(shape)
    if not validated_shape:
        _validate_horn_j(horn_j, None)
        return 0

    order_k = len(validated_shape)
    dim_n = min(validated_shape) - 1
    _validate_horn_j(horn_j, dim_n)

    if order_k < dim_n:
        return 0

    return sum(
        (-1) ** j
        * math.comb(dim_n, j)
        * math.prod(axis - j for axis in validated_shape)
        for j in range(dim_n + 1)
    )


def _matching_tuples_for_heads(
    heads: Iterable[int],
    rest_shape: tuple[int, ...],
    required_labels: frozenset[int],
) -> list[tuple[int, ...]]:
    results: list[tuple[int, ...]] = []
    if not rest_shape:
        for head in heads:
            if not (required_labels - {head}):
                results.append((head,))
        return results
    for head in heads:
        remaining = required_labels - {head}
        for tail in itertools.product(*(range(s) for s in rest_shape)):
            if remaining.issubset(tail):
                results.append((head, *tail))
    return results


def compute_missing_indices_dask(
    shape: Iterable[int], horn_j: int
) -> set[tuple[int, ...]]:
    """Return coordinates killed by every included horn face, in axis order.

    Nonempty shapes require positive exact integer axis lengths, and ``horn_j``
    must lie in ``0, ..., min(shape) - 1``.  Validation runs before the
    ``k < n`` shortcut and before importing Dask.  Only nontrivial set
    enumeration (``len(shape) >= min(shape) - 1 >= 1``) imports ``dask.bag``;
    it partitions over the first axis rather than copying the full Cartesian
    product into memory, while materializing the returned set takes memory
    proportional to :func:`count_missing_indices`.
    """
    validated_shape = _validate_shape(shape)
    if not validated_shape:
        _validate_horn_j(horn_j, None)
        return set()

    order_k = len(validated_shape)
    dim_n = min(validated_shape) - 1
    j = _validate_horn_j(horn_j, dim_n)

    if order_k < dim_n:
        return set()

    horn_faces = frozenset(k for k in range(dim_n + 1) if k != j)
    if not horn_faces:
        return set(itertools.product(*(range(s) for s in validated_shape)))

    try:
        import dask.bag as db
    except ModuleNotFoundError as exc:
        if exc.name in ("dask", "dask.bag"):
            raise ModuleNotFoundError(
                "Enumerating nontrivial horn coordinate sets requires the optional "
                "dependency 'dask'. Install it with `python -m pip install 'dask[bag]'`, "
                "or call `count_missing_indices(shape, horn_j)` for exact counts without Dask."
            ) from exc
        raise

    first_axis = range(validated_shape[0])
    rest_shape = validated_shape[1:]
    partitions = min(len(first_axis), 8) or 1
    bag = db.from_sequence(first_axis, npartitions=partitions)
    filtered = bag.map_partitions(
        _matching_tuples_for_heads, rest_shape, horn_faces
    )
    return set(filtered.compute())


def main() -> None:
    shape_ex = (2, 2)
    horn_j_ex = 1
    missing_indices_ex = compute_missing_indices_dask(shape_ex, horn_j_ex)
    expected_ex = {(0, 1), (1, 0), (0, 0)}
    print(f"For shape = {shape_ex} and horn_j = {horn_j_ex}:")
    print(f"The missing indices are: {sorted(missing_indices_ex)}")
    if missing_indices_ex != expected_ex:
        raise RuntimeError(f"Expected {expected_ex}, got {missing_indices_ex}")
    print("Example check passed.")

    shape_complex = (4, 4, 4)
    horn_j_complex = 0
    missing_indices_complex = compute_missing_indices_dask(shape_complex, horn_j_complex)
    expected_complex = set(itertools.permutations([1, 2, 3]))
    print(f"\nFor shape = {shape_complex} and horn_j = {horn_j_complex}:")
    print(f"The missing indices are: {sorted(missing_indices_complex)}")
    if missing_indices_complex != expected_complex:
        raise RuntimeError(f"Expected {expected_complex}, got {missing_indices_complex}")
    print("Complex example check passed.")

    shape_large = (10, 10, 10)
    horn_j_large = 2
    print(f"\nComputing for large shape = {shape_large} and horn_j = {horn_j_large}...")
    missing_indices_large = compute_missing_indices_dask(shape_large, horn_j_large)
    print(f"Found {len(missing_indices_large)} missing indices.")

    shapes = [(2, 2), (3, 3, 3), (3, 3, 3, 3), (3, 4, 5, 6)]
    horn_j = 1
    for shape in shapes:
        missing_indices = compute_missing_indices_dask(shape, horn_j)
        expected_count = count_missing_indices(shape, horn_j)
        if len(missing_indices) != expected_count:
            raise RuntimeError(
                f"Count mismatch for {shape}: len={len(missing_indices)}, formula={expected_count}"
            )
        print(f"\nFor shape = {shape} and horn_j = {horn_j}:")
        print(f"There are {len(missing_indices)} missing indices.")


if __name__ == "__main__":
    main()
