"""Integral simplicial compression of unweighted finite-map tail coordinates."""

from dataclasses import dataclass
from functools import cached_property

from .rank_shifted import SparseTensor
from .tensor_geometry import _integer, _labels

__all__ = ["FiberTailCompression", "finite_fiber_tensor"]


def _surjection(labels, target_count):
    labels = _labels(labels)
    target_count = _integer(target_count, "target count")
    if max(labels) + 1 != target_count:
        raise ValueError("Supply a surjection onto the specified ordered targets.")
    return labels, target_count


def finite_fiber_tensor(labels, target_count, *, relation=False):
    """Sparse incidence matrix or relation tensor of an ordered surjection.

    The positions in labels are the ordered source. Targets are 0 through
    target_count - 1. The generating degree is target_count - 1. Each object
    axis has offset len(labels) - target_count. Only one entry per source
    object is allocated, including for the three-axis relation tensor.
    """
    labels, q = _surjection(labels, target_count)
    tail = len(labels) - q
    shifts = (0, tail, tail) if relation else (0, tail)
    entries = {(y, x, x) if relation else (y, x): 1 for x, y in enumerate(labels)}
    return SparseTensor(q - 1, shifts, entries)


@dataclass(frozen=True)
class FiberTailCompression:
    """Keep the active source labels and one tail representative per target.

    The maps are simplicial linear maps. For relation tensors the expansion
    on the tail-tail block is a joint linear map, not a product of axis maps.
    """

    labels: tuple[int, ...]
    target_count: int

    def __post_init__(self):
        labels, q = _surjection(self.labels, self.target_count)
        object.__setattr__(self, "labels", labels)
        object.__setattr__(self, "target_count", q)

    @cached_property
    def tail_targets(self):
        return tuple(sorted(set(self.labels[self.target_count :])))

    @cached_property
    def groups(self):
        groups = {y: [] for y in self.tail_targets}
        for x in range(self.target_count, len(self.labels)):
            groups[self.labels[x]].append(x)
        return tuple(tuple(group) for group in groups.values())

    @property
    def compressed_labels(self):
        return self.labels[: self.target_count] + self.tail_targets

    def _check(self, tensor, compressed):
        if not isinstance(tensor, SparseTensor) or len(tensor.shifts) not in (2, 3):
            raise TypeError("Supply a two-axis or three-axis SparseTensor.")
        tail = len(self.tail_targets) if compressed else len(self.labels) - self.target_count
        expected = (0,) + (tail,) * (len(tensor.shifts) - 1)
        if tensor.shifts != expected:
            raise ValueError("The tensor offsets do not match the compression type.")

    def compress(self, tensor):
        """Apply the integral simplicial map to the smaller ambient tensor module."""
        self._check(tensor, False)
        p = tensor.degree
        representatives = {group[0]: j for j, group in enumerate(self.groups)}
        out = {}
        for index, value in tensor.entries.items():
            objects = index[1:]
            if all(x <= p for x in objects):
                target = index
            elif all(x > p for x in objects) and len(set(objects)) == 1:
                original = objects[0] - (p + 1) + self.target_count
                if original not in representatives:
                    continue
                new_index = p + 1 + representatives[original]
                target = (index[0],) + (new_index,) * len(objects)
            else:
                continue
            out[target] = out.get(target, 0) + value
        return SparseTensor(p, (0,) + (len(self.tail_targets),) * (len(tensor.shifts) - 1), out)

    def expand(self, tensor):
        """Expand a compressed tail diagonal to the sum over its original fiber."""
        self._check(tensor, True)
        p = tensor.degree
        groups = self.groups
        out = {}
        for index, value in tensor.entries.items():
            objects = index[1:]
            if all(x <= p for x in objects):
                targets = (index,)
            elif all(x > p for x in objects) and len(set(objects)) == 1:
                group = groups[objects[0] - (p + 1)]
                targets = (
                    (index[0],) + (p + 1 + x - self.target_count,) * len(objects) for x in group
                )
            else:
                continue
            for target in targets:
                out[target] = out.get(target, 0) + value
        return SparseTensor(
            p, (0,) + (len(self.labels) - self.target_count,) * (len(tensor.shifts) - 1), out
        )
