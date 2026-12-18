"""Core package for simplicial tensor computations."""

from importlib import import_module
from typing import TYPE_CHECKING

__all__ = [
    "adjoint_ops",
    "architecture_ops",
    "graph_ops",
    "homology",
    "chain_complex",
    "chain_maps",
    "kernel_sequences",
    "hypergraph_homology",
    "tensor_chain_complex",
    "integer_linalg",
    "integral_tensor_complex",
    "fiber_compression",
    "tensor_geometry",
    "introspection_ops",
    "rank_shifted",
    "sphere_cuts",
    "lie_boundary_probes",
    "tensor_ops",
    "symbolic_tensor_ops",
]

if TYPE_CHECKING:  # pragma: no cover - only for type checkers
    from . import tensor_ops as tensor_ops
    from . import symbolic_tensor_ops as symbolic_tensor_ops


def __getattr__(name: str):
    if name in __all__:
        module = import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
