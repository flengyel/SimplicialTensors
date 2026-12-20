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
    from . import adjoint_ops as adjoint_ops
    from . import architecture_ops as architecture_ops
    from . import chain_complex as chain_complex
    from . import chain_maps as chain_maps
    from . import fiber_compression as fiber_compression
    from . import graph_ops as graph_ops
    from . import homology as homology
    from . import hypergraph_homology as hypergraph_homology
    from . import integer_linalg as integer_linalg
    from . import integral_tensor_complex as integral_tensor_complex
    from . import introspection_ops as introspection_ops
    from . import kernel_sequences as kernel_sequences
    from . import lie_boundary_probes as lie_boundary_probes
    from . import rank_shifted as rank_shifted
    from . import sphere_cuts as sphere_cuts
    from . import symbolic_tensor_ops as symbolic_tensor_ops
    from . import tensor_chain_complex as tensor_chain_complex
    from . import tensor_geometry as tensor_geometry
    from . import tensor_ops as tensor_ops


def __getattr__(name: str):
    if name in __all__:
        module = import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
