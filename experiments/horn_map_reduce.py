"""Runnable wrapper around ``simplicial_tensors.notebooks.horn_map_reduce``."""

from simplicial_tensors.notebooks.horn_map_reduce import (
    compute_missing_indices_dask,
    count_missing_indices,
    main,
)

__all__ = [
    "compute_missing_indices_dask",
    "count_missing_indices",
    "main",
]

if __name__ == "__main__":
    main()
