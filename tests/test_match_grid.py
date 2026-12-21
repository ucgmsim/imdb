"""Tests for `_match_grid`: locating frequencies on a grid within a relative tolerance."""

from decimal import Decimal

import numpy as np
import pytest

from imdb.imdb import FREQUENCY_RTOL, _match_grid


def test_match_grid_exact_positions_on_unsorted_grid():
    """Positions index the grid as given, not its sorted order; misses are -1."""
    grid = np.array([10.0, 1.0, 5.0])
    positions = _match_grid(np.array([1.0, 5.0, 10.0, 3.0, 0.5, 20.0]), grid)

    assert positions.tolist() == [1, 2, 0, -1, -1, -1]
    assert positions.dtype.kind == "i"


def test_match_grid_positions_can_index_arrays():
    """The result is usable directly as an index (it is an integer array)."""
    grid = np.array([1.0, 2.0, 5.0])
    positions = _match_grid(np.array([5.0, 1.0]), grid)

    assert grid[positions].tolist() == [5.0, 1.0]


@pytest.mark.parametrize("side", [1 - 0.5 * FREQUENCY_RTOL, 1 + 0.5 * FREQUENCY_RTOL])
def test_match_grid_within_tolerance_either_side_of_every_point(side):
    """Values just above or below any grid point (first, middle or last) match it."""
    grid = np.array([1.0, 5.0, 10.0, 40.0])
    positions = _match_grid(grid * side, grid)

    assert positions.tolist() == [0, 1, 2, 3]


@pytest.mark.parametrize("side", [1 - 5 * FREQUENCY_RTOL, 1 + 5 * FREQUENCY_RTOL])
def test_match_grid_outside_tolerance_does_not_match(side):
    """Values further than `FREQUENCY_RTOL` (relatively) from every point are -1."""
    grid = np.array([1.0, 5.0, 10.0])
    positions = _match_grid(grid * side, grid)

    assert positions.tolist() == [-1, -1, -1]


def test_match_grid_tolerance_is_purely_relative():
    """No absolute tolerance: tiny values differing by far more than their size miss."""
    grid = np.array([1e-10, 1.0])
    positions = _match_grid(np.array([5e-9, 1e-10, 0.0]), grid)

    assert positions.tolist() == [-1, 0, -1]


@pytest.mark.parametrize(
    ("values", "grid"),
    [([], [1.0, 2.0]), ([1.0, 2.0], []), ([], [])],
)
def test_match_grid_empty_inputs(values, grid):
    """An empty grid matches nothing; no values gives an empty result."""
    positions = _match_grid(np.array(values), np.array(grid))

    assert positions.tolist() == [-1] * len(values)
    assert positions.dtype.kind == "i"


def test_match_grid_single_point_grid():
    grid = np.array([2.0])
    positions = _match_grid(
        np.array([2.0 * (1 + 1e-9), 2.0 * (1 - 1e-9), 3.0, 1.0]), grid
    )

    assert positions.tolist() == [0, 0, -1, -1]


def test_match_grid_accepts_object_dtype_values():
    """Values from an object-dtype array (e.g. a pandas object column) are coerced to float."""
    values = np.array([5.0, 1.0, 3.0], dtype=object)
    positions = _match_grid(values, np.array([1.0, 5.0]))

    assert positions.tolist() == [1, 0, -1]


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        # Below the smallest point: only the smallest point is a candidate, even
        # though the largest point is also within tolerance.
        (1.0 - 1e-7, 0),
        # Between two points both within tolerance: the lower match is kept
        # rather than being overwritten by the upper one.
        (1.0 + 1e-7, 0),
    ],
)
def test_match_grid_near_duplicate_grid_points(value, expected):
    """With two grid points closer than `FREQUENCY_RTOL`, a value matches the nearest."""
    grid = np.array([1.0, 1.0 + 5e-7])
    positions = _match_grid(np.array([value]), grid)

    assert positions.tolist() == [expected]


def test_match_grid_near_duplicate_grid_points_unsorted():
    """The near-duplicate tie-break uses grid order, not sorted order."""
    grid = np.array([1.0 + 5e-7, 1.0])
    positions = _match_grid(np.array([1.0 - 1e-7, 1.0 + 1e-7]), grid)

    assert positions.tolist() == [1, 1]


def test_match_grid_accepts_object_dtype_grid():
    """An object-dtype grid (e.g. DECIMAL values via pandas) is coerced to float too."""
    grid = np.array([Decimal("5.0"), Decimal("1.0"), Decimal("10.0")], dtype=object)
    positions = _match_grid(np.array([1.0, 10.0 * (1 + 1e-7), 5.0, 3.0]), grid)

    assert positions.tolist() == [1, 2, 0, -1]
