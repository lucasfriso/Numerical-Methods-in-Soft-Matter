import numpy as np
import pytest

from Ex6 import Walkstate,run_trajectory,attempt_pivot,attempt_local,attempt_sweep

def test_valid_l_shaped_walk():
    positions = np.array(
        [[0, 0], [1, 0], [1, 1]],
        dtype=np.int64,
    )
    state = Walkstate(positions)

    Walkstate.validate_state(state)

def test_invalid_broken_walk():
    positions = np.array([[0,0],[1,0],[3,0]],dtype=np.int64)
    state = Walkstate(positions)

    with pytest.raises(ValueError, match="nearest-neighbor"):
        Walkstate.validate_state(state)

def test_invalid_overlapping_walk():
    positions = np.array([[0,0],[1,0],[1,1],[0,1],[0,0]],dtype=np.int64)
    state = Walkstate(positions)

    with pytest.raises(ValueError, match="overlapping"):
        Walkstate.validate_state(state)

def test_inconsistent_occupancy():
    positions = np.array(
        [[0, 0], [1, 0], [1, 1]],
        dtype=np.int64,
    )
    state = Walkstate(positions)
    state.occupied.remove((1, 1))

    with pytest.raises(ValueError, match="occupancy must be consistent"):
        Walkstate.validate_state(state)

@pytest.mark.parametrize("mode", ["local", "pivot", "mixed"])
def test_run_trajectory(mode):
    walk = Walkstate.make_straight_walk(10)
    rng = np.random.Generator(np.random.PCG64(12345))

    data = run_trajectory(walk, rng, n_sweeps=20, mode=mode)

    assert set(data) == {"sweep", "re2", "rg2"}

    for values in data.values():
        assert values.shape == (21,)

    assert np.array_equal(data["sweep"], np.arange(21))

    # Initial straight-walk observables
    assert np.isclose(data["re2"][0], 81.0)
    assert np.isclose(data["rg2"][0], 8.25)

    # Final measurements match the final configuration
    assert np.isclose(data["re2"][-1], walk.end_to_end_squared())
    assert np.isclose(data["rg2"][-1], walk.radius_of_gyration_squared())

    assert np.all(np.isfinite(data["re2"]))
    assert np.all(np.isfinite(data["rg2"]))

    walk.validate_state()

def test_zero_sweeps():
    walk = Walkstate.make_straight_walk(10)
    rng = np.random.Generator(np.random.PCG64(12345))

    original_positions = walk.positions.copy()
    original_occupied = walk.occupied.copy()

    data = run_trajectory(walk, rng, n_sweeps=0)

    assert np.array_equal(data["sweep"], [0])
    assert np.allclose(data["re2"], [81.0])
    assert np.allclose(data["rg2"], [8.25])

    assert np.array_equal(walk.positions, original_positions)
    assert walk.occupied == original_occupied

def test_negative_sweeps():
    walk = Walkstate.make_straight_walk(10)
    rng = np.random.Generator(np.random.PCG64(12345))

    with pytest.raises(ValueError, match="nonnegative"):
        run_trajectory(walk, rng, n_sweeps=-1)


def test_invalid_trajectory_mode():
    walk = Walkstate.make_straight_walk(10)
    rng = np.random.Generator(np.random.PCG64(12345))

    with pytest.raises(ValueError, match="Mode"):
        run_trajectory(walk, rng, n_sweeps=0, mode="unknown")

def test_trajectory_reproducibility():
    walk_a = Walkstate.make_straight_walk(10)
    walk_b = Walkstate.make_straight_walk(10)

    rng_a = np.random.Generator(np.random.PCG64(12345))
    rng_b = np.random.Generator(np.random.PCG64(12345))

    data_a = run_trajectory(walk_a, rng_a, 20)
    data_b = run_trajectory(walk_b, rng_b, 20)

    for key in data_a:
        assert np.array_equal(data_a[key], data_b[key])

    assert np.array_equal(walk_a.positions, walk_b.positions)
    assert walk_a.occupied == walk_b.occupied