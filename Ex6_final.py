import json
import platform
import re

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.lines import Line2D
from matplotlib.ticker import (
    MultipleLocator,
    MaxNLocator,
    ScalarFormatter,
)
from scipy.optimize import curve_fit


LENGTHS = (16, 32, 64, 128)
MODES = ("local", "pivot", "mixed")
SHAPES = ("straight", "compact")

COLORS = {
    "local": "tab:blue",
    "pivot": "tab:orange",
    "mixed": "tab:green",
}

MARKERS = {
    "local": "o",
    "pivot": "s",
    "mixed": "^",
}

LABELS = {
    "rg2": r"$R_g^2$",
    "re2": r"$R_e^2$",
}


def configure_plotting(use_tex=True):
    plt.rcParams.update({
        "text.usetex": use_tex,
        "text.latex.preamble": (
            r"\usepackage{amsfonts} \usepackage{amsmath}"
        ),
        "font.family": "serif",
        "font.size": 14,
        "axes.labelsize": 16,
        "axes.titlesize": 16,
        "legend.fontsize": 12,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
    })


@dataclass(frozen=True)
class MoveResult:
    move_type: str
    accepted: bool
    changed: bool
    reason: str = ""

PIVOT_SYMMETRIES = np.array(
    [
        [[ 0, -1], [ 1,  0]],  # Rotation 90 degrees
        [[-1,  0], [ 0, -1]],  # Rotation 180 degrees
        [[ 0,  1], [-1,  0]],  # Rotation 270 degrees
        [[ 1,  0], [ 0, -1]],  # Reflection in x-axis
        [[-1,  0], [ 0,  1]],  # Reflection in y-axis
        [[ 0,  1], [ 1,  0]],  # Reflection in y=x
        [[ 0, -1], [-1,  0]],  # Reflection in y=-x
    ],
    dtype=np.int64,
)


class Walkstate:
    def __init__(self,positions:np.ndarray) -> None:
        self.positions = positions.copy()
        self.occupied = {tuple(row) for row in self.positions}

    @property
    def N(self) -> int:
        return len(self.positions)


    def validate_state(self)->None:
        """Validate the state of the walk"""
        if self.positions.ndim != 2 or self.positions.shape[1] !=2:
            raise ValueError("Positions array must have shape (N, 2)")
        if self.positions.dtype != np.int64:
            raise ValueError("Positions array must be int64")
        if len(self.positions) < 2:
            raise ValueError("The walk must contain at least two vertices")

        if not np.array_equal(self.positions[0], [0, 0]):
            raise ValueError("First vertex must be at the origin")

        differences=self.positions[1:,:]-self.positions[:-1,:]
        bond_lengths = np.abs(differences).sum(axis=1)
        if not np.all(bond_lengths == 1):
            raise ValueError("Every bond must connect nearest-neighbor lattice sites")

        check_occupied = {tuple(row) for row in self.positions}
        if len(check_occupied) != self.N:
            raise ValueError("There must be no overlapping vertices")
        if check_occupied != self.occupied:
            raise ValueError("The occupancy must be consistent")



    @classmethod
    def make_straight_walk(cls, N: int) -> "Walkstate":
        if N < 2:
            raise ValueError("The walk must contain at least two vertices")

        straight_positions = np.zeros((N, 2), dtype=np.int64)
        straight_positions[:, 0] = np.arange(N,dtype=np.int64)

        straight_walk = cls(straight_positions)
        straight_walk.validate_state()

        return straight_walk

    @classmethod
    def make_compact_walk(cls, N: int) -> "Walkstate":
        if N < 2:
            raise ValueError("The walk must contain at least two vertices")

        width = int(np.ceil(np.sqrt(N)))
        compact_positions = np.zeros((N, 2), dtype=np.int64)

        for i in range(N):
            row = i // width
            offset = i % width

            if row % 2 == 0:
                x = offset
            else:
                x = width - 1 - offset

            compact_positions[i] = (x, row)

        compact_walk = cls(compact_positions)
        compact_walk.validate_state()
        return compact_walk



    def end_to_end_squared(self)->float:
        displacement=self.positions[-1]-self.positions[0]
        squared_displacement = np.dot(displacement,displacement)
        return float(squared_displacement)



    def radius_of_gyration_squared(self) -> float:
        center_of_mass=self.positions.mean(axis=0)
        differences_com=self.positions-center_of_mass
        squared_differences_com=(differences_com ** 2).sum(axis=1)
        radius_of_gyration_squared = np.mean(squared_differences_com)
        return float(radius_of_gyration_squared)

    def try_end_move(self,endpoint:int,direction: tuple[int, int])->MoveResult:
        if endpoint not in (0, self.N - 1):
            raise ValueError("Selected vertex must be an endpoint")
        if direction not in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            raise ValueError("Direction must be a unit lattice vector")

        neighbor =1 if endpoint==0 else self.N-2

        old_position = self.positions[endpoint].copy()
        candidate = self.positions[neighbor] + np.array(direction, dtype=np.int64)

        if np.array_equal(candidate, old_position):
            return MoveResult(
                move_type="end",
                accepted=True,
                changed=False,
                reason="no_op",
            )

        candidate_site = tuple(candidate)

        if candidate_site in self.occupied:
            return MoveResult(
                move_type="end",
                accepted=False,
                changed=False,
                reason="collision",
            )

        if endpoint == 0:
            self.positions[0] = candidate
            self.positions -= candidate
            self.occupied = {tuple(row) for row in self.positions}

        else:
            self.occupied.remove(tuple(old_position))
            self.positions[endpoint] = candidate
            self.occupied.add(candidate_site)

        return MoveResult(
            move_type="end",
            accepted=True,
            changed=True,
        )

    def try_corner_flip(self,index:int)->MoveResult:
        if not 1 <= index < self.N - 1:
            raise ValueError("Corner flips require an interior vertex")

        incoming = self.positions[index] - self.positions[index - 1]
        outgoing = self.positions[index + 1] - self.positions[index]

        if np.dot(incoming,outgoing) != 0:
            return MoveResult(
                move_type="corner",
                accepted=False,
                changed=False,
                reason="not_corner",
            )

        opposite_corner_candidate=self.positions[index-1] + self.positions[index + 1]-self.positions[index]

        candidate_site = tuple(opposite_corner_candidate)

        if candidate_site in self.occupied:
            return MoveResult(
                move_type="corner",
                accepted=False,
                changed=False,
                reason="collision",
            )

        old_site = tuple(self.positions[index])

        self.occupied.remove(old_site)
        self.positions[index] = opposite_corner_candidate
        self.occupied.add(candidate_site)

        return MoveResult(
            move_type="corner",
            accepted=True,
            changed=True,
        )

    def try_pivot(self,pivot: int, symmetry_index: int) -> MoveResult:
        if not 0 <= pivot < self.N - 1:
            raise ValueError("Pivot must have at least one vertex after it")

        if not 0 <= symmetry_index < len(PIVOT_SYMMETRIES):
            raise ValueError("Invalid symmetry index")

        Q = PIVOT_SYMMETRIES[symmetry_index]

        pivot_position = self.positions[pivot]
        tail = self.positions[pivot + 1:]

        relative_positions=tail-pivot_position

        candidate_tail=relative_positions @ Q.T + pivot_position

        fixed_sites = {
            tuple(row) for row in self.positions[:pivot + 1]
        }

        if any(tuple(row) in fixed_sites for row in candidate_tail):
            return MoveResult(
                move_type="pivot",
                accepted=False,
                changed=False,
                reason="collision",
            )

        if np.array_equal(candidate_tail, tail):
            return MoveResult(
                move_type="pivot",
                accepted=True,
                changed=False,
                reason="no_op",
            )

        self.positions[pivot + 1:] = candidate_tail
        self.occupied = {tuple(row) for row in self.positions}

        return MoveResult(
            move_type="pivot",
            accepted=True,
            changed=True,
        )


def attempt_local(walk:Walkstate,rng:np.random.Generator)->MoveResult:
    index = int(rng.integers(walk.N))
    if index==0 or index == walk.N-1:
        directions = ((1, 0), (-1, 0), (0, 1), (0, -1))
        direction_index = int(rng.integers(len(directions)))
        direction = directions[direction_index]

        return walk.try_end_move(index, direction)

    else:
        return walk.try_corner_flip(index)


def attempt_pivot(walk: Walkstate,rng: np.random.Generator) -> MoveResult:
    pivot = int(rng.integers(walk.N-1))
    symmetry_index = int(rng.integers(len(PIVOT_SYMMETRIES)))

    return walk.try_pivot(pivot, symmetry_index)

def attempt_sweep(walk: Walkstate, rng: np.random.Generator, mode: str = "mixed") -> list[MoveResult]:
    if mode not in ("mixed", "local", "pivot"):
        raise ValueError("Mode must be 'mixed', 'local', or 'pivot'")
    result = []
    if mode == "mixed":
        result.append(attempt_pivot(walk, rng))
        for i in range(walk.N):
            move = attempt_local(walk, rng)
            result.append(move)
        return result

    if mode == "local":
        for _ in range(walk.N):
            move = attempt_local(walk, rng)
            result.append(move)
        return result
    if mode == "pivot":
        result.append(attempt_pivot(walk,rng))
        return result


def run_trajectory(walk: Walkstate,rng: np.random.Generator,n_sweeps: int, mode: str = "mixed",snapshot_interval: int = 100)->dict[str, object]:
    if mode not in ("mixed", "local", "pivot"):
        raise ValueError("Mode must be 'mixed', 'local', or 'pivot'")
    if n_sweeps < 0:
        raise ValueError("Number of sweeps must be nonnegative")
    if snapshot_interval <= 0:
        raise ValueError("Snapshot interval must be positive")

    move_counts = {}

    for move_type in ("end", "corner", "pivot"):
        move_counts[move_type] = {
            "attempted": np.zeros(n_sweeps + 1, dtype=np.int64),
            "accepted": np.zeros(n_sweeps + 1, dtype=np.int64),
            "changed": np.zeros(n_sweeps + 1, dtype=np.int64),
        }

    re2 = np.empty(n_sweeps + 1, dtype=float)
    rg2 = np.empty(n_sweeps + 1, dtype=float)
    re2[0]=walk.end_to_end_squared()
    rg2[0]=walk.radius_of_gyration_squared()

    snapshots = {0: walk.positions.copy()}

    initial_rng_state = deepcopy(rng.bit_generator.state)

    metadata = {
        "N": walk.N,
        "n_sweeps": n_sweeps,
        "mode": mode,
        "snapshot_interval": snapshot_interval,
        "measurement_interval_sweeps": 1,
        "bit_generator": type(rng.bit_generator).__name__,
        "initial_rng_state": initial_rng_state,
        "numpy_version": np.__version__,
        "python_version": platform.python_version(),
        "includes_initial_measurement": True,
        "validation_every_sweep": True,
    }
    metadata["local_attempts_per_sweep"] = (
        walk.N if mode in ("local", "mixed") else 0
    )

    metadata["pivot_attempts_per_sweep"] = (
        1 if mode in ("pivot", "mixed") else 0
    )

    metadata["move_order"] = (
        "pivot_then_local" if mode == "mixed" else mode
    )

    start_time = perf_counter()

    for i in range(1, n_sweeps + 1):
        results=attempt_sweep(walk, rng, mode)
        walk.validate_state()

        re2[i] = walk.end_to_end_squared()
        rg2[i] = walk.radius_of_gyration_squared()
        for result in results:
            counts = move_counts[result.move_type]

            counts["attempted"][i] += 1
            counts["accepted"][i] += int(result.accepted)
            counts["changed"][i] += int(result.changed)

        if i % snapshot_interval == 0:
            snapshots[i] = walk.positions.copy()

    snapshots[n_sweeps] = walk.positions.copy()

    elapsed_seconds = perf_counter() - start_time

    seconds_per_sweep = (
        elapsed_seconds / n_sweeps
        if n_sweeps > 0
        else None
    )

    metadata["final_rng_state"] = deepcopy(rng.bit_generator.state)


    return {
        "sweep": np.arange(n_sweeps + 1),
        "move_counts": move_counts,
        "re2": re2,
        "rg2": rg2,
        "snapshots": snapshots,
        "final_positions": walk.positions.copy(),
        "timing": {
            "elapsed_seconds": elapsed_seconds,
            "seconds_per_sweep": seconds_per_sweep,
            "timer": "time.perf_counter",
            "includes_validation": True,
        },
        "metadata": metadata,
    }

def save_trajectory(data, directory, name):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    npz_path = directory / f"{name}.npz"
    json_path = directory / f"{name}.json"

    if npz_path.exists() or json_path.exists():
        raise FileExistsError(f"Output already exists: {name}")

    arrays = {
        "sweep": data["sweep"],
        "rg2": data["rg2"],
        "re2": data["re2"],
        "final_positions": data["final_positions"],
    }

    for move_type, counts in data["move_counts"].items():
        for count_name, values in counts.items():
            arrays[f"{move_type}_{count_name}"] = values

    snapshot_sweeps = sorted(data["snapshots"])

    arrays["snapshot_sweeps"] = np.asarray(
        snapshot_sweeps, dtype=np.int64
    )
    arrays["snapshot_positions"] = np.stack([
        data["snapshots"][sweep]
        for sweep in snapshot_sweeps
    ])

    with npz_path.open("xb") as file:
        np.savez_compressed(file, **arrays)

    with json_path.open("x") as file:
        json.dump(
            {
                "metadata": data["metadata"],
                "timing": data["timing"],
            },
            file,
            indent=2,
        )


def simulate_batch(
    directory,
    repeat_ids,
    n_sweeps=20_000,
    snapshot_interval=500,
    batch_seed=20261116,
):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    repeat_ids = tuple(repeat_ids)

    initializers = {
        "straight": Walkstate.make_straight_walk,
        "compact": Walkstate.make_compact_walk,
    }

    for N in LENGTHS:
        for mode_index, mode in enumerate(MODES):
            for shape_index, shape in enumerate(SHAPES):
                for repeat in repeat_ids:
                    name = (
                        f"N{N}_{mode}_{shape}_rep{repeat:02d}"
                    )

                    npz_path = directory / f"{name}.npz"
                    json_path = directory / f"{name}.json"

                    if npz_path.exists() and json_path.exists():
                        with json_path.open() as file:
                            info = json.load(file)

                        metadata = info["metadata"]

                        if (
                            metadata["n_sweeps"] != n_sweeps
                            or metadata["N"] != N
                            or metadata["mode"] != mode
                            or metadata["initial_shape"] != shape
                            or metadata["repeat"] != repeat
                        ):
                            raise ValueError(
                                f"Existing run settings differ: {name}"
                            )

                        print(f"Already saved: {name}")
                        continue

                    if npz_path.exists() or json_path.exists():
                        raise RuntimeError(
                            f"Incomplete output pair: {name}"
                        )

                    entropy = [
                        batch_seed,
                        N,
                        mode_index,
                        shape_index,
                        repeat,
                    ]

                    sequence = np.random.SeedSequence(entropy)
                    rng = np.random.Generator(
                        np.random.PCG64(sequence)
                    )

                    walk = initializers[shape](N)

                    data = run_trajectory(
                        walk,
                        rng,
                        n_sweeps=n_sweeps,
                        mode=mode,
                        snapshot_interval=snapshot_interval,
                    )

                    data["metadata"].update({
                        "initial_shape": shape,
                        "repeat": repeat,
                        "root_seed": batch_seed,
                        "seed_entropy": entropy,
                    })

                    save_trajectory(data, directory, name)
                    print(f"Saved: {name}")


def extend_batch(
    source_dir,
    extended_dir,
    n_extra=10_000,
    repeat_ids=range(4),
):
    source_dir = Path(source_dir)
    extended_dir = Path(extended_dir)
    extended_dir.mkdir(parents=True, exist_ok=True)

    if n_extra <= 0:
        raise ValueError("n_extra must be positive")

    repeat_ids = tuple(repeat_ids)

    lengths = LENGTHS
    modes = MODES
    shapes = SHAPES

    total_runs = len(lengths) * len(modes) * len(shapes) * len(repeat_ids)
    completed = 0

    for N in lengths:
        for mode in modes:
            for shape in shapes:
                for repeat in range(repeat_ids):

                    name = f"N{N}_{mode}_{shape}_rep{repeat:02d}"

                    source_npz = source_dir / f"{name}.npz"
                    source_json = source_dir / f"{name}.json"

                    target_npz = extended_dir / f"{name}.npz"
                    target_json = extended_dir / f"{name}.json"


                    with np.load(source_npz, allow_pickle=False) as saved:
                        old_arrays = {
                            key: saved[key].copy()
                            for key in saved.files
                        }

                    with source_json.open("r") as file:
                        old_info = json.load(file)

                    metadata = old_info["metadata"]
                    last_old_sweep = int(old_arrays["sweep"][-1])
                    expected_final_sweep = last_old_sweep + n_extra


                    assert old_arrays["sweep"][0] == 0
                    assert np.all(np.diff(old_arrays["sweep"]) == 1)
                    assert metadata["n_sweeps"] == last_old_sweep
                    assert metadata["N"] == N
                    assert metadata["mode"] == mode
                    assert metadata["initial_shape"] == shape
                    assert metadata["repeat"] == repeat


                    if target_npz.exists() and target_json.exists():
                        with np.load(
                                target_npz, allow_pickle=False
                        ) as saved:
                            if (
                                    int(saved["sweep"][-1]) != expected_final_sweep
                                    or len(saved["rg2"]) != expected_final_sweep + 1
                                    or len(saved["re2"]) != expected_final_sweep + 1
                            ):
                                raise ValueError(
                                    f"Existing output has unexpected length: {name}"
                                )

                        with target_json.open("r") as file:
                            existing_info = json.load(file)

                        if (
                                existing_info["metadata"]["n_sweeps"]
                                != expected_final_sweep
                        ):
                            raise ValueError(
                                f"Existing output metadata disagrees: {name}"
                            )

                        completed += 1
                        print(f"[{completed}/{total_runs}] Already saved: {name}")
                        continue

                    if target_npz.exists() or target_json.exists():
                        raise RuntimeError(
                            f"Incomplete output pair for {name}. "
                            "Inspect the output files before continuing."
                        )

                    # Restore configuration and random-generator state.
                    walk = Walkstate(old_arrays["final_positions"])
                    walk.validate_state()

                    if metadata["bit_generator"] != "PCG64":
                        raise ValueError(f"Expected PCG64 for {name}")

                    rng = np.random.Generator(np.random.PCG64())
                    rng.bit_generator.state = deepcopy(
                        metadata["final_rng_state"]
                    )

                    assert np.isclose(
                        walk.end_to_end_squared(),
                        old_arrays["re2"][-1],
                    )
                    assert np.isclose(
                        walk.radius_of_gyration_squared(),
                        old_arrays["rg2"][-1],
                    )

                    # Continue this run.
                    extension = run_trajectory(
                        walk=walk,
                        rng=rng,
                        n_sweeps=n_extra,
                        mode=mode,
                        snapshot_interval=metadata["snapshot_interval"],
                    )

                    assert np.isclose(
                        extension["rg2"][0], old_arrays["rg2"][-1]
                    )
                    assert np.isclose(
                        extension["re2"][0], old_arrays["re2"][-1]
                    )

                    # Start with all original saved arrays.
                    combined = old_arrays.copy()

                    # Append measurements, excluding the duplicated join point.
                    combined["sweep"] = np.concatenate([
                        old_arrays["sweep"],
                        last_old_sweep + extension["sweep"][1:],
                    ])

                    for observable in ("rg2", "re2"):
                        combined[observable] = np.concatenate([
                            old_arrays[observable],
                            extension[observable][1:],
                        ])

                    # Append the per-sweep move counts.
                    for move_type, counts in extension["move_counts"].items():
                        for count_name, values in counts.items():
                            key = f"{move_type}_{count_name}"

                            combined[key] = np.concatenate([
                                old_arrays[key],
                                values[1:],
                            ])


                    extra_snapshot_sweeps = sorted(
                        sweep
                        for sweep in extension["snapshots"]
                        if sweep > 0
                    )

                    combined["snapshot_sweeps"] = np.concatenate([
                        old_arrays["snapshot_sweeps"],
                        last_old_sweep + np.asarray(
                            extra_snapshot_sweeps, dtype=np.int64
                        ),
                    ])

                    combined["snapshot_positions"] = np.concatenate([
                        old_arrays["snapshot_positions"],
                        np.stack([
                            extension["snapshots"][sweep]
                            for sweep in extra_snapshot_sweeps
                        ]),
                    ], axis=0)

                    combined["final_positions"] = (
                        extension["final_positions"].copy()
                    )


                    new_info = deepcopy(old_info)
                    new_metadata = new_info["metadata"]

                    new_metadata["n_sweeps"] = expected_final_sweep
                    new_metadata["final_rng_state"] = deepcopy(
                        extension["metadata"]["final_rng_state"]
                    )

                    new_metadata.setdefault("extensions", []).append({
                        "from_sweep": last_old_sweep,
                        "additional_sweeps": n_extra,
                        "to_sweep": expected_final_sweep,
                    })

                    total_elapsed = (
                            old_info["timing"]["elapsed_seconds"]
                            + extension["timing"]["elapsed_seconds"]
                    )

                    new_info["timing"]["elapsed_seconds"] = total_elapsed
                    new_info["timing"]["seconds_per_sweep"] = (
                            total_elapsed / expected_final_sweep
                    )

                    # Validate the combined trajectory before saving.
                    assert len(combined["sweep"]) == expected_final_sweep + 1
                    assert np.all(np.diff(combined["sweep"]) == 1)

                    for observable in ("rg2", "re2"):
                        assert len(combined[observable]) == len(combined["sweep"])
                        assert np.array_equal(
                            combined[observable][:len(old_arrays[observable])],
                            old_arrays[observable],
                        )

                    assert np.isclose(
                        walk.radius_of_gyration_squared(),
                        combined["rg2"][-1],
                    )


                    with target_npz.open("xb") as file:
                        np.savez_compressed(file, **combined)

                    with target_json.open("x") as file:
                        json.dump(new_info, file, indent=2)

                    completed += 1
                    print(
                        f"[{completed}/{total_runs}] Saved {name}: "
                        f"{last_old_sweep} -> {expected_final_sweep} sweeps"
                    )





def estimate_autocorrelation(
    values: np.ndarray,
    max_lag: int,
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=float)
    if values.ndim != 1:
        raise ValueError("Values must be a one-dimensional array")

    if len(values) < 2:
        raise ValueError("At least two measurements are required")

    if not np.all(np.isfinite(values)):
        raise ValueError("Values must contain only finite numbers")

    if isinstance(max_lag, (bool, np.bool_)) or not isinstance(
            max_lag, (int, np.integer)
    ):
        raise ValueError("Maximum lag must be an integer")

    if not 0 <= max_lag < len(values):
        raise ValueError("Maximum lag must satisfy 0 <= max_lag < len(values)")
    centered = values - values.mean()
    C = np.empty(max_lag + 1, dtype=float)
    C[0] = np.mean(centered ** 2)
    if C[0] == 0:
        raise ValueError(
            "The series has zero variance; normalized autocorrelation is undefined"
        )

    for k in range(1, max_lag + 1):
        C[k] = np.mean(centered[:-k] * centered[k:])

    rho = C / C[0]
    return C, rho

def select_integration_window(
    rho: np.ndarray,
    n_samples: int,
    c: float = 5.0,
) -> dict:
    rho = np.asarray(rho, dtype=float)

    if rho.ndim != 1 or len(rho) < 2:
        raise ValueError("rho must contain lag zero and at least one positive lag")

    if not np.all(np.isfinite(rho)):
        raise ValueError("rho must contain only finite values")

    if not np.isclose(rho[0], 1.0):
        raise ValueError("rho[0] must equal one")

    if n_samples < len(rho):
        raise ValueError("Maximum lag must be smaller than the sample count")

    if c <= 0:
        raise ValueError("c must be positive")

    tau_partial = np.empty(len(rho), dtype=float)
    tau_partial[0] = 0.5
    tau_partial[1:] = 0.5 + np.cumsum(rho[1:])

    windows = np.arange(1, len(rho))
    candidates = windows[
        (tau_partial[1:] > 0)
        & (windows >= c * tau_partial[1:])
    ]

    if len(candidates) == 0:
        return {
            "tau_int": None,
            "window": None,
            "window_found": False,
            "length_check": None,
            "c": c,
            "tau_partial": tau_partial,
        }

    W = int(candidates[0])
    tau = float(tau_partial[W])

    return {
        "tau_int": tau,
        "window": W,
        "window_found": True,
        "length_check": bool(n_samples >= 50 * tau),
        "c": c,
        "tau_partial": tau_partial,
    }


def load_runs(data_dir):
    """Load complete trajectories, snapshots, and move counts (not ACF files)."""
    pattern = re.compile(
        r"N(\d+)_(local|pivot|mixed)_(straight|compact)_rep(\d+)\.npz"
    )
    runs = {}
    for path in sorted(Path(data_dir).glob("*.npz")):
        match = pattern.fullmatch(path.name)
        if match is None:
            continue
        n, mode, shape, repeat = match.groups()
        with np.load(path, allow_pickle=False) as saved:
            data = {name: saved[name].copy() for name in saved.files}
        sweeps = data["sweep"]
        if sweeps[0] != 0 or not np.all(np.diff(sweeps) == 1):
            raise ValueError(f"Nonconsecutive full trajectory: {path.name}")
        if len(data["rg2"]) != len(sweeps):
            raise ValueError(f"Measurement length mismatch: {path.name}")
        runs[(int(n), mode, shape, int(repeat))] = data
    if not runs:
        raise ValueError(f"No trajectory files found in {data_dir}")
    return runs


def log_scaling_model(log_N, log_A, slope):
    return log_A + slope * log_N


def fit_size_scaling(equilibrium_summary):
    def model(log_N, log_A, slope):
        return log_A + slope * log_N

    fit_rows = []
    fit_curves = {}

    for (mode, shape), group in equilibrium_summary.groupby(
        ["mode", "shape"], sort=True
    ):
        for min_N in (16, 32):
            selected = group[
                (group["N"] >= min_N)
                & np.isfinite(group["mean_rg2"])
                & np.isfinite(group["se_mean"])
                & (group["mean_rg2"] > 0)
                & (group["se_mean"] > 0)
            ].sort_values("N")

            # Two parameters require more than two points
            # for a meaningful assessment of the fit.
            if len(selected) < 3:
                print(
                    f"Skipping {mode}, {shape}, N >= {min_N}: "
                    f"only {len(selected)} usable lengths."
                )
                continue

            N = selected["N"].to_numpy(dtype=float)
            means = selected["mean_rg2"].to_numpy(dtype=float)
            errors = selected["se_mean"].to_numpy(dtype=float)

            # Propagate uncertainties through the logarithm.
            sigma_log = errors / means

            parameters, covariance = curve_fit(
                model,
                np.log(N),
                np.log(means),
                sigma=sigma_log,
                absolute_sigma=True,
            )

            log_A, slope = parameters

            nu = slope / 2
            se_nu = np.sqrt(covariance[1, 1]) / 2

            fit_rows.append({
                "mode": mode,
                "shape": shape,
                "min_N": min_N,
                "n_lengths": len(N),
                "A": np.exp(log_A),
                "slope_2nu": slope,
                "nu": nu,
                "se_nu": se_nu,
                "interpretation": (
                    "diagnostic: unresolved local sampling"
                    if mode == "local"
                    else "equilibrium fit, conditional on burn-in"
                ),
            })

            fit_curves[(mode, shape, min_N)] = {
                "N_min": N.min(),
                "N_max": N.max(),
                "log_A": log_A,
                "slope": slope,
            }

    return pd.DataFrame(fit_rows), fit_curves


def _se(values):
    values = np.asarray(values, dtype=float)
    return values.std(ddof=1)/np.sqrt(len(values)) if len(values) > 1 else np.nan

def acceptance_statistics(series, burnin_common):
    rows = []
    for (n, mode, shape, repeat), d in sorted(series.items()):
        b = burnin_common[n, mode]
        if b is None:
            continue
        mask = d["sweep"] > b
        for move in ("end", "corner", "pivot"):
            attempted = int(d[f"{move}_attempted"][mask].sum())
            accepted = int(d[f"{move}_accepted"][mask].sum())
            changed = int(d[f"{move}_changed"][mask].sum())
            if not 0 <= changed <= accepted <= attempted:
                raise ValueError(f"Inconsistent move counts: {(n,mode,shape,repeat,move)}")
            if attempted == 0:
                continue
            rows.append(dict(N=n, mode=mode, shape=shape, repeat=repeat,
                             move=move, attempted=attempted, accepted=accepted,
                             changed=changed, acceptance=accepted/attempted,
                             changed_fraction=changed/attempted))
    if not rows:
        raise ValueError("No post-burn-in move counts available")
    runs = pd.DataFrame(rows)
    summary = []
    for (n,mode,shape,move), group in runs.groupby(["N","mode","shape","move"]):
        summary.append(dict(N=n, mode=mode, shape=shape, move=move,
                            n_runs=len(group), acceptance=group["acceptance"].mean(),
                            se_acceptance=_se(group["acceptance"]),
                            changed_fraction=group["changed_fraction"].mean(),
                            se_changed=_se(group["changed_fraction"])))
    return runs, pd.DataFrame(summary)


def computational_cost(series, data_dir, burnin_common, tau_table,
                       trusted_tau_groups=None):
    if trusted_tau_groups is None:
        trusted_tau_groups = {(n,m) for n,m,_,_ in series
                              if m in ("pivot","mixed") or (m=="local" and n==16)}
    rows=[]
    for (n,mode,shape,repeat), d in sorted(series.items()):
        name=f"N{n}_{mode}_{shape}_rep{repeat:02d}"
        with (Path(data_dir)/f"{name}.json").open() as file:
            info=json.load(file)
        n_sweeps=int(d["sweep"][-1])
        if info["metadata"]["n_sweeps"] != n_sweeps:
            raise ValueError(f"JSON and trajectory lengths disagree: {name}")
        elapsed=float(info["timing"]["elapsed_seconds"])
        if n_sweeps <= 0 or not np.isfinite(elapsed) or elapsed <= 0:
            raise ValueError(f"Invalid timing: {name}")
        attempts=sum(int(d[f"{move}_attempted"].sum())
                     for move in ("end","corner","pivot"))
        if attempts <= 0:
            raise ValueError(f"No stored move attempts: {name}")
        c=elapsed/n_sweeps
        selection=tau_table[(tau_table["N"]==n)&(tau_table["mode"]==mode)
                            &(tau_table["shape"]==shape)&(tau_table["repeat"]==repeat)]
        if len(selection)>1:
            raise ValueError(f"Duplicate autocorrelation rows: {name}")
        usable=False
        tau=np.nan
        b=burnin_common[n,mode]
        if len(selection)==1 and (n,mode) in trusted_tau_groups and b is not None:
            record=selection.iloc[0]
            usable=(record["window_found"] == True and record["length_check"] == True
                    and np.isfinite(record["tau_int"]) and record["tau_int"]>0
                    and np.sum(d["sweep"]>b)>=2)
            if usable:
                tau=float(record["tau_int"])
        rows.append(dict(N=n, mode=mode, shape=shape, repeat=repeat,
                         elapsed_seconds=elapsed, seconds_per_sweep=c,
                         amortized_seconds_per_attempt=elapsed/attempts,
                         tau_usable=bool(usable), tau_int=tau,
                         seconds_per_effective_measurement=2*tau*c if usable else np.nan))
    runs=pd.DataFrame(rows)
    summary=[]
    for (n,mode,shape), g in runs.groupby(["N","mode","shape"]):
        all_usable=bool(g["tau_usable"].all())
        costs=g["seconds_per_effective_measurement"]
        summary.append(dict(
            N=n, mode=mode, shape=shape, n_runs=len(g),
            seconds_per_sweep=g["seconds_per_sweep"].mean(),
            se_seconds_per_sweep=_se(g["seconds_per_sweep"]),
            amortized_seconds_per_attempt=g["amortized_seconds_per_attempt"].mean(),
            efficiency_available=all_usable,
            seconds_per_effective_measurement=costs.mean() if all_usable else np.nan,
            se_effective_cost=_se(costs) if all_usable else np.nan))
    return runs,pd.DataFrame(summary)


def make_burnin_table(series, burnin_common):
    rows = []
    groups = sorted({key[:3] for key in series})
    for n, mode, shape in groups:
        keys = _keys(series, n, mode, shape)
        b = burnin_common[n, mode]
        counts = [int(np.sum(series[k]["sweep"] > b)) if b is not None else 0
                  for k in keys]
        endings = [int(series[k]["sweep"][-1]) for k in keys]
        rows.append(dict(N=n, mode=mode, shape=shape, n_runs=len(keys), burnin=b,
                         final_sweep_min=min(endings), final_sweep_max=max(endings),
                         retained_per_run_min=min(counts), retained_per_run_max=max(counts),
                         retained_total=sum(counts),
                         status="included provisionally" if b is not None else "excluded: unresolved equilibration"))
    return pd.DataFrame(rows)

def get_burnin_choices():
    burnin_rg2 = {}
    # N=16
    burnin_rg2[(16, "local")] = 500
    burnin_rg2[(16, "pivot")] = 300
    burnin_rg2[(16, "mixed")] = 300
    # N=32
    burnin_rg2[(32, "local")] = 1000
    burnin_rg2[(32, "pivot")] = 500
    burnin_rg2[(32, "mixed")] = 500
    # N=64
    burnin_rg2[(64, "local")] = 10000
    burnin_rg2[(64, "pivot")] = 500
    burnin_rg2[(64, "mixed")] = 500
    # N=128
    burnin_rg2[(128, "local")] = 15000
    burnin_rg2[(128, "pivot")] = 500
    burnin_rg2[(128, "mixed")] = 500

    burnin_re2 = {}
    # N=16
    burnin_re2[(16, "local")] = 500
    burnin_re2[(16, "pivot")] = 300
    burnin_re2[(16, "mixed")] = 300
    # N=32
    burnin_re2[(32, "local")] = 1000
    burnin_re2[(32, "pivot")] = 500
    burnin_re2[(32, "mixed")] = 500
    # N=64
    burnin_re2[(64, "local")] = 12000
    burnin_re2[(64, "pivot")] = 500
    burnin_re2[(64, "mixed")] = 500
    # N=128
    burnin_re2[(128, "local")] = 15000
    burnin_re2[(128, "pivot")] = 500
    burnin_re2[(128, "mixed")] = 500

    burnin_common = {}

    for key in burnin_rg2:
        B_rg2 = burnin_rg2[key]
        B_re2 = burnin_re2[key]

        burnin_common[key] = (
            None
            if B_rg2 is None or B_re2 is None
            else max(B_rg2, B_re2)
        )

    return burnin_common


def analyse_measurements(
    series,
    burnin_common,
    trusted_tau_groups,
):

    retained = {}

    for key, data in series.items():
        N, mode, shape, repeat = key
        B = burnin_common[(N, mode)]

        if B is None:
            continue

        # Keep measurements strictly after the chosen burn-in sweep.
        mask = data["sweep"] > B

        if mask.sum() < 2:
            raise ValueError(f"Too few retained measurements: {key}")

        retained[key] = {
            name: data[name][mask].copy()
            for name in ("sweep", "rg2", "re2")
        }

    print(f"Retained {len(retained)} runs.")


    acf_results = {}
    tau_rows = []

    for key, data in retained.items():
        N, mode, shape, repeat = key

        for observable in ("rg2", "re2"):
            values = data[observable]

            # Same initial lag range as your earlier analysis.
            if mode == "local" and N >= 32:
                max_lag = min(5000, len(values) // 3)
            else:
                max_lag = min(2000, len(values) // 5)

            C, rho = estimate_autocorrelation(values, max_lag)

            window = select_integration_window(
                rho,
                n_samples=len(values),
                c=5.0,
            )

            result = {
                "lag": np.arange(len(rho)),
                "C": C,
                "rho": rho,
                "tau_curve": window["tau_partial"],
            }
            result.update(window)

            acf_results[(*key, observable)] = result

            if observable == "rg2":
                tau_rows.append({
                    "N": N,
                    "mode": mode,
                    "shape": shape,
                    "repeat": repeat,
                    "W": window["window"],
                    "tau_int": window["tau_int"],
                    "window_found": window["window_found"],
                    "length_check": window["length_check"],
                    "n_samples": len(values),
                    "max_lag": max_lag,
                })

    tau_table = pd.DataFrame(tau_rows)

    print(tau_table.to_string(index=False))

    print("\nRuns requiring attention:")
    print(
        tau_table[
            (~tau_table["window_found"])
            | (tau_table["length_check"] != True)
        ].to_string(index=False)
    )

    run_rows = []

    for key, data in sorted(retained.items()):
        N, mode, shape, repeat = key
        values = np.asarray(data["rg2"], dtype=float)
        M = len(values)

        if M < 2:
            continue

        mean_rg2 = values.mean()
        variance_rg2 = values.var(ddof=1)


        estimate = tau_table[
            (tau_table["N"] == N)
            & (tau_table["mode"] == mode)
            & (tau_table["shape"] == shape)
            & (tau_table["repeat"] == repeat)
        ]

        tau = np.nan
        length_ok = False

        if len(estimate) == 1:
            row = estimate.iloc[0]

            if bool(row["window_found"]):
                tau = float(row["tau_int"])
                length_ok = bool(row["length_check"])


        se_acf = (
            np.sqrt(2.0 * tau * variance_rg2 / M)
            if np.isfinite(tau) and tau > 0
            else np.nan
        )

        run_rows.append({
            "N": N,
            "mode": mode,
            "shape": shape,
            "repeat": repeat,
            "n_samples": M,
            "mean_rg2": mean_rg2,
            "tau_int": tau,
            "se_acf": se_acf,
            "length_check": length_ok,
        })

    run_summary = pd.DataFrame(run_rows)

    print("\nIndividual runs:")
    print(run_summary.to_string(index=False))



    group_rows = []

    for (N, mode, shape), group in run_summary.groupby(
        ["N", "mode", "shape"], sort=True
    ):
        means = group["mean_rg2"].to_numpy(dtype=float)
        run_errors = group["se_acf"].to_numpy(dtype=float)
        n_runs = len(means)

        if n_runs < 2:
            continue

        mean_rg2 = means.mean()


        se_runs = means.std(ddof=1) / np.sqrt(n_runs)


        use_acf = (N, mode) in trusted_tau_groups

        acf_usable = (
            np.isfinite(run_errors).all()
            and (run_errors >= 0).all()
            and group["length_check"].eq(True).all()
        )

        se_acf_propagated = np.nan

        if use_acf:
            if not acf_usable:
                raise ValueError(
                    f"Unreliable autocorrelation uncertainty for "
                    f"N={N}, {mode}, {shape}. "
                    "Inspect the run-level diagnostics."
                )

            # Propagation for the equally weighted mean.
            se_acf_propagated = (
                np.sqrt(np.sum(run_errors**2)) / n_runs
            )

            se_mean = se_acf_propagated
            error_method = "autocorrelation propagation"

        else:
            se_mean = se_runs
            error_method = "independent run means"

        group_rows.append({
            "N": N,
            "mode": mode,
            "shape": shape,
            "n_runs": n_runs,
            "mean_rg2": mean_rg2,
            "se_mean": se_mean,
            "error_method": error_method,

            # Retain both estimates for comparison.
            "se_runs": se_runs,
            "se_acf_propagated": se_acf_propagated,

            "all_tau_found": bool(
                group["tau_int"].notna().all()
            ),
            "all_length_checks": bool(
                group["length_check"].eq(True).all()
            ),
        })

    equilibrium_summary = pd.DataFrame(group_rows)

    print(equilibrium_summary.to_string(index=False))

    return {
        "retained": retained,
        "acf_results": acf_results,
        "tau_table": tau_table,
        "run_summary": run_summary,
        "equilibrium_summary": equilibrium_summary,
    }


def run_analysis(data_dir, burnin_common, repeats=range(8)):
    data_dir = Path(data_dir)
    repeats = tuple(repeats)

    series = load_runs(data_dir)

    expected = {
        (N, mode, shape, repeat)
        for N in LENGTHS
        for mode in MODES
        for shape in SHAPES
        for repeat in repeats
    }

    missing = expected - set(series)
    unexpected = set(series) - expected

    if missing or unexpected:
        raise ValueError(
            f"Missing runs: {sorted(missing)}\n"
            f"Unexpected runs: {sorted(unexpected)}"
        )

    trusted_tau_groups = {
        (N, mode)
        for N in LENGTHS
        for mode in MODES
        if mode in ("pivot", "mixed")
        or (mode == "local" and N == 16)
    }

    results = analyse_measurements(
        series,
        burnin_common,
        trusted_tau_groups,
    )

    fit_summary, fit_curves = fit_size_scaling(
        results["equilibrium_summary"]
    )

    acceptance_runs, acceptance_summary = acceptance_statistics(
        series,
        burnin_common,
    )

    cost_runs, cost_summary = computational_cost(
        series,
        data_dir,
        burnin_common,
        results["tau_table"],
        trusted_tau_groups=trusted_tau_groups,
    )

    results.update({
        "series": series,
        "burnin_common": burnin_common,
        "trusted_tau_groups": trusted_tau_groups,
        "fit_summary": fit_summary,
        "fit_curves": fit_curves,
        "acceptance_runs": acceptance_runs,
        "acceptance_summary": acceptance_summary,
        "cost_runs": cost_runs,
        "cost_summary": cost_summary,
        "burnin_table": make_burnin_table(
            series, burnin_common
        ),
    })

    return results


def _panels(lengths):
    if not 1 <= len(lengths) <= 4:
        raise ValueError("Choose one to four lengths")
    cols = min(2, len(lengths))
    rows = (len(lengths) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5.3*cols, 3.8*rows), squeeze=False)
    for ax in list(axes.flat)[len(lengths):]:
        ax.set_visible(False)
    return fig, axes


def _keys(series, n, mode, shape):
    return sorted(key for key in series if key[:3] == (n, mode, shape))


def save_figure(fig, name, directory="report_figures", close=False):
    """Save a PDF and PNG; give each figure a distinct name."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    paths = []
    for ext in ("pdf", "png"):
        path = directory / f"{name}.{ext}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        paths.append(path)
    if close:
        plt.close(fig)
    return paths

def plot_conformations(
    series,
    burnin_common,
    lengths=(16, 32, 64, 128),
    mode="pivot",
    shape="straight",
    repeat=0,
    common_scale=False,
):
    """
    Plot the final saved post-burn-in conformation for each N.

    common_scale=False:
        Each panel fits its own conformation, with square lattice cells.

    common_scale=True:
        All panels also use the same coordinate span, allowing direct
        visual comparison of polymer sizes.
    """
    if not 1 <= len(lengths) <= 4:
        raise ValueError("Choose between one and four lengths")

    snapshots = {}

    # Select and validate the saved configurations.
    for N in lengths:
        B = burnin_common[(N, mode)]

        if B is None:
            continue

        data = series[(N, mode, shape, repeat)]

        indices = np.flatnonzero(data["snapshot_sweeps"] > B)

        if len(indices) == 0:
            raise ValueError(f"No post-burn-in snapshot for N={N}")

        index = indices[-1]
        positions = np.asarray(data["snapshot_positions"][index])

        if positions.shape != (N, 2):
            raise ValueError(f"Incorrect coordinate-array shape for N={N}")

        if (
            not np.isfinite(positions).all()
            or not np.array_equal(positions, np.rint(positions))
        ):
            raise ValueError(f"Noninteger lattice coordinates for N={N}")

        positions = positions.astype(np.int64)

        if len(np.unique(positions, axis=0)) != N:
            raise ValueError(
                f"Self-intersection detected for N={N}: repeated lattice site"
            )

        bond_lengths = np.abs(np.diff(positions, axis=0)).sum(axis=1)

        if not np.all(bond_lengths == 1):
            raise ValueError(f"Non-nearest-neighbor bond detected for N={N}")

        if not np.array_equal(positions[0], [0, 0]):
            raise ValueError(f"The first vertex is not at the origin for N={N}")

        snapshots[N] = {
            "positions": positions,
            "sweep": int(data["snapshot_sweeps"][index]),
        }

    # Add one lattice spacing of padding on every side.
    spans = {
        N: float(np.ptp(item["positions"], axis=0).max()) + 2
        for N, item in snapshots.items()
    }

    shared_span = max(spans.values()) if spans else 2

    ncols = min(2, len(lengths))
    nrows = (len(lengths) + ncols - 1) // ncols

    with plt.rc_context({
        "text.usetex": True,
        "font.family": "serif",
        "text.latex.preamble": r"\usepackage{amsfonts} \usepackage{amsmath}",
        "font.size": 16,
        "axes.titlesize": 20,
        "axes.labelsize": 16,
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
        "legend.fontsize": 14,
    }):

        fig, axes = plt.subplots(
            nrows,
            ncols,
            figsize=(5.2 * ncols, 5.2 * nrows),
            squeeze=False,
        )

        for ax, N in zip(axes.flat, lengths):
            if N not in snapshots:
                ax.set_title(f"N = {N}")
                ax.text(
                    0.5, 0.5,
                    "Equilibration unresolved",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                )
                ax.set_axis_off()
                continue

            item = snapshots[N]
            p = item["positions"]

            span = shared_span if common_scale else spans[N]
            center = (p.min(axis=0) + p.max(axis=0)) / 2

            # Square coordinate window and equal x/y unit lengths.
            ax.set_xlim(center[0] - span / 2, center[0] + span / 2)
            ax.set_ylim(center[1] - span / 2, center[1] + span / 2)
            ax.set_aspect("equal", adjustable="box")

            # Unit lattice: draw a line at every integer coordinate.
            # Label only a few integer ticks to avoid crowded axes.
            for axis in (ax.xaxis, ax.yaxis):
                axis.set_major_locator(
                    MaxNLocator(nbins=5, integer=True)
                )
                axis.set_minor_locator(MultipleLocator(1))

            ax.set_axisbelow(True)
            ax.grid(
                which="both",
                color="0.87",
                linewidth=0.5,
            )
            ax.tick_params(which="minor", length=0)

            # Smaller markers for conformations spanning more lattice sites.
            marker_size = min(3.5, 80.0 / span)

            ax.plot(
                p[:, 0],
                p[:, 1],
                "-o",
                color="tab:blue",
                linewidth=1.1,
                markersize=marker_size,
                markeredgewidth=0,
                zorder=3,
            )

            # Distinguish the two endpoints.
            ax.plot(
                p[0, 0], p[0, 1],
                marker="o",
                markersize=6,
                markerfacecolor="white",
                markeredgecolor="tab:green",
                markeredgewidth=1.5,
                linestyle="none",
                zorder=4,
            )

            ax.plot(
                p[-1, 0], p[-1, 1],
                marker="s",
                markersize=6,
                markerfacecolor="white",
                markeredgecolor="tab:red",
                markeredgewidth=1.5,
                linestyle="none",
                zorder=4,
            )

            ax.set_title(f"N = {N}; sweep {item['sweep']}")
            ax.set_xlabel("x")
            ax.set_ylabel("y")

        for ax in list(axes.flat)[len(lengths):]:
            ax.set_visible(False)

        handles = [
            Line2D(
                [], [], marker="o", linestyle="none",
                markerfacecolor="white", markeredgecolor="tab:green",
                label="First vertex",
            ),
            Line2D(
                [], [], marker="s", linestyle="none",
                markerfacecolor="white", markeredgecolor="tab:red",
                label="Last vertex",
            ),
        ]

        fig.legend(
            handles=handles,
            loc="lower center",
            ncol=2,
            frameon=False,
        )

        fig.suptitle(
            f"Retained conformations: {mode}, {shape} start, run {repeat}",
            fontsize=13,
        )

        fig.tight_layout(rect=(0, 0.05, 1, 0.95))

    return fig, axes

def plot_algorithm_comparison(
    series,
    shape="straight",
    repeat=0,
    lengths=(16, 32, 64, 128),
    time_windows=None,
    observable="rg2",
):

    if time_windows is None:
        time_windows = {
            16: 1000,
            32: 3000,
            64: 10000,
            128: 20000,
        }

    modes = ("local", "pivot", "mixed")
    colors = {
        "local": "tab:blue",
        "pivot": "tab:orange",
        "mixed": "tab:green",
    }
    labels = {
        "rg2": r"$R_g^2$",
        "re2": r"$R_e^2$",
    }

    if observable not in labels:
        raise ValueError("Choose 'rg2' or 're2'")

    with plt.rc_context({
        "text.usetex": True,
        "font.family": "serif",
        "text.latex.preamble": r"\usepackage{amsfonts} \usepackage{amsmath}",
        "font.size": 16,
        "axes.titlesize": 20,
        "axes.labelsize": 16,
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
        "legend.fontsize": 14,
    }):
        fig, axes = plt.subplots(
            len(lengths),
            len(modes),
            figsize=(13, 2.8 * len(lengths)),
            sharex="row",
            sharey="row",
            squeeze=False,
            constrained_layout=True,
        )

        for row, N in enumerate(lengths):
            # Require the same selected repeat for every algorithm.
            trajectories = {}

            for mode in modes:
                key = (N, mode, shape, repeat)

                if key not in series:
                    raise KeyError(f"Missing trajectory: {key}")

                trajectories[mode] = series[key]

            # Use an interval available for all three algorithms.
            final_sweep = min(
                int(data["sweep"][-1])
                for data in trajectories.values()
            )
            end = min(time_windows[N], final_sweep)

            if end <= 0:
                raise ValueError(f"Invalid time window for N={N}")

            for column, mode in enumerate(modes):
                ax = axes[row, column]
                data = trajectories[mode]

                sweeps = np.asarray(data["sweep"])
                values = np.asarray(data[observable])
                mask = sweeps <= end

                ax.plot(
                    sweeps[mask],
                    values[mask],
                    color=colors[mode],
                    linewidth=0.7,
                )

                ax.set_title(f"N = {N}: {mode}")
                ax.set_xlim(0, end)
                ax.set_xlabel("Monte Carlo time (sweeps)")
                ax.grid(alpha=0.2)

                if column == 0:
                    ax.set_ylabel(labels[observable])

        fig.suptitle(
            f"Algorithm comparison: {shape} start; run {repeat}",
        )

    return fig, axes


def plot_thermalization(
    series,
    n,
    burnin_common,
    repeat=0,
    observable="rg2",
    early_sweep=None,
):
    """
    Rows: local, pivot, mixed.
    Left: early relaxation.
    Right: full trajectory.

    One run per starting shape; no smoothing or averaging.
    """
    modes = ("local", "pivot", "mixed")

    labels = {
        "rg2": r"$R_g^2$",
        "re2": r"$R_e^2$",
    }

    if observable not in labels:
        raise ValueError("Choose 'rg2' or 're2'")

    if early_sweep is None:
        early_sweep = {
            16: 1000,
            32: 3000,
            64: 3000,
            128: 3000,
        }[n]

    # Check that all selected trajectories exist.
    trajectories = {}

    for mode in modes:
        for shape in ("straight", "compact"):
            key = (n, mode, shape, repeat)

            if key not in series:
                raise KeyError(f"Missing trajectory: {key}")

            trajectories[(mode, shape)] = series[key]

    final_sweep = min(
        int(data["sweep"][-1])
        for data in trajectories.values()
    )
    early_sweep = min(early_sweep, final_sweep)

    with plt.rc_context({
        "text.usetex": True,
        "font.family": "serif",
        "text.latex.preamble": r"\usepackage{amsfonts} \usepackage{amsmath}",
        "font.size": 16,
        "axes.titlesize": 20,
        "axes.labelsize": 16,
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
        "legend.fontsize": 14,
    }):
        fig, axes = plt.subplots(
            3, 2,
            figsize=(12, 8.5),
            sharey="row",
            squeeze=False,
            constrained_layout=True,
        )

        for row, mode in enumerate(modes):
            B = burnin_common[(n, mode)]

            for column, end in enumerate(
                (early_sweep, final_sweep)
            ):
                ax = axes[row, column]

                for shape, color in (
                    ("straight", "tab:blue"),
                    ("compact", "tab:orange"),
                ):
                    data = trajectories[(mode, shape)]
                    mask = data["sweep"] <= end

                    ax.plot(
                        data["sweep"][mask],
                        data[observable][mask],
                        color=color,
                        linewidth=0.75,
                        alpha=0.85,
                        label=shape,
                    )

                if B is None:
                    status = "equilibration unresolved"
                else:
                    status = f"proposed B = {B}"

                    if B <= end:
                        ax.axvline(
                            B,
                            color="black",
                            linestyle="--",
                            linewidth=1,
                        )

                view = "early relaxation" if column == 0 else "full trajectory"

                ax.set_title(f"{mode}: {view}")
                ax.set_xlim(0, end)
                ax.set_xlabel("Monte Carlo time (sweeps)")
                ax.grid(alpha=0.2)

                if column == 0:
                    ax.set_ylabel(labels[observable])

                if row == 0 and column == 0:
                    ax.legend(loc="best")

                # State the burn-in even if outside the displayed window.
                ax.text(
                    0.98, 0.96,
                    status,
                    transform=ax.transAxes,
                    ha="right",
                    va="top",
                    fontsize=8,
                    bbox={
                        "facecolor": "white",
                        "edgecolor": "none",
                        "alpha": 0.8,
                    },
                )

        fig.suptitle(
            f"Straight and compact starts: N = {n}; run {repeat}",
        )

    return fig, axes

def plot_autocorrelations(acf_results, shape="straight", observable="rg2",
                          lengths=(16,32,64,128), max_lag=None):
    fig, axes = _panels(lengths)
    for ax, n in zip(axes.flat,lengths):
        for mode in MODES:
            results = [v for k,v in sorted(acf_results.items())
                       if k[0] == n and k[1] == mode and k[2] == shape and k[4] == observable]
            if not results:
                continue
            size = min(len(r["rho"]) for r in results)
            rho = np.mean([r["rho"][:size] for r in results],axis=0)
            ax.plot(np.arange(size),rho,color=COLORS[mode],label=f"{mode} ({len(results)} runs)")
        ax.axhline(0,color="black",lw=.6)
        if max_lag is not None:
            ax.set_xlim(0,max_lag)
        ax.set_title(f"N={n}")
        ax.set_xlabel("Lag (sweeps)")
        ax.set_ylabel(r"$\rho(k)$")
        ax.grid(alpha=.2)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8)
    fig.suptitle(f"Autocorrelation of {LABELS[observable]}: {shape} start")
    fig.tight_layout()
    return fig, axes

def plot_integrated_times(tau_table, series, shape="straight", lengths=(16,32,64,128)):
    fig, ax = plt.subplots(figsize=(7,4.5))
    omissions = []
    for mode in MODES:
        points = []
        for n in lengths:
            expected = {k[3] for k in _keys(series,n,mode,shape)}
            t = tau_table[(tau_table["N"] == n) & (tau_table["mode"] == mode)
                          & (tau_table["shape"] == shape)]
            valid = (len(expected) >= 2 and len(t) == len(expected)
                     and set(t["repeat"]) == expected
                     and t["window_found"].eq(True).all()
                     and t["length_check"].eq(True).all())
            if not valid:
                omissions.append(f"{mode} N={n}")
                continue
            values = t["tau_int"].to_numpy(dtype=float)
            if not np.isfinite(values).all() or (values <= 0).any():
                omissions.append(f"{mode} N={n}")
                continue
            points.append((n,values.mean(),values.std(ddof=1)/np.sqrt(len(values))))
        if points:
            x,y,e = np.array(points).T
            ax.errorbar(x,y,yerr=e,fmt="o",markersize=2,capsize=3,color=COLORS[mode],label=mode)
    ax.set_xlabel("N")
    ax.set_ylabel(r"$\tau_{\mathrm{int},R_g^2}$ (sweeps)")
    ax.set_title(f"Integrated autocorrelation times: {shape} start")
    ax.grid(alpha=.2)
    if ax.get_legend_handles_labels()[0]:
        ax.legend()
    if omissions:
        print("Omitted from integrated-time plot:", "; ".join(omissions))
    fig.tight_layout()
    return fig, ax

def plot_histograms(retained,shape="straight",lengths=(16,32,64,128),bins=35):
    fig,axes=_panels(lengths)
    for ax,n in zip(axes.flat,lengths):
        groups={mode:[retained[k]["rg2"] for k in _keys(retained,n,mode,shape)]
                for mode in MODES}
        arrays=[v for values in groups.values() for v in values]
        if not arrays:
            ax.text(.5,.5,"No retained measurements",ha="center",transform=ax.transAxes)
            continue
        edges=np.histogram_bin_edges(np.concatenate(arrays),bins=bins)
        for mode,values in groups.items():
            if not values:
                continue
            density=np.mean([np.histogram(v,bins=edges,density=True)[0] for v in values],axis=0)
            ax.stairs(density,edges,color=COLORS[mode],
                      label=mode+(" (provisional)" if mode=="local" else ""))
        ax.set_title(f"N={n}")
        ax.set_xlabel(r"$R_g^2$")
        ax.set_ylabel("Probability density")
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle(f"Retained size distributions: {shape} start")
    fig.tight_layout()
    return fig,axes

def plot_acceptance(acceptance_summary, shape="straight", changed=False):
    field = "changed_fraction" if changed else "acceptance"
    error = "se_changed" if changed else "se_acceptance"
    with plt.rc_context({"text.usetex": False, "font.size": 10}):
        fig, axes = plt.subplots(1,3,figsize=(12,3.8),sharey=True,
                                 constrained_layout=True)
        for ax, move in zip(axes,("end","corner","pivot")):
            for mode in MODES:
                g = acceptance_summary[(acceptance_summary["shape"]==shape)
                                        &(acceptance_summary["mode"]==mode)
                                        &(acceptance_summary["move"]==move)].sort_values("N")
                if g.empty:
                    continue
                ax.errorbar(g["N"],g[field],yerr=g[error],
                            marker=MARKERS[mode],color=COLORS[mode],
                            linestyle="-",lw=1,ms=5,capsize=3,label=mode)
            ax.set_title({"end":"Endpoint moves","corner":"Corner flips","pivot":"Pivot moves"}[move])
            ax.set_xticks([16,32,64,128])
            ax.set_xlabel("N")
            ax.set_ylim(0,1.05)
            ax.grid(alpha=.2)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=9)
        axes[0].set_ylabel("Changed fraction" if changed else "Acceptance fraction")
        #fig.suptitle(f"{shape.capitalize()} start: post-burn-in fractions",fontsize=13)
    return fig, axes

def plot_size_scaling(
    equilibrium_summary,
    fit_curves,
    min_N=16,
):
    colors = {
        "local": "tab:blue",
        "pivot": "tab:orange",
        "mixed": "tab:green",
    }
    markers = {
        "local": "x",
        "pivot": "s",
        "mixed": "^",
    }

    with plt.rc_context({
        "text.usetex": False,
        "font.size": 10,
    }):
        fig, axes = plt.subplots(
            1, 2,
            figsize=(11, 4.5),
            sharex=True,
            sharey=True,
            constrained_layout=True,
        )

        for ax, shape in zip(
            axes, ("straight", "compact")
        ):
            for mode in ("local", "pivot", "mixed"):
                group = equilibrium_summary[
                    (equilibrium_summary["shape"] == shape)
                    & (equilibrium_summary["mode"] == mode)
                    & (equilibrium_summary["N"] >= min_N)
                ].sort_values("N")

                if group.empty:
                    continue

                label = (
                    "local (diagnostic)"
                    if mode == "local"
                    else mode
                )

                ax.errorbar(
                    group["N"],
                    group["mean_rg2"],
                    yerr=group["se_mean"],
                    fmt=markers[mode],
                    color=colors[mode],
                    markersize=6,
                    capsize=3,
                    linestyle="none",
                    label=label,
                )

                fit = fit_curves.get(
                    (mode, shape, min_N)
                )

                if fit is not None:
                    N_grid = np.geomspace(
                        fit["N_min"], fit["N_max"], 200
                    )

                    ax.plot(
                        N_grid,
                        np.exp(fit["log_A"])
                        * N_grid**fit["slope"],
                        color=colors[mode],
                        linestyle=(
                            "--" if mode == "local" else "-"
                        ),
                        linewidth=1.2,
                    )

            ax.set_xscale("log")
            ax.set_yscale("log")

            ticks = [
                N for N in (16, 32, 64, 128)
                if N >= min_N
            ]
            ax.set_xticks(ticks)
            #ax.xaxis.set_major_formatter(ScalarFormatter())

            ax.set_xlabel("N")
            ax.set_title(f"{shape.capitalize()} start")
            ax.grid(alpha=0.2, which="both")
            ax.legend(fontsize=9)

        axes[0].set_ylabel(
            r"$\langle R_g^2\rangle$"
        )

        fig.suptitle(
            f"Size scaling: N >= {min_N}; fitted slope = 2 nu"
        )

    return fig, axes


def make_all_figures(results, figure_dir, repeat=0):
    series = results["series"]
    burnin = results["burnin_common"]

    def save(plot_result, name):
        fig = plot_result[0]
        save_figure(
            fig,
            name,
            directory=figure_dir,
            close=True,
        )

    save(
        plot_conformations(
            series,
            burnin,
            repeat=repeat,
            common_scale=False,
        ),
        "01_equilibrium_conformations",
    )

    for shape in SHAPES:
        save(
            plot_algorithm_comparison(
                series, shape=shape, repeat=repeat
            ),
            f"02_algorithm_comparison_{shape}",
        )

        for max_lag, suffix in (
            (None, "full"),
            (150, "short"),
        ):
            save(
                plot_autocorrelations(
                    results["acf_results"],
                    shape=shape,
                    max_lag=max_lag,
                ),
                f"04_autocorrelation_{shape}_{suffix}",
            )

        save(
            plot_integrated_times(
                results["tau_table"],
                series,
                shape=shape,
                trusted_tau_groups=results[
                    "trusted_tau_groups"
                ],
            ),
            f"05_integrated_times_{shape}",
        )

        save(
            plot_acceptance(
                results["acceptance_summary"],
                shape=shape,
            ),
            f"06_acceptance_{shape}",
        )

        save(
            plot_histograms(
                results["retained"], shape=shape
            ),
            f"08_histograms_{shape}",
        )

    for N in LENGTHS:
        for observable in ("rg2", "re2"):
            save(
                plot_thermalization(
                    series,
                    n=N,
                    burnin_common=burnin,
                    repeat=repeat,
                    observable=observable,
                ),
                f"03_thermalization_N{N}_{observable}"
                f"_rep{repeat:02d}",
            )

    for min_N in (16, 32):
        save(
            plot_size_scaling(
                results["equilibrium_summary"],
                results["fit_curves"],
                min_N=min_N,
            ),
            f"07_scaling_minN{min_N}",
        )


def main():
    data_dir = (
        Path("FigEx6")
        / "saw_experiments_extended"
    )
    figure_dir = Path("report_figures")
    table_dir = Path("report_tables")

    configure_plotting(use_tex=True)

    # Enable explicitly only when adding new independent runs.
    # simulate_batch(
    #     data_dir,
    #     repeat_ids=range(8, 12),
    #     n_sweeps=20_000,
    # )

    burnin_common = get_burnin_choices()

    results = run_analysis(
        data_dir,
        burnin_common,
        repeats=range(8),
    )

    print(results["equilibrium_summary"].to_string(index=False))
    print(results["fit_summary"].to_string(index=False))
    print(results["cost_summary"].to_string(index=False))

    make_all_figures(results, figure_dir, repeat=0)

    return results


if __name__ == "__main__":
    results = main()