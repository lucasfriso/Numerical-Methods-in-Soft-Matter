import numpy as np
import scipy as sp
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.ticker as ticker
from matplotlib.ticker import (
    MultipleLocator,
    MaxNLocator,
    ScalarFormatter,
)
from matplotlib.lines import Line2D
import os
from time import perf_counter
from dataclasses import dataclass
from collections import Counter
from copy import deepcopy
import platform
import pandas as pd
from pathlib import Path
import json

output_dir = "FigEx7"
os.makedirs(output_dir, exist_ok=True)

LENGTHS = (16, 32, 64, 128)
MODES = ("local", "mixed")
SHAPES = ("vertical", "horizontal")

plt.rcParams.update({
    "text.usetex": True,
"text.latex.preamble": r"\usepackage{amsfonts} \usepackage{amsmath}",
    "font.family": "serif",
    "font.size": 14,
    "axes.labelsize": 16,
    "axes.titlesize": 16,
    "legend.fontsize": 12,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12
})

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

@dataclass(frozen=True)
class MoveResult:
    move_type: str
    accepted: bool
    changed: bool
    reason: str = ""


class AdsorbingWalkstate:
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

        if np.any(self.positions[:, 1] < 0):
            raise ValueError("The walk must satisfy y >= 0")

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
    def make_vertical_walk(cls, N):
        """Desorbed-looking initial state."""
        if N < 2:
            raise ValueError("At least two vertices are required")

        positions = np.zeros((N, 2), dtype=np.int64)
        positions[:, 1] = np.arange(N)

        return cls(positions)

    @classmethod
    def make_horizontal_walk(cls, N):
        """Adsorbed-looking initial state."""
        if N < 2:
            raise ValueError("At least two vertices are required")

        positions = np.zeros((N, 2), dtype=np.int64)
        positions[:,0] = np.arange(N)

        return cls(positions)

    def wall_contacts(self):
        """Compute the wall contact."""
        return int(np.count_nonzero(self.positions[:, 1] == 0))

    def radius_of_gyration_components_squared(self):
        """Return components parallel and perpendicular to the wall."""
        center_of_mass = self.positions.mean(axis=0)
        differences = self.positions - center_of_mass

        components = np.mean(differences**2, axis=0)

        rg_parallel_squared = float(components[0])
        rg_perpendicular_squared = float(components[1])

        return rg_parallel_squared, rg_perpendicular_squared

    def radius_of_gyration_squared(self):
        parallel, perpendicular = (
            self.radius_of_gyration_components_squared()
        )

        return parallel + perpendicular

    def try_end_move(self, direction, K, rng):
        """Attempt a move of the free endpoint."""
        if not np.isfinite(K) or K < 0:
            raise ValueError("K must be finite and nonnegative")

        directions = (
            (1, 0), (-1, 0),
            (0, 1), (0, -1),
        )

        if direction not in directions:
            raise ValueError("Direction must be a unit lattice vector")

        endpoint = self.N - 1
        neighbor = self.N - 2

        old_position = self.positions[endpoint].copy()
        candidate = (
                self.positions[neighbor]
                + np.asarray(direction, dtype=np.int64)
        )

        if np.array_equal(candidate, old_position):
            return MoveResult("end", True, False, "no_op")

        if candidate[1] < 0:
            return MoveResult("end", False, False, "wall")

        candidate_site = tuple(candidate)

        if candidate_site in self.occupied:
            return MoveResult("end", False, False, "collision")


        delta_m = (
                int(candidate[1] == 0)
                - int(old_position[1] == 0)
        )

        if delta_m < 0:
            if rng.random() >= np.exp(K * delta_m):
                return MoveResult(
                    "end", False, False, "metropolis"
                )


        self.occupied.remove(tuple(old_position))
        self.positions[endpoint] = candidate
        self.occupied.add(candidate_site)
        self.validate_state()
        return MoveResult("end", True, True)


    def try_corner_flip(self,index,K,rng):
        """Attempt a corner flip move."""
        if not np.isfinite(K) or K < 0:
            raise ValueError("K must be finite and nonnegative")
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

        opposite_corner_candidate = self.positions[index - 1] + self.positions[index + 1] - self.positions[index]

        candidate_site = tuple(opposite_corner_candidate)

        if candidate_site in self.occupied:
            return MoveResult(
                move_type="corner",
                accepted=False,
                changed=False,
                reason="collision",
            )
        if candidate_site[1]<0:
            return MoveResult("corner", False, False, "wall")

        old_site = tuple(self.positions[index])

        delta_m = (
                int(candidate_site[1] == 0)
                - int(old_site[1] == 0)
        )

        if delta_m < 0:
            if rng.random() >= np.exp(K * delta_m):
                return MoveResult(
                    "corner", False, False, "metropolis"
                )

        self.occupied.remove(old_site)
        self.positions[index] = opposite_corner_candidate
        self.occupied.add(candidate_site)
        self.validate_state()
        return MoveResult(move_type="corner",accepted=True,changed=True,)

    def try_pivot(self, pivot, symmetry_index, K, rng):
        """Attempt a pivot move."""
        if not np.isfinite(K) or K < 0:
            raise ValueError("K must be finite and nonnegative")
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

        if np.any(candidate_tail[:, 1] < 0):
            return MoveResult("pivot", False, False, "wall")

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

        delta_m = (
                np.count_nonzero(candidate_tail[:, 1] == 0)
                - np.count_nonzero(tail[:, 1] == 0)
        )

        if delta_m < 0:
            if rng.random() >= np.exp(K * delta_m):
                return MoveResult(
                    "pivot", False, False, "metropolis"
                )

        self.positions[pivot + 1:] = candidate_tail
        self.occupied = {tuple(row) for row in self.positions}
        self.validate_state()
        return MoveResult(
            move_type="pivot",
            accepted=True,
            changed=True,
        )

def attempt_local(walk:AdsorbingWalkstate,K,rng:np.random.Generator)->MoveResult:
    """Attempt a local move."""
    if not np.isfinite(K) or K < 0:
        raise ValueError("K must be finite and nonnegative")
    index = int(rng.integers(1, walk.N))

    if index == walk.N - 1:
        directions = ((1, 0), (-1, 0), (0, 1), (0, -1))
        direction_index = int(rng.integers(len(directions)))
        direction = directions[direction_index]

        return walk.try_end_move(direction,K,rng)

    else:
        return walk.try_corner_flip(index, K, rng)

def attempt_pivot(walk: AdsorbingWalkstate,K,rng: np.random.Generator) -> MoveResult:
    """Attempt a pivot move."""
    if not np.isfinite(K) or K < 0:
        raise ValueError("K must be finite and nonnegative")
    pivot = int(rng.integers(walk.N-1))
    symmetry_index = int(rng.integers(len(PIVOT_SYMMETRIES)))

    return walk.try_pivot(pivot, symmetry_index, K, rng)

N_check = 32
n_check_sweeps = 1_000
rng_check = np.random.default_rng(20261124)
check_rows = []

for K in (0.0, 0.75, 1.50):
    for shape, make_walk in (
        ("vertical", AdsorbingWalkstate.make_vertical_walk),
        ("horizontal", AdsorbingWalkstate.make_horizontal_walk),
    ):
        walk = make_walk(N_check)
        walk.validate_state()

        accepted = Counter()
        changed = Counter()

        for _ in range(n_check_sweeps):
            move = attempt_pivot(walk, K, rng_check)
            if move.accepted:
                walk.validate_state()
                accepted[move.move_type] += 1
                changed[move.move_type] += int(move.changed)

            for _ in range(N_check):
                move = attempt_local(walk, K, rng_check)
                if move.accepted:
                    walk.validate_state()
                    accepted[move.move_type] += 1
                    changed[move.move_type] += int(move.changed)

        for move_type in ("end", "corner", "pivot"):
            check_rows.append({
                "K": K,
                "start": shape,
                "move": move_type,
                "accepted_checked": accepted[move_type],
                "changed_checked": changed[move_type],
            })

validation_summary = pd.DataFrame(check_rows)
print(validation_summary.to_string(index=False))

def attempt_sweep(walk: AdsorbingWalkstate,K, rng: np.random.Generator, mode: str = "mixed") -> list[MoveResult]:
    if mode not in ("mixed", "local"):
        raise ValueError("Mode must be 'mixed', 'local'")
    if not np.isfinite(K) or K < 0:
        raise ValueError("K must be finite and nonnegative")
    result = []
    if mode == "mixed":
        result.append(attempt_pivot(walk,K, rng))
        for i in range(walk.N):
            move = attempt_local(walk,K, rng)
            result.append(move)
        return result

    if mode == "local":
        for _ in range(walk.N):
            move = attempt_local(walk,K, rng)
            result.append(move)
        return result


def run_trajectory(walk: AdsorbingWalkstate,K,rng: np.random.Generator,n_sweeps: int, mode: str = "mixed",snapshot_interval: int = 100)->dict[str, object]:
    if mode not in ("mixed", "local"):
        raise ValueError("Mode must be 'mixed', 'local'")
    if n_sweeps < 0:
        raise ValueError("Number of sweeps must be nonnegative")
    if snapshot_interval <= 0:
        raise ValueError("Snapshot interval must be positive")
    if not np.isfinite(K) or K < 0:
        raise ValueError("K must be finite and nonnegative")

    move_counts = {}

    for move_type in ("end", "corner", "pivot"):
        move_counts[move_type] = {
            "attempted": np.zeros(n_sweeps + 1, dtype=np.int64),
            "accepted": np.zeros(n_sweeps + 1, dtype=np.int64),
            "changed": np.zeros(n_sweeps + 1, dtype=np.int64),
        }

    walk.validate_state()

    rg2 = np.empty(n_sweeps + 1, dtype=float)
    rg2_parallel = np.empty(n_sweeps + 1, dtype=float)
    rg2_perpendicular = np.empty(n_sweeps + 1, dtype=float)
    m=np.empty(n_sweeps + 1, dtype=np.int64)

    parallel, perpendicular = (
        walk.radius_of_gyration_components_squared()
    )

    rg2_parallel[0] = parallel
    rg2_perpendicular[0] = perpendicular
    rg2[0] = parallel + perpendicular
    m[0] = walk.wall_contacts()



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
        "K": float(K),
        "includes_anchor_in_contacts": True,
        "chain_length_convention": "N_vertices",
    }
    metadata["local_attempts_per_sweep"] =walk.N

    metadata["pivot_attempts_per_sweep"] = int(mode == "mixed")

    metadata["move_order"] = (
        "pivot_then_local" if mode == "mixed" else mode
    )

    start_time = perf_counter()

    for i in range(1, n_sweeps + 1):
        results=attempt_sweep(walk,K, rng, mode)
        walk.validate_state()

        parallel, perpendicular = (
            walk.radius_of_gyration_components_squared()
        )
        rg2_parallel[i] = parallel
        rg2_perpendicular[i] = perpendicular
        rg2[i] = parallel + perpendicular
        m[i] = walk.wall_contacts()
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
        "m":m,
        "rg2": rg2,
        "rg2_parallel": rg2_parallel,
        "rg2_perpendicular": rg2_perpendicular,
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
        "rg2_parallel": data["rg2_parallel"],
        "rg2_perpendicular": data["rg2_perpendicular"],
        "m":data["m"],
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
    K_values,
    n_sweeps=20_000,
    snapshot_interval=500,
    batch_seed=20261116,
    lengths=LENGTHS,
    modes=MODES,
):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    repeat_ids = tuple(repeat_ids)

    K_values = tuple(float(K) for K in K_values)

    for K in K_values:
        if not np.isfinite(K) or K < 0:
            raise ValueError("K must be finite and nonnegative")

    settings = {
        "lengths": list(lengths),
        "modes": list(modes),
        "shapes": list(SHAPES),
        "K_values": list(K_values),
        "repeat_ids": list(repeat_ids),
        "n_sweeps": n_sweeps,
        "snapshot_interval": snapshot_interval,
        "batch_seed": batch_seed,
    }

    settings_path = directory / "settings.json"

    if settings_path.exists():
        with settings_path.open("r") as file:
            saved_settings = json.load(file)

        if saved_settings != settings:
            raise ValueError(
                "Batch settings differ from the existing settings.json. "
                "Use a separate directory for a different batch."
            )
    else:
        with settings_path.open("x") as file:
            json.dump(settings, file, indent=2)

    initializers = {
        "vertical": AdsorbingWalkstate.make_vertical_walk,
        "horizontal": AdsorbingWalkstate.make_horizontal_walk,
    }

    for N in lengths:
        for k_index, K in enumerate(K_values):
            for mode in modes:
                mode_index = MODES.index(mode)
                for shape_index, shape in enumerate(SHAPES):
                    for repeat in repeat_ids:
                        name = (
                            f"N{N}_K{k_index:03d}_{mode}_{shape}_rep{repeat:02d}"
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
                                or metadata["K"] != K
                                or metadata["K_index"] != k_index
                                or metadata["root_seed"] != batch_seed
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
                            k_index,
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
                            walk=walk,
                            rng=rng,
                            K=K,
                            n_sweeps=n_sweeps,
                            mode=mode,
                            snapshot_interval=snapshot_interval,
                        )

                        data["metadata"].update({
                            "initial_shape": shape,
                            "K": float(K),
                            "K_index": k_index,
                            "repeat": repeat,
                            "root_seed": batch_seed,
                            "seed_entropy": entropy,
                        })

                        save_trajectory(data, directory, name)
                        print(f"Saved: {name}")


def extend_batch(
    source_dir,
    extended_dir,
    n_extra=5_000,
    repeat_ids=None,
    groups=None,
):
    source_dir = Path(source_dir)
    extended_dir = Path(extended_dir)

    if source_dir.resolve() == extended_dir.resolve():
        raise ValueError("Source and destination must be different")

    if (
        isinstance(n_extra, (bool, np.bool_))
        or not isinstance(n_extra, (int, np.integer))
        or n_extra <= 0
    ):
        raise ValueError("n_extra must be a positive integer")

    n_extra = int(n_extra)

    with (source_dir / "settings.json").open("r") as file:
        settings = json.load(file)

    repeat_ids = tuple(
        settings["repeat_ids"]
        if repeat_ids is None
        else repeat_ids
    )

    if not repeat_ids or len(set(repeat_ids)) != len(repeat_ids):
        raise ValueError("Provide a nonempty set of distinct repeat IDs")

    if not set(repeat_ids).issubset(settings["repeat_ids"]):
        raise ValueError("Requested repeats are absent from source settings")

    if groups is not None:
        groups = set(groups)

    lengths = settings["lengths"]
    modes = settings["modes"]
    shapes = settings["shapes"]
    K_values = settings["K_values"]

    old_sweeps = settings["n_sweeps"]
    final_sweeps = old_sweeps + n_extra

    observables = (
        "m",
        "rg2",
        "rg2_parallel",
        "rg2_perpendicular",
    )

    count_fields = [
        f"{move}_{count}"
        for move in ("end", "corner", "pivot")
        for count in ("attempted", "accepted", "changed")
    ]

    # Save settings describing the complete extended trajectories.
    extended_dir.mkdir(parents=True, exist_ok=True)

    extended_settings = deepcopy(settings)
    extended_settings["n_sweeps"] = final_sweeps
    extended_settings["repeat_ids"] = list(repeat_ids)

    settings_path = extended_dir / "settings.json"

    if settings_path.exists():
        with settings_path.open("r") as file:
            existing_settings = json.load(file)

        if existing_settings != extended_settings:
            raise ValueError(
                "Destination batch settings differ. "
                "Use a different destination directory."
            )
    else:
        with settings_path.open("x") as file:
            json.dump(extended_settings, file, indent=2)

    total_runs = (
        len(lengths)
        * len(K_values)
        * len(modes)
        * len(shapes)
        * len(repeat_ids)
    )
    if groups is not None:
        total_runs = len(groups) * len(shapes) * len(repeat_ids)
    completed = 0

    def check_saved_run(arrays, info, expected, name):
        """Check run identity and measurement-array lengths."""
        for field, value in expected.items():
            if info["metadata"].get(field) != value:
                raise ValueError(
                    f"{name}: metadata mismatch for {field}"
                )

        size = expected["n_sweeps"] + 1

        if not np.array_equal(arrays["sweep"], np.arange(size)):
            raise ValueError(f"{name}: incorrect sweep indices")

        for field in (*observables, *count_fields):
            if arrays[field].shape != (size,):
                raise ValueError(
                    f"{name}: incorrect length for {field}"
                )

        if not np.allclose(
            arrays["rg2"],
            arrays["rg2_parallel"] + arrays["rg2_perpendicular"],
        ):
            raise ValueError(f"{name}: inconsistent gyration components")

    for N in lengths:
        for k_index, K in enumerate(K_values):
            for mode in modes:
                if groups is not None and (N, k_index, mode) not in groups:
                    continue
                for shape in shapes:
                    for repeat in repeat_ids:
                        name = (
                            f"N{N}_K{k_index:03d}_{mode}_"
                            f"{shape}_rep{repeat:02d}"
                        )

                        source_npz = source_dir / f"{name}.npz"
                        source_json = source_dir / f"{name}.json"

                        target_npz = extended_dir / f"{name}.npz"
                        target_json = extended_dir / f"{name}.json"

                        with np.load(
                            source_npz, allow_pickle=False
                        ) as saved:
                            old_arrays = {
                                key: saved[key].copy()
                                for key in saved.files
                            }

                        with source_json.open("r") as file:
                            old_info = json.load(file)

                        expected = {
                            "N": N,
                            "K": K,
                            "K_index": k_index,
                            "mode": mode,
                            "initial_shape": shape,
                            "repeat": repeat,
                            "n_sweeps": old_sweeps,
                        }

                        check_saved_run(
                            old_arrays, old_info, expected, name
                        )

                        # Skip complete, matching extended runs.
                        if target_npz.exists() and target_json.exists():
                            with np.load(
                                target_npz, allow_pickle=False
                            ) as saved:
                                existing_arrays = {
                                    key: saved[key].copy()
                                    for key in saved.files
                                }

                            with target_json.open("r") as file:
                                existing_info = json.load(file)

                            expected_extended = {
                                **expected,
                                "n_sweeps": final_sweeps,
                            }

                            check_saved_run(
                                existing_arrays,
                                existing_info,
                                expected_extended,
                                name,
                            )

                            for field in (*observables, *count_fields):
                                if not np.array_equal(
                                    existing_arrays[field][:old_sweeps + 1],
                                    old_arrays[field],
                                ):
                                    raise ValueError(
                                        f"{name}: original data do not match"
                                    )

                            completed += 1
                            print(
                                f"[{completed}/{total_runs}] "
                                f"Already saved: {name}"
                            )
                            continue

                        if target_npz.exists() or target_json.exists():
                            raise RuntimeError(
                                f"Incomplete output pair: {name}"
                            )

                        # Restore the old final state and random stream.
                        metadata = old_info["metadata"]

                        walk = AdsorbingWalkstate(
                            old_arrays["final_positions"]
                        )
                        walk.validate_state()

                        if metadata["bit_generator"] != "PCG64":
                            raise ValueError(f"Expected PCG64: {name}")

                        rng = np.random.Generator(np.random.PCG64())
                        rng.bit_generator.state = deepcopy(
                            metadata["final_rng_state"]
                        )

                        # Check the restored state BEFORE advancing it.
                        parallel, perpendicular = (
                            walk.radius_of_gyration_components_squared()
                        )

                        restored = {
                            "m": walk.wall_contacts(),
                            "rg2": parallel + perpendicular,
                            "rg2_parallel": parallel,
                            "rg2_perpendicular": perpendicular,
                        }

                        for field in observables:
                            if not np.isclose(
                                restored[field],
                                old_arrays[field][-1],
                            ):
                                raise ValueError(
                                    f"{name}: restored state disagrees "
                                    f"with final {field}"
                                )

                        extension = run_trajectory(
                            walk=walk,
                            K=metadata["K"],
                            rng=rng,
                            n_sweeps=n_extra,
                            mode=mode,
                            snapshot_interval=metadata[
                                "snapshot_interval"
                            ],
                        )

                        # Extension index zero duplicates the old endpoint.
                        for field in observables:
                            assert np.isclose(
                                extension[field][0],
                                old_arrays[field][-1],
                            )

                        combined = old_arrays.copy()

                        combined["sweep"] = np.concatenate([
                            old_arrays["sweep"],
                            old_sweeps + extension["sweep"][1:],
                        ])

                        for field in observables:
                            combined[field] = np.concatenate([
                                old_arrays[field],
                                extension[field][1:],
                            ])

                        for move, counts in extension["move_counts"].items():
                            for count, values in counts.items():
                                field = f"{move}_{count}"
                                combined[field] = np.concatenate([
                                    old_arrays[field],
                                    values[1:],
                                ])

                        extra_snapshots = sorted(
                            sweep
                            for sweep in extension["snapshots"]
                            if sweep > 0
                        )

                        combined["snapshot_sweeps"] = np.concatenate([
                            old_arrays["snapshot_sweeps"],
                            old_sweeps + np.asarray(
                                extra_snapshots, dtype=np.int64
                            ),
                        ])

                        combined["snapshot_positions"] = np.concatenate([
                            old_arrays["snapshot_positions"],
                            np.stack([
                                extension["snapshots"][sweep]
                                for sweep in extra_snapshots
                            ]),
                        ], axis=0)

                        combined["final_positions"] = (
                            extension["final_positions"].copy()
                        )

                        # Preserve original metadata; update continuation data.
                        new_info = deepcopy(old_info)
                        new_metadata = new_info["metadata"]

                        new_metadata["n_sweeps"] = final_sweeps
                        new_metadata["final_rng_state"] = deepcopy(
                            extension["metadata"]["final_rng_state"]
                        )
                        new_metadata.setdefault("extensions", []).append({
                            "from_sweep": old_sweeps,
                            "additional_sweeps": n_extra,
                            "to_sweep": final_sweeps,
                        })

                        elapsed = (
                            old_info["timing"]["elapsed_seconds"]
                            + extension["timing"]["elapsed_seconds"]
                        )

                        new_info["timing"]["elapsed_seconds"] = elapsed
                        new_info["timing"]["seconds_per_sweep"] = (
                            elapsed / final_sweeps
                        )

                        expected_extended = {
                            **expected,
                            "n_sweeps": final_sweeps,
                        }

                        check_saved_run(
                            combined,
                            new_info,
                            expected_extended,
                            name,
                        )

                        for field in (*observables, *count_fields):
                            assert np.array_equal(
                                combined[field][:old_sweeps + 1],
                                old_arrays[field],
                            )

                        assert walk.wall_contacts() == combined["m"][-1]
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
                            f"{old_sweeps} -> {final_sweeps} sweeps"
                        )





def load_batch(directory):
    directory = Path(directory)

    # 1. Read the settings that describe the batch.
    with (directory / "settings.json").open("r") as file:
        settings = json.load(file)

    series = {}
    run_info = {}

    # 2. Visit every expected combination.
    for N in settings["lengths"]:
        for k_index, K in enumerate(settings["K_values"]):
            for mode in settings["modes"]:
                for shape in settings["shapes"]:
                    for repeat in settings["repeat_ids"]:

                        name = (
                            f"N{N}_K{k_index:03d}_{mode}_"
                            f"{shape}_rep{repeat:02d}"
                        )

                        npz_path = directory / f"{name}.npz"
                        json_path = directory / f"{name}.json"

                        # 3. Load metadata and numerical arrays.
                        with json_path.open("r") as file:
                            info = json.load(file)

                        with np.load(
                            npz_path,
                            allow_pickle=False,
                        ) as saved:
                            arrays = {
                                field: saved[field].copy()
                                for field in saved.files
                            }

                        # 4. Check that the metadata matches this run.
                        expected = {
                            "N": N,
                            "K": K,
                            "K_index": k_index,
                            "mode": mode,
                            "initial_shape": shape,
                            "repeat": repeat,
                            "n_sweeps": settings["n_sweeps"],
                        }

                        for field, value in expected.items():
                            if info["metadata"].get(field) != value:
                                raise ValueError(
                                    f"{name}: incorrect metadata "
                                    f"for {field}"
                                )

                        # 5. Check measurement indices and observables.
                        n_samples = settings["n_sweeps"] + 1

                        if not np.array_equal(
                            arrays["sweep"],
                            np.arange(n_samples),
                        ):
                            raise ValueError(
                                f"{name}: incorrect sweep indices"
                            )

                        for field in (
                            "m",
                            "rg2",
                            "rg2_parallel",
                            "rg2_perpendicular",
                        ):
                            if (
                                arrays[field].shape != (n_samples,)
                                or not np.isfinite(arrays[field]).all()
                            ):
                                raise ValueError(
                                    f"{name}: invalid {field} array"
                                )

                        if not np.all(
                            (arrays["m"] >= 1)
                            & (arrays["m"] <= N)
                        ):
                            raise ValueError(
                                f"{name}: invalid contact count"
                            )

                        if not np.allclose(
                            arrays["rg2"],
                            arrays["rg2_parallel"]
                            + arrays["rg2_perpendicular"],
                        ):
                            raise ValueError(
                                f"{name}: inconsistent gyration components"
                            )

                        # 6. Store this run.
                        key = (N, k_index, mode, shape, repeat)

                        series[key] = arrays
                        run_info[key] = info

    return series, run_info, settings


def overlay_extensions(series, run_info, directory, groups):
    """Load selected extended trajectories over an already loaded batch."""
    directory = Path(directory)
    groups = set(groups)

    available_groups = {key[:3] for key in series}
    if not groups <= available_groups:
        raise ValueError("Some requested groups are absent from the base batch")

    observable_names = (
        "m",
        "rg2",
        "rg2_parallel",
        "rg2_perpendicular",
    )

    count_names = tuple(
        f"{move}_{count}"
        for move in ("end", "corner", "pivot")
        for count in ("attempted", "accepted", "changed")
    )

    # Collect replacements before changing the loaded batch.
    replacements = {}

    for key, old_arrays in series.items():
        N, k_index, mode, shape, repeat = key

        if (N, k_index, mode) not in groups:
            continue

        name = (
            f"N{N}_K{k_index:03d}_{mode}_{shape}_rep{repeat:02d}"
        )

        with (directory / f"{name}.npz").open("rb") as file:
            with np.load(file, allow_pickle=False) as saved:
                arrays = {
                    field: saved[field].copy()
                    for field in saved.files
                }

        with (directory / f"{name}.json").open() as file:
            info = json.load(file)

        metadata = info["metadata"]
        old_metadata = run_info[key]["metadata"]

        # Check that this is the same simulation.
        for field in (
            "N", "K", "K_index", "mode",
            "initial_shape", "repeat", "root_seed",
        ):
            if metadata[field] != old_metadata[field]:
                raise ValueError(f"Metadata mismatch: {name}, {field}")

        old_length = len(old_arrays["sweep"])
        n_sweeps = metadata["n_sweeps"]

        if n_sweeps <= int(old_arrays["sweep"][-1]):
            raise ValueError(f"Trajectory was not extended: {name}")

        if not np.array_equal(
            arrays["sweep"], np.arange(n_sweeps + 1)
        ):
            raise ValueError(f"Invalid sweep array: {name}")

        # The original measurements and move counts must be preserved.
        for field in ("sweep",) + observable_names + count_names:
            values = arrays[field]

            if values.shape != (n_sweeps + 1,):
                raise ValueError(f"Invalid array length: {name}, {field}")

            if not np.all(np.isfinite(values)):
                raise ValueError(f"Nonfinite values: {name}, {field}")

            if not np.array_equal(
                values[:old_length], old_arrays[field]
            ):
                raise ValueError(f"Original data changed: {name}, {field}")

        if np.any((arrays["m"] < 1) | (arrays["m"] > N)):
            raise ValueError(f"Invalid contact count: {name}")

        if not np.allclose(
            arrays["rg2"],
            arrays["rg2_parallel"] + arrays["rg2_perpendicular"],
        ):
            raise ValueError(f"Inconsistent gyration components: {name}")

        replacements[key] = (arrays, info)

    for key, (arrays, info) in replacements.items():
        series[key] = arrays
        run_info[key] = info

    print(f"Loaded {len(replacements)} extended trajectories")
    return series, run_info

def summarize_relaxation(series, settings):
    rows = []

    for key, data in sorted(series.items()):
        N, k_index, mode, shape, repeat = key

        K = float(settings["K_values"][k_index])

        sweeps = data["sweep"]
        final_sweep = int(sweeps[-1])

        # Exclude the cutoff sweep, consistently with our burn-in convention.
        half_mask = sweeps > 0.5 * final_sweep
        quarter_mask = sweeps > 0.75 * final_sweep

        if not half_mask.any() or not quarter_mask.any():
            raise ValueError(
                f"Trajectory too short for interval comparison: {key}"
            )

        rows.append({
            "N": N,
            "K_index": k_index,
            "K": K,
            "mode": mode,
            "shape": shape,
            "repeat": repeat,

            "n_half": int(half_mask.sum()),
            "n_quarter": int(quarter_mask.sum()),

            "mean_m_half": float(
                data["m"][half_mask].mean()
            ),
            "mean_m_quarter": float(
                data["m"][quarter_mask].mean()
            ),

            "mean_rg2_half": float(
                data["rg2"][half_mask].mean()
            ),
            "mean_rg2_quarter": float(
                data["rg2"][quarter_mask].mean()
            ),
        })

    return pd.DataFrame(rows)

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
    n = len(centered)

    if np.all(centered == 0):
        raise ValueError("The series has zero variance; normalized ACF is undefined")

    # Zero-padding prevents correlations from wrapping around the endpoints.
    fft_size = 1 << (2 * n - 1).bit_length()
    spectrum = np.fft.rfft(centered, n=fft_size)
    sums = np.fft.irfft(spectrum * spectrum.conj(), n=fft_size)[:max_lag + 1]

    # At lag k, the original estimator averages over n - k pairs.
    C = sums / (n - np.arange(max_lag + 1))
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


def plot_initial_relaxation(
    series,
    settings,
    N,
    k_index,
    observable="m",
    repeat=0,
):
    labels = {
        "m": r"Wall contacts $m$",
        "rg2": r"$R_g^2$",
        "rg2_parallel": r"R_g2 parallel",
        "rg2_perpendicular": r"R_g2 perpendicular",
    }

    if observable not in labels:
        raise ValueError("Observable must be 'm', 'rg2', 'rg2_parallel' or 'rg2_perpendicular'")

    K = settings["K_values"][k_index]
    plot_modes = settings["modes"]

    fig, axes = plt.subplots(
        len(plot_modes), 1,
        figsize=(10, 6),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    axes = np.atleast_1d(axes)

    for ax, mode in zip(axes, plot_modes):
        for shape, color in (
            ("vertical", "tab:blue"),
            ("horizontal", "tab:orange"),
        ):
            key = (N, k_index, mode, shape, repeat)
            data = series[key]

            ax.plot(
                data["sweep"],
                data[observable],
                color=color,
                linewidth=0.8,
                alpha=0.8,
                label=shape,
            )

        ax.set_title(mode.capitalize())
        ax.set_ylabel(labels[observable])
        ax.grid(alpha=0.2)
        ax.legend()

    axes[-1].set_xlabel("Monte Carlo time (sweeps)")

    fig.suptitle(
        f"Initial relaxation: N={N}, K={K:g}, repeat={repeat}"
    )

    plt.savefig(os.path.join(output_dir, f"Coarse_scan_{observable}_{N}_{K}_{repeat}.pdf"), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, f"Coarse_scan_{observable}_{N}_{K}_{repeat}.png"), dpi=300, bbox_inches='tight')
    return fig, axes



def plot_acf_comparison(
    acf_results,
    settings,
    N,
    k_index,
    observable="m",
    lag_limit=None,
):
    fig, axes = plt.subplots(
        1, 2,
        figsize=(11, 4),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    axes = axes[0]

    colors = {"local": "tab:blue", "mixed": "tab:orange"}

    for ax, shape in zip(axes, ("vertical", "horizontal")):
        plotted = False

        for mode in ("local", "mixed"):
            for repeat in settings["repeat_ids"]:
                key = (N, k_index, mode, shape, repeat, observable)
                result = acf_results.get(key)

                if result is None:
                    continue

                lag = result["lag"]
                mask = (
                    np.ones(len(lag), dtype=bool)
                    if lag_limit is None
                    else lag <= lag_limit
                )

                ax.plot(
                    lag[mask],
                    result["rho"][mask],
                    color=colors[mode],
                    linestyle="-" if repeat % 2 == 0 else "--",
                    linewidth=1,
                    alpha=0.8,
                    label=f"{mode}, repeat {repeat}",
                )
                plotted = True

        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_title(f"{shape.capitalize()} start")
        ax.set_xlabel("Lag (sweeps)")
        ax.grid(alpha=0.2)

        if plotted:
            ax.legend(fontsize=8)
        else:
            ax.text(
                0.5, 0.5,
                "No ACF available",
                transform=ax.transAxes,
                ha="center",
            )

    axes[0].set_ylabel(r"$\widehat{\rho}(k)$")

    K = settings["K_values"][k_index]
    fig.suptitle(
        f"Autocorrelation of {observable}: N={N}, K={K:g}"
    )
    fig.tight_layout()

    return fig, axes

"""
COARSE SIMULATION
K_values = np.linspace(0.0, 2.0, 9)

simulate_batch(
    directory=Path("adsorption_coarse_01"),
    repeat_ids=range(2),
    K_values=K_values,
    n_sweeps=5_000,
    snapshot_interval=250,
    batch_seed=20261118,
)


series, run_info, settings = load_batch(
    "adsorption_coarse_01"
)

print(f"Loaded {len(series)} runs.")
"""

directory_48 = Path("adsorption_N48_30k")
K_values = np.linspace(0.0, 2.0, 9)

simulate_batch(
    directory=directory_48,
    repeat_ids=range(2),
    K_values=K_values,
    n_sweeps=30_000,
    snapshot_interval=250,
    batch_seed=20261118,
    lengths=(48,),
)

series_48, run_info_48, settings_48 = load_batch(directory_48)
print(f"Loaded {len(series_48)} trajectories for N=48")



extend_batch(
    source_dir="adsorption_coarse_01",
    extended_dir="adsorption_coarse_01_extended",
    n_extra=5_000,
)

series, run_info, settings = load_batch(
    "adsorption_coarse_01_extended"
)

print(len(series))                         # 288
print(settings["n_sweeps"])                # 10000
print(len(next(iter(series.values()))["m"]))  # 10001

relaxation_summary = summarize_relaxation(
    series, settings
)


# Load the complete original batch.
series, run_info, settings = load_batch(
    "adsorption_coarse_01_extended"
)

extension_groups = {
    (64, k_index, "mixed")
    for k_index in (4, 5, 6)
} | {
    (128, k_index, "mixed")
    for k_index in (3, 4, 5, 6, 7, 8)
}

# Replace only the selected trajectories.
series, run_info = overlay_extensions(
    series,
    run_info,
    directory="adsorption_selected_20k",
    groups=extension_groups,
)

K_fine_16 = [0.65, 0.70, 0.80, 0.85, 0.90, 0.95]
directory_fine_16 = Path("adsorption_N16_fine_30k")

simulate_batch(
    directory=directory_fine_16,
    repeat_ids=settings["repeat_ids"],
    K_values=K_fine_16,
    n_sweeps=30_000,
    snapshot_interval=250,
    batch_seed=20261123,
    lengths=(16,),
)

series_fine_16, run_info_fine_16, settings_fine_16 = load_batch(
    directory_fine_16
)

print(f"Loaded {len(series_fine_16)} fine-grid trajectories")  # expected: 48

directory_fine_32 = Path("adsorption_N32_fine_mixed_70k")

simulate_batch(
    directory=directory_fine_32,
    repeat_ids=settings_fine_16["repeat_ids"],
    K_values=settings_fine_16["K_values"],
    n_sweeps=70_000,
    snapshot_interval=250,
    batch_seed=settings_fine_16["batch_seed"],
    lengths=(32,),
    modes=("mixed",),
)

series_fine_32, run_info_fine_32, settings_fine_32 = load_batch(directory_fine_32)
print(f"Loaded {len(series_fine_32)} trajectories")  # expected: 24

directory_fine_48 = Path("adsorption_N48_fine_mixed_70k")

simulate_batch(
    directory=directory_fine_48,
    repeat_ids=settings_fine_32["repeat_ids"],
    K_values=settings_fine_32["K_values"],
    n_sweeps=70_000,
    snapshot_interval=250,
    batch_seed=settings_fine_32["batch_seed"],
    lengths=(48,),
    modes=("mixed",),
)
groups_48_peak = {(48, i, "mixed") for i in (2, 3, 4)}  # K = 0.80, 0.85, 0.90



series_fine_48, run_info_fine_48, settings_fine_48 = load_batch(directory_fine_48)
print(f"Loaded {len(series_fine_48)} trajectories")  # expected: 24

extend_batch(
    source_dir="adsorption_N48_fine_mixed_70k",
    extended_dir="adsorption_N48_fine_peak_150k",
    n_extra=80_000,
    groups=groups_48_peak,
)

series_fine_48, run_info_fine_48 = overlay_extensions(
    series_fine_48,
    run_info_fine_48,
    directory="adsorption_N48_fine_peak_150k",
    groups=groups_48_peak,
)


burnin_rg2 = {}
burnin_fine_rg2 = {}
#N=16
burnin_rg2[(16,0, "local")] = 2000
burnin_rg2[(16,0, "mixed")] = 1000
burnin_rg2[(16,1, "local")] = 2000
burnin_rg2[(16,1, "mixed")] = 1000
burnin_rg2[(16,2, "local")] = 2000
burnin_rg2[(16,2, "mixed")] = 1000
burnin_rg2[(16,3, "local")] = 2500
burnin_rg2[(16,3, "mixed")] = 1000
burnin_rg2[(16,4, "local")] = 2500
burnin_rg2[(16,4, "mixed")] = 2000
burnin_rg2[(16,5, "local")] = None
burnin_rg2[(16,5, "mixed")] = 3500
burnin_rg2[(16,6, "local")] = None
burnin_rg2[(16,6, "mixed")] = 2500
burnin_rg2[(16,7, "local")] = None
burnin_rg2[(16,7, "mixed")] = 3000
burnin_rg2[(16,8, "local")] = None
burnin_rg2[(16,8, "mixed")] = 4500

#N=16 FINE

burnin_fine_rg2[(16,0, "local")] = None
burnin_fine_rg2[(16,0, "mixed")] = 5000
burnin_fine_rg2[(16,1, "local")] = None
burnin_fine_rg2[(16,1, "mixed")] = 5000
burnin_fine_rg2[(16,2, "local")] =None
burnin_fine_rg2[(16,2, "mixed")] = 5000
burnin_fine_rg2[(16,3, "local")] = None
burnin_fine_rg2[(16,3, "mixed")] = 5000
burnin_fine_rg2[(16,4, "local")] = None
burnin_fine_rg2[(16,4, "mixed")] = 10000
burnin_fine_rg2[(16,5, "local")] = None
burnin_fine_rg2[(16,5, "mixed")] = 15000

#N=32
burnin_rg2[(32,0, "local")] = 3000
burnin_rg2[(32,0, "mixed")] = 1000
burnin_rg2[(32,1, "local")] = 4000
burnin_rg2[(32,1, "mixed")] = 1000
burnin_rg2[(32,2, "local")] = 2500
burnin_rg2[(32,2, "mixed")] = 2000
burnin_rg2[(32,3, "local")] = None
burnin_rg2[(32,3, "mixed")] = 2000
burnin_rg2[(32,4, "local")] = None
burnin_rg2[(32,4, "mixed")] = 4500
burnin_rg2[(32,5, "local")] = None
burnin_rg2[(32,5, "mixed")] = 4000
burnin_rg2[(32,6, "local")] = None
burnin_rg2[(32,6, "mixed")] = 4000
burnin_rg2[(32,7, "local")] = None
burnin_rg2[(32,7, "mixed")] = 3000
burnin_rg2[(32,8, "local")] = None
burnin_rg2[(32,8, "mixed")] = 4500
#N=32 FINE
burnin_fine_rg2[(32, 0, "mixed")] = 10000
burnin_fine_rg2[(32, 1, "mixed")] = 15000
burnin_fine_rg2[(32, 2, "mixed")] = 17000
burnin_fine_rg2[(32, 3, "mixed")] = 25000
burnin_fine_rg2[(32, 4, "mixed")] = 25000
burnin_fine_rg2[(32, 5, "mixed")] = 30000

#N=48
burnin_rg2[(48,0, "local")] = 5000
burnin_rg2[(48,0, "mixed")] = 1000
burnin_rg2[(48,1, "local")] = 5000
burnin_rg2[(48,1, "mixed")] = 1000
burnin_rg2[(48,2, "local")] = 1000
burnin_rg2[(48,2, "mixed")] = 5000
burnin_rg2[(48,3, "local")] = None
burnin_rg2[(48,3, "mixed")] = 10000
burnin_rg2[(48,4, "local")] = None
burnin_rg2[(48,4, "mixed")] = 15000
burnin_rg2[(48,5, "local")] = None
burnin_rg2[(48,5, "mixed")] = 60000
burnin_rg2[(48,6, "local")] = None
burnin_rg2[(48,6, "mixed")] = 22000
burnin_rg2[(48,7, "local")] = None
burnin_rg2[(48,7, "mixed")] = 15000
burnin_rg2[(48,8, "local")] = None
burnin_rg2[(48,8, "mixed")] = 65000
#N=48 FINE
burnin_fine_rg2[(48, 0, "mixed")] = 10000
burnin_fine_rg2[(48, 1, "mixed")] = 25000
burnin_fine_rg2[(48, 2, "mixed")] = 25000
burnin_fine_rg2[(48, 3, "mixed")] = 45000
burnin_fine_rg2[(48, 4, "mixed")] = 25000
burnin_fine_rg2[(48, 5, "mixed")] = 45000


#N=64
burnin_rg2[(64,0, "local")] = 4000
burnin_rg2[(64,0, "mixed")] = 1000
burnin_rg2[(64,1, "local")] = 4500
burnin_rg2[(64,1, "mixed")] = 1000
burnin_rg2[(64,2, "local")] = 6000
burnin_rg2[(64,2, "mixed")] = 2000
burnin_rg2[(64,3, "local")] = 6000
burnin_rg2[(64,3, "mixed")] = 2000
burnin_rg2[(64,4, "local")] = None
burnin_rg2[(64,4, "mixed")] = 12500
burnin_rg2[(64,5, "local")] = None
burnin_rg2[(64,5, "mixed")] = 45000
burnin_rg2[(64,6, "local")] = None
burnin_rg2[(64,6, "mixed")] = 45000
burnin_rg2[(64,7, "local")] = None
burnin_rg2[(64,7, "mixed")] = 4000
burnin_rg2[(64,8, "local")] = None
burnin_rg2[(64,8, "mixed")] = 4500
#N=64 FINE
burnin_fine_rg2[(64, 0, "mixed")] = 20000
burnin_fine_rg2[(64, 1, "mixed")] = 20000
burnin_fine_rg2[(64, 2, "mixed")] = 20000
burnin_fine_rg2[(64, 3, "mixed")] = 40000
burnin_fine_rg2[(64, 4, "mixed")] = 40000
burnin_fine_rg2[(64, 5, "mixed")] = 80000


#N=128
burnin_rg2[(128,0, "local")] = None
burnin_rg2[(128,0, "mixed")] = 1000
burnin_rg2[(128,1, "local")] = None
burnin_rg2[(128,1, "mixed")] = 2000
burnin_rg2[(128,2, "local")] = None
burnin_rg2[(128,2, "mixed")] = 2000
burnin_rg2[(128,3, "local")] = None
burnin_rg2[(128,3, "mixed")] = 2000
burnin_rg2[(128,4, "local")] = None
burnin_rg2[(128,4, "mixed")] = None
burnin_rg2[(128,5, "local")] = None
burnin_rg2[(128,5, "mixed")] = None
burnin_rg2[(128,6, "local")] = None
burnin_rg2[(128,6, "mixed")] = None
burnin_rg2[(128,7, "local")] = None
burnin_rg2[(128,7, "mixed")] = None
burnin_rg2[(128,8, "local")] = None
burnin_rg2[(128,8, "mixed")] = None

burnin_rg2_parallel = {}
burnin_fine_rg2_parallel = {}
#N=16
burnin_rg2_parallel[(16,0, "local")] = 500
burnin_rg2_parallel[(16,0, "mixed")] = 500
burnin_rg2_parallel[(16,1, "local")] = 1000
burnin_rg2_parallel[(16,1, "mixed")] = 1000
burnin_rg2_parallel[(16,2, "local")] = 2000
burnin_rg2_parallel[(16,2, "mixed")] = 1000
burnin_rg2_parallel[(16,3, "local")] = 2500
burnin_rg2_parallel[(16,3, "mixed")] = 2000
burnin_rg2_parallel[(16,4, "local")] = 2500
burnin_rg2_parallel[(16,4, "mixed")] = 2000
burnin_rg2_parallel[(16,5, "local")] = None
burnin_rg2_parallel[(16,5, "mixed")] = 2000
burnin_rg2_parallel[(16,6, "local")] = None
burnin_rg2_parallel[(16,6, "mixed")] = 2500
burnin_rg2_parallel[(16,7, "local")] = None
burnin_rg2_parallel[(16,7, "mixed")] = 3000
burnin_rg2_parallel[(16,8, "local")] = None
burnin_rg2_parallel[(16,8, "mixed")] = 3000

#N=16 FINE

burnin_fine_rg2_parallel[(16,0, "local")] = None
burnin_fine_rg2_parallel[(16,0, "mixed")] = 5000
burnin_fine_rg2_parallel[(16,1, "local")] = None
burnin_fine_rg2_parallel[(16,1, "mixed")] = 5000
burnin_fine_rg2_parallel[(16,2, "local")] = None
burnin_fine_rg2_parallel[(16,2, "mixed")] = 10000
burnin_fine_rg2_parallel[(16,3, "local")] = None
burnin_fine_rg2_parallel[(16,3, "mixed")] = 10000
burnin_fine_rg2_parallel[(16,4, "local")] = None
burnin_fine_rg2_parallel[(16,4, "mixed")] = 10000
burnin_fine_rg2_parallel[(16,5, "local")] = None
burnin_fine_rg2_parallel[(16,5, "mixed")] = 15000


#N=32
burnin_rg2_parallel[(32,0, "local")] = None
burnin_rg2_parallel[(32,0, "mixed")] = 1000
burnin_rg2_parallel[(32,1, "local")] = None
burnin_rg2_parallel[(32,1, "mixed")] = 1000
burnin_rg2_parallel[(32,2, "local")] = None
burnin_rg2_parallel[(32,2, "mixed")] = 1000
burnin_rg2_parallel[(32,3, "local")] = None
burnin_rg2_parallel[(32,3, "mixed")] = 2000
burnin_rg2_parallel[(32,4, "local")] = None
burnin_rg2_parallel[(32,4, "mixed")] = 2000
burnin_rg2_parallel[(32,5, "local")] = None
burnin_rg2_parallel[(32,5, "mixed")] = 2000
burnin_rg2_parallel[(32,6, "local")] = None
burnin_rg2_parallel[(32,6, "mixed")] = 2000
burnin_rg2_parallel[(32,7, "local")] = None
burnin_rg2_parallel[(32,7, "mixed")] = 2500
burnin_rg2_parallel[(32,8, "local")] = None
burnin_rg2_parallel[(32,8, "mixed")] = 4500
#N=32
burnin_fine_rg2_parallel[(32, 0, "mixed")] = 10000
burnin_fine_rg2_parallel[(32, 1, "mixed")] = 15000
burnin_fine_rg2_parallel[(32, 2, "mixed")] = 20000
burnin_fine_rg2_parallel[(32, 3, "mixed")] =25000
burnin_fine_rg2_parallel[(32, 4, "mixed")] = 25000
burnin_fine_rg2_parallel[(32, 5, "mixed")] = 25000

#N=48
burnin_rg2_parallel[(48,0, "local")] = None
burnin_rg2_parallel[(48,0, "mixed")] = 2500
burnin_rg2_parallel[(48,1, "local")] = None
burnin_rg2_parallel[(48,1, "mixed")] = 2500
burnin_rg2_parallel[(48,2, "local")] = None
burnin_rg2_parallel[(48,2, "mixed")] = 5000
burnin_rg2_parallel[(48,3, "local")] = None
burnin_rg2_parallel[(48,3, "mixed")] = 12000
burnin_rg2_parallel[(48,4, "local")] = None
burnin_rg2_parallel[(48,4, "mixed")] = 12000
burnin_rg2_parallel[(48,5, "local")] = None
burnin_rg2_parallel[(48,5, "mixed")] = 65000
burnin_rg2_parallel[(48,6, "local")] = None
burnin_rg2_parallel[(48,6, "mixed")] = 22000
burnin_rg2_parallel[(48,7, "local")] = None
burnin_rg2_parallel[(48,7, "mixed")] = 15000
burnin_rg2_parallel[(48,8, "local")] = None
burnin_rg2_parallel[(48,8, "mixed")] = 65000
#N=48 FINE
burnin_fine_rg2_parallel[(48, 0, "mixed")] = 20000
burnin_fine_rg2_parallel[(48, 1, "mixed")] = 30000
burnin_fine_rg2_parallel[(48, 2, "mixed")] = 35000
burnin_fine_rg2_parallel[(48, 3, "mixed")] = 35000
burnin_fine_rg2_parallel[(48, 4, "mixed")] = 35000
burnin_fine_rg2_parallel[(48, 5, "mixed")] = 45000


#N=64
burnin_rg2_parallel[(64,0, "local")] = None
burnin_rg2_parallel[(64,0, "mixed")] = 1000
burnin_rg2_parallel[(64,1, "local")] = None
burnin_rg2_parallel[(64,1, "mixed")] = 1000
burnin_rg2_parallel[(64,2, "local")] = None
burnin_rg2_parallel[(64,2, "mixed")] = 1000
burnin_rg2_parallel[(64,3, "local")] = None
burnin_rg2_parallel[(64,3, "mixed")] = 2000
burnin_rg2_parallel[(64,4, "local")] = None
burnin_rg2_parallel[(64,4, "mixed")] = 15000
burnin_rg2_parallel[(64,5, "local")] = None
burnin_rg2_parallel[(64,5, "mixed")] = 45000
burnin_rg2_parallel[(64,6, "local")] = None
burnin_rg2_parallel[(64,6, "mixed")] = 45000
burnin_rg2_parallel[(64,7, "local")] = None
burnin_rg2_parallel[(64,7, "mixed")] = 4000
burnin_rg2_parallel[(64,8, "local")] = None
burnin_rg2_parallel[(64,8, "mixed")] = 4000
#N=64 FINE

burnin_fine_rg2_parallel[(64, 0, "mixed")] = 20000
burnin_fine_rg2_parallel[(64, 1, "mixed")] = 20000
burnin_fine_rg2_parallel[(64, 2, "mixed")] = 40000
burnin_fine_rg2_parallel[(64, 3, "mixed")] = 40000
burnin_fine_rg2_parallel[(64, 4, "mixed")] = 45000
burnin_fine_rg2_parallel[(64, 5, "mixed")] = 80000

#N=128
burnin_rg2_parallel[(128,0, "local")] = None
burnin_rg2_parallel[(128,0, "mixed")] = 1000
burnin_rg2_parallel[(128,1, "local")] = None
burnin_rg2_parallel[(128,1, "mixed")] = 2000
burnin_rg2_parallel[(128,2, "local")] = None
burnin_rg2_parallel[(128,2, "mixed")] = 2000
burnin_rg2_parallel[(128,3, "local")] = None
burnin_rg2_parallel[(128,3, "mixed")] = None
burnin_rg2_parallel[(128,4, "local")] = None
burnin_rg2_parallel[(128,4, "mixed")] = None
burnin_rg2_parallel[(128,5, "local")] = None
burnin_rg2_parallel[(128,5, "mixed")] = None
burnin_rg2_parallel[(128,6, "local")] = None
burnin_rg2_parallel[(128,6, "mixed")] = None
burnin_rg2_parallel[(128,7, "local")] = None
burnin_rg2_parallel[(128,7, "mixed")] = None
burnin_rg2_parallel[(128,8, "local")] = None
burnin_rg2_parallel[(128,8, "mixed")] = None

burnin_rg2_perpendicular = {}
burnin_fine_rg2_perpendicular = {}
#N=16
burnin_rg2_perpendicular[(16,0, "local")] = 500
burnin_rg2_perpendicular[(16,0, "mixed")] = 500
burnin_rg2_perpendicular[(16,1, "local")] = 1000
burnin_rg2_perpendicular[(16,1, "mixed")] = 1000
burnin_rg2_perpendicular[(16,2, "local")] = 2000
burnin_rg2_perpendicular[(16,2, "mixed")] = 1000
burnin_rg2_perpendicular[(16,3, "local")] = 2500
burnin_rg2_perpendicular[(16,3, "mixed")] = 2000
burnin_rg2_perpendicular[(16,4, "local")] = 2500
burnin_rg2_perpendicular[(16,4, "mixed")] = 2000
burnin_rg2_perpendicular[(16,5, "local")] = None
burnin_rg2_perpendicular[(16,5, "mixed")] = 1000
burnin_rg2_perpendicular[(16,6, "local")] = None
burnin_rg2_perpendicular[(16,6, "mixed")] = 1000
burnin_rg2_perpendicular[(16,7, "local")] = None
burnin_rg2_perpendicular[(16,7, "mixed")] = 1000
burnin_rg2_perpendicular[(16,8, "local")] = None
burnin_rg2_perpendicular[(16,8, "mixed")] = 2000
#N=16 FINE
burnin_fine_rg2_perpendicular[(16,0, "local")] = None
burnin_fine_rg2_perpendicular[(16,0, "mixed")] = 5000
burnin_fine_rg2_perpendicular[(16,1, "local")] = None
burnin_fine_rg2_perpendicular[(16,1, "mixed")] = 5000
burnin_fine_rg2_perpendicular[(16,2, "local")] = None
burnin_fine_rg2_perpendicular[(16,2, "mixed")] = 5000
burnin_fine_rg2_perpendicular[(16,3, "local")] = None
burnin_fine_rg2_perpendicular[(16,3, "mixed")] = 5000
burnin_fine_rg2_perpendicular[(16,4, "local")] = None
burnin_fine_rg2_perpendicular[(16,4, "mixed")] = 5000
burnin_fine_rg2_perpendicular[(16,5, "local")] = None
burnin_fine_rg2_perpendicular[(16,5, "mixed")] = 5000
#N=32
burnin_rg2_perpendicular[(32,0, "local")] = None
burnin_rg2_perpendicular[(32,0, "mixed")] = 1000
burnin_rg2_perpendicular[(32,1, "local")] = None
burnin_rg2_perpendicular[(32,1, "mixed")] = 1000
burnin_rg2_perpendicular[(32,2, "local")] = None
burnin_rg2_perpendicular[(32,2, "mixed")] = 1000
burnin_rg2_perpendicular[(32,3, "local")] = None
burnin_rg2_perpendicular[(32,3, "mixed")] = 1000
burnin_rg2_perpendicular[(32,4, "local")] = None
burnin_rg2_perpendicular[(32,4, "mixed")] = 1000
burnin_rg2_perpendicular[(32,5, "local")] = None
burnin_rg2_perpendicular[(32,5, "mixed")] = 1000
burnin_rg2_perpendicular[(32,6, "local")] = None
burnin_rg2_perpendicular[(32,6, "mixed")] = 1000
burnin_rg2_perpendicular[(32,7, "local")] = None
burnin_rg2_perpendicular[(32,7, "mixed")] = 1000
burnin_rg2_perpendicular[(32,8, "local")] = None
burnin_rg2_perpendicular[(32,8, "mixed")] = 1000
#N=32 FINE
burnin_fine_rg2_perpendicular[(32, 0, "mixed")] = 10000
burnin_fine_rg2_perpendicular[(32, 1, "mixed")] = 10000
burnin_fine_rg2_perpendicular[(32, 2, "mixed")] = 10000
burnin_fine_rg2_perpendicular[(32, 3, "mixed")] = 10000
burnin_fine_rg2_perpendicular[(32, 4, "mixed")] = 10000
burnin_fine_rg2_perpendicular[(32, 5, "mixed")] = 10000
#N=48
burnin_rg2_perpendicular[(48,0, "local")] = None
burnin_rg2_perpendicular[(48,0, "mixed")] = 2500
burnin_rg2_perpendicular[(48,1, "local")] = None
burnin_rg2_perpendicular[(48,1, "mixed")] = 5000
burnin_rg2_perpendicular[(48,2, "local")] = None
burnin_rg2_perpendicular[(48,2, "mixed")] = 5000
burnin_rg2_perpendicular[(48,3, "local")] = None
burnin_rg2_perpendicular[(48,3, "mixed")] = 5000
burnin_rg2_perpendicular[(48,4, "local")] = None
burnin_rg2_perpendicular[(48,4, "mixed")] = 5000
burnin_rg2_perpendicular[(48,5, "local")] = None
burnin_rg2_perpendicular[(48,5, "mixed")] = 5000
burnin_rg2_perpendicular[(48,6, "local")] = None
burnin_rg2_perpendicular[(48,6, "mixed")] = 5000
burnin_rg2_perpendicular[(48,7, "local")] = None
burnin_rg2_perpendicular[(48,7, "mixed")] = 1200
burnin_rg2_perpendicular[(48,8, "local")] = None
burnin_rg2_perpendicular[(48,8, "mixed")] = 5000
#N=48 FINE
burnin_fine_rg2_perpendicular[(48, 0, "mixed")] = 10000
burnin_fine_rg2_perpendicular[(48, 1, "mixed")] = 10000
burnin_fine_rg2_perpendicular[(48, 2, "mixed")] = 10000
burnin_fine_rg2_perpendicular[(48, 3, "mixed")] = 10000
burnin_fine_rg2_perpendicular[(48, 4, "mixed")] = 10000
burnin_fine_rg2_perpendicular[(48, 5, "mixed")] = 10000
#N=64
burnin_rg2_perpendicular[(64,0, "local")] = None
burnin_rg2_perpendicular[(64,0, "mixed")] = 1000
burnin_rg2_perpendicular[(64,1, "local")] = None
burnin_rg2_perpendicular[(64,1, "mixed")] = 1000
burnin_rg2_perpendicular[(64,2, "local")] = None
burnin_rg2_perpendicular[(64,2, "mixed")] = 1000
burnin_rg2_perpendicular[(64,3, "local")] = None
burnin_rg2_perpendicular[(64,3, "mixed")] = 1000
burnin_rg2_perpendicular[(64,4, "local")] = None
burnin_rg2_perpendicular[(64,4, "mixed")] = 1500
burnin_rg2_perpendicular[(64,5, "local")] = None
burnin_rg2_perpendicular[(64,5, "mixed")] = 1500
burnin_rg2_perpendicular[(64,6, "local")] = None
burnin_rg2_perpendicular[(64,6, "mixed")] = 1000
burnin_rg2_perpendicular[(64,7, "local")] = None
burnin_rg2_perpendicular[(64,7, "mixed")] = 1500
burnin_rg2_perpendicular[(64,8, "local")] = None
burnin_rg2_perpendicular[(64,8, "mixed")] = 1500
#N=64 FINE
burnin_fine_rg2_perpendicular[(64, 0, "mixed")] = 10000
burnin_fine_rg2_perpendicular[(64, 1, "mixed")] = 10000
burnin_fine_rg2_perpendicular[(64, 2, "mixed")] = 10000
burnin_fine_rg2_perpendicular[(64, 3, "mixed")] = 10000
burnin_fine_rg2_perpendicular[(64, 4, "mixed")] = 10000
burnin_fine_rg2_perpendicular[(64, 5, "mixed")] = 20000

#N=128
burnin_rg2_perpendicular[(128,0, "local")] = None
burnin_rg2_perpendicular[(128,0, "mixed")] = 1000
burnin_rg2_perpendicular[(128,1, "local")] = None
burnin_rg2_perpendicular[(128,1, "mixed")] = 1000
burnin_rg2_perpendicular[(128,2, "local")] = None
burnin_rg2_perpendicular[(128,2, "mixed")] = 2000
burnin_rg2_perpendicular[(128,3, "local")] = None
burnin_rg2_perpendicular[(128,3, "mixed")] = 2000
burnin_rg2_perpendicular[(128,4, "local")] = None
burnin_rg2_perpendicular[(128,4, "mixed")] = 2000
burnin_rg2_perpendicular[(128,5, "local")] = None
burnin_rg2_perpendicular[(128,5, "mixed")] = 1000
burnin_rg2_perpendicular[(128,6, "local")] = None
burnin_rg2_perpendicular[(128,6, "mixed")] = 1000
burnin_rg2_perpendicular[(128,7, "local")] = None
burnin_rg2_perpendicular[(128,7, "mixed")] = 1500
burnin_rg2_perpendicular[(128,8, "local")] = None
burnin_rg2_perpendicular[(128,8, "mixed")] = 1500


burnin_m = {}
burnin_fine_m = {}
#N=16
burnin_m[(16,0, "local")] = 1000
burnin_m[(16,0, "mixed")] = 1000
burnin_m[(16,1, "local")] = 1000
burnin_m[(16,1, "mixed")] = 1000
burnin_m[(16,2, "local")] = 1000
burnin_m[(16,2, "mixed")] = 1000
burnin_m[(16,3, "local")] = 2500
burnin_m[(16,3, "mixed")] = 1000
burnin_m[(16,4, "local")] = 2500
burnin_m[(16,4, "mixed")] = 2000
burnin_m[(16,5, "local")] = None
burnin_m[(16,5, "mixed")] = 2000
burnin_m[(16,6, "local")] = None
burnin_m[(16,6, "mixed")] = 2000
burnin_m[(16,7, "local")] = None
burnin_m[(16,7, "mixed")] = 3000
burnin_m[(16,8, "local")] = None
burnin_m[(16,8, "mixed")] = 2000
#N=16 FINE
burnin_fine_m[(16,0, "local")] = None
burnin_fine_m[(16,0, "mixed")] = 5000
burnin_fine_m[(16,1, "local")] = None
burnin_fine_m[(16,1, "mixed")] = 5000
burnin_fine_m[(16,2, "local")] = None
burnin_fine_m[(16,2, "mixed")] = 10000
burnin_fine_m[(16,3, "local")] = None
burnin_fine_m[(16,3, "mixed")] = 10000
burnin_fine_m[(16,4, "local")] = None
burnin_fine_m[(16,4, "mixed")] = 10000
burnin_fine_m[(16,5, "local")] = None
burnin_fine_m[(16,5, "mixed")] = 15000
#N=32
burnin_m[(32,0, "local")] = None
burnin_m[(32,0, "mixed")] = 1000
burnin_m[(32,1, "local")] = 4000
burnin_m[(32,1, "mixed")] = 1000
burnin_m[(32,2, "local")] = 2500
burnin_m[(32,2, "mixed")] = 1000
burnin_m[(32,3, "local")] = None
burnin_m[(32,3, "mixed")] = 2000
burnin_m[(32,4, "local")] = None
burnin_m[(32,4, "mixed")] = 2000
burnin_m[(32,5, "local")] = None
burnin_m[(32,5, "mixed")] = 2000
burnin_m[(32,6, "local")] = None
burnin_m[(32,6, "mixed")] = 2000
burnin_m[(32,7, "local")] = None
burnin_m[(32,7, "mixed")] = 2000
burnin_m[(32,8, "local")] = None
burnin_m[(32,8, "mixed")] = 2000
# N=32 FINE
burnin_fine_m[(32, 0, "mixed")] = 10000
burnin_fine_m[(32, 1, "mixed")] = 10000
burnin_fine_m[(32, 2, "mixed")] = 10000
burnin_fine_m[(32, 3, "mixed")] = 20000
burnin_fine_m[(32, 4, "mixed")] = 20000
burnin_fine_m[(32, 5, "mixed")] = 20000
#N=48
burnin_m[(48,0, "local")] = None
burnin_m[(48,0, "mixed")] = 1000
burnin_m[(48,1, "local")] = 4000
burnin_m[(48,1, "mixed")] = 1000
burnin_m[(48,2, "local")] = 2500
burnin_m[(48,2, "mixed")] = 5000
burnin_m[(48,3, "local")] = None
burnin_m[(48,3, "mixed")] = 15000
burnin_m[(48,4, "local")] = None
burnin_m[(48,4, "mixed")] = 15000
burnin_m[(48,5, "local")] = None
burnin_m[(48,5, "mixed")] = 15000
burnin_m[(48,6, "local")] = None
burnin_m[(48,6, "mixed")] = 22000
burnin_m[(48,7, "local")] = None
burnin_m[(48,7, "mixed")] = 15000
burnin_m[(48,8, "local")] = None
burnin_m[(48,8, "mixed")] = 65000
# N=48 FINE
burnin_fine_m[(48, 0, "mixed")] = 10000
burnin_fine_m[(48, 1, "mixed")] = 25000
burnin_fine_m[(48, 2, "mixed")] = 40000
burnin_fine_m[(48, 3, "mixed")] = 40000
burnin_fine_m[(48, 4, "mixed")] = 40000
burnin_fine_m[(48, 5, "mixed")] = 45000
#N=64
burnin_m[(64,0, "local")] = 4000
burnin_m[(64,0, "mixed")] = 1000
burnin_m[(64,1, "local")] = None
burnin_m[(64,1, "mixed")] = 1000
burnin_m[(64,2, "local")] = 6000
burnin_m[(64,2, "mixed")] = 2000
burnin_m[(64,3, "local")] = None
burnin_m[(64,3, "mixed")] = 2000
burnin_m[(64,4, "local")] = None
burnin_m[(64,4, "mixed")] = 6000
burnin_m[(64,5, "local")] = None
burnin_m[(64,5, "mixed")] = 45000
burnin_m[(64,6, "local")] = None
burnin_m[(64,6, "mixed")] = 45000
burnin_m[(64,7, "local")] = None
burnin_m[(64,7, "mixed")] = 4000
burnin_m[(64,8, "local")] = None
burnin_m[(64,8, "mixed")] = 4000
# N=64 FINE
burnin_fine_m[(64, 0, "mixed")] = 45000
burnin_fine_m[(64, 1, "mixed")] = 45000
burnin_fine_m[(64, 2, "mixed")] = 45000
burnin_fine_m[(64, 3, "mixed")] = 45000
burnin_fine_m[(64, 4, "mixed")] = 45000
burnin_fine_m[(64, 5, "mixed")] = 75000

#N=128
burnin_m[(128,0, "local")] = 2000
burnin_m[(128,0, "mixed")] = 1000
burnin_m[(128,1, "local")] = 6000
burnin_m[(128,1, "mixed")] = 2000
burnin_m[(128,2, "local")] = None
burnin_m[(128,2, "mixed")] = 2500
burnin_m[(128,3, "local")] = None
burnin_m[(128,3, "mixed")] = 2000
burnin_m[(128,4, "local")] = None
burnin_m[(128,4, "mixed")] = 30000
burnin_m[(128,5, "local")] = None
burnin_m[(128,5, "mixed")] = 30000
burnin_m[(128,6, "local")] = None
burnin_m[(128,6, "mixed")] = 20000
burnin_m[(128,7, "local")] = None
burnin_m[(128,7, "mixed")] = 15000
burnin_m[(128,8, "local")] = None
burnin_m[(128,8, "mixed")] = 65000


burnins = {
    "m": burnin_m,
    "rg2": burnin_rg2,
    "rg2_parallel": burnin_rg2_parallel,
    "rg2_perpendicular": burnin_rg2_perpendicular,
}

burnins_fine = {
    "m": burnin_fine_m,
    "rg2": burnin_fine_rg2,
    "rg2_parallel": burnin_fine_rg2_parallel,
    "rg2_perpendicular": burnin_fine_rg2_perpendicular,
}
burnins["m"][(64, 4, "mixed")] = 200_000
burnins["m"][(48, 4, "mixed")] = 150_000



unresolved_mixed = (
    {(64, i, "mixed") for i in (5, 6)}
    | {(128, i, "mixed") for i in range(3, 9)}
)

"""
extend_batch(
    source_dir="adsorption_selected_30k",
    extended_dir="adsorption_selected_50k",
    n_extra=20_000,
    groups=unresolved_mixed,
)
"""

series, run_info = overlay_extensions(
    series,
    run_info,
    directory="adsorption_selected_50k",
    groups=unresolved_mixed,
)
print(series[(64, 5, "mixed", "vertical", 1)]["sweep"][-1])


extensions = [
    (
        {(64, 5, "mixed"), (64, 6, "mixed")},  # K = 1.25, 1.50
        "adsorption_selected_50k",
        "adsorption_N64_rep1_70k",
        50_000,
    ),
    (
        {(64, 7, "mixed"), (64, 8, "mixed")},  # K = 1.75, 2.00
        "adsorption_coarse_01_extended",
        "adsorption_N64_rep1_30k",
        10_000,
    ),
]

for groups, source_dir, extended_dir, start_sweep in extensions:
    keys = [
        (N, k_index, mode, shape, 1)
        for N, k_index, mode in sorted(groups)
        for shape in settings["shapes"]
    ]

    # Check the starting point before spending time on the extension.
    for key in keys:
        last_sweep = int(series[key]["sweep"][-1])
        if last_sweep != start_sweep:
            raise ValueError(
                f"{key} ends at sweep {last_sweep}, expected {start_sweep}. "
                "Check which batch contains its latest trajectory."
            )

    extend_batch(
        source_dir=source_dir,
        extended_dir=extended_dir,
        n_extra=20_000,
        repeat_ids=[1],
        groups=groups,
    )

    # Give the existing loader exactly the runs in this extension.
    extended_series, extended_info = overlay_extensions(
        series={key: series[key] for key in keys},
        run_info={key: run_info[key] for key in keys},
        directory=extended_dir,
        groups=groups,
    )
    series.update(extended_series)
    run_info.update(extended_info)

groups_32 = {(32, i, "mixed") for i in (2, 3, 4)}  # K = 0.50, 0.75, 1.00

extend_batch(
    source_dir="adsorption_coarse_01_extended",
    extended_dir="adsorption_N32_peak_30k",
    n_extra=20_000,
    groups=groups_32,
)

series, run_info = overlay_extensions(
    series,
    run_info,
    directory="adsorption_N32_peak_30k",
    groups=groups_32,
)

groups_16_high_K = {(16, i, "mixed") for i in (5, 6, 7, 8)}

extend_batch(
    source_dir="adsorption_coarse_01_extended",
    extended_dir="adsorption_N16_highK_30k",
    n_extra=20_000,
    groups=groups_16_high_K,
)

series, run_info = overlay_extensions(
    series,
    run_info,
    directory="adsorption_N16_highK_30k",
    groups=groups_16_high_K,
)

group_32_K1 = {(32, 4, "mixed")}

extend_batch(
    source_dir="adsorption_N32_peak_30k",
    extended_dir="adsorption_N32_K1_70k",
    n_extra=40_000,
    groups=group_32_K1,
)

series, run_info = overlay_extensions(
    series,
    run_info,
    directory="adsorption_N32_K1_70k",
    groups=group_32_K1,
)

groups_32_high_K = {(32, i, "mixed") for i in (5, 6, 7, 8)}

extend_batch(
    source_dir="adsorption_coarse_01_extended",
    extended_dir="adsorption_N32_highK_70k",
    n_extra=60_000,
    groups=groups_32_high_K,
)

series, run_info = overlay_extensions(
    series,
    run_info,
    directory="adsorption_N32_highK_70k",
    groups=groups_32_high_K,
)

group_32_K125 = {(32, 5, "mixed")}

extend_batch(
    source_dir="adsorption_N32_highK_70k",
    extended_dir="adsorption_N32_K125_180k",
    n_extra=110_000,
    groups=group_32_K125,
)

series, run_info = overlay_extensions(
    series,
    run_info,
    directory="adsorption_N32_K125_180k",
    groups=group_32_K125,
)

burnins["m"][(32, 5, "mixed")] = 19_000

group_64_K050 = {(64, 2, "mixed")}

extend_batch(
    source_dir="adsorption_coarse_01_extended",
    extended_dir="adsorption_N64_K050_30k",
    n_extra=20_000,
    groups=group_64_K050,
)

series, run_info = overlay_extensions(
    series,
    run_info,
    directory="adsorption_N64_K050_30k",
    groups=group_64_K050,
)

groups_64_next = {(64, 1, "mixed"), (64, 3, "mixed")}

extend_batch(
    source_dir="adsorption_coarse_01_extended",
    extended_dir="adsorption_N64_K025_K075_30k",
    n_extra=20_000,
    groups=groups_64_next,
)

series, run_info = overlay_extensions(
    series,
    run_info,
    directory="adsorption_N64_K025_K075_30k",
    groups=groups_64_next,
)

group_64_K075 = {(64, 3, "mixed")}

extend_batch(
    source_dir="adsorption_N64_K025_K075_30k",
    extended_dir="adsorption_N64_K075_70k",
    n_extra=40_000,
    groups=group_64_K075,
)

series, run_info = overlay_extensions(
    series,
    run_info,
    directory="adsorption_N64_K075_70k",
    groups=group_64_K075,
)

group_64_K075 = {(64, 3, "mixed")}

extend_batch(
    source_dir="adsorption_N64_K075_70k",
    extended_dir="adsorption_N64_K075_120k",
    n_extra=50_000,
    groups=group_64_K075,
)

series, run_info = overlay_extensions(
    series,
    run_info,
    directory="adsorption_N64_K075_120k",
    groups=group_64_K075,
)

group_64_K075 = {(64, 3, "mixed")}

extend_batch(
    source_dir="adsorption_N64_K075_120k",
    extended_dir="adsorption_N64_K075_200k",
    n_extra=80_000,
    groups=group_64_K075,
)

series, run_info = overlay_extensions(
    series,
    run_info,
    directory="adsorption_N64_K075_200k",
    groups=group_64_K075,
)
group_64_K100 = {(64, 4, "mixed")}

extend_batch(
    source_dir="adsorption_selected_20k",
    extended_dir="adsorption_N64_K100_120k",
    n_extra=100_000,
    groups=group_64_K100,
)

series, run_info = overlay_extensions(
    series,
    run_info,
    directory="adsorption_N64_K100_120k",
    groups=group_64_K100,
)

group_64_K125 = {(64, 5, "mixed")}
target_dir = "adsorption_N64_K125_120k"

for repeat, source_dir, extra in [
    (0, "adsorption_selected_50k", 70_000),
    (1, "adsorption_N64_rep1_70k", 50_000),
]:
    repeat_dir = f"{target_dir}_rep{repeat}"

    extend_batch(
        source_dir=source_dir,
        extended_dir=repeat_dir,
        n_extra=extra,
        repeat_ids=[repeat],
        groups=group_64_K125,
    )

    keys = [(64, 5, "mixed", shape, repeat) for shape in settings["shapes"]]
    updated_series, updated_info = overlay_extensions(
        series={key: series[key] for key in keys},
        run_info={key: run_info[key] for key in keys},
        directory=repeat_dir,
        groups=group_64_K125,
    )

    series.update(updated_series)
    run_info.update(updated_info)

group_64_K100 = {(64, 4, "mixed")}

extend_batch(
    source_dir="adsorption_N64_K100_120k",
    extended_dir="adsorption_N64_K100_240k",
    n_extra=120_000,
    groups=group_64_K100,
)

series, run_info = overlay_extensions(
    series,
    run_info,
    directory="adsorption_N64_K100_240k",
    groups=group_64_K100,
)

group_64_K100 = {(64, 4, "mixed")}

extend_batch(
    source_dir="adsorption_N64_K100_240k",
    extended_dir="adsorption_N64_K100_300k",
    n_extra=60_000,
    groups=group_64_K100,
)

series, run_info = overlay_extensions(
    series,
    run_info,
    directory="adsorption_N64_K100_300k",
    groups=group_64_K100,
)

group_64_K125 = {(64, 5, "mixed")}

for repeat in (0, 1):
    source = f"adsorption_N64_K125_120k_rep{repeat}"
    target = f"adsorption_N64_K125_200k_rep{repeat}"

    extend_batch(
        source_dir=source,
        extended_dir=target,
        n_extra=80_000,
        repeat_ids=[repeat],
        groups=group_64_K125,
    )

    keys = [(64, 5, "mixed", shape, repeat) for shape in settings["shapes"]]
    updated_series, updated_info = overlay_extensions(
        series={key: series[key] for key in keys},
        run_info={key: run_info[key] for key in keys},
        directory=target,
        groups=group_64_K125,
    )
    series.update(updated_series)
    run_info.update(updated_info)





for repeat in (0, 1):
    source = f"adsorption_N64_K125_200k_rep{repeat}"
    target = f"adsorption_N64_K125_300k_rep{repeat}"

    extend_batch(
        source_dir=source,
        extended_dir=target,
        n_extra=100_000,
        repeat_ids=[repeat],
        groups=group_64_K125,
    )

    keys = [(64, 5, "mixed", shape, repeat) for shape in settings["shapes"]]
    updated_series, updated_info = overlay_extensions(
        series={key: series[key] for key in keys},
        run_info={key: run_info[key] for key in keys},
        directory=target,
        groups=group_64_K125,
    )
    series.update(updated_series)
    run_info.update(updated_info)

groups_48_extend = {(48, i, "mixed") for i in (2, 3, 4, 5, 8)}

extend_batch(
    source_dir="adsorption_N48_30k",
    extended_dir="adsorption_N48_selected_70k",
    n_extra=40_000,
    groups=groups_48_extend,
)

series_48, run_info_48 = overlay_extensions(
    series_48,
    run_info_48,
    directory="adsorption_N48_selected_70k",
    groups=groups_48_extend,
)

group_48_K100 = {(48, 4, "mixed")}

extend_batch(
    source_dir="adsorption_N48_selected_70k",
    extended_dir="adsorption_N48_K100_150k",
    n_extra=80_000,
    groups=group_48_K100,
)

series_48, run_info_48 = overlay_extensions(
    series_48,
    run_info_48,
    directory="adsorption_N48_K100_150k",
    groups=group_48_K100,
)

group_48_K100 = {(48, 4, "mixed")}

extend_batch(
    source_dir="adsorption_N48_K100_150k",
    extended_dir="adsorption_N48_K100_230k",
    n_extra=80_000,
    groups=group_48_K100,
)

series_48, run_info_48 = overlay_extensions(
    series_48,
    run_info_48,
    directory="adsorption_N48_K100_230k",
    groups=group_48_K100,
)

group_48_K100 = {(48, 4, "mixed")}  # coarse grid: K = 1.00

extend_batch(
    source_dir="adsorption_N48_K100_230k",
    extended_dir="adsorption_N48_K100_350k",
    n_extra=120_000,
    groups=group_48_K100,
)

series_48, run_info_48 = overlay_extensions(
    series_48,
    run_info_48,
    directory="adsorption_N48_K100_350k",
    groups=group_48_K100,
)

group_48_fine_090 = {(48, 4, "mixed")}  # fine index 4 = K=0.90

extend_batch(
    source_dir="adsorption_N48_fine_peak_150k",
    extended_dir="adsorption_N48_fine_K090_250k",
    n_extra=100_000,
    groups=group_48_fine_090,
)

series_fine_48, run_info_fine_48 = overlay_extensions(
    series_fine_48,
    run_info_fine_48,
    directory="adsorption_N48_fine_K090_250k",
    groups=group_48_fine_090,
)

series.update(series_48)
run_info.update(run_info_48)

group_085 = {(32, 3, "mixed")}
target_085 = "adsorption_N32_fine_K085_rep1_90k"

extend_batch(
    source_dir="adsorption_N32_fine_mixed_70k",
    extended_dir=target_085,
    n_extra=20_000,
    repeat_ids=[1],
    groups=group_085,
)

keys = [(32, 3, "mixed", shape, 1) for shape in settings_fine_32["shapes"]]
updated_series, updated_info = overlay_extensions(
    series={key: series_fine_32[key] for key in keys},
    run_info={key: run_info_fine_32[key] for key in keys},
    directory=target_085,
    groups=group_085,
)

series_fine_32.update(updated_series)
run_info_fine_32.update(updated_info)

directory_fine_64 = Path("adsorption_N64_fine_mixed_100k")

simulate_batch(
    directory=directory_fine_64,
    lengths=(64,),
    modes=("mixed",),
    K_values=settings_fine_48["K_values"],
    repeat_ids=settings_fine_48["repeat_ids"],
    n_sweeps=100_000,
    snapshot_interval=250,
    batch_seed=settings_fine_48["batch_seed"],
)

series_fine_64, run_info_fine_64, settings_fine_64 = load_batch(directory_fine_64)

print("Fine-grid K values:", settings_fine_64["K_values"])
print("Trajectories loaded:", len(series_fine_64))

groups_64_fine_peak = {(64, 2, "mixed"), (64, 3, "mixed")}  # K = 0.80, 0.85
target = "adsorption_N64_fine_peak_200k"

extend_batch(
    source_dir="adsorption_N64_fine_mixed_100k",
    extended_dir=target,
    n_extra=100_000,
    groups=groups_64_fine_peak,
)

series_fine_64, run_info_fine_64 = overlay_extensions(
    series_fine_64,
    run_info_fine_64,
    directory=target,
    groups=groups_64_fine_peak,
)

group_64_fine_085 = {(64, 3, "mixed")}  # fine-grid index 3
target = "adsorption_N64_fine_K085_300k"

extend_batch(
    source_dir="adsorption_N64_fine_peak_200k",
    extended_dir=target,
    n_extra=100_000,
    groups=group_64_fine_085,
)

series_fine_64, run_info_fine_64 = overlay_extensions(
    series_fine_64,
    run_info_fine_64,
    directory=target,
    groups=group_64_fine_085,
)

group_64_fine_070 = {(64, 1, "mixed")}
target = "adsorption_N64_fine_K070_160k"

extend_batch(
    source_dir="adsorption_N64_fine_mixed_100k",
    extended_dir=target,
    n_extra=60_000,
    groups=group_64_fine_070,
)

series_fine_64, run_info_fine_64 = overlay_extensions(
    series_fine_64,
    run_info_fine_64,
    directory=target,
    groups=group_64_fine_070,
)

target = "adsorption_N64_fine_K070_rep0_220k"

extend_batch(
    source_dir="adsorption_N64_fine_K070_160k",
    extended_dir=target,
    n_extra=60_000,
    repeat_ids=[0],
    groups=group_64_fine_070,
)

# This extension directory contains only repeat 0.
keys = [(64, 1, "mixed", shape, 0) for shape in settings_fine_64["shapes"]]
updated_series, updated_info = overlay_extensions(
    series={key: series_fine_64[key] for key in keys},
    run_info={key: run_info_fine_64[key] for key in keys},
    directory=target,
    groups=group_64_fine_070,
)

series_fine_64.update(updated_series)
run_info_fine_64.update(updated_info)


"""
for k_index, K in enumerate(settings["K_values"]):
    fig, axes = plot_initial_relaxation(
        series_48,
        settings_48,
        N=48,
        k_index=k_index,
        observable="rg2_parallel",
        repeat=0,
    )

    plt.show()
    plt.close(fig)




for k_index, K in enumerate(settings_fine_64["K_values"]):
    fig, axes = plot_initial_relaxation(
        series_fine_64,
        settings_fine_64,
        N=64,
        k_index=k_index,
        observable="m",
        repeat=0,
    )
    plt.show()
    plt.close(fig)
"""



acf_results = {}
summary_rows = []
for key, arrays in sorted(series.items()):
    N, k_index, mode, shape, repeat = key

    for observable, choices in burnins.items():
        B = choices[(N, k_index, mode)]

        row = {
            "N": N,
            "K_index": k_index,
            "K": settings["K_values"][k_index],
            "mode": mode,
            "shape": shape,
            "repeat": repeat,
            "observable": observable,
            "burnin": B,
            "M": 0,
            "max_lag": np.nan,
            "tau_int": np.nan,
            "window": np.nan,
            "window_found": False,
            "length_check": None,
            "status": "unresolved_burnin",
            "mean": np.nan,
            "n_eff": np.nan,
            "se": np.nan,
        }

        if B is None:
            summary_rows.append(row)
            continue

        values = np.asarray(
            arrays[observable][arrays["sweep"] > B],
            dtype=float,
        )
        M = len(values)
        row["M"] = M

        if M < 4:
            row["status"] = "too_few_measurements"
            summary_rows.append(row)
            continue

        if not np.all(np.isfinite(values)):
            raise ValueError(f"Nonfinite measurements: {key}, {observable}")

        row["mean"] = values.mean()

        if np.all(values == values[0]):
            row["status"] = "constant_series"
            summary_rows.append(row)
            continue

        # Calculate correlations up to one quarter of the retained length.
        max_lag = M // 4
        row["max_lag"] = max_lag

        C, rho = estimate_autocorrelation(
            values,
            max_lag=max_lag,
        )

        integration = select_integration_window(
            rho,
            n_samples=M,
            c=5.0,
        )

        acf_results[(*key, observable)] = {
            "lag": np.arange(max_lag + 1),
            "C": C,
            "rho": rho,
            "burnin": B,
            "M": M,
            **integration,
        }

        row["window_found"] = integration["window_found"]
        row["length_check"] = integration["length_check"]

        if integration["window_found"]:
            tau = integration["tau_int"]
            n_eff = M / (2 * tau)

            row["tau_int"] = tau
            row["window"] = integration["window"]
            row["n_eff"] = n_eff
            row["se"] = np.sqrt(values.var(ddof=1) / n_eff)
            row["status"] = (
                "passes_acf_checks" if integration["length_check"] else "too_short"
            )
        else:
            row["status"] = "no_window"

        summary_rows.append(row)


acf_summary = pd.DataFrame(summary_rows)


selection = (
    acf_summary["N"].eq(64)
    & acf_summary["K_index"].isin([5, 6])  # K = 1.25, 1.50
    & acf_summary["mode"].eq("mixed")
    & acf_summary["observable"].isin(["m", "rg2_parallel"])
)

comparison = acf_summary.loc[selection].pivot(
    index=["K", "observable", "repeat"],
    columns="shape",
    values=["mean", "se", "status"],
)

result = pd.DataFrame(index=comparison.index)
result["vertical"] = comparison["mean"]["vertical"]
result["horizontal"] = comparison["mean"]["horizontal"]
result["difference"] = result["vertical"] - result["horizontal"]
result["se_difference"] = np.hypot(
    comparison["se"]["vertical"].astype(float),
    comparison["se"]["horizontal"].astype(float),
)
result["vertical_status"] = comparison["status"]["vertical"]
result["horizontal_status"] = comparison["status"]["horizontal"]

print(result.round(3).to_string())


fig, axes = plot_acf_comparison(
    acf_results,
    settings,
    N=16,
    k_index=4,
    observable="m",
    lag_limit=2000,
)
plt.show()
plt.close(fig)

selection = (
    acf_summary["N"].eq(16)
    & acf_summary["K_index"].eq(4)
    & acf_summary["observable"].eq("m")
)

check_32 = acf_summary.loc[
    acf_summary["N"].eq(32)
    & acf_summary["K_index"].eq(5)  # K = 1.00
    & acf_summary["mode"].eq("mixed")
    & acf_summary["observable"].eq("m"),
    ["shape", "repeat", "burnin", "M", "mean", "se", "tau_int", "status"],
].sort_values(["repeat", "shape"])

print(check_32.round(3).to_string(index=False))

block_means = {}

for shape in ("vertical", "horizontal"):
    for repeat in (0, 1):
        arrays = series[(32, 5, "mixed", shape, repeat)]  # K = 1.25
        sweep = arrays["sweep"]
        m = arrays["m"]

        # Four equal blocks after burn-in, 17,000 sweeps each.
        block_means[(shape, repeat)] = [
            m[(sweep > start) & (sweep <= start + 17_000)].mean()
            for start in (2_000, 19_000, 36_000, 53_000)
        ]

blocks = pd.DataFrame(
    block_means,
    index=["2k–19k", "19k–36k", "36k–53k", "53k–70k"],
)
print(blocks.round(2).to_string())


check48 = acf_summary.loc[
    acf_summary["N"].eq(48)
    & acf_summary["K_index"].isin([0,1,2,3,4])
    & acf_summary["mode"].eq("mixed")
    & acf_summary["observable"].eq("m"),
    ["K", "K_index", "shape", "repeat", "burnin", "M",
     "mean", "se", "n_eff", "status"],
].copy()

first_half = []
second_half = []

for run in check48.itertuples(index=False):
    arrays = series[(48, run.K_index, "mixed", run.shape, run.repeat)]
    m = arrays["m"][arrays["sweep"] > run.burnin]
    mid = len(m) // 2
    first_half.append(m[:mid].mean() if mid else np.nan)
    second_half.append(m[mid:].mean() if mid else np.nan)

check48["first_half"] = first_half
check48["second_half"] = second_half

print(check48.sort_values(["K", "repeat", "shape"]).round(2).to_string(index=False))

"""
for shape in ("horizontal", "vertical"):
    for repeat in (0, 1):
        arrays = series[(48, 3, "mixed", shape, repeat)]
        t, m = arrays["sweep"], arrays["m"]

        previous = m[(t > 80_000) & (t <= 100_000)].mean()
        latest = m[(t > 100_000) & (t <= 120_000)].mean()

        print(f"{shape:10s} repeat {repeat}: {previous:.2f} → {latest:.2f}")

for shape in ("horizontal", "vertical"):
    for repeat in (0, 1):
        arrays = series[(64, 4, "mixed", shape, repeat)]
        t, m = arrays["sweep"], arrays["m"]
        previous = m[(t > 80_000) & (t <= 100_000)].mean()
        latest = m[(t > 100_000) & (t <= 120_000)].mean()
        print(f"{shape:10s} repeat {repeat}: {previous:.2f} → {latest:.2f}")


rows = []

for start in range(120_000, 300_000, 20_000):
    stop = start + 20_000
    row = {"sweeps": f"{start // 1000}k–{stop // 1000}k"}

    for shape in ("horizontal", "vertical"):
        for repeat in (0, 1):
            arrays = series[(64, 5, "mixed", shape, repeat)]
            t = arrays["sweep"]
            row[f"{shape}_{repeat}"] = arrays["m"][(t > start) & (t <= stop)].mean()

    rows.append(row)

print(pd.DataFrame(rows).set_index("sweeps").round(2).to_string())


rows = []

for B in (200_000, 220_000):
    for shape in ("horizontal", "vertical"):
        for repeat in (0, 1):
            arrays = series[(64, 4, "mixed", shape, repeat)]
            m = arrays["m"][arrays["sweep"] > B].astype(float)
            M = len(m)

            _, rho = estimate_autocorrelation(m, max_lag=M // 4)
            check = select_integration_window(rho, n_samples=M, c=5.0)

            se = np.nan
            status = "no_window"
            if check["window_found"]:
                se = np.sqrt(2 * check["tau_int"] * m.var(ddof=1) / M)
                status = "passes" if check["length_check"] else "too_short"

            rows.append({
                "burnin": B, "shape": shape, "repeat": repeat,
                "M": M, "mean_m": m.mean(), "se_m": se, "status": status,
            })

print(pd.DataFrame(rows).round(2).to_string(index=False))

for B in (200_000, 220_000):
    traces = []
    for shape in ("horizontal", "vertical"):
        for repeat in (0, 1):
            arrays = series[(64, 4, "mixed", shape, repeat)]
            traces.append(arrays["m"][arrays["sweep"] > B].astype(float))

    mean_m = np.concatenate(traces).mean()
    chi_runs = []
    chi_errors = []
    n_pass = 0

    for m in traces:
        fluct = (m - mean_m)**2 / 64
        chi_runs.append(fluct.mean())

        _, rho = estimate_autocorrelation(fluct, max_lag=len(m) // 4)
        check = select_integration_window(rho, n_samples=len(m), c=5.0)

        se = np.nan
        if check["window_found"]:
            se = np.sqrt(2 * check["tau_int"] * fluct.var(ddof=1) / len(m))
            n_pass += int(check["length_check"])
        chi_errors.append(se)

    # All four runs have equal retained length at each cutoff.
    chi = np.mean(chi_runs)
    se_chi = np.linalg.norm(chi_errors) / 4
    print(f"B={B}: chi_m={chi:.4f}, SE={se_chi:.4f}, "
          f"pass={n_pass}/4, per-run estimates={np.round(chi_runs, 3)}")
"""

unresolved_48 = acf_summary.loc[
    acf_summary["N"].eq(48)
    & acf_summary["mode"].eq("mixed")
    & acf_summary["status"].eq("unresolved_burnin"),
    ["K_index", "K", "observable"],
].drop_duplicates().sort_values(["K_index", "observable"])

print(unresolved_48.to_string(index=False))

for shape in ("horizontal", "vertical"):
    for repeat in (0, 1):
        arrays = series_48[(48, 3, "mixed", shape, repeat)]
        t, m = arrays["sweep"], arrays["m"]
        earlier = m[(t > 40_000) & (t <= 55_000)].mean()
        later = m[(t > 55_000) & (t <= 70_000)].mean()
        print(f"{shape:10s} repeat {repeat}: {earlier:.2f} → {later:.2f}")



rows = []

for start in range(70_000, 230_000, 20_000):
    stop = start + 20_000
    row = {"sweeps": f"{start // 1000}k–{stop // 1000}k"}

    for shape in ("horizontal", "vertical"):
        for repeat in (0, 1):
            arrays = series_48[(48, 4, "mixed", shape, repeat)]
            t = arrays["sweep"]
            row[f"{shape}_{repeat}"] = arrays["m"][(t > start) & (t <= stop)].mean()

    rows.append(row)

print(pd.DataFrame(rows).set_index("sweeps").round(2).to_string())


for B in (130_000, 150_000):
    traces = []
    for shape in ("horizontal", "vertical"):
        for repeat in (0, 1):
            arrays = series_48[(48, 4, "mixed", shape, repeat)]
            m = arrays["m"][arrays["sweep"] > B].astype(float)
            traces.append(m)

    mean_m = np.mean([m.mean() for m in traces])  # equal retained lengths

    for name in ("rho_s", "chi_m"):
        means, errors = [], []
        n_pass = 0

        for m in traces:
            x = m / 48 if name == "rho_s" else (m - mean_m)**2 / 48
            means.append(x.mean())

            _, rho = estimate_autocorrelation(x, max_lag=len(x) // 4)
            check = select_integration_window(rho, n_samples=len(x), c=5.0)

            se = np.nan
            if check["window_found"]:
                se = np.sqrt(2 * check["tau_int"] * x.var(ddof=1) / len(x))
                n_pass += int(check["length_check"])
            errors.append(se)

        print(f"B={B}, {name}: {np.mean(means):.4f} ± "
              f"{np.linalg.norm(errors) / 4:.4f}, pass={n_pass}/4, "
              f"per run={np.round(means, 3)}")




#FINE ANALYSIS
acf_fine_results = {}
summary_fine_rows = []
assert settings_fine_16["K_values"] == settings_fine_32["K_values"]
series_fine = {**series_fine_16, **series_fine_32,**series_fine_48,**series_fine_64}
K_values_fine = settings_fine_16["K_values"]


for key, arrays in sorted(series_fine.items()):
    N, k_index, mode, shape, repeat = key

    for observable, choices in burnins_fine.items():
        B = choices[(N, k_index, mode)]

        row = {
            "N": N,
            "K_index": k_index,
            "K": K_values_fine[k_index],
            "mode": mode,
            "shape": shape,
            "repeat": repeat,
            "observable": observable,
            "burnin": B,
            "M": 0,
            "max_lag": np.nan,
            "tau_int": np.nan,
            "window": np.nan,
            "window_found": False,
            "length_check": None,
            "status": "unresolved_burnin",
            "mean": np.nan,
            "n_eff": np.nan,
            "se": np.nan,
        }

        if B is None:
            summary_fine_rows.append(row)
            continue

        values = np.asarray(
            arrays[observable][arrays["sweep"] > B],
            dtype=float,
        )
        M = len(values)
        row["M"] = M

        if M < 4:
            row["status"] = "too_few_measurements"
            summary_fine_rows.append(row)
            continue

        if not np.all(np.isfinite(values)):
            raise ValueError(f"Nonfinite measurements: {key}, {observable}")

        row["mean"] = values.mean()

        if np.all(values == values[0]):
            row["status"] = "constant_series"
            summary_fine_rows.append(row)
            continue

        # Calculate correlations up to one quarter of the retained length.
        max_lag = M // 4
        row["max_lag"] = max_lag

        C, rho = estimate_autocorrelation(
            values,
            max_lag=max_lag,
        )

        integration = select_integration_window(
            rho,
            n_samples=M,
            c=5.0,
        )

        acf_fine_results[(*key, observable)] = {
            "lag": np.arange(max_lag + 1),
            "C": C,
            "rho": rho,
            "burnin": B,
            "M": M,
            **integration,
        }

        row["window_found"] = integration["window_found"]
        row["length_check"] = integration["length_check"]

        if integration["window_found"]:
            tau = integration["tau_int"]
            n_eff = M / (2 * tau)

            row["tau_int"] = tau
            row["window"] = integration["window"]
            row["n_eff"] = n_eff
            row["se"] = np.sqrt(values.var(ddof=1) / n_eff)
            row["status"] = (
                "passes_acf_checks" if integration["length_check"] else "too_short"
            )
        else:
            row["status"] = "no_window"

        summary_fine_rows.append(row)


acf_fine_summary = pd.DataFrame(summary_fine_rows)


fine_contacts = acf_fine_summary.loc[
    acf_fine_summary["observable"].eq("m")
    & acf_fine_summary["mode"].eq("mixed")
].copy()

print(
    fine_contacts.loc[fine_contacts["N"].eq(32)]
    .pivot(index="K", columns=["shape", "repeat"], values="status")
    .to_string()
)


contact_rows = []

for grid, summary, trajectories in (
    ("coarse", acf_summary, series),
    ("fine", acf_fine_summary, series_fine),
):
    contacts = summary.loc[
        summary["observable"].eq("m")
        & summary["mode"].eq("mixed")
        & summary["N"].isin([16, 32, 48, 64])
    ]

    for (N, k_index, K), runs in contacts.groupby(["N", "K_index", "K"]):
        # A missing burn-in leaves the production interval undefined.
        if runs["burnin"].isna().any():
            continue

        run_ids = list(zip(runs["shape"], runs["repeat"]))
        expected = {(s, r) for s in ("horizontal", "vertical") for r in (0, 1)}
        if len(run_ids) != len(expected) or set(run_ids) != expected:
            raise ValueError(f"Incomplete or duplicate runs: {grid}, N={N}, K={K}")

        if (runs["M"] < 4).any():
            continue

        lengths = runs["M"].to_numpy(dtype=float)
        weights = lengths / lengths.sum()
        mean_m = np.dot(weights, runs["mean"].to_numpy(dtype=float))

        # rho_s uses the ACF errors already calculated for m.
        rho_s = mean_m / N
        rho_errors = runs["se"].to_numpy(dtype=float) / N
        se_rho_s = np.linalg.norm(weights * rho_errors)
        n_rho_pass = runs["status"].eq("passes_acf_checks").sum()

        # chi_m gets its own ACF calculation, regardless of n_rho_pass.
        chi_runs = []
        chi_errors = []
        n_chi_pass = 0

        for run in runs.itertuples(index=False):
            key = (N, k_index, "mixed", run.shape, run.repeat)
            arrays = trajectories[key]
            m = arrays["m"][arrays["sweep"] > run.burnin].astype(float)

            if len(m) != run.M or not np.isclose(m.mean(), run.mean):
                raise ValueError(f"Trajectory and ACF summary disagree: {grid}, {key}")

            fluct = (m - mean_m)**2 / N
            chi_runs.append(fluct.mean())

            se = np.nan
            if np.any(fluct != fluct[0]):
                _, rho = estimate_autocorrelation(fluct, max_lag=len(m) // 4)
                check = select_integration_window(rho, n_samples=len(m), c=5.0)

                if check["window_found"]:
                    se = np.sqrt(2 * check["tau_int"] * fluct.var(ddof=1) / len(m))
                    n_chi_pass += int(check["length_check"])

            chi_errors.append(se)

        contact_rows.append({
            "grid": grid,
            "N": N,
            "K_index": k_index,
            "K": K,
            "mean_m": mean_m,
            "rho_s": rho_s,
            "se_rho_s": se_rho_s,
            "n_rho_pass": n_rho_pass,
            "chi_m": np.dot(weights, chi_runs),
            "se_chi": np.linalg.norm(weights * np.asarray(chi_errors)),
            "n_chi_pass": n_chi_pass,
        })

contact_results = (
    pd.DataFrame(contact_rows)
    .sort_values(["N", "K"])
    .reset_index(drop=True)
)
fine_summary = contact_results.loc[contact_results["grid"].eq("fine")].copy()
rho_plot = contact_results.copy()
chi_plot = contact_results.copy()

cols = ["grid", "N", "K", "rho_s", "se_rho_s", "n_rho_pass",
        "chi_m", "se_chi", "n_chi_pass"]

print(contact_results.loc[
    contact_results["N"].eq(48) & contact_results["K"].eq(1.00),
    cols,
].round(4).to_string(index=False))

print("GYRATION ANALYSIS")
gyration_rows = []

for grid, summary in (("coarse", acf_summary), ("fine", acf_fine_summary)):
    selected = summary.loc[
        summary["mode"].eq("mixed")
        & summary["N"].isin([16, 32, 48, 64])
        & summary["observable"].isin(["rg2", "rg2_parallel", "rg2_perpendicular"])
    ]

    for (N, K, observable), runs in selected.groupby(["N", "K", "observable"]):
        expected = {(s, r) for s in ("horizontal", "vertical") for r in (0, 1)}
        run_ids = list(zip(runs["shape"], runs["repeat"]))
        if len(run_ids) != 4 or set(run_ids) != expected:
            raise ValueError(f"Incomplete or duplicate runs: {grid}, {N}, {K}, {observable}")

        row = {
            "grid": grid, "N": N, "K": K, "observable": observable,
            "mean": np.nan, "se": np.nan,
            "n_pass": runs["status"].eq("passes_acf_checks").sum(),
            "M_min": runs["M"].min(),
        }

        if runs["mean"].notna().all() and runs["M"].gt(0).all():
            weights = runs["M"].to_numpy(dtype=float)
            weights /= weights.sum()

            row["mean"] = np.dot(weights, runs["mean"].to_numpy())
            row["se"] = np.linalg.norm(weights * runs["se"].to_numpy())

        gyration_rows.append(row)

gyration_results = pd.DataFrame(gyration_rows)

check = gyration_results.loc[
    gyration_results["grid"].eq("coarse")
    & gyration_results["N"].eq(16)
    & gyration_results["K"].eq(0.0),
    ["observable", "mean", "se", "n_pass", "M_min"],
]
print(check.round(4).to_string(index=False))

components = gyration_results.loc[
    gyration_results["observable"].isin(["rg2_parallel", "rg2_perpendicular"])
].copy()

components["with_error"] = np.isfinite(components["se"])
components["will_plot"] = components["n_pass"].eq(4) & components["with_error"]

print(
    components.groupby("observable").agg(
        rows=("N", "size"),
        with_error=("with_error", "sum"),
        will_plot=("will_plot", "sum"),
    )
)

print(components.loc[
    components["grid"].eq("coarse")
    & components["N"].eq(16)
    & components["K"].eq(0.0),
    ["observable", "mean", "se", "n_pass", "will_plot"],
].to_string(index=False))

print("GYRATION RATIO")
anisotropy_rows = []

for grid, trajectories, cuts, K_values in (
    ("coarse", series, burnins, settings["K_values"]),
    ("fine", series_fine, burnins_fine, K_values_fine),
):
    for (N, k_index, mode), Bx in cuts["rg2_parallel"].items():
        if mode != "mixed" or N not in (16, 32, 48, 64):
            continue

        By = cuts["rg2_perpendicular"][(N, k_index, mode)]
        if Bx is None or By is None:
            continue
        B = max(Bx, By)

        pairs = []
        for shape in settings["shapes"]:
            for repeat in settings["repeat_ids"]:
                key = (N, k_index, mode, shape, repeat)
                if key in trajectories:
                    arrays = trajectories[key]
                    keep = arrays["sweep"] > B
                    pairs.append((
                        arrays["rg2_parallel"][keep],
                        arrays["rg2_perpendicular"][keep],
                    ))

        if len(pairs) != 4 or any(len(x) < 4 for x, y in pairs):
            continue

        M_total = sum(len(x) for x, y in pairs)
        mean_x = sum(x.sum() for x, y in pairs) / M_total
        mean_y = sum(y.sum() for x, y in pairs) / M_total
        if mean_y == 0:
            continue

        A = mean_x / mean_y
        weighted_errors = []
        n_pass = 0

        for x, y in pairs:
            M = len(x)
            z = (x - A * y) / mean_y
            se = np.nan

            if np.any(z != z[0]):
                _, rho = estimate_autocorrelation(z, max_lag=M // 4)
                check = select_integration_window(rho, n_samples=M, c=5.0)
                if check["window_found"]:
                    se = np.sqrt(2 * check["tau_int"] * z.var(ddof=1) / M)
                    n_pass += int(check["length_check"])

            weighted_errors.append((M / M_total) * se)

        anisotropy_rows.append({
            "grid": grid, "N": N, "K": K_values[k_index], "burnin": B,
            "anisotropy": A, "se": np.linalg.norm(weighted_errors),
            "n_pass": n_pass,
        })

anisotropy_results = pd.DataFrame(anisotropy_rows).sort_values(["N", "K"])

fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
colors = {16: "tab:blue", 32: "tab:orange", 48: "tab:green", 64: "tab:red"}

for N, group in anisotropy_results.groupby("N", sort=True):
    points = group.loc[group["n_pass"].eq(4) & group["se"].notna()]
    if points.empty:
        continue
    ax.errorbar(
        points["K"], points["anisotropy"], yerr=points["se"],
        fmt="o", capsize=3, markersize=4, color=colors[N], label=f"N = {N}",
    )

ax.axhline(1, color="0.5", linestyle="--", linewidth=1)
ax.set_yscale("log")
ax.set_xlabel(r"$K=\beta\epsilon$")
ax.set_ylabel(r"$\langle R_{g,\parallel}^2\rangle/"
              r"\langle R_{g,\perp}^2\rangle$")
ax.legend()
ax.grid(alpha=0.2)
fig.savefig(os.path.join(output_dir, "anisotropy_vs_K.pdf"), dpi=300)
plt.show()
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True,
                         constrained_layout=True)

panels = [
    ("rg2_parallel", r"$\langle R_{g,\parallel}^2\rangle$"),
    ("rg2_perpendicular", r"$\langle R_{g,\perp}^2\rangle$"),
]

for ax, (observable, ylabel) in zip(axes, panels):
    points = gyration_results.loc[
        gyration_results["observable"].eq(observable)
        & gyration_results["n_pass"].eq(4)
        & gyration_results["se"].notna()
    ]

    for N, group in points.groupby("N", sort=True):
        group = group.sort_values("K")
        ax.errorbar(
            group["K"], group["mean"], yerr=group["se"],
            fmt="o", markersize=4, capsize=3, label=f"N = {N}",
            color={16: "tab:blue", 32: "tab:orange",
                   48: "tab:green", 64: "tab:red"}[N],
        )

    ax.set_xlabel(r"$K=\beta\epsilon$")
    ax.set_ylabel(ylabel)
    ax.grid()
    ax.legend()
plt.savefig(os.path.join(output_dir, "rg2_par-rg2_perp-vs-K.pdf"), dpi=300, bbox_inches='tight')
plt.show()
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4.5))
coarse_K = np.asarray(settings["K_values"])

for N, group in chi_plot.groupby("N", sort=True):
    K_grid = np.union1d(coarse_K, group["K"].to_numpy())
    points = group.set_index("K").reindex(K_grid)
    valid = points["se_chi"].notna()

    if valid.any():
        ax.errorbar(
            K_grid,
            points["chi_m"].where(valid),
            yerr=points["se_chi"],
            fmt="o--",
            capsize=3,
            label=f"N = {N}",
        )

ax.set_xlabel(r"$K=\beta\epsilon$")
ax.set_ylabel(r"$\chi_m=(\langle m^2\rangle-\langle m\rangle^2)/N$")
ax.set_xticks(coarse_K)
ax.legend()
ax.grid(alpha=0.2)
fig.tight_layout()
plt.savefig(os.path.join(output_dir, "chi.pdf"), dpi=300, bbox_inches='tight')
plt.show()
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4.5))

for N, points in rho_plot.groupby("N", sort=True):
    ax.errorbar(
        points["K"],
        points["rho_s"],
        yerr=points["se_rho_s"],
        fmt="o",
        capsize=3,
        label=f"N = {N}", markersize=2,
    )

ax.set_xlabel(r"$K=\beta\epsilon$")
ax.set_ylabel(r"$\rho_s=\langle m\rangle/N$")
ax.set_xticks(settings["K_values"])
ax.legend()
ax.grid(alpha=0.2)
fig.tight_layout()

plt.savefig(os.path.join(output_dir, "rho-vs-K.pdf"), dpi=300, bbox_inches='tight')
plt.show()
plt.close(fig)

print("AAAA")
check_085 = fine_contacts.loc[
    fine_contacts["N"].eq(32) & fine_contacts["K_index"].eq(3),
    ["K", "shape", "repeat", "burnin", "M", "mean", "se",
     "tau_int", "n_eff", "status"],
].copy()

# Extra sweeps needed to reach M >= 50*tau, if tau stays similar.
check_085["extra_est"] = (
    (50 * check_085["tau_int"] - check_085["M"])
    .clip(lower=0)
    .apply(np.ceil)
    .astype("Int64")
)

print(check_085.sort_values(["repeat", "shape"]).round(2).to_string(index=False))

print("48 ANALYSIS")
# 1. Contact ACF status for each start and repeat.
contacts_48 = fine_contacts.loc[fine_contacts["N"].eq(48)]

print(contacts_48.pivot(
    index="K", columns=["shape", "repeat"], values="status"
).to_string())

# 2. Pooled contact fractions and susceptibilities.
cols = ["K", "rho_s", "se_rho_s", "chi_m", "se_chi", "n_chi_pass"]
print(fine_summary.loc[
    fine_summary["N"].eq(48), cols
].sort_values("K").round(4).to_string(index=False))

print(contacts_48.pivot(
    index="K",
    columns=["shape", "repeat"],
    values="mean",
).round(2).to_string())

rows = []
print("LOOK at this")
for i in (3,4):  # fine-grid K = 0.80, 0.85, 0.90
    for start in range(70_000, 250_000, 20_000):
        stop = start + 20_000
        row = {
            "K": settings_fine_48["K_values"][i],
            "sweeps": f"{start // 1000}k–{stop // 1000}k",
        }

        for shape in ("horizontal", "vertical"):
            for repeat in (0, 1):
                arrays = series_fine_48[(48, i, "mixed", shape, repeat)]
                t = arrays["sweep"]
                row[f"{shape}_{repeat}"] = arrays["m"][
                    (t > start) & (t <= stop)
                ].mean()

        rows.append(row)

print(pd.DataFrame(rows).set_index(["K", "sweeps"]).round(2).to_string())

for i in (2, 3):  # fine-grid K = 0.80, 0.85
    K = settings_fine_48["K_values"][i]
    B = burnins_fine["m"][(48, i, "mixed")]

    traces = {}
    for shape in ("horizontal", "vertical"):
        for repeat in (0, 1):
            arrays = series_fine_48[(48, i, "mixed", shape, repeat)]
            traces[(shape, repeat)] = arrays["m"][arrays["sweep"] > B].astype(float)

    M_total = sum(len(m) for m in traces.values())
    mean_m = sum(m.sum() for m in traces.values()) / M_total
    chi = 0.0
    weighted_errors = []

    print(f"\nK = {K:.2f}, burn-in = {B}")
    for (shape, repeat), m in traces.items():
        fluct = (m - mean_m)**2 / 48
        weight = len(m) / M_total
        chi += weight * fluct.mean()

        _, rho = estimate_autocorrelation(fluct, max_lag=len(m) // 4)
        check = select_integration_window(rho, n_samples=len(m), c=5.0)

        se = np.nan
        status = "no_window"
        if check["window_found"]:
            se = np.sqrt(2 * check["tau_int"] * fluct.var(ddof=1) / len(m))
            status = "passes" if check["length_check"] else "too_short"

        weighted_errors.append(weight * se)
        print(f"  {shape:10s} {repeat}: contribution={fluct.mean():.3f}, "
              f"SE={se:.3f}, {status}")

    print(f"  pooled chi_m={chi:.4f}, SE={np.linalg.norm(weighted_errors):.4f}")


i = 3  # N=48 fine grid, K=0.85
B = burnins_fine["m"][(48, i, "mixed")]

fig, ax = plt.subplots(figsize=(7, 4))

for shape in ("horizontal", "vertical"):
    for repeat in (0, 1):
        arrays = series_fine_48[(48, i, "mixed", shape, repeat)]
        m = arrays["m"][arrays["sweep"] > B].astype(int)
        counts = np.bincount(m, minlength=49)
        ax.step(
            np.arange(49), counts / counts.sum(), where="mid",
            label=f"{shape}, repeat {repeat}",
        )

ax.set(xlabel="Wall contacts $m$", ylabel="$P(m)$", title="$N=48$, $K=0.85$")
ax.legend()
fig.tight_layout()

plt.savefig(os.path.join(output_dir, "hist.png"), dpi=300, bbox_inches='tight')
plt.show()
plt.close(fig)

print("LOOK AT THIS")
N, i = 48, 4  # fine grid, K = 0.90
original_B = burnins_fine["m"][(N, i, "mixed")]

for B in (original_B, 150_000):
    traces = []
    for shape in ("horizontal", "vertical"):
        for repeat in (0, 1):
            arrays = series_fine_48[(N, i, "mixed", shape, repeat)]
            traces.append(arrays["m"][arrays["sweep"] > B].astype(float))

    # The four runs have equal retained lengths at each cutoff.
    mean_m = np.mean([m.mean() for m in traces])
    chi_runs, errors = [], []
    n_pass = 0

    for m in traces:
        fluct = (m - mean_m)**2 / N
        chi_runs.append(fluct.mean())

        _, rho = estimate_autocorrelation(fluct, max_lag=len(m) // 4)
        check = select_integration_window(rho, n_samples=len(m), c=5.0)

        se = np.nan
        if check["window_found"]:
            se = np.sqrt(2 * check["tau_int"] * fluct.var(ddof=1) / len(m))
            n_pass += int(check["length_check"])
        errors.append(se)

    print(f"B={B}, rho_s={mean_m/N:.4f}, "
          f"chi_m={np.mean(chi_runs):.4f}, "
          f"SE={np.linalg.norm(errors)/4:.4f}, passes={n_pass}/4")
    print("  per-run chi contributions:", np.round(chi_runs, 3))

print("64 AAAA")
# 1. Pooled results for all six N=64 fine-grid temperatures.
cols = ["K", "rho_s", "se_rho_s", "n_rho_pass",
        "chi_m", "se_chi", "n_chi_pass"]

fine64 = contact_results.loc[
    contact_results["grid"].eq("fine") & contact_results["N"].eq(64)
].sort_values("K")

print(fine64[cols].round(4).to_string(index=False))

# 2. Individual contact runs around the jump in rho_s.
runs64 = acf_fine_summary.loc[
    acf_fine_summary["N"].eq(64)
    & acf_fine_summary["mode"].eq("mixed")
    & acf_fine_summary["observable"].eq("m")
    & acf_fine_summary["K_index"].eq(1)
].sort_values(["K", "repeat", "shape"]).copy()

halves = []
for run in runs64.itertuples(index=False):
    key = (64, run.K_index, "mixed", run.shape, run.repeat)
    arrays = series_fine_64[key]

    if pd.isna(run.burnin) or run.M < 4:
        halves.append((np.nan, np.nan))
        continue

    m = arrays["m"][arrays["sweep"] > run.burnin]
    if len(m) != run.M or not np.isclose(m.mean(), run.mean):
        raise ValueError(f"Trajectory and ACF summary disagree for {key}")

    mid = len(m) // 2
    halves.append((m[:mid].mean(), m[mid:].mean()))

runs64[["first_half", "second_half"]] = halves

cols = ["K", "shape", "repeat", "burnin", "M", "mean", "se",
        "n_eff", "status", "first_half", "second_half"]
print(runs64[cols].round(2).to_string(index=False))


for i in (2, 3):  # fine-grid K = 0.80, 0.85
    K = settings_fine_64["K_values"][i]
    B = burnins_fine["m"][(64, i, "mixed")]

    traces = {}
    for shape in ("horizontal", "vertical"):
        for repeat in (0, 1):
            arrays = series_fine_64[(64, i, "mixed", shape, repeat)]
            traces[(shape, repeat)] = arrays["m"][arrays["sweep"] > B].astype(float)

    M_total = sum(len(m) for m in traces.values())
    mean_m = sum(m.sum() for m in traces.values()) / M_total
    chi = 0.0
    weighted_errors = []

    print(f"\nK = {K:.2f}, burn-in = {B}")
    for (shape, repeat), m in traces.items():
        fluct = (m - mean_m)**2 / 64
        weight = len(m) / M_total
        chi += weight * fluct.mean()

        _, rho = estimate_autocorrelation(fluct, max_lag=len(m) // 4)
        check = select_integration_window(rho, n_samples=len(m), c=5.0)

        se = np.nan
        status = "no_window"
        if check["window_found"]:
            se = np.sqrt(2 * check["tau_int"] * fluct.var(ddof=1) / len(m))
            status = "passes" if check["length_check"] else "too_short"

        weighted_errors.append(weight * se)
        print(f"  {shape:10s} {repeat}: contribution={fluct.mean():.3f}, "
              f"SE={se:.3f}, {status}")

    print(f"  pooled chi_m={chi:.4f}, SE={np.linalg.norm(weighted_errors):.4f}")

rows = []

for start in range(100_000, 300_000, 20_000):
    stop = start + 20_000
    row = {"sweeps": f"{start // 1000}k–{stop // 1000}k"}

    for shape in ("horizontal", "vertical"):
        for repeat in (0, 1):
            arrays = series_fine_64[(64, 3, "mixed", shape, repeat)]  # K = 0.85
            t = arrays["sweep"]
            row[f"{shape}_{repeat}"] = arrays["m"][(t > start) & (t <= stop)].mean()

    rows.append(row)

print(pd.DataFrame(rows).set_index("sweeps").round(2).to_string())


N, i = 64, 3  # fine grid, K = 0.90


for B in (45_000, 200_000):
    traces = []
    for shape in ("horizontal", "vertical"):
        for repeat in (0, 1):
            arrays = series_fine_64[(N, i, "mixed", shape, repeat)]
            traces.append(arrays["m"][arrays["sweep"] > B].astype(float))

    # The four runs have equal retained lengths at each cutoff.
    mean_m = np.mean([m.mean() for m in traces])
    chi_runs, errors = [], []
    n_pass = 0

    for m in traces:
        fluct = (m - mean_m)**2 / N
        chi_runs.append(fluct.mean())

        _, rho = estimate_autocorrelation(fluct, max_lag=len(m) // 4)
        check = select_integration_window(rho, n_samples=len(m), c=5.0)

        se = np.nan
        if check["window_found"]:
            se = np.sqrt(2 * check["tau_int"] * fluct.var(ddof=1) / len(m))
            n_pass += int(check["length_check"])
        errors.append(se)

    print(f"B={B}, rho_s={mean_m/N:.4f}, "
          f"chi_m={np.mean(chi_runs):.4f}, "
          f"SE={np.linalg.norm(errors)/4:.4f}, passes={n_pass}/4")
    print("  per-run chi contributions:", np.round(chi_runs, 3))


print("FANGSBGSUIGBA")
group = (48, 8, "mixed")  # coarse grid: K = 2.00
B = max(burnins["rg2_parallel"][group],
        burnins["rg2_perpendicular"][group])

for shape in settings["shapes"]:
    for repeat in settings["repeat_ids"]:
        arrays = series[(48, 8, "mixed", shape, repeat)]
        keep = arrays["sweep"] > B
        x = arrays["rg2_parallel"][keep]
        y = arrays["rg2_perpendicular"][keep]

        print(f"{shape:10s} repeat {repeat}: "
              f"parallel={x.mean():.3f}, perpendicular={y.mean():.5f}, "
              f"fraction fully flat={np.mean(y == 0):.3f}")

print("PEAK ANALYSIS")
peak_region = contact_results.loc[
    contact_results["K"].between(0.65, 0.95),
    ["N", "K", "chi_m", "se_chi", "n_chi_pass"],
].sort_values(["N", "K"]).copy()

peak_region["gap_from_highest"] = (
    peak_region.groupby("N")["chi_m"].transform("max")
    - peak_region["chi_m"]
)

print(peak_region.round(4).to_string(index=False))

peak_handle = Line2D(
    [], [], marker="x", linestyle="none", color="black",
    markersize=7, label="Measured grid maximum",
)

rng_peak = np.random.default_rng(20261124)
fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
peak_rows=[]
for N, group in peak_region.groupby("N", sort=True):
    # Use all four fluctuation ACF checks for this primary comparison.
    g = group.loc[
        group["n_chi_pass"].eq(4) & group["se_chi"].notna()
    ].sort_values("K")

    K = g["K"].to_numpy()
    chi = g["chi_m"].to_numpy()
    se = g["se_chi"].to_numpy()

    draws = rng_peak.normal(chi, se, size=(20_000, len(K)))
    winners = draws.argmax(axis=1)
    fractions = np.bincount(winners, minlength=len(K)) / len(winners)

    # K_grid and chi_values must refer to the same eligible points, in the same order.
    K_peak = K[np.argmax(chi)]
    winning_K = K[winners]
    K_low, K_high = np.quantile(
        winning_K, [0.16, 0.84], method="inverted_cdf"
    )

    peak_rows.append({
        "N": N,
        "K_peak": K_peak,
        "K_low": K_low,
        "K_high": K_high,
    })

    # Open circles: area proportional to the fraction of draws won.
    visible = fractions >= 0.01
    ax.scatter(
        np.full(visible.sum(), 1 / N), K[visible],
        s=400 * fractions[visible],
        facecolors="none", edgecolors="tab:blue",
    )

    # Cross: largest actually measured central value.
    ax.plot(1 / N, K[chi.argmax()], "kx", markersize=7)
peak_intervals = pd.DataFrame(peak_rows).sort_values("N")
x = 1.0 / peak_intervals["N"].to_numpy()

ax.vlines(
    x, peak_intervals["K_low"], peak_intervals["K_high"],
    color="black", linewidth=1.3, zorder=3,
)
for endpoint in ("K_low", "K_high"):
    ax.plot(x, peak_intervals[endpoint], linestyle="none",
            marker="_", markersize=9, color="black", zorder=3)

print(peak_intervals.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
ax.set_xticks([1/64, 1/48, 1/32, 1/16], ["1/64", "1/48", "1/32", "1/16"])
ax.set_yticks(np.arange(0.65, 0.951, 0.05))
ax.set_xlabel(r"$1/N$")
ax.set_ylabel(r"Sampled peak position $K_{\rm peak}$")
ax.grid(alpha=0.2)
interval_handle = ax.errorbar(
    [], [], yerr=1, fmt="none", ecolor="black",
    elinewidth=1.3, capsize=3, label="65% confidence interval",
)

circle_handles = [
    ax.scatter(
        [], [], s=400 * fraction,
        facecolors="none", edgecolors="tab:blue",
        label=fr"Peak in {fraction:.0%} of draws".replace("%", r"\%"),
    )
    for fraction in (0.10, 0.50, 0.90)
]

ax.legend(
    handles=[peak_handle, interval_handle, *circle_handles],
    loc="center left", bbox_to_anchor=(1.02, 0.5),
    fontsize=9, labelspacing=0.9,
)
fig.savefig(os.path.join(output_dir, "Kpeak_vs_inverse_N.pdf"), dpi=300)
plt.show()
plt.close(fig)

print("AUTOCORRELATION ANALYSIS")
selection = (
    acf_summary["N"].eq(16)
    & acf_summary["K"].isin([0.50, 0.75, 1.25])
    & acf_summary["observable"].isin(["m", "rg2"])
    & acf_summary["mode"].isin(["local", "mixed"])
)

tau_check = acf_summary.loc[selection, [
    "K", "observable", "mode", "shape", "repeat",
    "burnin", "M", "tau_int", "n_eff", "status",
]].sort_values(["observable", "K", "mode", "shape", "repeat"])

print(tau_check.round(2).to_string(index=False))

k_index = list(settings["K_values"]).index(0.75)

for observable in ("m", "rg2"):
    fig, axes = plot_acf_comparison(
        acf_results,
        settings,
        N=16,
        k_index=k_index,
        observable=observable,
        lag_limit=1000,
    )
    plt.show()
    plt.close(fig)

times = acf_summary.loc[
    acf_summary["N"].eq(16)
    & acf_summary["observable"].eq("m")
    & acf_summary["mode"].isin(["local", "mixed"])
].copy()

fig, axes = plt.subplots(
    1, 2, figsize=(10, 4), sharex=True, sharey=True,
    constrained_layout=True,
)

for ax, mode in zip(axes, ("local", "mixed")):
    runs = times.loc[times["mode"].eq(mode)]

    for shape, color in (("horizontal", "tab:blue"), ("vertical", "tab:orange")):
        for status, marker, fill, label in (
            ("passes_acf_checks", "o", color, "passes"),
            ("too_short", "^", "none", "too short"),
        ):
            points = runs.loc[runs["shape"].eq(shape) & runs["status"].eq(status)]
            if points.empty:
                continue

            ax.plot(
                points["K"], points["tau_int"],
                linestyle="none", marker=marker, markersize=6,
                markeredgecolor=color, markerfacecolor=fill,
                label=f"{shape}, {label}",
            )

    ax.set_title(mode.capitalize())
    ax.set_xlabel(r"$K=\beta\epsilon$")
    ax.set_xticks(settings["K_values"])
    ax.tick_params(axis="x", labelrotation=45)
    ax.set_yscale("log")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)

axes[0].set_ylabel(r"$\tau_{\mathrm{int},m}$ (sweeps)")
fig.suptitle(r"Wall-contact autocorrelation time, $N=16$")
plt.savefig(os.path.join(output_dir, "WallContact.pdf"), dpi=300)
plt.show()
plt.close(fig)

print(pd.crosstab([times["mode"], times["K"]], times["status"]).to_string())

print("ACCEPTED MOVES ANALYSIS")
rows = []

for (N, k_index, mode, shape, repeat), arrays in series.items():
    if N != 16:
        continue

    B = burnins["m"][(N, k_index, mode)]
    if pd.isna(B):
        continue

    keep = arrays["sweep"] > B
    for move in ("end", "corner", "pivot"):
        attempted = arrays[f"{move}_attempted"][keep].sum()
        if attempted == 0:
            continue

        rows.append({
            "K": settings["K_values"][k_index],
            "mode": mode,
            "move": move,
            "attempted": attempted,
            "accepted": arrays[f"{move}_accepted"][keep].sum(),
            "changed": arrays[f"{move}_changed"][keep].sum(),
        })

counts = pd.DataFrame(rows).groupby(
    ["mode", "move", "K"], as_index=False
)[["attempted", "accepted", "changed"]].sum()

counts["acceptance"] = counts["accepted"] / counts["attempted"]
counts["changed_fraction"] = counts["changed"] / counts["attempted"]

fig, axes = plt.subplots(
    1, 2, figsize=(10, 4), sharex=True, sharey=True,
    constrained_layout=True,
)
colors = {"end": "tab:blue", "corner": "tab:orange", "pivot": "tab:green"}

for ax, mode in zip(axes, ("local", "mixed")):
    for move, group in counts.loc[counts["mode"].eq(mode)].groupby("move"):
        ax.plot(group["K"], group["acceptance"], "o-",
                color=colors[move], label=move)

    ax.set_title(mode.capitalize())
    ax.set_xlabel(r"$K=\beta\epsilon$")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.2)
    ax.legend()

axes[0].set_ylabel("Accepted moves / attempted moves")
fig.suptitle(r"Move acceptance, $N=16$")
plt.savefig(os.path.join(output_dir, "Move_acceptance.pdf"), dpi=300)
plt.show()
plt.close(fig)

print(counts.loc[counts["move"].eq("pivot"),
                 ["K", "acceptance", "changed_fraction"]]
      .round(3).to_string(index=False))

N = 16
fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)

for K in (0.50, 0.75, 1.25):
    k_index = list(settings["K_values"]).index(K)
    B = burnins["m"][(N, k_index, "mixed")]
    counts_m = np.zeros(N + 1, dtype=np.int64)

    for shape in settings["shapes"]:
        for repeat in settings["repeat_ids"]:
            run = series[(N, k_index, "mixed", shape, repeat)]
            m = run["m"][run["sweep"] > B].astype(int)
            counts_m += np.bincount(m, minlength=N + 1)

    probability = counts_m / counts_m.sum()
    contacts = np.arange(N + 1)
    ax.plot(contacts, probability, "o-", markersize=4, label=f"K = {K:.2f}")

    # Compare these moments with your existing rho and chi table.
    mean_m = np.dot(contacts, probability)
    chi_m = np.dot((contacts - mean_m)**2, probability) / N
    print(f"K={K:.2f}  rho_s={mean_m / N:.4f}  chi_m={chi_m:.4f}")

ax.set_xlabel(r"Wall contacts $m$")
ax.set_ylabel(r"$P(m)$")
ax.set_title(r"Contact distribution, $N=16$, mixed dynamics")
ax.set_xticks(range(0, N + 1, 2))
ax.legend()
plt.savefig(os.path.join(output_dir, "Contact_distribution.png"), dpi=300)
plt.show()
plt.close(fig)

N = 16
K_values = (0.50, 0.75, 1.25)
fig, axes = plt.subplots(
    1, 3, figsize=(11, 3.8), sharex=True, sharey=True,
    constrained_layout=True,
)

for ax, K in zip(axes, K_values):
    k_index = list(settings["K_values"]).index(K)
    B = burnins["m"][(N, k_index, "mixed")]

    contacts = []
    candidates = []
    for shape in settings["shapes"]:
        for repeat in settings["repeat_ids"]:
            run = series[(N, k_index, "mixed", shape, repeat)]
            contacts.append(run["m"][run["sweep"] > B])

            for sweep, xy in zip(run["snapshot_sweeps"], run["snapshot_positions"]):
                if sweep > B:
                    m = np.count_nonzero(xy[:, 1] == 0)
                    candidates.append((m, xy))

    median_m = np.median(np.concatenate(contacts))
    m, xy = min(candidates, key=lambda item: abs(item[0] - median_m))

    ax.axhline(0, color="0.45", linewidth=1)
    ax.plot(xy[:, 0], xy[:, 1], "o-", markersize=4, color="tab:blue")
    ax.plot(xy[0, 0], xy[0, 1], "s", color="black", markersize=6)
    #ax.set_aspect("equal", adjustable="box")
    ax.set_title(fr"$K={K:.2f},\quad m={m}$")
    ax.set_xlabel(r"$x$")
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

axes[0].set_ylabel(r"$y$")
#fig.suptitle(r"$N=64$, mixed dynamics")
plt.savefig(os.path.join(output_dir, "representative_conformations_N16.pdf"), dpi=300)
plt.show()
plt.close(fig)

print("TASK 4")
from collections import Counter

lengths = (16, 32, 48, 64)
validation_K = (0.0, 0.75, 1.50)
starts = (
    AdsorbingWalkstate.make_vertical_walk,
    AdsorbingWalkstate.make_horizontal_walk,
)
validation_rows = []

for N in lengths:
    for K in validation_K:
        for start_id, make_walk in enumerate(starts):
            rng = np.random.default_rng([7319, N, round(100 * K), start_id])
            walk = make_walk(N)
            walk.validate_state()

            accepted = Counter()
            changed = Counter()

            for sweep in range(500):
                for step in range(N + 1):
                    attempt = attempt_pivot if step == 0 else attempt_local
                    move = attempt(walk, K, rng)

                    if move.accepted:
                        try:
                            walk.validate_state()
                        except ValueError as exc:
                            raise RuntimeError(
                                f"N={N}, K={K}, start={start_id}, sweep={sweep}, "
                                f"step={step}, move={move.move_type}"
                            ) from exc

                        accepted[move.move_type] += 1
                        changed[move.move_type] += int(move.changed)

            for move in ("corner", "end", "pivot"):
                validation_rows.append({
                    "N": N, "K": K, "start": start_id, "move": move,
                    "accepted": accepted[move], "changed": changed[move],
                })

validation = pd.DataFrame(validation_rows)
print(validation[["accepted", "changed"]].sum())

coverage = validation.groupby(["N", "K"])["changed"].sum().unstack("K")

fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
x = np.arange(len(coverage))
width = 0.24

for j, K in enumerate(validation_K):
    ax.bar(x + (j - 1) * width, coverage[K], width, label=fr"$K={K:g}$")

ax.set_xticks(x, labels=coverage.index)
ax.set_xlabel(r"Chain length $N$")
ax.set_ylabel("Configuration changes checked")
ax.legend()
plt.savefig(os.path.join(output_dir, "Chain_length_changes.png"), dpi=300)
plt.savefig(os.path.join(output_dir, "Chain_length_changes.pdf"), dpi=300)
plt.show()
plt.close(fig)


N = 64
block_size = 5_000
cases = [(0.75, 2_000), (1.00, 200_000)]

colors = {"horizontal": "tab:blue", "vertical": "tab:orange"}
styles = {0: "-", 1: "--"}

fig, axes = plt.subplots(
    1, 2, figsize=(11, 4), sharex=True, sharey=True,
    constrained_layout=True,
)

for ax, (K, burnin) in zip(axes, cases):
    k_index = list(settings["K_values"]).index(K)

    for shape in ("horizontal", "vertical"):
        for repeat in (0, 1):
            run = series[(N, k_index, "mixed", shape, repeat)]
            sweeps = np.asarray(run["sweep"])
            contacts = np.asarray(run["m"])

            print(f"K={K:.2f}, {shape}, repeat {repeat}: "
                  f"last sweep = {sweeps[-1]:,}")

            # Sweep 0 is the prescribed starting configuration.
            # The first block contains sweeps 1 through 5,000.
            keep = sweeps > 0
            trace = pd.DataFrame({
                "sweep": sweeps[keep],
                "m": contacts[keep],
            })
            block_id = (trace["sweep"] - 1) // block_size
            blocks = trace.groupby(block_id).mean()

            ax.plot(
                blocks["sweep"] / 1_000, blocks["m"],
                color=colors[shape], linestyle=styles[repeat],
                linewidth=1.4, label=f"{shape}, repeat {repeat}",
            )

    ax.axvline(burnin / 1_000, color="black", linestyle=":", linewidth=1.5)
    ax.set_title(fr"$K={K:.2f}$, $B={burnin // 1_000}\,000$")
    ax.set_xlabel(r"Monte Carlo time ($10^3$ sweeps)")
    ax.grid(alpha=0.2)

axes[0].set_xlim(left=0)
axes[0].set_ylabel(r"$m$ (5,000-sweep block mean)")
axes[0].legend(fontsize=8)
fig.suptitle(r"Equilibration of wall contacts, $N=64$, mixed dynamics")
plt.savefig(os.path.join(output_dir, "Equilibrium_trajectories.pdf"), dpi=300)
plt.show()
plt.close(fig)

N, K = 16, 0.25
k_index = list(settings["K_values"]).index(K)
lag_limit = 1_000

fig, axes = plot_acf_comparison(
    acf_results, settings,
    N=N, k_index=k_index, observable="m", lag_limit=lag_limit,
)

for ax, shape in zip(axes, ("vertical", "horizontal")):
    for mode, color in (("local", "tab:blue"), ("mixed", "tab:orange")):
        for repeat in settings["repeat_ids"]:
            key = (N, k_index, mode, shape, repeat, "m")
            result = acf_results.get(key)
            if result is None or not result["length_check"]:
                continue

            W = int(result["window"])
            if W <= lag_limit:
                ax.plot(W, result["rho"][W], "o", color=color, markersize=5)

fig.suptitle(r"Wall-contact autocorrelation at $N=16$, $K=0.25$")
plt.savefig(os.path.join(output_dir, "autocorrelation.pdf"), dpi=300)
plt.show()
plt.close(fig)

runs = acf_summary.loc[
    acf_summary["N"].eq(N)
    & acf_summary["K_index"].eq(k_index)
    & acf_summary["mode"].eq("mixed")
    & acf_summary["observable"].eq("m")
].sort_values(["shape", "repeat"])

expected = {(shape, repeat) for shape in ("horizontal", "vertical")
                            for repeat in (0, 1)}
if len(runs) != 4 or set(zip(runs["shape"], runs["repeat"])) != expected:
    raise ValueError("Expected one row per start and repeat in the coarse summary.")
if not runs["status"].eq("passes_acf_checks").all():
    raise ValueError("Check the ACF statuses for this pooling example.")

weights = runs["M"].to_numpy(dtype=float)
weights /= weights.sum()
means = runs["mean"].to_numpy(dtype=float)
errors = runs["se"].to_numpy(dtype=float)

pooled_mean = np.dot(weights, means)
pooled_se = np.linalg.norm(weights * errors)

fig, ax = plt.subplots(figsize=(6.5, 3.8), constrained_layout=True)
ax.axhspan(
    pooled_mean - pooled_se, pooled_mean + pooled_se,
    color="0.85", label=r"Pooled mean $\pm$ 1 SE",
)
ax.axhline(pooled_mean, color="black", linewidth=1)

labels = []
for x, row in enumerate(runs.itertuples(index=False)):
    color = "tab:blue" if row.shape == "horizontal" else "tab:orange"
    ax.errorbar(x, row.mean, yerr=row.se, fmt="o", capsize=4, color=color)
    labels.append(f"{row.shape.capitalize()}\nrepeat {row.repeat}")

ax.set_xticks(range(len(runs)), labels=labels)
ax.set_ylabel(r"Mean wall contacts $\langle m\rangle$")
ax.set_title(r"Pooling four mixed runs at $N=16$, $K=0.75$")
ax.legend()
plt.savefig(os.path.join(output_dir, "Pooling_four_mixed_runs.pdf"), dpi=300)
plt.show()
plt.close(fig)

print(f"Pooled mean contacts = {pooled_mean:.4f} ± {pooled_se:.4f}")


eligible = contact_results.loc[
    contact_results["K"].between(0.65, 0.95)
    & contact_results["n_chi_pass"].eq(4)
    & contact_results["se_chi"].notna()
].copy()

peak_indices = eligible.groupby("N")["chi_m"].idxmax()
peaks = eligible.loc[peak_indices].sort_values("N")

fig, ax = plt.subplots(figsize=(5.5, 4), constrained_layout=True)

ax.errorbar(
    peaks["N"], peaks["chi_m"], yerr=peaks["se_chi"],
    fmt="o", color="black", markersize=6, capsize=4,
)
ax.set_xticks(peaks["N"])
ax.set_xlabel(r"Chain length $N$")
ax.set_ylabel(r"Measured peak height $\chi_m(K_{\mathrm{peak}})$")
ax.grid(alpha=0.2)
plt.savefig(os.path.join(output_dir, "chi-peak-vs-K.pdf"), dpi=300)
plt.show()
plt.close(fig)

lengths = (16, 32, 48, 64)
couplings = (0.50, 0.75, 1.00)
reviewed_B = {(48, 1.00): 150_000, (64, 1.00): 200_000}
colors = {0.50: "tab:blue", 0.75: "tab:orange", 1.00: "tab:green"}

fig, axes = plt.subplots(
    2, 2, figsize=(9, 6), sharey=True, constrained_layout=True,
)

for ax, N in zip(axes.flat, lengths):
    for K in couplings:
        k_index = list(settings["K_values"]).index(K)
        B = reviewed_B.get((N, K), burnins["m"][(N, k_index, "mixed")])
        if pd.isna(B):
            raise ValueError(f"Unresolved contact burn-in for N={N}, K={K}")

        counts = np.zeros(N + 1, dtype=np.int64)
        for shape in ("horizontal", "vertical"):
            for repeat in (0, 1):
                run = series[(N, k_index, "mixed", shape, repeat)]
                m = run["m"][run["sweep"] > B].astype(int)
                if m.size == 0:
                    raise ValueError(
                        f"No retained data for N={N}, K={K}, {shape}, repeat {repeat}"
                    )
                counts += np.bincount(m, minlength=N + 1)

        contacts = np.arange(N + 1)
        prob = counts / counts.sum()
        mean_m = np.dot(contacts, prob)
        chi_m = np.dot((contacts - mean_m)**2, prob) / N
        print(f"N={N:2d}, K={K:.2f}, B={B:6.0f}, "
              f"rho_s={mean_m / N:.4f}, chi_m={chi_m:.4f}")

        provisional = (N, K) in reviewed_B
        ax.plot(
            contacts, prob, color=colors[K],
            linestyle="--" if provisional else "-",
            linewidth=1.5, label=fr"$K={K:.2f}$",
        )

    ax.set_title(fr"$N={N}$")
    ax.set_xlim(0, N)
    ax.set_ylim(bottom=0)
    ax.set_xlabel(r"Wall contacts $m$")

for ax in axes[:, 0]:
    ax.set_ylabel(r"$P(m)$")

axes[0, 0].legend()
plt.savefig(os.path.join(output_dir, "Contact-distribution.pdf"), dpi=300)
plt.show()
plt.close(fig)

from scipy.optimize import curve_fit

g = gyration_results.loc[
    gyration_results["observable"].eq("rg2_perpendicular")
    & gyration_results["K"].eq(0.0)
    & gyration_results["n_pass"].eq(4),
    ["N", "mean", "se"],
].sort_values("N")

if g["N"].tolist() != [16, 32, 48, 64]:
    raise ValueError("Expected one K=0 perpendicular estimate for each chain length.")

N = g["N"].to_numpy(dtype=float)
y = g["mean"].to_numpy(dtype=float)
se = g["se"].to_numpy(dtype=float)

if not (np.isfinite(y).all() and np.isfinite(se).all() and (se > 0).all()):
    raise ValueError("Check the gyration estimates and their standard errors.")

# Scaling N by 32 makes the amplitude the fitted value at N=32.
model = lambda n, a32, nu: a32 * (n / 32.0)**(2 * nu)

for n_min in (16, 32):
    keep = N >= n_min
    params, cov = curve_fit(
        model, N[keep], y[keep],
        sigma=se[keep], absolute_sigma=True,
        p0=(y[N == 32][0], 0.75),
    )
    a32, nu = params
    se_nu = np.sqrt(cov[1, 1])
    residuals = (y[keep] - model(N[keep], a32, nu)) / se[keep]

    print(
        f"N >= {n_min}: nu_perp = {nu:.4f} ± {se_nu:.4f}, "
        f"chi² = {np.sum(residuals**2):.2f} "
        f"for {keep.sum() - 2} degrees of freedom"
    )

contacts = contact_results.loc[
    contact_results["K"].between(0.25, 1.00)
    & contact_results["n_rho_pass"].eq(4)
    & contact_results["se_rho_s"].notna(),
    ["N", "K", "rho_s", "se_rho_s"],
].copy()

contacts["mean_m"] = contacts["N"] * contacts["rho_s"]
contacts["se_m"] = contacts["N"] * contacts["se_rho_s"]

fig, ax = plt.subplots(figsize=(6.5, 4), constrained_layout=True)

for small, large in [(16, 32), (32, 64)]:
    a = contacts.loc[contacts["N"].eq(small)]
    b = contacts.loc[contacts["N"].eq(large)]
    pair = a.merge(b, on="K", suffixes=("_a", "_b"),
                   validate="one_to_one").sort_values("K")

    phi_eff = np.log(pair["mean_m_b"] / pair["mean_m_a"]) / np.log(2)
    se_phi = np.hypot(
        pair["se_m_a"] / pair["mean_m_a"],
        pair["se_m_b"] / pair["mean_m_b"],
    ) / np.log(2)

    ax.errorbar(pair["K"], phi_eff, yerr=se_phi, fmt="o", capsize=3,
                label=fr"${small}\to{large}$")

ax.axhline(0.5, color="0.4", linestyle="--", label=r"2D reference $\phi=1/2$")
ax.set_xlabel(r"$K=\beta\epsilon$")
ax.set_ylabel(r"Effective contact exponent $\phi_{\mathrm{eff}}$")
ax.legend()
ax.grid(alpha=0.2)
plt.show()
plt.close(fig)

# g is the four-row K=0 table from the fit above.
sizes = g["N"].to_numpy(dtype=float)
rg2_perp = g["mean"].to_numpy(dtype=float)
se_perp = g["se"].to_numpy(dtype=float)

params_all, cov_all = curve_fit(
    model, sizes, rg2_perp,
    sigma=se_perp, absolute_sigma=True,
    p0=(rg2_perp[sizes == 32][0], 0.75),
)
nu_all = params_all[1]
se_nu_all = np.sqrt(cov_all[1, 1])

fig, ax = plt.subplots(figsize=(6, 4.2), constrained_layout=True)

ax.errorbar(
    sizes, rg2_perp, yerr=se_perp,
    fmt="o", color="black", markersize=5, capsize=4,
    label="Mixed-dynamics measurements", zorder=3,
)

fit_sizes = np.geomspace(sizes.min(), sizes.max(), 200)
ax.plot(
    fit_sizes, model(fit_sizes, *params_all),
    color="tab:blue", linewidth=1.6,
    label=fr"Fit: $\nu_\perp^{{\mathrm{{eff}}}}={nu_all:.4f}\pm{se_nu_all:.4f}$",
)

ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xticks(sizes, labels=[str(int(n)) for n in sizes])
ax.tick_params(axis="x", which="minor", bottom=False, labelbottom=False)
ax.set_xlabel(r"Chain length $N$")
ax.set_ylabel(r"$\langle R_{g,\perp}^2\rangle$")
ax.legend()
ax.grid()
plt.savefig(os.path.join(output_dir, "fit.pdf"), dpi=300)
plt.show()
plt.close(fig)


from matplotlib.lines import Line2D

times = acf_summary.loc[
    acf_summary["N"].eq(16)
    & acf_summary["observable"].isin(["m", "rg2"])
    & acf_summary["mode"].isin(["local", "mixed"])
]

fig, axes = plt.subplots(
    2, 2, figsize=(10, 6.5), sharex=True, sharey=True,
    constrained_layout=True,
)

colors = {"horizontal": "tab:blue", "vertical": "tab:orange"}
observables = [
    ("m", r"$\tau_{\mathrm{int},m}$ (sweeps)"),
    ("rg2", r"$\tau_{\mathrm{int},R_g^2}$ (sweeps)"),
]

for row, (observable, ylabel) in enumerate(observables):
    axes[row, 0].set_ylabel(ylabel)

    for col, mode in enumerate(("local", "mixed")):
        ax = axes[row, col]
        panel = times.loc[
            times["observable"].eq(observable) & times["mode"].eq(mode)
        ]

        for shape, color in colors.items():
            for status, marker in (("passes_acf_checks", "o"), ("too_short", "^")):
                points = panel.loc[
                    panel["shape"].eq(shape) & panel["status"].eq(status)
                ]
                ax.plot(
                    points["K"], points["tau_int"],
                    linestyle="none", marker=marker, markersize=5,
                    markeredgecolor=color,
                    markerfacecolor=color if status == "passes_acf_checks" else "none",
                )

        ax.set_yscale("log")
        ax.grid(alpha=0.2)

for ax, mode in zip(axes[0], ("Local", "Mixed")):
    ax.set_title(mode)

for ax in axes[1]:
    ax.set_xlabel(r"$K=\beta\epsilon$")
    ax.set_xticks(settings["K_values"])
    ax.tick_params(axis="x", labelrotation=45)

handles = [
    Line2D([], [], color=color, lw=2, label=f"{shape.capitalize()} start")
    for shape, color in colors.items()
]
handles += [
    Line2D([], [], color="black", marker="o", linestyle="none", label="Passes"),
    Line2D([], [], color="black", marker="^", markerfacecolor="none",
           linestyle="none", label="Too short"),
]
axes[0, 0].legend(handles=handles, fontsize=8, loc="upper right")

plt.savefig(os.path.join(output_dir, "AAASA.pdf"), dpi=300)
plt.show()
plt.close(fig)