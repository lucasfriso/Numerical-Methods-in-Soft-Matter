import numpy as np
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.ticker as ticker
import os
from time import perf_counter
from dataclasses import dataclass
from collections import Counter
from copy import deepcopy
import platform
import pandas as pd
from pathlib import Path
import json

output_dir = "FigEx6"
os.makedirs(output_dir, exist_ok=True)

output_dir_blocking = "BlockingFigEx6"
os.makedirs(output_dir_blocking, exist_ok=True)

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


def blocking_summary(values, block_size):
    values = np.asarray(values, dtype=float)

    if values.ndim != 1 or not np.all(np.isfinite(values)):
        raise ValueError("Values must be a finite one-dimensional array")

    if not isinstance(block_size, (int, np.integer)) or block_size < 1:
        raise ValueError("Block size must be a positive integer")

    n_blocks = len(values) // block_size

    if n_blocks < 2:
        raise ValueError("At least two complete blocks are required")

    n_used = n_blocks * block_size

    # Discard only the incomplete final block.
    blocks = values[:n_used].reshape(n_blocks, block_size)
    block_means = blocks.mean(axis=1)

    variance_mean = block_means.var(ddof=1) / n_blocks

    return {
        "block_size": block_size,
        "n_blocks": n_blocks,
        "n_used": n_used,
        "n_discarded": len(values) - n_used,
        "mean": block_means.mean(),
        "variance_mean": variance_mean,
        "standard_error": np.sqrt(variance_mean),
    }

""""[
R_e^2=(N-1)^2,

R_g^2=frac{N^2-1}{12}.
"""
"""
# Experiment settings
lengths = (16, 32, 64, 128)
modes = ("local", "pivot", "mixed")
initializers = {
    "straight": Walkstate.make_straight_walk,
    "compact": Walkstate.make_compact_walk,
}

n_repeats = 4
n_sweeps = 10_000
snapshot_interval = 500
root_seed = 20261108

# Use a new directory for each experiment batch.
save_dir = Path(output_dir) / "saw_experiments_01"
save_dir.mkdir(parents=True, exist_ok=False)

n_runs = len(lengths) * len(modes) * len(initializers) * n_repeats
root_sequence = np.random.SeedSequence(root_seed)
streams = iter(root_sequence.spawn(n_runs))

# Save the batch settings.
settings = {
    "lengths": lengths,
    "modes": modes,
    "initial_shapes": list(initializers),
    "n_repeats": n_repeats,
    "n_sweeps": n_sweeps,
    "snapshot_interval": snapshot_interval,
    "root_seed": root_seed,
    "n_runs": n_runs,
}

with (save_dir / "settings.json").open("w") as file:
    json.dump(settings, file, indent=2)


completed = 0

for N in lengths:
    for mode in modes:
        for initial_shape, initializer in initializers.items():
            for repeat in range(n_repeats):
                # Fresh configuration and separate random stream.
                walk = initializer(N)
                stream = next(streams)
                rng = np.random.Generator(np.random.PCG64(stream))

                data = run_trajectory(
                    walk,
                    rng,
                    n_sweeps=n_sweeps,
                    mode=mode,
                    snapshot_interval=snapshot_interval,
                )

                data["metadata"].update({
                    "initial_shape": initial_shape,
                    "repeat": repeat,
                    "root_seed": root_seed,
                    "spawn_key": stream.spawn_key,
                })

                run_name = (
                    f"N{N}_{mode}_{initial_shape}_rep{repeat:02d}"
                )

                # Flatten numerical results into named arrays.
                arrays = {
                    "sweep": data["sweep"],
                    "re2": data["re2"],
                    "rg2": data["rg2"],
                    "final_positions": data["final_positions"],
                }

                for move_type, counts in data["move_counts"].items():
                    for count_name, values in counts.items():
                        arrays[f"{move_type}_{count_name}"] = values

                snapshot_sweeps = sorted(data["snapshots"])
                arrays["snapshot_sweeps"] = np.array(
                    snapshot_sweeps, dtype=np.int64
                )
                arrays["snapshot_positions"] = np.stack([
                    data["snapshots"][s] for s in snapshot_sweeps
                ])

                np.savez_compressed(
                    save_dir / f"{run_name}.npz",
                    **arrays,
                )

                with (save_dir / f"{run_name}.json").open("w") as file:
                    json.dump(
                        {
                            "metadata": data["metadata"],
                            "timing": data["timing"],
                        },
                        file,
                        indent=2,
                    )

                completed += 1
                print(f"[{completed}/{n_runs}] Saved {run_name}")
"""


"""
# Choose one existing run.
save_dir = Path(output_dir) / "saw_experiments_01"

N = 128
mode = "mixed"
shape = "compact"
repeat = 3

run_name = f"N{N}_{mode}_{shape}_rep{repeat:02d}"

# Load the saved numerical arrays.
with np.load(
    save_dir / f"{run_name}.npz",
    allow_pickle=False,
) as saved:
    old_arrays = {
        name: saved[name].copy()
        for name in saved.files
    }

# Load the saved metadata and timing.
with (save_dir / f"{run_name}.json").open("r") as file:
    old_info = json.load(file)

metadata = old_info["metadata"]

# Restore the final polymer configuration.
walk = Walkstate(old_arrays["final_positions"])
walk.validate_state()

# Restore the generator used by your original experiment.
if metadata["bit_generator"] != "PCG64":
    raise ValueError("This code expects a run generated with PCG64")

rng = np.random.Generator(np.random.PCG64())
rng.bit_generator.state = metadata["final_rng_state"]

# Check that the restored configuration matches the final measurements.
assert walk.N == N
assert metadata["N"] == N
assert metadata["mode"] == mode

assert np.isclose(
    walk.end_to_end_squared(),
    old_arrays["re2"][-1],
)

assert np.isclose(
    walk.radius_of_gyration_squared(),
    old_arrays["rg2"][-1],
)

print(f"Restored: {run_name}")
print(f"Last saved sweep: {old_arrays['sweep'][-1]}")
print(f"Final Rg²: {walk.radius_of_gyration_squared():.6f}")

n_extra = 10_000

extension = run_trajectory(
    walk=walk,
    rng=rng,
    n_sweeps=n_extra,
    mode=metadata["mode"],
    snapshot_interval=metadata["snapshot_interval"],
)

# The extension starts with the old final configuration.
assert np.isclose(
    extension["rg2"][0],
    old_arrays["rg2"][-1],
)

assert np.isclose(
    extension["re2"][0],
    old_arrays["re2"][-1],
)

print(f"Completed {n_extra} additional sweeps.")

last_old_sweep = int(old_arrays["sweep"][-1])

# Skip index 0: it duplicates the old final measurement.
combined_sweep = np.concatenate([
    old_arrays["sweep"],
    last_old_sweep + extension["sweep"][1:],
])

combined_rg2 = np.concatenate([
    old_arrays["rg2"],
    extension["rg2"][1:],
])

combined_re2 = np.concatenate([
    old_arrays["re2"],
    extension["re2"][1:],
])

assert len(combined_rg2) == len(old_arrays["rg2"]) + n_extra
assert np.all(np.diff(combined_sweep) == 1)

"""





"""
#ANALYSIS
series = {}
save_dir = Path(output_dir) / "saw_experiments_01"

for N in (16, 32, 64, 128):
    for mode in ("local", "pivot", "mixed"):
        for shape in ("straight", "compact"):
            for repeat in range(4):
                name = f"N{N}_{mode}_{shape}_rep{repeat:02d}"

                with np.load(
                    save_dir / f"{name}.npz",
                    allow_pickle=False,
                ) as saved:
                    series[(N, mode, shape, repeat)] = {
                        "sweep": saved["sweep"].copy(),
                        "rg2": saved["rg2"].copy(),
                        "re2": saved["re2"].copy(),
                    }

def plot_initial_conditions(
    series,
    N,
    observable="rg2",
    max_sweep=None,
):
    labels = {
        "rg2": r"$R_g^2$",
        "re2": r"$R_e^2$",
    }

    if observable not in labels:
        raise ValueError("Observable must be 'rg2' or 're2'")

    fig, axes = plt.subplots(
        3, 1,
        figsize=(10, 9),
        sharex=True,
        sharey=True,
    )

    for ax, mode in zip(axes, ("local", "pivot", "mixed")):
        for shape, color in (
            ("straight", "tab:blue"),
            ("compact", "tab:orange"),
        ):
            repeats = sorted(
                key[3]
                for key in series
                if key[:3] == (N, mode, shape)
            )

            for index, repeat in enumerate(repeats):
                data = series[(N, mode, shape, repeat)]

                ax.plot(
                    data["sweep"],
                    data[observable],
                    color=color,
                    alpha=0.4,
                    linewidth=0.7,
                    label=shape if index == 0 else None,
                )

        ax.set_title(mode)
        ax.set_ylabel(labels[observable])
        ax.grid(alpha=0.2)
        ax.legend()

    axes[-1].set_xlabel("Sweeps")

    if max_sweep is not None:
        axes[-1].set_xlim(0, max_sweep)

    fig.suptitle(
        f"Initial-condition comparison: {labels[observable]}, N={N}"
    )
    fig.tight_layout()

    return fig, axes

fig, axes = plot_initial_conditions(
    series,
    N=128,
    observable="re2",
max_sweep=500,
)
plt.show()


burnin_rg2 = {}
#N=16
burnin_rg2[(16, "local")] = 500
burnin_rg2[(16, "pivot")] = 300
burnin_rg2[(16, "mixed")] = 300
#N=32
burnin_rg2[(32, "local")] = 1000
burnin_rg2[(32, "pivot")] = 500
burnin_rg2[(32, "mixed")] = 500
#N=64
burnin_rg2[(64, "local")] = 3000
burnin_rg2[(64, "pivot")] = 500
burnin_rg2[(64, "mixed")] = 500
#N=128
burnin_rg2[(128, "local")] = None
burnin_rg2[(128, "pivot")] = 500
burnin_rg2[(128, "mixed")] = 500

burnin_re2 = {}
#N=16
burnin_re2[(16, "local")] = 500
burnin_re2[(16, "pivot")] = 300
burnin_re2[(16, "mixed")] = 300
#N=32
burnin_re2[(32, "local")] = 1000
burnin_re2[(32, "pivot")] = 500
burnin_re2[(32, "mixed")] = 500
#N=64
burnin_re2[(64, "local")] = 6000
burnin_re2[(64, "pivot")] = 500
burnin_re2[(64, "mixed")] = 500
#N=128
burnin_re2[(128, "local")] = None
burnin_re2[(128, "pivot")] = 500
burnin_re2[(128, "mixed")] = 500

burnin_common = {}

for key, B_rg2 in burnin_rg2.items():
    B_re2 = burnin_re2[key]

    burnin_common[key] = (
        None
        if B_rg2 is None or B_re2 is None
        else max(B_rg2, B_re2)
    )

retained = {}

for key, data in series.items():
    N, mode, shape, repeat = key
    B = burnin_common[(N, mode)]

    if B is None:
        continue

    retained[key] = {
        "sweep": data["sweep"][B + 1:].copy(),
        "rg2": data["rg2"][B + 1:].copy(),
        "re2": data["re2"][B + 1:].copy(),
    }

assert len(retained) == 88

for key, data in retained.items():
    N, mode, shape, repeat = key
    expected = len(series[key]["rg2"]) - burnin_common[(N, mode)] - 1
    assert len(data["rg2"]) == expected


acf_dir = save_dir / "autocorrelation"
acf_dir.mkdir(exist_ok=True)

acf_results = {}

for key, data in retained.items():
    N, mode, shape, repeat = key

    for observable in ("rg2", "re2"):
        values = data[observable]

        # Initial inspection range; not the integration cutoff.
        max_lag = min(2000, len(values) // 5)

        C, rho = estimate_autocorrelation(values, max_lag)

        tau_curve = np.empty(len(rho), dtype=float)
        tau_curve[0] = 0.5
        tau_curve[1:] = 0.5 + np.cumsum(rho[1:])

        result = {
            "lag": np.arange(len(rho)),
            "C": C,
            "rho": rho,
            "tau_curve": tau_curve,
        }

        acf_results[(N, mode, shape, repeat, observable)] = result

        name = f"N{N}_{mode}_{shape}_rep{repeat:02d}_{observable}"
        np.savez_compressed(acf_dir / f"{name}.npz", **result)

print(f"Calculated {len(acf_results)} autocorrelation analyses.")

def plot_tau_overview(acf_results, observable):
    lengths = (16, 32, 64, 128)
    modes = ("local", "pivot", "mixed")
    colors = {"straight": "tab:blue", "compact": "tab:orange"}

    fig, axes = plt.subplots(
        len(lengths), len(modes),
        figsize=(15, 12),
        squeeze=False,
    )

    for row, N in enumerate(lengths):
        for column, mode in enumerate(modes):
            ax = axes[row, column]
            found = False

            for shape, color in colors.items():
                matches = sorted(
                    key for key in acf_results
                    if key[0] == N
                    and key[1] == mode
                    and key[2] == shape
                    and key[4] == observable
                )

                for index, key in enumerate(matches):
                    result = acf_results[key]

                    mask = result["lag"] <= 250

                    ax.plot(
                        result["lag"][mask],
                        result["tau_curve"][mask],
                        color=color,
                        alpha=0.65,
                        linewidth=1,
                        label=shape if index == 0 else None,
                    )
                    found = True

            if not found:
                ax.text(
                    0.5, 0.5, "Excluded: unresolved equilibration",
                    transform=ax.transAxes,
                    ha="center", va="center",
                    wrap=True,
                )
            else:
                ax.legend(fontsize=8)

            ax.set_title(f"N={N}, {mode}")
            ax.set_xlabel("Upper limit W (sweeps)")
            ax.set_ylabel(r"$\widehat{\tau}_{\rm int}(W)$")
            ax.grid(alpha=0.2)

    fig.suptitle(f"Cumulative autocorrelation times: {observable}")
    fig.tight_layout()
    return fig, axes

for observable in ("rg2", "re2"):
    fig, axes = plot_tau_overview(acf_results, observable)
    for ax in axes.flat:
        ax.set_xlim(0, 250)
    fig.savefig(
        acf_dir / f"tau_overview_{observable}.pdf",
        bbox_inches="tight",
    )

    plt.show()


tau_rows = []

for key, result in acf_results.items():
    N, mode, shape, repeat, observable = key

    if observable != "rg2":
        continue

    window = select_integration_window(
        result["rho"],
        n_samples=len(retained[(N, mode, shape, repeat)]["rg2"]),
        c=5.0,
    )

    result.update(window)

    tau_rows.append({
        "N": N,
        "mode": mode,
        "shape": shape,
        "repeat": repeat,
        "W": window["window"],
        "tau_int": window["tau_int"],
        "window_found": window["window_found"],
        "length_check": window["length_check"],
    })

tau_table = pd.DataFrame(tau_rows)
print(tau_table.to_string(index=False))

for shape in ("straight", "compact"):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    for ax, N in zip(axes.flat, (16, 32, 64, 128)):
        for mode in ("local", "pivot", "mixed"):
            runs = [
                acf_results[(N, mode, shape, repeat, "rg2")]
                for repeat in range(4)
                if (N, mode, shape, repeat, "rg2") in acf_results
            ]

            if len(runs) != 4:
                continue

            rho_mean = np.mean(
                np.stack([run["rho"] for run in runs]), axis=0
            )
            ax.plot(runs[0]["lag"], rho_mean, label=mode)

        ax.axhline(0, color="black", linewidth=0.7)
        ax.set_title(f"N={N}")
        ax.set_xlabel("Lag (sweeps)")
        ax.set_ylabel(r"$\rho_{R_g^2}(k)$")
        ax.legend()
        ax.grid(alpha=0.2)

    fig.suptitle(f"Normalized autocorrelation: {shape} start")
    fig.tight_layout()
    plt.savefig(os.path.join(output_dir, "C.pdf"), dpi=300, bbox_inches='tight')
    plt.show()

fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)

for ax, shape in zip(axes, ("straight", "compact")):
    for mode in ("local", "pivot", "mixed"):
        lengths, mean_times = [], []

        for N in (16, 32, 64, 128):
            group = tau_table[
                (tau_table["N"] == N)
                & (tau_table["mode"] == mode)
                & (tau_table["shape"] == shape)
            ]

            if len(group) != 4 or not group["window_found"].all():
                continue

            lengths.append(N)
            mean_times.append(group["tau_int"].mean())

        ax.plot(lengths, mean_times, "o-", label=mode)

    ax.set_title(f"{shape} start")
    ax.set_xlabel("N")
    ax.set_ylabel(r"$\tau_{\mathrm{int},R_g^2}$ (sweeps)")
    ax.legend()
    ax.grid(alpha=0.2)

fig.tight_layout()
plt.savefig(os.path.join(output_dir, "B.pdf"), dpi=300, bbox_inches='tight')
plt.show()

run_rows = []

for key, data in sorted(retained.items()):
    N, mode, shape, repeat = key
    values = np.asarray(data["rg2"], dtype=float)
    M = len(values)

    if M < 2:
        continue

    mean_rg2 = values.mean()
    variance_rg2 = values.var(ddof=1)

    # Look up the autocorrelation-time estimate for this run.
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

    # Approximate uncertainty of the RUN MEAN:
    # Var(mean) ≈ 2 * tau_int * Var(Rg^2) / M.
    # Missing tau estimates remain NaN.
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


# ------------------------------------------------------------
# 2. Combine independent run means
# ------------------------------------------------------------

group_rows = []

for (N, mode, shape), group in run_summary.groupby(
    ["N", "mode", "shape"], sort=True
):
    means = group["mean_rg2"].to_numpy()
    n_runs = len(means)

    if n_runs < 2:
        continue

    # Equal weight for each independent run.
    mean_rg2 = means.mean()

    # Standard error of the average of independent run means.
    se_runs = means.std(ddof=1) / np.sqrt(n_runs)

    group_rows.append({
        "N": N,
        "mode": mode,
        "shape": shape,
        "n_runs": n_runs,
        "mean_rg2": mean_rg2,
        "se_runs": se_runs,
        "all_tau_found": bool(group["tau_int"].notna().all()),
        "all_length_checks": bool(group["length_check"].all()),
    })

equilibrium_summary = pd.DataFrame(group_rows)

print("\nCombined independent runs:")
print(equilibrium_summary.to_string(index=False))


# ------------------------------------------------------------
# 3. Fit log(<Rg^2>) = log(A) + 2*nu*log(N)
# ------------------------------------------------------------

def log_scaling_model(log_N, log_A, slope):
    return log_A + slope * log_N


fit_rows = []
fit_curves = {}

for (mode, shape), group in equilibrium_summary.groupby(
    ["mode", "shape"], sort=True
):
    for min_N in (16, 32):
        selected = group[
            (group["N"] >= min_N)
            & (group["mean_rg2"] > 0)
            & (group["se_runs"] > 0)
        ].sort_values("N")

        # Require at least three lengths for a two-parameter fit.
        if len(selected) < 3:
            print(
                f"Skipping fit: {mode}, {shape}, N >= {min_N}; "
                f"only {len(selected)} usable lengths."
            )
            continue

        N_values = selected["N"].to_numpy(dtype=float)
        means = selected["mean_rg2"].to_numpy(dtype=float)
        errors = selected["se_runs"].to_numpy(dtype=float)

        log_N = np.log(N_values)
        log_means = np.log(means)

        # First-order propagation of uncertainty through the log.
        log_errors = errors / means

        parameters, covariance = curve_fit(
            log_scaling_model,
            log_N,
            log_means,
            sigma=log_errors,
            absolute_sigma=True,
        )

        log_A, slope = parameters
        parameter_errors = np.sqrt(np.diag(covariance))

        nu = slope / 2.0
        se_nu = parameter_errors[1] / 2.0

        fit_rows.append({
            "mode": mode,
            "shape": shape,
            "min_N": min_N,
            "n_lengths": len(selected),
            "nu": nu,
            "se_nu": se_nu,
            "slope_2nu": slope,
        })

        fit_curves[(mode, shape, min_N)] = {
            "N_min": N_values.min(),
            "N_max": N_values.max(),
            "log_A": log_A,
            "slope": slope,
        }

fit_summary = pd.DataFrame(fit_rows)

print("\nProvisional scaling fits:")
print(fit_summary.to_string(index=False))


# ------------------------------------------------------------
# 4. Plot equilibrium means, uncertainty bars, and fits
# ------------------------------------------------------------

colors = {
    "local": "tab:blue",
    "pivot": "tab:orange",
    "mixed": "tab:green",
}

for min_N in (16, 32):
    fig, axes = plt.subplots(
        1, 2, figsize=(12, 4.5), sharex=True, sharey=True
    )

    for ax, shape in zip(axes, ("straight", "compact")):
        for mode, color in colors.items():
            group = equilibrium_summary[
                (equilibrium_summary["mode"] == mode)
                & (equilibrium_summary["shape"] == shape)
                & (equilibrium_summary["N"] >= min_N)
            ].sort_values("N")

            if group.empty:
                continue

            ax.errorbar(
                group["N"],
                group["mean_rg2"],
                yerr=group["se_runs"],
                fmt="o",
                capsize=3,
                color=color,
                label=mode,
            )

            fit = fit_curves.get((mode, shape, min_N))

            if fit is not None:
                N_grid = np.geomspace(
                    fit["N_min"], fit["N_max"], 100
                )
                prediction = (
                    np.exp(fit["log_A"]) * N_grid**fit["slope"]
                )
                ax.plot(N_grid, prediction, color=color)

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("N")
        ax.set_ylabel(r"$\langle R_g^2\rangle$")
        ax.set_title(f"{shape} start")
        ax.legend()
        ax.grid(alpha=0.2, which="both")

    fig.suptitle(f"Provisional scaling fits: N >= {min_N}")
    fig.tight_layout()
    plt.savefig(os.path.join(output_dir, "Nu.pdf"), dpi=300, bbox_inches='tight')
    plt.show()

"""

"""
source_dir = Path(output_dir) / "saw_experiments_01"
extended_dir = Path(output_dir) / "saw_experiments_extended"
extended_dir.mkdir(parents=True, exist_ok=True)

n_extra = 10_000

lengths = (16, 32, 64, 128)
modes = ("local", "pivot", "mixed")
shapes = ("straight", "compact")
n_repeats = 4

total_runs = len(lengths) * len(modes) * len(shapes) * n_repeats
completed = 0

for N in lengths:
    for mode in modes:
        for shape in shapes:
            for repeat in range(n_repeats):

                name = f"N{N}_{mode}_{shape}_rep{repeat:02d}"

                source_npz = source_dir / f"{name}.npz"
                source_json = source_dir / f"{name}.json"

                target_npz = extended_dir / f"{name}.npz"
                target_json = extended_dir / f"{name}.json"

                # Load the original run.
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

                # Check source consistency.
                assert old_arrays["sweep"][0] == 0
                assert np.all(np.diff(old_arrays["sweep"]) == 1)
                assert metadata["n_sweeps"] == last_old_sweep
                assert metadata["N"] == N
                assert metadata["mode"] == mode
                assert metadata["initial_shape"] == shape
                assert metadata["repeat"] == repeat

                # Resume the batch without overwriting completed runs.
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

                # Append snapshots, excluding the duplicated join snapshot.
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

                # Preserve original metadata and update continuation details.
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

                # Exclusive creation prevents accidental overwriting.
                with target_npz.open("xb") as file:
                    np.savez_compressed(file, **combined)

                with target_json.open("x") as file:
                    json.dump(new_info, file, indent=2)

                completed += 1
                print(
                    f"[{completed}/{total_runs}] Saved {name}: "
                    f"{last_old_sweep} -> {expected_final_sweep} sweeps"
                )
                
"""


source_dir = Path(output_dir) / "saw_experiments_01"
extended_dir = Path(output_dir) / "saw_experiments_extended"
# Replace this with the directory containing your extended runs.
analysis_dir = extended_dir

series = {}

for N in (16, 32, 64, 128):
    for mode in ("local", "pivot", "mixed"):
        for shape in ("straight", "compact"):
            for repeat in range(8):
                name = f"N{N}_{mode}_{shape}_rep{repeat:02d}"

                with np.load(
                    analysis_dir / f"{name}.npz",
                    allow_pickle=False,
                ) as saved:
                    data = {
                        name: saved[name].copy()
                        for name in saved.files
                    }

                assert len(data["sweep"]) == len(data["rg2"])
                assert len(data["sweep"]) == len(data["re2"])
                assert data["sweep"][0] == 0
                assert np.all(np.diff(data["sweep"]) == 1)

                series[(N, mode, shape, repeat)] = data

# Check that these really are the extended trajectories.
print("Final sweep, grouped by length and algorithm:")

for N in (16, 32, 64, 128):
    for mode in ("local", "pivot", "mixed"):
        endings = [
            int(data["sweep"][-1])
            for key, data in series.items()
            if key[:2] == (N, mode)
        ]
        print(f"N={N}, {mode}: {sorted(set(endings))}")


def plot_initial_conditions(
    series,
    N,
    observable="rg2",
    max_sweep=None,
):
    labels = {
        "rg2": r"$R_g^2$",
        "re2": r"$R_e^2$",
    }

    if observable not in labels:
        raise ValueError("Observable must be 'rg2' or 're2'")

    fig, axes = plt.subplots(
        3, 1,
        figsize=(10, 9),
        sharex=True,
        sharey=True,
    )

    for ax, mode in zip(axes, ("local", "pivot", "mixed")):
        for shape, color in (
            ("straight", "tab:blue"),
            ("compact", "tab:orange"),
        ):
            repeats = sorted(
                key[3]
                for key in series
                if key[:3] == (N, mode, shape)
            )

            for index, repeat in enumerate(repeats):
                data = series[(N, mode, shape, repeat)]

                ax.plot(
                    data["sweep"],
                    data[observable],
                    color=color,
                    alpha=0.4,
                    linewidth=0.7,
                    label=shape if index == 0 else None,
                )

        ax.set_title(mode)
        ax.set_ylabel(labels[observable])
        ax.grid(alpha=0.2)
        ax.legend()

    axes[-1].set_xlabel("Sweeps")

    if max_sweep is not None:
        axes[-1].set_xlim(0, max_sweep)

    fig.suptitle(
        f"Initial-condition comparison: {labels[observable]}, N={N}"
    )
    fig.tight_layout()

    return fig, axes


fig, axes = plot_initial_conditions(
    series,
    N=16,
    observable="rg2",
max_sweep=1000,
)
plt.show()

burnin_rg2 = {}
#N=16
burnin_rg2[(16, "local")] = 500
burnin_rg2[(16, "pivot")] = 300
burnin_rg2[(16, "mixed")] = 300
#N=32
burnin_rg2[(32, "local")] = 1000
burnin_rg2[(32, "pivot")] = 500
burnin_rg2[(32, "mixed")] = 500
#N=64
burnin_rg2[(64, "local")] = 10000
burnin_rg2[(64, "pivot")] = 500
burnin_rg2[(64, "mixed")] = 500
#N=128
burnin_rg2[(128, "local")] = 15000
burnin_rg2[(128, "pivot")] = 500
burnin_rg2[(128, "mixed")] = 500

burnin_re2 = {}
#N=16
burnin_re2[(16, "local")] = 500
burnin_re2[(16, "pivot")] = 300
burnin_re2[(16, "mixed")] = 300
#N=32
burnin_re2[(32, "local")] = 1000
burnin_re2[(32, "pivot")] = 500
burnin_re2[(32, "mixed")] = 500
#N=64
burnin_re2[(64, "local")] = 12000
burnin_re2[(64, "pivot")] = 500
burnin_re2[(64, "mixed")] = 500
#N=128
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

    # Look up the autocorrelation-time estimate for this run.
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

    # Approximate uncertainty of the RUN MEAN:
    # Var(mean) ≈ 2 * tau_int * Var(Rg^2) / M.
    # Missing tau estimates remain NaN.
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


# ------------------------------------------------------------
# 2. Combine independent run means
# ------------------------------------------------------------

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

    # Uncertainty from independent run means.
    se_runs = means.std(ddof=1) / np.sqrt(n_runs)

    # Use autocorrelation-based propagation for these groups.
    use_acf = (
        mode in ("pivot", "mixed")
        or (mode == "local" and N == 16)
    )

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


# ------------------------------------------------------------
# 3. Fit log(<Rg^2>) = log(A) + 2*nu*log(N)
# ------------------------------------------------------------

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


fit_summary, fit_curves = fit_size_scaling(
    equilibrium_summary
)

print(fit_summary.to_string(index=False))


# ------------------------------------------------------------
# 4. Plot equilibrium means, uncertainty bars, and fits
# ------------------------------------------------------------

colors = {
    "local": "tab:blue",
    "pivot": "tab:orange",
    "mixed": "tab:green",
}

for min_N in (16, 32):
    fig, axes = plt.subplots(
        1, 2, figsize=(12, 4.5), sharex=True, sharey=True
    )

    for ax, shape in zip(axes, ("straight", "compact")):
        for mode, color in colors.items():
            group = equilibrium_summary[
                (equilibrium_summary["mode"] == mode)
                & (equilibrium_summary["shape"] == shape)
                & (equilibrium_summary["N"] >= min_N)
            ].sort_values("N")

            if group.empty:
                continue

            ax.errorbar(
                group["N"],
                group["mean_rg2"],
                yerr=group["se_mean"],
                fmt="o",
                capsize=3,
                color=color,
                label=mode,
            )

            fit = fit_curves.get((mode, shape, min_N))

            if fit is not None:
                N_grid = np.geomspace(
                    fit["N_min"], fit["N_max"], 100
                )
                prediction = (
                    np.exp(fit["log_A"]) * N_grid**fit["slope"]
                )
                ax.plot(N_grid, prediction, color=color)

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("N")
        ax.set_ylabel(r"$\langle R_g^2\rangle$")
        ax.set_title(f"{shape} start")
        ax.legend()
        ax.grid(alpha=0.2, which="both")

    fig.suptitle(f"Provisional scaling fits: N >= {min_N}")
    fig.tight_layout()
    plt.savefig(os.path.join(output_dir, "Nu.pdf"), dpi=300, bbox_inches='tight')
    plt.show()


for key, data in retained.items():
    N, mode, shape, repeat = key

    if mode != "local" or N not in (32, 64):
        continue

    values = data["rg2"]

    # Longer inspection range; still not the integration cutoff.
    max_lag = min(5000, len(values) // 3)

    C, rho = estimate_autocorrelation(values, max_lag)

    window = select_integration_window(
        rho,
        n_samples=len(values),
        c=5.0,
    )

    print(
        f"N={N}, {shape}, repeat={repeat}: "
        f"M={len(values)}, max_lag={max_lag}, "
        f"W={window['window']}, "
        f"tau={window['tau_int']}, "
        f"length_check={window['length_check']}"
    )

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))

    axes[0].plot(np.arange(len(rho)), rho)
    axes[0].axhline(0, color="black", linewidth=0.7)
    axes[0].set_xlabel("Lag (sweeps)")
    axes[0].set_ylabel(r"$\rho_{R_g^2}$")

    axes[1].plot(
        np.arange(len(rho)), window["tau_partial"]
    )
    if window["window_found"]:
        axes[1].axvline(
            window["window"], color="red", linestyle="--"
        )
    axes[1].set_xlabel("Upper summation limit W (sweeps)")
    axes[1].set_ylabel(r"$\widehat{\tau}_{\mathrm{int}}(W)$")

    fig.suptitle(f"Local: N={N}, {shape}, repeat={repeat}")
    fig.tight_layout()
    plt.show()
    
from saw_plotting_functions import (
    save_figure,
    make_burnin_table,
    plot_conformations,
    plot_algorithm_comparison,
    plot_thermalization,
    plot_autocorrelations,
    plot_integrated_times,
    plot_acceptance,
    plot_scaling,
    plot_histograms,
)

figure_dir = Path("Figures")
figure_dir.mkdir(parents=True, exist_ok=True)

# Figure 2: local/pivot from the same starting configuration.
for shape in ("straight", "compact"):
    fig, axes = plot_algorithm_comparison(
        series,
        shape=shape,
        repeat=0,
    )

    fig.savefig(
        figure_dir / f"02_algorithm_comparison_{shape}.pdf",
        bbox_inches="tight",
    )
    fig.savefig(
        figure_dir / f"02_algorithm_comparison_{shape}.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.show()

# Figure 3: straight/compact comparison for each algorithm.
# Inspect both observables when checking the common burn-in.
for N in (16, 32, 64, 128):
    for observable in ("rg2", "re2"):
        fig, axes = plot_thermalization(
            series,
            n=N,
            burnin_common=burnin_common,
            repeat=0,
            observable=observable,
        )

        filename = f"03_thermalization_N{N}_{observable}_rep00"

        fig.savefig(
            figure_dir / f"{filename}.pdf",
            bbox_inches="tight",
        )
        fig.savefig(
            figure_dir / f"{filename}.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(fig)

# Table for the equilibration section.
burnin_table = make_burnin_table(series, burnin_common)

print(burnin_table.to_string(index=False))

burnin_table.to_csv(
    figure_dir / "burnin_and_retained_counts.csv",
    index=False,
)

# Figure 1: retained conformations from a checked pivot trajectory.
fig, axes = plot_conformations(
    series,
    burnin_common,
    mode="pivot",
    shape="straight",
    repeat=0,
    common_scale=False,
)

figure_dir = Path("report_figures")
figure_dir.mkdir(parents=True, exist_ok=True)

fig.savefig(
    figure_dir / "01_equilibrium_conformations.pdf",
    bbox_inches="tight",
)
fig.savefig(
    figure_dir / "01_equilibrium_conformations.png",
    dpi=300,
    bbox_inches="tight",
)

plt.show()


for shape in ("straight", "compact"):

    # Figure 4: normalized autocorrelations.
    fig, axes = plot_autocorrelations(
        acf_results,
        shape=shape,
        max_lag=None,
    )
    save_figure(
        fig, f"04_autocorrelation_{shape}",
        directory=figure_dir, close=True,
    )

    # Figure 5: integrated autocorrelation times.
    fig, ax = plot_integrated_times(
        tau_table, series, shape=shape,
    )
    save_figure(
        fig, f"05_integrated_times_{shape}",
        directory=figure_dir, close=True,
    )

    # Figure 6: acceptance fractions.
    fig, axes = plot_acceptance(
        series, burnin_common, shape=shape,
    )
    save_figure(
        fig, f"06_acceptance_{shape}",
        directory=figure_dir, close=True,
    )

    # Figure 8: optional normalized histograms.
    fig, axes = plot_histograms(
        retained, shape=shape,
    )
    save_figure(
        fig, f"08_histograms_{shape}",
        directory=figure_dir, close=True,
    )

# Figure 7: existing means, uncertainties, and fitted curves.
for min_N in (16, 32):
    fig, axes = plot_scaling(
        equilibrium_summary,
        fit_curves,
        min_n=min_N,
    )
    save_figure(
        fig, f"07_scaling_minN{min_N}",
        directory=figure_dir, close=True,
    )


def format_measurement(mean, error):
    """Format uncertainty to two significant digits."""
    if not np.isfinite(mean) or not np.isfinite(error) or error <= 0:
        raise ValueError("Expected a finite mean and positive uncertainty")

    exponent = int(np.floor(np.log10(error)))
    decimals = 1 - exponent

    # Account for rounding across a power of ten.
    rounded_error = round(float(error), decimals)
    exponent = int(np.floor(np.log10(rounded_error)))
    decimals = max(0, 1 - exponent)

    return (
        f"${mean:.{decimals}f}"
        rf" \pm {error:.{decimals}f}$"
    )


def make_rg2_latex_table(equilibrium_summary):
    lines = [
        r"\begin{table}[htbp]",
        r"    \centering",
        r"    \small",
        r"    \begin{tabular}{rlcc}",
        r"        \toprule",
        r"        $N$ & Dynamics & Straight start & Compact start \\",
        r"        \midrule",
    ]

    lengths = sorted(equilibrium_summary["N"].unique())
    modes = ("local", "pivot", "mixed")
    names = {
        "local": "Local",
        "pivot": "Pivot",
        "mixed": "Mixed",
    }

    for index, N in enumerate(lengths):
        for mode in modes:
            group = equilibrium_summary[
                (equilibrium_summary["N"] == N)
                & (equilibrium_summary["mode"] == mode)
            ]

            # Omit combinations excluded from the analysis.
            if group.empty:
                continue

            values = []

            for shape in ("straight", "compact"):
                selected = group[group["shape"] == shape]

                if selected.empty:
                    values.append(r"\textemdash")
                    continue

                if len(selected) != 1:
                    raise ValueError(
                        f"Duplicate summary rows: N={N}, {mode}, {shape}"
                    )

                row = selected.iloc[0]
                values.append(
                    format_measurement(
                        row["mean_rg2"],
                        row["se_mean"],
                    )
                )

            # Larger local cases remain provisional.
            name = names[mode]
            if mode == "local" and N > 16:
                name += r"$^\dagger$"

            lines.append(
                f"        {N} & {name} & "
                + " & ".join(values)
                + r" \\"
            )

        if index < len(lengths) - 1:
            lines.append(r"        \addlinespace")

    lines.extend([
        r"        \bottomrule",
        r"    \end{tabular}",
        r"    \caption{",
        r"        Mean squared radius of gyration "
        r"$\langle R_g^2\rangle$ and estimated standard errors,",
        r"        calculated separately for straight and compact starts.",
        r"        Each mean combines eight independent run means.",
        r"        For pivot and mixed dynamics and local dynamics at "
        r"$N=16$, uncertainties are propagated from the",
        r"        autocorrelation-corrected uncertainties of individual "
        r"run means.",
        r"        For the other local cases, uncertainties are estimated "
        r"from variation between independent run means.",
        r"        $^\dagger$These local results remain provisional "
        r"because equilibration is unresolved;",
        r"        the quoted errors do not account for equilibration bias.",
        r"        Combinations excluded from the analysis are omitted.",
        r"    }",
        r"    \label{tab:rg2_results}",
        r"\end{table}",
    ])

    return "\n".join(lines)


latex_table = make_rg2_latex_table(equilibrium_summary)
print(latex_table)


from saw_acceptance_cost import (
    acceptance_statistics,
    plot_acceptance,
    computational_cost,
)

acceptance_runs, acceptance_summary = acceptance_statistics(
    series,
    burnin_common,
)

print(acceptance_summary.to_string(index=False))

figure_dir = Path("report_figures")
figure_dir.mkdir(parents=True, exist_ok=True)

for shape in ("straight", "compact"):
    fig, axes = plot_acceptance(
        acceptance_summary,
        shape=shape,
    )

    for extension in ("pdf", "png"):
        fig.savefig(
            figure_dir / f"06_acceptance_{shape}.{extension}",
            dpi=300,
            bbox_inches="tight",
        )

    plt.close(fig)

acceptance_summary.to_csv(
    figure_dir / "acceptance_summary.csv",
    index=False,
)


cost_runs, cost_summary = computational_cost(
    series=series,
    data_dir=analysis_dir,
    burnin_common=burnin_common,
    tau_table=tau_table,
)

print(cost_summary.to_string(index=False))

cost_runs.to_csv(
    figure_dir / "runtime_per_run.csv",
    index=False,
)

cost_summary.to_csv(
    figure_dir / "runtime_and_efficiency.csv",
    index=False,
)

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

figure_dir = Path("report_figures")
figure_dir.mkdir(parents=True, exist_ok=True)

for min_N in (16, 32):
    fig, axes = plot_size_scaling(
        equilibrium_summary,
        fit_curves,
        min_N=min_N,
    )

    for extension in ("pdf", "png"):
        fig.savefig(
            figure_dir / f"07_scaling_minN{min_N}.{extension}",
            dpi=300,
            bbox_inches="tight",
        )

    plt.close(fig)

fit_summary.to_csv(
    figure_dir / "scaling_fit_results.csv",
    index=False,
)


def format_exponent(value, error):
    """Display uncertainty to approximately two significant digits."""
    if (
        not np.isfinite(value)
        or not np.isfinite(error)
        or error <= 0
    ):
        raise ValueError("Invalid exponent or uncertainty")

    decimals = 1 - int(np.floor(np.log10(error)))

    rounded_error = round(float(error), decimals)
    decimals = max(
        0,
        1 - int(np.floor(np.log10(rounded_error))),
    )

    return (
        f"${value:.{decimals}f}"
        rf" \pm {error:.{decimals}f}$"
    )


def make_exponent_table(fit_summary):
    if fit_summary.empty:
        raise ValueError("No fitted exponents are available")

    lines = [
        r"\begin{table}[htbp]",
        r"    \centering",
        r"    \small",
        r"    \begin{tabular}{llrrc}",
        r"        \toprule",
        r"        Dynamics & Initial shape & $N_{\min}$ "
        r"& Lengths fitted & $\nu$ \\",
        r"        \midrule",
    ]

    names = {
        "local": r"Local$^\dagger$",
        "pivot": "Pivot",
        "mixed": "Mixed",
    }

    first_group = True

    for mode in ("local", "pivot", "mixed"):
        group = fit_summary[
            fit_summary["mode"] == mode
        ].sort_values(["shape", "min_N"])

        if group.empty:
            continue

        if not first_group:
            lines.append(r"        \addlinespace")

        for row in group.itertuples(index=False):
            estimate = format_exponent(row.nu, row.se_nu)

            lines.append(
                f"        {names[mode]} & "
                f"{row.shape.capitalize()} & "
                f"{int(row.min_N)} & "
                f"{int(row.n_lengths)} & "
                f"{estimate}"
                + r" \\"
            )

        first_group = False

    lines.extend([
        r"        \midrule",
        r"        \multicolumn{4}{l}{"
        r"Two-dimensional SAW reference} & $3/4$ \\",
        r"        \bottomrule",
        r"    \end{tabular}",
        r"    \caption{",
        r"        Exponents obtained from weighted fits of",
        r"        $\langle R_g^2\rangle=A N^{2\nu}$.",
        r"        Fits use available lengths with $N\geq N_{\min}$",
        r"        and the selected uncertainties of the size averages.",
        r"        Quoted errors are conditional statistical standard errors",
        r"        from the fitted parameter covariance.",
        r"        They exclude equilibration bias and finite-length corrections.",
        r"        $^\dagger$Local fits are diagnostic because sampling",
        r"        remains unresolved for the larger chains.",
        r"        The theoretical reference is the asymptotic prediction",
        r"        $\nu=3/4$~\cite{Nienhuis1982}.",
        r"    }",
        r"    \label{tab:scaling_exponents}",
        r"\end{table}",
    ])

    return "\n".join(lines)


latex_table = make_exponent_table(fit_summary)
print(latex_table)

table_dir = Path("report_tables")
table_dir.mkdir(parents=True, exist_ok=True)

(table_dir / "scaling_exponents.tex").write_text(
    latex_table,
    encoding="utf-8",
)