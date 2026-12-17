import numpy as np
import scipy as sp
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
from numba import njit
from itertools import product
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

output_dir = "FigEx8"
os.makedirs(output_dir, exist_ok=True)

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


def initialize_state(Lx, Ly, N, rng,initial_spins="random"):

    if not initial_spins in ("random","all_up"):
        raise ValueError("Initializer must be either random or all_up.")

    n_plus=np.zeros((Ly,Lx),dtype=int)
    n_minus = np.zeros((Ly, Lx), dtype=int)
    x_pos = np.empty(N, dtype=int)
    y_pos = np.empty(N, dtype=int)
    spins = np.empty(N, dtype=int)

    for p in range(N):
        x=rng.integers(Lx)
        y=rng.integers(Ly)
        x_pos[p] = x
        y_pos[p] = y

        if initial_spins == "random":
            s = +1 if rng.random() < 0.5 else -1
        else:  # "all_up"
            s = +1

        spins[p] = s

        if s == +1:
            n_plus[y, x] += 1
        else:
            n_minus[y, x] += 1

    return n_plus, n_minus, x_pos, y_pos, spins

def initialize_state_ordered(Lx,Ly,N):
    n_plus=np.ones()

@njit
def flip_rate(n_plus_site,n_minus_site,s,beta):
    rho_site=n_plus_site+n_minus_site
    m_site=n_plus_site-n_minus_site

    if s not in (+1, -1):
        raise ValueError("The spin must be +1 or -1.")
    if s == +1 and n_plus_site <= 0:
        raise ValueError("There is no +1 particle at this site.")
    if s == -1 and n_minus_site <= 0:
        raise ValueError("There is no -1 particle at this site.")

    return np.exp(-beta*s*m_site/rho_site)

@njit
def hop_rates(s,D,epsilon):
    if s not in (+1, -1):
        raise ValueError("The spin must be +1 or -1.")
    if D<0:
        raise ValueError("Diffusion coefficient must be non negative.")
    if not 0 <= epsilon <= 1:
        raise ValueError("Activity must be in [0, 1].")

    right_rate=D*(1+s*epsilon)
    left_rate = D * (1 - s * epsilon)
    up_rate=D
    down_rate=D

    return [right_rate,left_rate,up_rate,down_rate]

@njit
def apply_hop(n_plus, n_minus, x, y, s, dx, dy,y_boundary="periodic"):
    if s not in (+1, -1):
        raise ValueError("The spin must be +1 or -1.")

    counts = n_plus if s == +1 else n_minus
    Ly, Lx = counts.shape

    if (dx, dy) not in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        raise ValueError("A hop must be one nearest-neighbor step.")
    if counts[y, x] <= 0:
        raise ValueError("No particle of the requested spin at this site.")

    new_x = (x + dx) % Lx
    new_y = y + dy

    if y_boundary == "periodic":
        new_y %= Ly
    elif y_boundary == "reflecting":
        if new_y < 0 or new_y >= Ly:
            return
    else:
        raise ValueError("y_boundary must be 'periodic' or 'reflecting'.")

    counts[y, x] -= 1
    counts[new_y, new_x] += 1

@njit
def apply_flip(n_plus,n_minus,x,y,s):
    if s not in (+1, -1):
        raise ValueError("The spin must be +1 or -1.")

    source = n_plus if s == +1 else n_minus
    destination =n_minus if s == +1 else n_plus

    if source[y, x] <= 0:
        raise ValueError("No particle of the requested spin at this site.")

    source[y,x]-=1
    destination[y,x]+=1

@njit
def attempt_update(n_plus, n_minus, x_pos, y_pos, spins,D, epsilon, beta, dt, rng, flips_enabled=True):
    p = rng.integers(0, len(spins))
    x, y, s = x_pos[p], y_pos[p], spins[p]

    if flips_enabled:
        W_fl=flip_rate(n_plus[y,x],n_minus[y,x],s,beta)
    else:
        W_fl=0

    u=rng.random()

    if u<4*D*dt:

        direction_draw = rng.random()
        p_right = (1 + s * epsilon) / 4

        if direction_draw < p_right:
            dx, dy = 1, 0
        elif direction_draw < 0.5:
            dx, dy = -1, 0
        elif direction_draw < 0.75:
            dx, dy = 0, 1
        else:
            dx, dy = 0, -1
        apply_hop(n_plus, n_minus, x, y, s, dx, dy)
        Ly, Lx = n_plus.shape
        x_pos[p] = (x + dx) % Lx
        y_pos[p] = (y + dy) % Ly
        return "hop", dx, dy

    elif u < (4 * D + W_fl) * dt:

        apply_flip(n_plus, n_minus, x, y, s)
        spins[p] = -s
        return "flip",0,0
    else:
        return "idle",0,0


def run_single_particle(Lx, Ly, s, D, epsilon, n_steps, rng):
    if s not in (+1, -1):
        raise ValueError("The spin must be +1 or -1.")
    if D <= 0:
        raise ValueError("D must be positive when using dt = 1 / (4 * D).")
    if not 0 <= epsilon <= 1:
        raise ValueError("Activity must be in [0, 1].")

    x_pos=np.array([Lx // 2])
    y_pos = np.array([Ly // 2])
    spins=np.array([s])
    n_plus = np.zeros((Ly, Lx), dtype=int)
    n_minus = np.zeros((Ly, Lx), dtype=int)

    if s==+1:
        n_plus[y_pos,x_pos]=1
    else:
        n_minus[y_pos, x_pos] = 1

    dt=1/(4*D)
    X=np.zeros(n_steps+1)
    Y = np.zeros(n_steps + 1)
    t = np.arange(n_steps + 1) * dt

    for k in range(n_steps):
        _,dx,dy=attempt_update(n_plus=n_plus, n_minus=n_minus,x_pos=x_pos, y_pos=y_pos,spins=spins,D=D, epsilon=epsilon, beta=0, dt=dt, rng=rng,flips_enabled=False)
        X[k + 1] = X[k] + dx
        Y[k + 1] = Y[k] + dy

    return t,X,Y



"""TASK 2
#CONSERVATION OF N
rng = np.random.default_rng(40)
Lx,Ly,N=5,3,20

D,beta,epsilon=1,1,0.5

dt=1/(4*D+np.exp(beta))

n_plus, n_minus, x_pos, y_pos, spins = initialize_state(Lx, Ly, N, rng)

event_counts = Counter()

for i in range(1000):
    event, _, _ = attempt_update(
        n_plus, n_minus, x_pos, y_pos, spins,
        D, epsilon, beta, dt, rng, flips_enabled=True,
    )
    event_counts[event] += 1
    assert n_plus.sum() + n_minus.sum() == N, f"N changed at attempt {i + 1}"

print(event_counts)
assert event_counts["hop"] > 0 and event_counts["flip"] > 0


#SINGLE PARTICLE RUN
n_steps=200
replicas=1000



moments={}
for s in (+1, -1):
    for epsilon in (0.0, 0.5, 1.0):
        X_runs = np.empty((replicas, n_steps + 1))
        Y_runs = np.empty((replicas, n_steps + 1))
        for m in range(replicas):
            t, X, Y = run_single_particle(Lx, Ly, s, D, epsilon, n_steps, rng)
            X_runs[m] = X
            Y_runs[m]=Y

        weights = t / np.dot(t, t)  # Slope through the origin
        v_theory = 2 * D * epsilon * s

        v_rep = X_runs @ weights
        D_par_rep = ((X_runs - v_theory * t) ** 2) @ weights / 2
        D_perp_rep = (Y_runs ** 2) @ weights / 2

        for name, values in [("v", v_rep), ("D_par", D_par_rep), ("D_perp", D_perp_rep)]:
            mean = values.mean()
            se = values.std(ddof=1) / np.sqrt(replicas)
            print(f"s={s:+d}, epsilon={epsilon:.1f}, {name} = {mean:.3f} ± {se:.3f}")

        moments[s, epsilon] = {
            "mean_x": X_runs.mean(axis=0),
            "msd_x": (X_runs ** 2).mean(axis=0),
            "msd_y": (Y_runs ** 2).mean(axis=0),
            "var_x": X_runs.var(axis=0, ddof=1),
            "var_y": Y_runs.var(axis=0, ddof=1),
        }


fig, axes = plt.subplots(3, 3, figsize=(10, 8), sharex=True,
                         constrained_layout=True)

for row, epsilon in enumerate((0.0, 0.5, 1.0)):

    for s, color in ((+1, "tab:blue"), (-1, "tab:orange")):
        data = moments[s, epsilon]
        v_theory = 2 * D * epsilon * s

        axes[row, 0].plot(t, data["mean_x"], color=color, label=fr"$s={s:+d}$")
        axes[row, 0].plot(t, v_theory * t, "--", color=color, linewidth=1)

        # Column 2: raw mean-square displacements
        axes[row, 1].plot(t, data["msd_x"], color=color, linestyle="-")
        axes[row, 1].plot(t, data["msd_y"], color=color, linestyle=":")

        # Column 3: remove the theoretical drift before measuring the spread
        msd_x_centered = (
            data["msd_x"]
            - 2 * v_theory * t * data["mean_x"]
            + (v_theory * t)**2
        )
        axes[row, 2].plot(t, msd_x_centered, color=color, linestyle="-")
        axes[row, 2].plot(t, data["msd_y"], color=color, linestyle=":")

    speed = 2 * D * epsilon
    D_par_theory = D * (1 - epsilon**2 / 2)

    transverse = 2 * D * t
    longitudinal_centered = 2 * D_par_theory * t
    longitudinal_raw = longitudinal_centered + (speed * t)**2

    # Sparse markers keep the measured curves visible underneath.
    for col, longitudinal in ((1, longitudinal_raw), (2, longitudinal_centered)):
        axes[row, col].plot(
            t, longitudinal, "kx", markevery=10, markersize=4,
            label="Theory, x",
        )
        axes[row, col].plot(
            t, transverse, "k+", markevery=10, markersize=5,
            label="Theory, y",
        )
    
    axes[row,0].grid(alpha=0.5)
    axes[row, 1].grid(alpha=0.5)
    axes[row, 2].grid(alpha=0.5)

axes[0, 1].set_title("Raw MSD")
axes[0, 2].set_title("Drift-centered MSD")
axes[0, 2].legend()

for col in (1, 2):
    axes[2, col].set_xlabel("Time")

axes[0, 0].set_title("Mean displacement")
axes[0, 0].legend()
axes[2, 0].set_xlabel("Time")

plt.savefig(os.path.join(output_dir, "single-particle-validation.png"), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(output_dir, "single-particle-validation.pdf"), dpi=300, bbox_inches='tight')
plt.show()
"""


"""TASK 3"""
"""N PARTICLES SIMULATIONS"""
@njit
def advance_sweeps(
    n_plus, n_minus, x_pos, y_pos, spins,
    D, epsilon, beta, dt, start_sweep, n_sweeps,
    sample_sweeps, snapshot_sweeps,
    rho_x, m_x, rho_snapshot, m_snapshot,sample_every, snapshot_every, rng,):



    Ly, Lx = n_plus.shape
    N = len(spins)


    for sweep in range(1, n_sweeps + 1):
        absolute_sweep = start_sweep + sweep
        for _ in range(N):
            attempt_update(
                n_plus, n_minus, x_pos, y_pos, spins,
                D, epsilon, beta, dt, rng, flips_enabled=True,
            )

        if absolute_sweep % sample_every == 0:
            i = np.searchsorted(sample_sweeps, absolute_sweep)

            for x in range(Lx):
                plus_count = 0
                minus_count = 0

                for y in range(Ly):
                    plus_count += n_plus[y, x]
                    minus_count += n_minus[y, x]

                rho_x[i, x] = (plus_count + minus_count) / Ly
                m_x[i, x] = (plus_count - minus_count) / Ly

        if absolute_sweep % snapshot_every == 0:
            j = np.searchsorted(snapshot_sweeps, absolute_sweep)

            for y in range(Ly):
                for x in range(Lx):
                    rho_snapshot[j, y, x] = (
                        n_plus[y, x] + n_minus[y, x]
                    )
                    m_snapshot[j, y, x] = (
                        n_plus[y, x] - n_minus[y, x]
                    )



def N_particle_runner(Lx, Ly, N, D, beta, epsilon, n_sweeps,sample_every=1, snapshot_every=10, seed=42,initial_spins="random",checkpoint=None):
    rng = np.random.default_rng(seed)

    if checkpoint is None:
        start_sweep = 0
        n_plus, n_minus, x_pos, y_pos, spins = initialize_state(
            Lx, Ly, N, rng, initial_spins
        )
    else:
        start_sweep = checkpoint["completed_sweeps"]
        n_plus = checkpoint["n_plus"].copy()
        n_minus = checkpoint["n_minus"].copy()
        x_pos = checkpoint["x_pos"].copy()
        y_pos = checkpoint["y_pos"].copy()
        spins = checkpoint["spins"].copy()
        rng.bit_generator.state = deepcopy(checkpoint["rng_state"])

    dt = 1 / (4 * D + np.exp(beta))

    end_sweep = start_sweep + n_sweeps

    sample_sweeps = np.concatenate((
        [start_sweep],
        np.arange(
            (start_sweep // sample_every + 1) * sample_every,
            end_sweep + 1,
            sample_every,
        ),
    ))
    snapshot_sweeps = np.concatenate((
        [start_sweep],
        np.arange(
            (start_sweep // snapshot_every + 1) * snapshot_every,
            end_sweep + 1,
            snapshot_every,
        ),
    ))

    t = sample_sweeps * dt
    t_snapshot = snapshot_sweeps * dt

    rho_x = np.empty((len(sample_sweeps), Lx))
    m_x = np.empty_like(rho_x)

    rho_snapshot = np.empty((len(snapshot_sweeps), Ly, Lx), dtype=int)
    m_snapshot = np.empty_like(rho_snapshot)

    rho_snapshot[0]=n_plus + n_minus
    m_snapshot[0]=n_plus-n_minus
    rho_x[0] = (n_plus + n_minus).mean(axis=0)
    m_x[0] = (n_plus - n_minus).mean(axis=0)

    advance_sweeps(
        n_plus, n_minus, x_pos, y_pos, spins,
        D, epsilon, beta, dt, start_sweep, n_sweeps,
        sample_sweeps, snapshot_sweeps,
        rho_x, m_x, rho_snapshot, m_snapshot,
        sample_every, snapshot_every, rng,
    )

    checkpoint = {
        "n_plus": n_plus.copy(),
        "n_minus": n_minus.copy(),
        "x_pos": x_pos.copy(),
        "y_pos": y_pos.copy(),
        "spins": spins.copy(),
        "rng_state": deepcopy(rng.bit_generator.state),
        "completed_sweeps": end_sweep,}

    return t,rho_x,m_x,t_snapshot,rho_snapshot,m_snapshot,checkpoint


def plot_maps(rho_snapshot, m_snapshot, t_snapshot,dt, j=-1):
    rho=rho_snapshot[j]
    mag=m_snapshot[j]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)

    density_image = axes[0].imshow(
        rho, origin="lower", interpolation="nearest",
        cmap="viridis", vmin=0,
    )
    fig.colorbar(density_image, ax=axes[0], label=r"$\rho(x,y)$")

    limit = max(1, np.abs(mag).max())
    mag_image = axes[1].imshow(
        mag, origin="lower", interpolation="nearest",
        cmap="RdBu_r", vmin=-limit, vmax=limit,
    )
    fig.colorbar(mag_image, ax=axes[1], label=r"$m(x,y)$")
    axes[0].set_xlabel(f"x")
    axes[0].set_ylabel(f"y")
    axes[1].set_xlabel(f"x")
    axes[1].set_ylabel(f"y")
    axes[0].set_title(f"Density at t={t_snapshot[j]:.2f}")
    axes[1].set_title(f"Magnetization at t={t_snapshot[j]:.2f}")

    return fig,axes
"""
Lx,Ly,N=20,10,1000

D,beta,epsilon=1,1,0.5
n_sweeps=1000
initial_spins=("random")

dt=1/(4*D+np.exp(beta))
beta = 2.0
dt = 1 / (4 * D + np.exp(beta))
target_time = 150.0
n_sweeps = int(np.ceil(target_time / dt))

t,rho_x,m_x,t_snapshot,rho_snapshot,m_snapshot=N_particle_runner(Lx, Ly, N, D, beta, epsilon, n_sweeps,sample_every=1, snapshot_every=10, seed=42,initial_spins=initial_spins)




fig, axes = plot_maps(rho_snapshot, m_snapshot, t_snapshot,dt=dt)


plt.savefig(os.path.join(output_dir, f"maps-test-{n_sweeps}-{initial_spins}-{beta}.png"), dpi=300, bbox_inches='tight')
plt.show()


indices = np.unique(np.linspace(0, len(t) - 1, 4, dtype=int))
x = np.arange(Lx)

fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)

for i in indices:
    axes[0].plot(x, rho_x[i], label=fr"$t={t[i]:.1f}$")
    axes[1].plot(x, m_x[i], label=fr"$t={t[i]:.1f}$")

axes[0].axhline(N / (Lx * Ly), color="black", linestyle=":", linewidth=1)
axes[1].axhline(0, color="black", linestyle=":", linewidth=1)
axes[0].set_ylabel(r"$\bar{\rho}(x,t)$")
axes[1].set_ylabel(r"$\bar{m}(x,t)$")

for ax in axes:
    ax.set_xlabel(r"$x$")
    ax.legend(fontsize=8)
plt.savefig(os.path.join(output_dir, f"evolution-test-{n_sweeps}-{initial_spins}-{beta}.png"), dpi=300, bbox_inches='tight')
plt.show()

fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)

image = ax.pcolormesh(
    np.arange(Lx), t, rho_x,
    shading="nearest", cmap="viridis", vmin=0,
)
fig.colorbar(image, ax=ax, label=r"$\bar{\rho}(x,t)$")
ax.set_xlabel(r"$x$")
ax.set_ylabel("Physical time")
plt.savefig(os.path.join(output_dir, f"density-map-{n_sweeps}-{initial_spins}-{beta}.png"), dpi=300, bbox_inches='tight')
plt.show()

fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
limit = max(1, np.abs(m_x).max())
mag_image =ax.pcolormesh(np.arange(Lx),t,m_x,shading="nearest",cmap="RdBu_r", vmin=-limit, vmax=limit,)

fig.colorbar(mag_image, ax=ax, label=r"$m(x,y)$")
ax.set_xlabel(r"$x$")
ax.set_ylabel("Physical time")
plt.savefig(os.path.join(output_dir, f"magnetization-map-{n_sweeps}-{initial_spins}-{beta}.png"), dpi=300, bbox_inches='tight')
plt.show()


Lx, Ly = 80, 10
D, beta, epsilon = 1.0, 2.0, 0.5
target_time = 150.0

dt = 1 / (4 * D + np.exp(beta))
n_sweeps = int(np.ceil(target_time / dt))

densities = (0.5, 1.0, 2.0)
initializations = ("random", "all_up")
results = {}


for density_id, rho0 in enumerate(densities):
    N = int(round(rho0 * Lx * Ly))

    for start_id, initial_spins in enumerate(initializations):
        seed = 4200 + 2 * density_id + start_id

        print(f"Running rho0={rho0:g}, N={N}, start={initial_spins}")

        output = N_particle_runner(
            Lx, Ly, N, D, beta, epsilon, n_sweeps,
            sample_every=5,
            snapshot_every=50,
            seed=seed,
            initial_spins=initial_spins,
        )

        t, rho_x, m_x, t_snapshot, rho_snapshot, m_snapshot = output

        results[rho0, initial_spins] = {
            "t": t,
            "rho_x": rho_x,
            "m_x": m_x,
            "t_snapshot": t_snapshot,
            "rho_snapshot": rho_snapshot,
            "m_snapshot": m_snapshot,
            "settings": {
                "Lx": Lx, "Ly": Ly, "N": N,
                "rho0": N / (Lx * Ly),
                "D": D, "beta": beta, "epsilon": epsilon,
                "n_sweeps": n_sweeps,
                "sample_every": 5, "snapshot_every": 50,
                "initial_spins": initial_spins, "seed": seed,
            },
        }

        np.testing.assert_allclose(rho_x.mean(axis=1), N / (Lx * Ly))


run = results[2, "all_up"]

fig, axes = plot_maps(
    run["rho_snapshot"], run["m_snapshot"], run["t_snapshot"],dt=dt,
)
plt.savefig(os.path.join(output_dir, f"maps-{n_sweeps}-{initial_spins}-{beta}-coexistence.png"), dpi=300, bbox_inches='tight')
plt.show()
"""


"""PRODUCTION RUNS"""
save_dir = Path("AIM_data")
save_dir.mkdir(exist_ok=True)
Lx, Ly = 80, 10
D = 1.0
chunk_time = 150.0
sample_every = 5
snapshot_every = 50
base_seed = 4200

T_values = (0.5, 0.75, 1.0)
rho_values = (0.5, 2.0, 5.0)
epsilon_values = (0.25, 0.5)
initializations = ("random", "all_up")
repeat_ids = (0, 1)


for ti, T in enumerate(T_values):
    beta = 1.0 / T
    dt = 1.0 / (4 * D + np.exp(beta))
    n_sweeps = int(np.ceil(chunk_time / dt))

    for ri, rho0 in enumerate(rho_values):
        N = int(round(rho0 * Lx * Ly))

        for ei, epsilon in enumerate(epsilon_values):
            for si, initial_spins in enumerate(initializations):
                for repeat in repeat_ids:
                    path = save_dir / (
                        f"T{ti}_rho{ri}_eps{ei}_{initial_spins}_rep{repeat}.npz"
                    )

                    if path.exists():
                        print(f"Already saved: {path.name}")
                        continue

                    seed_sequence = np.random.SeedSequence(
                        [base_seed, ti, ri, ei, si, repeat]
                    )
                    seed = int(seed_sequence.generate_state(1)[0])

                    print(f"Running {path.name}")
                    output = N_particle_runner(
                        Lx, Ly, N, D, beta, epsilon, n_sweeps,
                        sample_every=sample_every,
                        snapshot_every=snapshot_every,
                        seed=seed,
                        initial_spins=initial_spins,
                    )

                    t, rho_x, m_x, t_snapshot, rho_snapshot, m_snapshot, checkpoint = output

                    settings = {
                        "Lx": Lx, "Ly": Ly, "N": N,
                        "rho0": N / (Lx * Ly),
                        "D": D, "T": T, "beta": beta, "epsilon": epsilon,
                        "dt": dt, "n_sweeps": n_sweeps,
                        "chunk_time_requested": chunk_time,
                        "burnin_time": None,
                        "sample_every": sample_every,
                        "snapshot_every": snapshot_every,
                        "initial_spins": initial_spins,
                        "repeat": repeat, "seed": seed,
                        "flip_rule": "Solon-Tailleur",
                        "boundaries": "periodic",
                    }

                    np.testing.assert_allclose(
                        rho_x.mean(axis=1), N / (Lx * Ly)
                    )

                    np.savez_compressed(
                        path,
                        t=t, rho_x=rho_x, m_x=m_x,
                        t_snapshot=t_snapshot,
                        rho_snapshot=rho_snapshot,
                        m_snapshot=m_snapshot,
                        final_n_plus=checkpoint["n_plus"],
                        final_n_minus=checkpoint["n_minus"],
                        final_x_pos=checkpoint["x_pos"],
                        final_y_pos=checkpoint["y_pos"],
                        final_spins=checkpoint["spins"],
                        rng_state=json.dumps(checkpoint["rng_state"]),
                        completed_sweeps=checkpoint["completed_sweeps"],
                        settings=json.dumps(settings),
                    )

runs = {}
burnins = {}   # Keys have the same form as runs.
review_notes = {}

###
burnins[(0.5, 0.5, 0.25, "random", 0)] = 20.0
review_notes[(0.5, 0.5, 0.25, "random", 0)] = "Candidate homogeneous gas"

burnins[(0.5, 0.5, 0.25, "random", 1)] = 20.0
review_notes[(0.5, 0.5, 0.25, "random", 1)] = "Candidate homogeneous gas"

burnins[(0.5, 0.5, 0.25, "all_up", 0)] = 20.0
review_notes[(0.5, 0.5, 0.25, "all_up", 0)] = "Candidate homogeneous gas"

burnins[(0.5, 0.5, 0.25, "all_up", 1)] = 20.0
review_notes[(0.5, 0.5, 0.25, "all_up", 1)] = "Candidate homogeneous gas"

###
burnins[(0.5, 0.5, 0.5, "random", 0)] = 20.0
review_notes[(0.5, 0.5, 0.5, "random", 0)] = "Candidate homogeneous gas"

burnins[(0.5, 0.5, 0.5, "random", 1)] = 20.0
review_notes[(0.5, 0.5, 0.5, "random", 1)] = "Candidate homogeneous gas"

burnins[(0.5, 0.5, 0.5, "all_up", 0)] = 20.0
review_notes[(0.5, 0.5, 0.5, "all_up", 0)] = "Candidate homogeneous gas"

burnins[(0.5, 0.5, 0.5, "all_up", 1)] = 20.0
review_notes[(0.5, 0.5, 0.5, "all_up", 1)] = "Candidate homogeneous gas"

###
burnins[(0.5,2.0,0.25,"random",0)]=50.0
review_notes[(0.5,2.0,0.25,"random",0)]="Band in the +x direction"

burnins[(0.5,2.0,0.25,"random",1)]=50.0
review_notes[(0.5,2.0,0.25,"random",1)]="Band in the +x direction"

burnins[(0.5,2.0,0.25,"all_up",0)]=50.0
review_notes[(0.5,2.0,0.25,"all_up",0)]="Band in the -x direction"

burnins[(0.5,2.0,0.25,"all_up",1)]=50.0
review_notes[(0.5,2.0,0.25,"all_up",1)]="Band in the +x direction"

###
burnins[(0.5,2.0,0.5,"random",0)]=40.0
review_notes[(0.5,2.0,0.5,"random",0)]="Band in the -x direction"

burnins[(0.5,2.0,0.5,"random",1)]=25.0
review_notes[(0.5,2.0,0.5,"random",1)]="Band in the -x direction"

burnins[(0.5,2.0,0.5,"all_up",0)]=25.0
review_notes[(0.5,2.0,0.5,"all_up",0)]="Band in the +x direction"

burnins[(0.5,2.0,0.5,"all_up",1)]=125
review_notes[(0.5,2.0,0.5,"all_up",1)]=" Band in the +x direction"

###
burnins[(0.5,5.0,0.25,"random",0)]=100
review_notes[(0.5,5.0,0.25,"random",0)]="homogeneous liquid"

burnins[(0.5,5.0,0.25,"random",1)]=150
review_notes[(0.5,5.0,0.25,"random",1)]=" homogeneous liquid"

burnins[(0.5,5.0,0.25,"all_up",0)]=20.0
review_notes[(0.5,5.0,0.25,"all_up",0)]="homogeneous liquid"

burnins[(0.5,5.0,0.25,"all_up",1)]=20.0
review_notes[(0.5,5.0,0.25,"all_up",1)]="homogeneous liquid"

###
burnins[(0.5,5.0,0.5,"random",0)]=150
review_notes[(0.5,5.0,0.5,"random",0)]=" homogeneous liquid"

burnins[(0.5,5.0,0.5,"random",1)]=150
review_notes[(0.5,5.0,0.5,"random",1)]=" homogeneous liquid"

burnins[(0.5,5.0,0.5,"all_up",0)]=20.0
review_notes[(0.5,5.0,0.5,"all_up",0)]="homogeneous liquid"

burnins[(0.5,5.0,0.5,"all_up",1)]=20.0
review_notes[(0.5,5.0,0.5,"all_up",1)]="homogeneous liquid"

###
burnins[(0.75, 0.5, 0.25, "random", 0)] = 20.0
review_notes[(0.75, 0.5, 0.25, "random", 0)] = "Candidate homogeneous gas"

burnins[(0.75, 0.5, 0.25, "random", 1)] = 20.0
review_notes[(0.75, 0.5, 0.25, "random", 1)] = "Candidate homogeneous gas"

burnins[(0.75, 0.5, 0.25, "all_up", 0)] = 20.0
review_notes[(0.75, 0.5, 0.25, "all_up", 0)] = "Candidate homogeneous gas"

burnins[(0.75, 0.5, 0.25, "all_up", 1)] = 20.0
review_notes[(0.75, 0.5, 0.25, "all_up", 1)] = "Candidate homogeneous gas"

###
burnins[(0.75, 0.5, 0.5, "random", 0)] = 20.0
review_notes[(0.75, 0.5, 0.5, "random", 0)] = "Candidate homogeneous gas"

burnins[(0.75, 0.5, 0.5, "random", 1)] = 20.0
review_notes[(0.75, 0.5, 0.5, "random", 1)] = "Candidate homogeneous gas"

burnins[(0.75, 0.5, 0.5, "all_up", 0)] = 20.0
review_notes[(0.75, 0.5, 0.5, "all_up", 0)] = "Candidate homogeneous gas"

burnins[(0.75, 0.5, 0.5, "all_up", 1)] = 20.0
review_notes[(0.75, 0.5, 0.5, "all_up", 1)] = "Candidate homogeneous gas"


###
burnins[(0.75, 2.0, 0.25, "random", 0)] = 20.0
review_notes[(0.75, 2.0, 0.25, "random", 0)] = "Candidate homogeneous gas"

burnins[(0.75, 2.0, 0.25, "random", 1)] = 20.0
review_notes[(0.75, 2.0, 0.25, "random", 1)] = "Candidate homogeneous gas"

burnins[(0.75, 2.0, 0.25, "all_up", 0)] = 20.0
review_notes[(0.75, 2.0, 0.25, "all_up", 0)] = "Candidate homogeneous gas"

burnins[(0.75, 2.0, 0.25, "all_up", 1)] = 20.0
review_notes[(0.75, 2.0, 0.25, "all_up", 1)] = "Candidate homogeneous gas"

###
burnins[(0.75, 2.0, 0.5, "random", 0)] = 20.0
review_notes[(0.75, 2.0, 0.5, "random", 0)] = "Candidate homogeneous gas"

burnins[(0.75, 2.0, 0.5, "random", 1)] = 20.0
review_notes[(0.75, 2.0, 0.5, "random", 1)] = "Candidate homogeneous gas"

burnins[(0.75,2.0, 0.5, "all_up", 0)] = 20.0
review_notes[(0.75, 2.0, 0.5, "all_up", 0)] = "Candidate homogeneous gas"

burnins[(0.75, 2.0, 0.5, "all_up", 1)] = 20.0
review_notes[(0.75, 2.0, 0.5, "all_up", 1)] = "Candidate homogeneous gas"

###
###
burnins[(0.75, 5.0, 0.25, "random", 0)] = 50.0
review_notes[(0.75, 5.0, 0.25, "random", 0)] = "disordered state"

burnins[(0.75, 5.0, 0.25, "random", 1)] = 50.0
review_notes[(0.75, 5.0, 0.25, "random", 1)] = "disordered state"

burnins[(0.75, 5.0, 0.25, "all_up", 0)] =50.0
review_notes[(0.75, 5.0, 0.25, "all_up", 0)] = "disordered state"

burnins[(0.75, 5.0, 0.25, "all_up", 1)] = 50.0
review_notes[(0.75, 5.0, 0.25, "all_up", 1)] = "disordered state"

###
burnins[(0.75, 5.0, 0.5, "random", 0)] = 150.0
review_notes[(0.75, 5.0, 0.5, "random", 0)] = "disordered state"

burnins[(0.75, 5.0, 0.5, "random", 1)] = 150.0
review_notes[(0.75, 5.0, 0.5, "random", 1)] = "disordered state"

burnins[(0.75, 5.0, 0.5, "all_up", 0)] = 150.0
review_notes[(0.75, 5.0, 0.5, "all_up", 0)] = "disordered state"

burnins[(0.75, 5.0, 0.5, "all_up", 1)] = 150.0
review_notes[(0.75, 5.0, 0.5, "all_up", 1)] = "disordered state"

###
burnins[(1.0, 0.5, 0.25, "random", 0)] = 20.0
review_notes[(1.0, 0.5, 0.25, "random", 0)] = "Candidate homogeneous gas"

burnins[(1.0, 0.5, 0.25, "random", 1)] = 20.0
review_notes[(1.0, 0.5, 0.25, "random", 1)] = "Candidate homogeneous gas"

burnins[(1.0, 0.5, 0.25, "all_up", 0)] = 20.0
review_notes[(1.0, 0.5, 0.25, "all_up", 0)] = "Candidate homogeneous gas"

burnins[(1.0, 0.5, 0.25, "all_up", 1)] = 20.0
review_notes[(1.0, 0.5, 0.25, "all_up", 1)] = "Candidate homogeneous gas"

###
burnins[(1.0, 0.5, 0.5, "random", 0)] = 20.0
review_notes[(1.0, 0.5, 0.5, "random", 0)] = "Candidate homogeneous gas"

burnins[(1.0, 0.5, 0.5, "random", 1)] = 20.0
review_notes[(1.0, 0.5, 0.5, "random", 1)] = "Candidate homogeneous gas"

burnins[(1.0, 0.5, 0.5, "all_up", 0)] = 20.0
review_notes[(1.0, 0.5, 0.5, "all_up", 0)] = "Candidate homogeneous gas"

burnins[(1.0, 0.5, 0.5, "all_up", 1)] = 20.0
review_notes[(1.0, 0.5, 0.5, "all_up", 1)] = "Candidate homogeneous gas"

###
burnins[(1.0, 2.0, 0.25, "random", 0)] = 20.0
review_notes[(1.0, 2.0, 0.25, "random", 0)] = "Candidate homogeneous gas"

burnins[(1.0, 2.0, 0.25, "random", 1)] = 20.0
review_notes[(1.0, 2.0, 0.25, "random", 1)] = "Candidate homogeneous gas"

burnins[(1.0, 2.0, 0.25, "all_up", 0)] = 20.0
review_notes[(1.0, 2.0, 0.25, "all_up", 0)] = "Candidate homogeneous gas"

burnins[(1.0, 2.0, 0.25, "all_up", 1)] = 20.0
review_notes[(1.0, 2.0, 0.25, "all_up", 1)] = "Candidate homogeneous gas"

###
burnins[(1.0, 2.0, 0.5, "random", 0)] = 20.0
review_notes[(1.0, 2.0, 0.5, "random", 0)] = "Candidate homogeneous gas"

burnins[(1.0, 2.0, 0.5, "random", 1)] = 20.0
review_notes[(1.0, 2.0, 0.5, "random", 1)] = "Candidate homogeneous gas"

burnins[(1.0, 2.0, 0.5, "all_up", 0)] = 20.0
review_notes[(1.0, 2.0, 0.5, "all_up", 0)] = "Candidate homogeneous gas"

burnins[(1.0, 2.0, 0.5, "all_up", 1)] = 20.0
review_notes[(1.0, 2.0, 0.5, "all_up", 1)] = "Candidate homogeneous gas"

###
burnins[(1.0, 5.0, 0.25, "random", 0)] = 20.0
review_notes[(1.0, 5.0, 0.25, "random", 0)] = "Candidate homogeneous gas"

burnins[(1.0, 5.0, 0.25, "random", 1)] = 20.0
review_notes[(1.0, 5.0, 0.25, "random", 1)] = "Candidate homogeneous gas"

burnins[(1.0, 5.0, 0.25, "all_up", 0)] = 20.0
review_notes[(1.0, 5.0, 0.25, "all_up", 0)] = "Candidate homogeneous gas"

burnins[(1.0, 5.0, 0.25, "all_up", 1)] = 20.0
review_notes[(1.0, 5.0, 0.25, "all_up", 1)] = "Candidate homogeneous gas"

###
burnins[(1.0, 5.0, 0.5, "random", 0)] = 20.0
review_notes[(1.0, 5.0, 0.5, "random", 0)] = "Candidate homogeneous gas"

burnins[(1.0, 5.0, 0.5, "random", 1)] = 20.0
review_notes[(1.0, 5.0, 0.5, "random", 1)] = "Candidate homogeneous gas"

burnins[(1.0, 5.0, 0.5, "all_up", 0)] = 20.0
review_notes[(1.0, 5.0, 0.5, "all_up", 0)] = "Candidate homogeneous gas"

burnins[(1.0, 5.0, 0.5, "all_up", 1)] = 20.0
review_notes[(1.0, 5.0, 0.5, "all_up", 1)] = "Candidate homogeneous gas"



paths_by_key = {}

for path in sorted(save_dir.glob("T*_rho*_eps*_rep*.npz")):
    with np.load(path, allow_pickle=False) as saved:
        settings = json.loads(saved["settings"].item())

    key = (
        settings["T"], settings["rho0"], settings["epsilon"],
        settings["initial_spins"], settings["repeat"],
    )
    if key in paths_by_key:
        raise ValueError(f"Duplicate archive for {key}")
    paths_by_key[key] = path

unresolved = sorted(key for key, B in burnins.items() if B is None)
print(f"Unresolved trajectories: {len(unresolved)}")

target_time = 300.0

for key in unresolved:
    path = paths_by_key[key]

    with np.load(path, allow_pickle=False) as saved:
        arrays = {name: saved[name].copy() for name in saved.files}

    settings = json.loads(arrays["settings"].item())
    completed = int(arrays["completed_sweeps"].item())
    dt = settings["dt"]
    target_sweeps = int(np.ceil(target_time / dt))
    n_extra = target_sweeps - completed

    if n_extra <= 0:
        print(f"Already at target: {key}")
        continue

    checkpoint = {
        "n_plus": arrays["final_n_plus"],
        "n_minus": arrays["final_n_minus"],
        "x_pos": arrays["final_x_pos"],
        "y_pos": arrays["final_y_pos"],
        "spins": arrays["final_spins"],
        "rng_state": json.loads(arrays["rng_state"].item()),
        "completed_sweeps": completed,
    }

    print(f"Extending {key}: t={completed * dt:.2f} → {target_sweeps * dt:.2f}")

    output = N_particle_runner(
        settings["Lx"], settings["Ly"], settings["N"],
        settings["D"], settings["beta"], settings["epsilon"],
        n_extra,
        sample_every=settings["sample_every"],
        snapshot_every=settings["snapshot_every"],
        seed=settings["seed"],
        initial_spins=settings["initial_spins"],
        checkpoint=checkpoint,
    )

    t_new, rho_new, m_new, ts_new, rhos_new, ms_new, final = output

    assert final["completed_sweeps"] == target_sweeps
    assert final["n_plus"].sum() + final["n_minus"].sum() == settings["N"]
    np.testing.assert_allclose(
        rho_new.mean(axis=1),
        settings["N"] / (settings["Lx"] * settings["Ly"]),
    )

    # Index zero repeats the restart state. Append only later measurements.
    for name, new_values in (
        ("t", t_new),
        ("rho_x", rho_new),
        ("m_x", m_new),
        ("t_snapshot", ts_new),
        ("rho_snapshot", rhos_new),
        ("m_snapshot", ms_new),
    ):
        arrays[name] = np.concatenate((arrays[name], new_values[1:]), axis=0)

    for name in ("n_plus", "n_minus", "x_pos", "y_pos", "spins"):
        arrays[f"final_{name}"] = final[name]

    arrays["rng_state"] = json.dumps(final["rng_state"])
    arrays["completed_sweeps"] = final["completed_sweeps"]

    settings["n_sweeps"] = final["completed_sweeps"]
    settings["extension_target_time"] = target_time
    arrays["settings"] = json.dumps(settings)

    # Replace the archive after the complete updated archive has been written.
    temporary_path = path.with_suffix(".tmp")
    with temporary_path.open("wb") as file:
        np.savez_compressed(file, **arrays)
    temporary_path.replace(path)




for path in sorted(save_dir.glob("T*_rho*_eps*_rep*.npz")):
    with np.load(path, allow_pickle=False) as saved:
        settings = json.loads(saved["settings"].item())
        key = (
            settings["T"], settings["rho0"], settings["epsilon"],
            settings["initial_spins"], settings["repeat"],
        )

        if key in runs:
            raise ValueError(f"Duplicate trajectory: {key}, file: {path.name}")

        runs[key] = {
            "t": saved["t"].copy(),
            "rho_x": saved["rho_x"].copy(),
            "m_x": saved["m_x"].copy(),
            "settings": settings,
        }

print(f"Loaded {len(runs)} trajectories")

expected = {
    (T, rho0, epsilon, start, repeat)
    for T in T_values
    for rho0 in rho_values
    for epsilon in epsilon_values
    for start in ("random", "all_up")
    for repeat in (0, 1)
}

missing = expected - runs.keys()
print("Missing:", sorted(missing))

"""
for T in T_values:
    for rho0 in rho_values:
        for epsilon in epsilon_values:
            keys = [
                (T, rho0, epsilon, start, repeat)
                for start in ("random", "all_up")
                for repeat in (0, 1)
            ]
            selected = [runs[key] for key in keys]

            rho_max = max(run["rho_x"].max() for run in selected)
            m_limit = max(1.0, max(np.abs(run["m_x"]).max() for run in selected))

            fig, axes = plt.subplots(
                4, 2, figsize=(11, 10), sharex=True, sharey=True,
                constrained_layout=True,
            )

            for row, (key, run) in enumerate(zip(keys, selected)):
                x = np.arange(run["settings"]["Lx"])

                density_image = axes[row, 0].pcolormesh(
                    run["t"], x, run["rho_x"].T,
                    shading="nearest", cmap="viridis", vmin=0, vmax=rho_max,
                )
                magnetization_image = axes[row, 1].pcolormesh(
                    run["t"], x, run["m_x"].T,
                    shading="nearest", cmap="RdBu_r", vmin=-m_limit, vmax=m_limit,
                )

                axes[row, 0].set_ylabel(f"{key[3]}, repeat {key[4]}\n" + r"$x$")

            axes[0, 0].set_title(r"$\bar{\rho}(x,t)$")
            axes[0, 1].set_title(r"$\bar{m}(x,t)$")
            for ax in axes[-1]:
                ax.set_xlabel("Physical time")

            fig.colorbar(density_image, ax=axes[:, 0], label=r"$\bar{\rho}$")
            fig.colorbar(magnetization_image, ax=axes[:, 1], label=r"$\bar{m}$")
            fig.suptitle(fr"$T={T}$, $\rho_0={rho0}$, $\epsilon={epsilon}$")
            fig.savefig(
                os.path.join(
                    output_dir,
                    f"maps_T{T:g}_rho{rho0:g}_eps{epsilon:g}.png",
                ),
                dpi=300, bbox_inches="tight",
            )
            plt.show()
            plt.close(fig)
"""

"""ANALYSIS CODE"""
examples = [
    ("Gas", (1.0, 0.5, 0.5, "random", 0)),
    ("Coexistence", (0.5, 2.0, 0.5, "random", 0)),
    ("Liquid", (0.5, 5.0, 0.5, "all_up", 0)),
]

maps = []

for label, key in examples:
    B = burnins[key]

    with np.load(paths_by_key[key], allow_pickle=False) as saved:
        times = saved["t_snapshot"]
        eligible = np.flatnonzero(times > B)

        if eligible.size == 0:
            raise ValueError(f"No post-burn-in snapshots for {key}")

        midpoint = 0.5 * (B + times[-1])
        j = eligible[np.argmin(np.abs(times[eligible] - midpoint))]

        maps.append({
            "label": label,
            "key": key,
            "time": float(times[j]),
            "rho": saved["rho_snapshot"][j].copy(),
            "m": saved["m_snapshot"][j].copy(),
        })

key = (0.5, 2.0, 0.5, "random", 0)

with np.load(paths_by_key[key], allow_pickle=False) as saved:
    times = saved["t_snapshot"]
    eligible = np.flatnonzero(times > burnins[key])

    density_maps = saved["rho_snapshot"][eligible]
    profiles = density_maps.mean(axis=1)  # Shape: (snapshots, Lx)
    contrast = profiles.std(axis=1)

    chosen = np.argmin(np.abs(contrast - np.median(contrast)))
    j = eligible[chosen]

    rho = saved["rho_snapshot"][j].copy()
    mag = saved["m_snapshot"][j].copy()
    snapshot_time = float(times[j])

# Circular center from the density profile's first Fourier component.
Lx = rho.shape[1]
angles = 2 * np.pi * np.arange(Lx) / Lx
z = np.sum(rho.mean(axis=0) * np.exp(1j * angles))
center = int(np.rint((np.angle(z) % (2 * np.pi)) * Lx / (2 * np.pi)))
shift = Lx // 2 - center

maps[1] = {
    "label": "Coexistence",
    "key": key,
    "time": snapshot_time,
    "rho": np.roll(rho, shift, axis=1),
    "m": np.roll(mag, shift, axis=1),
}

rho_max = max(item["rho"].max() for item in maps)
m_limit = max(1, max(np.abs(item["m"]).max() for item in maps))

fig, axes = plt.subplots(
    3, 2, figsize=(12, 4.5),
    constrained_layout=True,
)

for row, item in enumerate(maps):
    T, rho0, epsilon, start, repeat = item["key"]
    rho = item["rho"]
    mag = item["m"]
    m_limit = max(1, np.abs(mag).max())

    density_image = axes[row, 0].imshow(
        rho, origin="lower", interpolation="nearest",
        cmap="viridis", vmin=0, vmax=max(1, rho.max()),
    )
    magnetization_image = axes[row, 1].imshow(
        mag, origin="lower", interpolation="nearest",
        cmap="RdBu_r", vmin=-m_limit, vmax=m_limit,
    )

    axes[row, 0].set_ylabel(item["label"] + "\n" + r"$y$")

    for ax in axes[row]:
        ax.set_title(
            fr"$T={T:g},\ \rho_0={rho0:g},\ t={item['time']:.1f}$",
            fontsize=10,
        )
        ax.set_yticks([0, rho.shape[0] - 1])
        ax.tick_params(labelsize=9)

    fig.colorbar(
        density_image, ax=axes[row, 0],
        fraction=0.025, pad=0.02,
    )
    fig.colorbar(
        magnetization_image, ax=axes[row, 1],
        fraction=0.025, pad=0.02,
    )

for ax in axes[-1]:
    ax.set_xlabel(r"$x$")

fig.suptitle(
    r"$\rho(x,y)$ (left) and $m(x,y)$ (right), "
    r"$\epsilon=0.5$",
    fontsize=13,
)
fig.savefig(os.path.join(
                    output_dir,
                    f"maps_production.pdf",
                ),
                dpi=600, bbox_inches="tight",)
plt.show()
plt.close(fig)


key = (0.5, 2.0, 0.5, "random", 0)
run = runs[key]
keep = run["t"] > burnins[key]

times = run["t"][keep]
density = run["rho_x"][keep]
Lx = run["settings"]["Lx"]
x = np.arange(Lx)

magnetization = run["m_x"][keep]

density_comoving = np.empty_like(density)
magnetization_comoving = np.empty_like(magnetization)



angles = 2 * np.pi * x / Lx
z = density @ np.exp(1j * angles)

phase = np.angle(z)
position = np.mod(phase, 2 * np.pi) * Lx / (2 * np.pi)
position_unwrapped = np.unwrap(phase) * Lx / (2 * np.pi)


for i, center in enumerate(position):
    shift = Lx // 2 - int(np.rint(center))
    density_comoving[i] = np.roll(density[i], shift)
    magnetization_comoving[i] = np.roll(magnetization[i], shift)


elapsed = times - times[0]
speed, intercept = np.polyfit(elapsed, position_unwrapped, 1)

fitted_position = intercept + speed * elapsed
fitted_wrapped = np.mod(fitted_position, Lx)

for n_blocks in (4, 6, 8):
    # Equal-sized blocks; discard at most n_blocks - 1 final records.
    block_length = len(times) // n_blocks
    n_used = block_length * n_blocks

    time_fit = times[:n_used] - times[0]
    position_fit = position_unwrapped[:n_used]
    v_fit = np.polyfit(time_fit, position_fit, 1)[0]

    leave_one_out = np.empty(n_blocks)

    for b in range(n_blocks):
        retained = np.ones(n_used, dtype=bool)
        retained[b * block_length:(b + 1) * block_length] = False

        leave_one_out[b] = np.polyfit(
            time_fit[retained], position_fit[retained], 1
        )[0]

    se_v = np.sqrt(
        (n_blocks - 1) / n_blocks
        * np.sum((leave_one_out - leave_one_out.mean())**2)
    )

    block_duration = block_length * (times[1] - times[0])
    print(
        f"{n_blocks} blocks, duration ≈ {block_duration:.1f}: "
        f"v = {v_fit:.4f} ± {se_v:.4f}"
    )

fig, ax = plt.subplots(figsize=(8, 3.5), constrained_layout=True)

image = ax.pcolormesh(
    times, x, density.T,
    shading="nearest", cmap="viridis", vmin=0,
)

for values, style, label in (
    (position, "w-", "Circular density center"),
    (fitted_wrapped, "r--", "Constant-speed fit"),
):
    plotted = values.copy()
    crossings = np.flatnonzero(np.abs(np.diff(values)) > Lx / 2) + 1
    plotted[crossings] = np.nan
    ax.plot(times, plotted, style, linewidth=1.3, label=label)

ax.set_xlabel("Physical time")
ax.set_ylabel(r"$x$")
ax.legend(fontsize=8, loc="upper right")
fig.colorbar(image, ax=ax, label=r"$\bar{\rho}(x,t)$")
fig.savefig(os.path.join(
                    output_dir,
                    f"fit_band_speed.png",
                ),
                dpi=300, bbox_inches="tight",)
plt.show()
plt.close(fig)


mean_density = density_comoving.mean(axis=0)
mean_magnetization = magnetization_comoving.mean(axis=0)

relative_x = np.arange(Lx) - Lx // 2

fig, axes = plt.subplots(
    1, 2, figsize=(10, 3.5), sharex=True, constrained_layout=True,
)

axes[0].plot(relative_x, mean_density)
axes[1].plot(relative_x, mean_magnetization)
axes[1].axhline(0, color="0.5", linestyle=":", linewidth=1)

axes[0].set_ylabel(r"$\langle\bar{\rho}\rangle_{\mathrm{comoving}}$")
axes[1].set_ylabel(r"$\langle\bar{m}\rangle_{\mathrm{comoving}}$")

for ax in axes:
    ax.set_xlabel(r"Position relative to band center")

plt.show()
fig.savefig(os.path.join(
                    output_dir,
                    f"plateau.png",
                ),
                dpi=300, bbox_inches="tight",)
plt.close(fig)


indices = np.unique(
    np.linspace(0, len(density_comoving) - 1, 5, dtype=int)
)

fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)

for i in indices:
    ax.plot(
        relative_x, density_comoving[i],
        linewidth=0.8, alpha=0.5,
        label=fr"$t={times[i]:.1f}$",
    )

ax.plot(relative_x, mean_density, color="black", linewidth=2, label="Mean")
ax.set_xlabel("Position relative to band center")
ax.set_ylabel(r"$\bar{\rho}_{\mathrm{comoving}}$")
ax.legend(fontsize=8)
plt.show()
fig.savefig(os.path.join(
                    output_dir,
                    f"plateau_check.png",
                ),
                dpi=300, bbox_inches="tight",)
plt.close(fig)


"""EXTRA PRODUCTION RUN"""
save_dir = Path("AIMx160_data")
save_dir.mkdir(exist_ok=True)
Lx, Ly = 160, 10
rho0 = 2.0
N = int(rho0 * Lx * Ly)  # 3200

chunk_time = 150.0
sample_every = 5
snapshot_every = 50
base_seed = 4200

D=1.0
T_values = (0.5,)
rho_values = (2.0,)
epsilon_values = (0.5,)
initializations = ("random", "all_up")
repeat_ids = (0, 1)

for ti, T in enumerate(T_values):
    beta = 1.0 / T
    dt = 1.0 / (4 * D + np.exp(beta))
    n_sweeps = int(np.ceil(chunk_time / dt))

    for ri, rho0 in enumerate(rho_values):
        N = int(round(rho0 * Lx * Ly))

        for ei, epsilon in enumerate(epsilon_values):
            for si, initial_spins in enumerate(initializations):
                for repeat in repeat_ids:
                    path = save_dir / (
                        f"T{ti}_rho{ri}_eps{ei}_{initial_spins}_rep{repeat}.npz"
                    )

                    if path.exists():
                        print(f"Already saved: {path.name}")
                        continue

                    seed_sequence = np.random.SeedSequence(
                        [base_seed, Lx, Ly, ti, ri, ei, si, repeat]
                    )
                    seed = int(seed_sequence.generate_state(1)[0])

                    print(f"Running {path.name}")
                    output = N_particle_runner(
                        Lx, Ly, N, D, beta, epsilon, n_sweeps,
                        sample_every=sample_every,
                        snapshot_every=snapshot_every,
                        seed=seed,
                        initial_spins=initial_spins,
                    )

                    t, rho_x, m_x, t_snapshot, rho_snapshot, m_snapshot, checkpoint = output

                    settings = {
                        "Lx": Lx, "Ly": Ly, "N": N,
                        "rho0": N / (Lx * Ly),
                        "D": D, "T": T, "beta": beta, "epsilon": epsilon,
                        "dt": dt, "n_sweeps": n_sweeps,
                        "chunk_time_requested": chunk_time,
                        "burnin_time": None,
                        "sample_every": sample_every,
                        "snapshot_every": snapshot_every,
                        "initial_spins": initial_spins,
                        "repeat": repeat, "seed": seed,
                        "flip_rule": "Solon-Tailleur",
                        "boundaries": "periodic",
                    }

                    np.testing.assert_allclose(
                        rho_x.mean(axis=1), N / (Lx * Ly)
                    )

                    np.savez_compressed(
                        path,
                        t=t, rho_x=rho_x, m_x=m_x,
                        t_snapshot=t_snapshot,
                        rho_snapshot=rho_snapshot,
                        m_snapshot=m_snapshot,
                        final_n_plus=checkpoint["n_plus"],
                        final_n_minus=checkpoint["n_minus"],
                        final_x_pos=checkpoint["x_pos"],
                        final_y_pos=checkpoint["y_pos"],
                        final_spins=checkpoint["spins"],
                        rng_state=json.dumps(checkpoint["rng_state"]),
                        completed_sweeps=checkpoint["completed_sweeps"],
                        settings=json.dumps(settings),
                    )






save_dir160 = Path("AIMx160_data")
runs160 = {}
paths160 = {}

for path in sorted(save_dir160.glob("T*_rho*_eps*_rep*.npz")):
    with np.load(path, allow_pickle=False) as saved:
        settings = json.loads(saved["settings"].item())

        if (settings["Lx"], settings["Ly"]) != (160, 10):
            raise ValueError(f"Unexpected box dimensions in {path.name}")

        key = (
            settings["T"], settings["rho0"], settings["epsilon"],
            settings["initial_spins"], settings["repeat"],
        )
        if key in runs160:
            raise ValueError(f"Duplicate trajectory: {key}")

        runs160[key] = {
            "t": saved["t"].copy(),
            "rho_x": saved["rho_x"].copy(),
            "m_x": saved["m_x"].copy(),
            "settings": settings,
        }
        paths160[key] = path

print(f"Loaded {len(runs160)} trajectories")

target_time = 2500.0

keys_to_extend = [
(0.5, 2.0, 0.5, "all_up", 0),

]



for key in keys_to_extend:
    path = paths160[key]
    with np.load(path, allow_pickle=False) as saved:
        arrays = {name: saved[name].copy() for name in saved.files}

    settings = json.loads(arrays["settings"].item())
    completed = int(arrays["completed_sweeps"].item())
    target_sweeps = int(np.ceil(target_time / settings["dt"]))
    n_extra = target_sweeps - completed

    if n_extra <= 0:
        print(f"Already at target: {key}")
        continue

    checkpoint = {
        "n_plus": arrays["final_n_plus"],
        "n_minus": arrays["final_n_minus"],
        "x_pos": arrays["final_x_pos"],
        "y_pos": arrays["final_y_pos"],
        "spins": arrays["final_spins"],
        "rng_state": json.loads(arrays["rng_state"].item()),
        "completed_sweeps": completed,
    }

    print(
        f"Extending {key}: "
        f"t={completed * settings['dt']:.2f} → "
        f"{target_sweeps * settings['dt']:.2f}"
    )

    output = N_particle_runner(
        settings["Lx"], settings["Ly"], settings["N"],
        settings["D"], settings["beta"], settings["epsilon"],
        n_extra,
        sample_every=settings["sample_every"],
        snapshot_every=settings["snapshot_every"],
        seed=settings["seed"],
        initial_spins=settings["initial_spins"],
        checkpoint=checkpoint,
    )

    t_new, rho_new, m_new, ts_new, rhos_new, ms_new, final = output

    assert final["completed_sweeps"] == target_sweeps
    assert final["n_plus"].sum() + final["n_minus"].sum() == settings["N"]
    np.testing.assert_allclose(
        rho_new.mean(axis=1),
        settings["N"] / (settings["Lx"] * settings["Ly"]),
    )

    # Omit the restart-boundary record from the appended measurements.
    for name, new_values in (
        ("t", t_new),
        ("rho_x", rho_new),
        ("m_x", m_new),
        ("t_snapshot", ts_new),
        ("rho_snapshot", rhos_new),
        ("m_snapshot", ms_new),
    ):
        arrays[name] = np.concatenate((arrays[name], new_values[1:]), axis=0)

    assert np.all(np.diff(arrays["t"]) > 0)

    for name in ("n_plus", "n_minus", "x_pos", "y_pos", "spins"):
        arrays[f"final_{name}"] = final[name]

    arrays["rng_state"] = json.dumps(final["rng_state"])
    arrays["completed_sweeps"] = final["completed_sweeps"]

    settings["n_sweeps"] = final["completed_sweeps"]
    settings["extension_target_time"] = target_time
    arrays["settings"] = json.dumps(settings)

    temporary_path = path.with_suffix(".tmp")
    with temporary_path.open("wb") as file:
        np.savez_compressed(file, **arrays)
    temporary_path.replace(path)


burnins160 = {}
review_notes160 = {}

burnins160[(0.5, 2.0, 0.5, "random", 0)] = 150
review_notes160[(0.5, 2.0, 0.5, "random", 0)] = ""

burnins160[(0.5, 2.0, 0.5, "random", 1)] = 150
review_notes160[(0.5, 2.0, 0.5, "random", 1)] = ""

burnins160[(0.5, 2.0, 0.5, "all_up", 0)] = 1500
review_notes160[(0.5, 2.0, 0.5, "all_up", 0)] = ""

burnins160[(0.5, 2.0, 0.5, "all_up", 1)] = 150
review_notes160[(0.5, 2.0, 0.5, "all_up", 1)] = ""

keys160 = [
    (0.5, 2.0, 0.5, start, repeat)
    for start in ("random", "all_up")
    for repeat in (0, 1)
]
selected160 = [runs160[key] for key in keys160]

rho_max = max(run["rho_x"].max() for run in selected160)
m_limit = max(1.0, max(np.abs(run["m_x"]).max() for run in selected160))

fig, axes = plt.subplots(
    4, 2, figsize=(11, 10), sharex=True, sharey=True,
    constrained_layout=True,
)

for row, (key, run) in enumerate(zip(keys160, selected160)):
    x = np.arange(run["settings"]["Lx"])

    density_image = axes[row, 0].pcolormesh(
        run["t"], x, run["rho_x"].T,
        shading="nearest", cmap="viridis", vmin=0, vmax=rho_max,
    )
    magnetization_image = axes[row, 1].pcolormesh(
        run["t"], x, run["m_x"].T,
        shading="nearest", cmap="RdBu_r", vmin=-m_limit, vmax=m_limit,
    )

    axes[row, 0].set_ylabel(
        f"{key[3]}, repeat {key[4]}\n" + r"$x$"
    )

    B = burnins160[key]
    if B is not None:
        for ax in axes[row]:
            ax.axvline(B, color="black", linestyle=":", linewidth=1)

axes[0, 0].set_title(r"$\bar{\rho}(x,t)$")
axes[0, 1].set_title(r"$\bar{m}(x,t)$")

for ax in axes[-1]:
    ax.set_xlabel("Physical time")

fig.colorbar(density_image, ax=axes[:, 0], label=r"$\bar{\rho}$")
fig.colorbar(magnetization_image, ax=axes[:, 1], label=r"$\bar{m}$")
fig.suptitle(
    r"$L_x=160,\ L_y=10,\ T=0.5,\ \rho_0=2,\ \epsilon=0.5$"
)

plt.show()


key = (0.5, 2.0, 0.5, "random", 0)

run = runs160[key]
keep = run["t"] > burnins160[key]

times = run["t"][keep]
density = run["rho_x"][keep]
magnetization = run["m_x"][keep]

Lx = run["settings"]["Lx"]
x = np.arange(Lx)

magnetization = run["m_x"][keep]

density_comoving = np.empty_like(density)
magnetization_comoving = np.empty_like(magnetization)



angles = 2 * np.pi * x / Lx
z = density @ np.exp(1j * angles)

phase = np.angle(z)
position = np.mod(phase, 2 * np.pi) * Lx / (2 * np.pi)
position_unwrapped = np.unwrap(phase) * Lx / (2 * np.pi)


for i, center in enumerate(position):
    shift = Lx // 2 - int(np.rint(center))
    density_comoving[i] = np.roll(density[i], shift)
    magnetization_comoving[i] = np.roll(magnetization[i], shift)


elapsed = times - times[0]
speed, intercept = np.polyfit(elapsed, position_unwrapped, 1)

fitted_position = intercept + speed * elapsed
fitted_wrapped = np.mod(fitted_position, Lx)

for n_blocks in (4, 6, 8):
    # Equal-sized blocks; discard at most n_blocks - 1 final records.
    block_length = len(times) // n_blocks
    n_used = block_length * n_blocks

    time_fit = times[:n_used] - times[0]
    position_fit = position_unwrapped[:n_used]
    v_fit = np.polyfit(time_fit, position_fit, 1)[0]

    leave_one_out = np.empty(n_blocks)

    for b in range(n_blocks):
        retained = np.ones(n_used, dtype=bool)
        retained[b * block_length:(b + 1) * block_length] = False

        leave_one_out[b] = np.polyfit(
            time_fit[retained], position_fit[retained], 1
        )[0]

    se_v = np.sqrt(
        (n_blocks - 1) / n_blocks
        * np.sum((leave_one_out - leave_one_out.mean())**2)
    )

    block_duration = block_length * (times[1] - times[0])
    print(
        f"{n_blocks} blocks, duration ≈ {block_duration:.1f}: "
        f"v = {v_fit:.4f} ± {se_v:.4f}"
    )

fig, ax = plt.subplots(figsize=(8, 3.5), constrained_layout=True)

image = ax.pcolormesh(
    times, x, density.T,
    shading="nearest", cmap="viridis", vmin=0,
)

for values, style, label in (
    (position, "w-", "Circular density center"),
    (fitted_wrapped, "r--", "Constant-speed fit"),
):
    plotted = values.copy()
    crossings = np.flatnonzero(np.abs(np.diff(values)) > Lx / 2) + 1
    plotted[crossings] = np.nan
    ax.plot(times, plotted, style, linewidth=1.3, label=label)

ax.set_xlabel("Physical time")
ax.set_ylabel(r"$x$")
ax.legend(fontsize=8, loc="upper right")
fig.colorbar(image, ax=ax, label=r"$\bar{\rho}(x,t)$")
fig.savefig(os.path.join(
                    output_dir,
                    f"fit_band_speed-160.pdf",
                ),
                dpi=600, bbox_inches="tight",)
plt.show()
plt.close(fig)


mean_density = density_comoving.mean(axis=0)
mean_magnetization = magnetization_comoving.mean(axis=0)

relative_x = np.arange(Lx) - Lx // 2

fig, axes = plt.subplots(
    1, 2, figsize=(10, 3.5), sharex=True, constrained_layout=True,
)

axes[0].plot(relative_x, mean_density)
axes[1].plot(relative_x, mean_magnetization)
axes[1].axhline(0, color="0.5", linestyle=":", linewidth=1)

axes[0].set_ylabel(r"$\langle\bar{\rho}\rangle_{\mathrm{comoving}}$")
axes[1].set_ylabel(r"$\langle\bar{m}\rangle_{\mathrm{comoving}}$")

for ax in axes:
    ax.set_xlabel(r"Position relative to band center")

plt.show()
fig.savefig(os.path.join(
                    output_dir,
                    f"plateau-160.png",
                ),
                dpi=300, bbox_inches="tight",)
plt.close(fig)


indices = np.unique(
    np.linspace(0, len(density_comoving) - 1, 5, dtype=int)
)

fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)

for i in indices:
    ax.plot(
        relative_x, density_comoving[i],
        linewidth=0.8, alpha=0.5,
        label=fr"$t={times[i]:.1f}$",
    )

ax.plot(relative_x, mean_density, color="black", linewidth=2, label="Mean")
ax.set_xlabel("Position relative to band center")
ax.set_ylabel(r"$\bar{\rho}_{\mathrm{comoving}}$")
ax.legend(fontsize=8)
plt.show()
fig.savefig(os.path.join(
                    output_dir,
                    f"plateau_check-160.png",
                ),
                dpi=300, bbox_inches="tight",)
plt.close(fig)

liquid_window = (relative_x >= -2) & (relative_x <= 10)
gas_window = np.abs(relative_x) >= 50

n_blocks = 6
blocks = np.array_split(np.arange(len(times)), n_blocks)

rho_blocks = np.stack([
    density_comoving[idx].mean(axis=0) for idx in blocks
])
m_blocks = np.stack([
    magnetization_comoving[idx].mean(axis=0) for idx in blocks
])

rho_g_blocks = rho_blocks[:, gas_window].mean(axis=1)
rho_l_blocks = rho_blocks[:, liquid_window].mean(axis=1)

for b, idx in enumerate(blocks):
    print(
        f"t={times[idx[0]]:.1f}–{times[idx[-1]]:.1f}: "
        f"rho_g={rho_g_blocks[b]:.3f}, rho_l={rho_l_blocks[b]:.3f}"
    )

rho_g = rho_g_blocks.mean()
rho_l = rho_l_blocks.mean()

se_g = rho_g_blocks.std(ddof=1) / np.sqrt(n_blocks)
se_l = rho_l_blocks.std(ddof=1) / np.sqrt(n_blocks)

print(f"rho_g = {rho_g:.3f} ± {se_g:.3f}")
print(f"rho_l = {rho_l:.3f} ± {se_l:.3f}")

rho_mean = rho_blocks.mean(axis=0)
m_mean = m_blocks.mean(axis=0)
rho_se = rho_blocks.std(axis=0, ddof=1) / np.sqrt(n_blocks)
m_se = m_blocks.std(axis=0, ddof=1) / np.sqrt(n_blocks)

fig, axes = plt.subplots(
    1, 2, figsize=(10, 3.5), sharex=True, constrained_layout=True,
)

for ax, mean, se, ylabel in (
    (axes[0], rho_mean, rho_se, r"$\langle\bar{\rho}\rangle_{\mathrm{comoving}}$"),
    (axes[1], m_mean, m_se, r"$\langle\bar{m}\rangle_{\mathrm{comoving}}$"),
):
    ax.plot(relative_x, mean, color="tab:blue")
    ax.fill_between(
        relative_x, mean - se, mean + se,
        color="tab:blue", alpha=0.25,
    )
    ax.axvspan(-2, 10, color="tab:orange", alpha=0.15)
    ax.axvspan(relative_x.min(), -50, color="0.5", alpha=0.1)
    ax.axvspan(50, relative_x.max(), color="0.5", alpha=0.1)
    ax.set_xlabel("Position relative to band center")
    ax.set_ylabel(ylabel)

axes[1].axhline(0, color="0.5", linestyle=":", linewidth=1)
fig.savefig(os.path.join(
                    output_dir,
                    f"plateau_check-160-errors.png",
                ),
                dpi=300, bbox_inches="tight",)
plt.show()
plt.close(fig)


windows = [
    ("gas |x|>=45", np.abs(relative_x) >= 45),
    ("gas |x|>=50", np.abs(relative_x) >= 50),
    ("gas |x|>=55", np.abs(relative_x) >= 55),
    ("liquid [-5,8]", (relative_x >= -5) & (relative_x <= 8)),
    ("liquid [-2,10]", (relative_x >= -2) & (relative_x <= 10)),
    ("liquid [0,12]", (relative_x >= 0) & (relative_x <= 12)),
]

for label, window in windows:
    estimates = rho_blocks[:, window].mean(axis=1)
    mean = estimates.mean()
    se = estimates.std(ddof=1) / np.sqrt(len(estimates))
    print(f"{label}: {mean:.3f} ± {se:.3f}")

for n_blocks in (4, 6, 8):
    blocks = np.array_split(np.arange(len(times)), n_blocks)

    rho_g_blocks = np.array([
        density_comoving[idx][:, gas_window].mean()
        for idx in blocks
    ])
    rho_l_blocks = np.array([
        density_comoving[idx][:, liquid_window].mean()
        for idx in blocks
    ])

    se_g = rho_g_blocks.std(ddof=1) / np.sqrt(n_blocks)
    se_l = rho_l_blocks.std(ddof=1) / np.sqrt(n_blocks)

    print(
        f"{n_blocks} blocks: "
        f"rho_g={rho_g_blocks.mean():.3f} ± {se_g:.3f}, "
        f"rho_l={rho_l_blocks.mean():.3f} ± {se_l:.3f}"
    )


band_results160 = {}
summary_rows160 = []

for key, run in sorted(runs160.items()):
    B = burnins160[key]
    if B is None:
        raise ValueError(f"Unresolved burn-in: {key}")

    keep = run["t"] > B
    times = run["t"][keep]
    density = run["rho_x"][keep]
    magnetization = run["m_x"][keep]

    Lx = run["settings"]["Lx"]
    if len(times) < 12:
        raise ValueError(f"Too few production measurements: {key}")

    # Track the band on the periodic lattice.
    angles = 2 * np.pi * np.arange(Lx) / Lx
    z = density @ np.exp(1j * angles)
    tracking_strength = np.abs(z) / density.sum(axis=1)

    if np.any(tracking_strength < 1e-12):
        raise ValueError(f"Circular band position is undefined: {key}")

    phase = np.angle(z)
    position = np.mod(phase, 2 * np.pi) * Lx / (2 * np.pi)
    position_unwrapped = np.unwrap(phase) * Lx / (2 * np.pi)

    elapsed = times - times[0]
    speed, intercept = np.polyfit(elapsed, position_unwrapped, 1)

    # Six-block jackknife uncertainty for the signed fitted speed.
    blocks = np.array_split(np.arange(len(times)), 6)
    jackknife_speeds = np.empty(len(blocks))

    for b, idx in enumerate(blocks):
        retained = np.ones(len(times), dtype=bool)
        retained[idx] = False
        jackknife_speeds[b] = np.polyfit(
            elapsed[retained], position_unwrapped[retained], 1
        )[0]

    se_speed = np.sqrt(
        (len(blocks) - 1) / len(blocks)
        * np.sum((jackknife_speeds - jackknife_speeds.mean())**2)
    )

    # Translate each profile to place the circular center at Lx // 2.
    density_comoving = np.empty_like(density)
    magnetization_comoving = np.empty_like(magnetization)

    for i, center in enumerate(position):
        shift = Lx // 2 - int(np.rint(center))
        density_comoving[i] = np.roll(density[i], shift)
        magnetization_comoving[i] = np.roll(magnetization[i], shift)

    # Orient negative-moving bands toward positive propagation.
    if speed < 0:
        reflection = (-np.arange(Lx)) % Lx
        density_comoving = density_comoving[:, reflection]
        magnetization_comoving = -magnetization_comoving[:, reflection]

    relative_x = np.arange(Lx) - Lx // 2
    liquid_window = (relative_x >= -2) & (relative_x <= 10)
    gas_window = np.abs(relative_x) >= 50

    # Block-averaged profiles and plateau estimates.
    rho_blocks = np.stack([
        density_comoving[idx].mean(axis=0) for idx in blocks
    ])
    m_blocks = np.stack([
        magnetization_comoving[idx].mean(axis=0) for idx in blocks
    ])

    rho_g_blocks = rho_blocks[:, gas_window].mean(axis=1)
    rho_l_blocks = rho_blocks[:, liquid_window].mean(axis=1)

    rho_g = rho_g_blocks.mean()
    rho_l = rho_l_blocks.mean()
    se_g = rho_g_blocks.std(ddof=1) / np.sqrt(len(blocks))
    se_l = rho_l_blocks.std(ddof=1) / np.sqrt(len(blocks))

    band_results160[key] = {
        "burnin": B,
        "times": times,
        "relative_x": relative_x,
        "position": position,
        "position_unwrapped": position_unwrapped,
        "tracking_strength": tracking_strength,
        "speed": speed,
        "se_speed": se_speed,
        "rho_mean": rho_blocks.mean(axis=0),
        "rho_se": rho_blocks.std(axis=0, ddof=1) / np.sqrt(len(blocks)),
        "m_mean": m_blocks.mean(axis=0),
        "m_se": m_blocks.std(axis=0, ddof=1) / np.sqrt(len(blocks)),
        "rho_g_blocks": rho_g_blocks,
        "rho_l_blocks": rho_l_blocks,
        "rho_g": rho_g,
        "se_g": se_g,
        "rho_l": rho_l,
        "se_l": se_l,
    }

    summary_rows160.append({
        "start": key[3],
        "repeat": key[4],
        "burnin": B,
        "M": len(times),
        "speed": speed,
        "se_speed": se_speed,
        "rho_g": rho_g,
        "se_g": se_g,
        "rho_l": rho_l,
        "se_l": se_l,
    })

band_summary160 = pd.DataFrame(summary_rows160)
print(band_summary160.round(4).to_string(index=False))

fig, axes = plt.subplots(
    1, 2, figsize=(10, 3.5), sharex=True, constrained_layout=True,
)

for key, result in band_results160.items():
    color = "tab:blue" if key[3] == "random" else "tab:orange"
    style = "-" if key[4] == 0 else "--"
    label = f"{key[3]}, repeat {key[4]}"

    for ax, observable in zip(axes, ("rho", "m")):
        ax.plot(
            result["relative_x"], result[f"{observable}_mean"],
            color=color, linestyle=style, label=label,
        )

axes[0].set_ylabel(r"$\langle\bar{\rho}\rangle_{\mathrm{comoving}}$")
axes[1].set_ylabel(r"$\langle\bar{m}\rangle_{\mathrm{comoving}}$")

for ax in axes:
    ax.axvspan(-2, 10, color="0.5", alpha=0.1)
    ax.set_xlabel("Position relative to band center")

axes[0].legend(fontsize=8)
fig.savefig(os.path.join(
                    output_dir,
                    f"plateau_check-160-4runs.png",
                ),
                dpi=300, bbox_inches="tight",)
plt.show()
plt.close(fig)


pooled_rows = []

for observable, error_column in (
    ("rho_g", "se_g"),
    ("rho_l", "se_l"),
    ("speed", "se_speed"),
):
    values = band_summary160[observable].to_numpy(dtype=float)
    errors = band_summary160[error_column].to_numpy(dtype=float)

    if observable == "speed":
        values = np.abs(values)

    pooled_rows.append({
        "observable": observable,
        "mean": values.mean(),
        "se_from_blocks": np.linalg.norm(errors) / len(values),
        "se_between_runs": values.std(ddof=1) / np.sqrt(len(values)),
    })

pooled160 = pd.DataFrame(pooled_rows)
print(pooled160.round(4).to_string(index=False))

results = list(band_results160.values())
relative_x = results[0]["relative_x"]
n_runs = len(results)

fig, axes = plt.subplots(
    1, 2, figsize=(10, 3.5), sharex=True, constrained_layout=True,
)

for ax, observable, ylabel in (
    (axes[0], "rho", r"$\langle\bar{\rho}\rangle_{\mathrm{comoving}}$"),
    (axes[1], "m", r"$\langle\bar{m}\rangle_{\mathrm{comoving}}$"),
):
    means = np.stack([r[f"{observable}_mean"] for r in results])
    errors = np.stack([r[f"{observable}_se"] for r in results])

    mean = means.mean(axis=0)
    se = np.sqrt((errors**2).sum(axis=0)) / n_runs

    ax.plot(relative_x, mean, color="tab:blue")
    ax.fill_between(
        relative_x, mean - se, mean + se,
        color="tab:blue", alpha=0.25,
    )
    ax.axvspan(-2, 10, color="tab:orange", alpha=0.15)
    ax.axvspan(relative_x.min(), -50, color="0.5", alpha=0.1)
    ax.axvspan(50, relative_x.max(), color="0.5", alpha=0.1)
    ax.set_xlabel("Position relative to band center")
    ax.set_ylabel(ylabel)

axes[1].axhline(0, color="0.5", linestyle=":", linewidth=1)
plt.show()
plt.close(fig)


# Keys are (T, rho0, epsilon).
phase_labels = {}

for epsilon in (0.25, 0.5):
    phase_labels[(0.5, 0.5, epsilon)] = "gas"
    phase_labels[(0.5, 2.0, epsilon)] = "coexistence"
    phase_labels[(0.5, 5.0, epsilon)] = "liquid"

    phase_labels[(0.75, 0.5, epsilon)] = "gas"
    phase_labels[(0.75, 2.0, epsilon)] = "gas"
    phase_labels[(0.75, 5.0, epsilon)] = "gas"

    phase_labels[(1.0, 0.5, epsilon)] = "gas"
    phase_labels[(1.0, 2.0, epsilon)] = "gas"
    phase_labels[(1.0, 5.0, epsilon)] = "gas"


phase_rows = []

for (T, rho0, epsilon), phase in sorted(phase_labels.items()):
    keys = [
        (T, rho0, epsilon, start, repeat)
        for start in ("random", "all_up")
        for repeat in (0, 1)
    ]

    for key in keys:
        if key not in runs:
            raise ValueError(f"Missing trajectory: {key}")
        if burnins[key] is None:
            raise ValueError(f"Unresolved burn-in: {key}")
        if runs[key]["settings"]["Lx"] != 80:
            raise ValueError(f"Unexpected box size: {key}")

    phase_rows.append({
        "T": T,
        "rho0": rho0,
        "epsilon": epsilon,
        "phase": phase,
    })

phase_summary = pd.DataFrame(phase_rows)
print(phase_summary.to_string(index=False))

styles = {
    "gas": ("o", "tab:blue", "Homogeneous gas"),
    "coexistence": ("s", "tab:orange", "Coexistence"),
    "liquid": ("^", "tab:red", "Homogeneous liquid"),
    "unresolved": ("x", "0.4", "Unresolved"),
}

fig, axes = plt.subplots(
    1, 2, figsize=(9, 4), sharex=True, sharey=True,
    constrained_layout=True,
)

for ax, epsilon in zip(axes, (0.25, 0.5)):
    selected = phase_summary.loc[phase_summary["epsilon"].eq(epsilon)]

    for phase, (marker, color, label) in styles.items():
        points = selected.loc[selected["phase"].eq(phase)]
        if points.empty:
            continue

        ax.scatter(
            points["T"], points["rho0"],
            marker=marker, color=color, s=90, label=label,
        )

    ax.set_title(fr"$\epsilon={epsilon}$")
    ax.set_xlabel(r"$T=\beta^{-1}$")
    ax.set_xticks([0.5, 0.75, 1.0])
    ax.set_yticks([0.5, 2.0, 5.0])
    ax.set_xlim(0.45, 1.05)
    ax.set_ylim(0, 5.5)
    ax.grid(alpha=0.2)

axes[0].set_ylabel(r"Mean density $\rho_0$")
axes[0].legend(fontsize=8)
fig.suptitle(r"Sampled stationary-state regimes, $L_x=80,\ L_y=10$")

plt.show()
plt.close(fig)


"""FINER PHASE DIAGRAM"""


save_dir = Path("AIM_phase160_data")
save_dir.mkdir(exist_ok=True)

Lx, Ly = 160, 10
D = 1.0

T_values = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75)
rho_values = (2.0, 3.5, 5.0)
epsilon_values = (0.5,)

initializations = ("random", "all_up")
repeat_ids = (0, 1)

# First assessment chunk. Extend individual trajectories afterward.
chunk_time = 500.0
sample_every = 5
snapshot_every = 50
base_seed = 4300

for T in T_values:
    beta = 1.0 / T
    dt = 1.0 / (4 * D + np.exp(beta))
    n_sweeps = int(np.ceil(chunk_time / dt))

    for rho0 in rho_values:
        N = int(round(rho0 * Lx * Ly))

        for epsilon in epsilon_values:
            if T == 0.5 and rho0 == 2.0 and epsilon == 0.5:
                continue
            for si, initial_spins in enumerate(initializations):
                for repeat in repeat_ids:

                    # Names contain parameter values, so adding grid points
                    # later does not change existing file identities.
                    path = save_dir / (
                        f"Lx{Lx}_Ly{Ly}_T{T:.3f}_"
                        f"rho{rho0:.3f}_eps{epsilon:.3f}_"
                        f"{initial_spins}_rep{repeat}.npz"
                    )

                    if path.exists():
                        print(f"Already saved: {path.name}")
                        continue

                    # Parameter-based seeds remain unchanged if the grid
                    # is reordered or expanded.
                    seed_sequence = np.random.SeedSequence([
                        base_seed,
                        Lx, Ly,
                        int(round(T * 1000)),
                        N,
                        int(round(epsilon * 1000)),
                        si,
                        repeat,
                    ])
                    seed = int(seed_sequence.generate_state(1)[0])

                    print(f"Running {path.name}", flush=True)

                    output = N_particle_runner(
                        Lx, Ly, N, D, beta, epsilon, n_sweeps,
                        sample_every=sample_every,
                        snapshot_every=snapshot_every,
                        seed=seed,
                        initial_spins=initial_spins,
                    )

                    (
                        t, rho_x, m_x,
                        t_snapshot, rho_snapshot, m_snapshot,
                        checkpoint,
                    ) = output

                    np.testing.assert_allclose(
                        rho_x.mean(axis=1),
                        N / (Lx * Ly),
                    )
                    np.testing.assert_array_equal(
                        rho_snapshot.sum(axis=(1, 2)),
                        np.full(len(t_snapshot), N),
                    )
                    assert np.all(
                        np.abs(m_snapshot) <= rho_snapshot
                    )

                    settings = {
                        "Lx": Lx,
                        "Ly": Ly,
                        "N": N,
                        "rho0_requested": rho0,
                        "rho0": N / (Lx * Ly),
                        "D": D,
                        "T": T,
                        "beta": beta,
                        "epsilon": epsilon,
                        "dt": dt,
                        "n_sweeps": n_sweeps,
                        "chunk_time_requested": chunk_time,
                        "burnin_time": None,
                        "sample_every": sample_every,
                        "snapshot_every": snapshot_every,
                        "initial_spins": initial_spins,
                        "repeat": repeat,
                        "seed": seed,
                        "flip_rule": "Solon-Tailleur",
                        "boundaries": "periodic",
                        "engine": "numba",
                    }

                    # Replace the destination only after writing succeeds.
                    temporary_path = path.with_suffix(".tmp")

                    with temporary_path.open("wb") as file:
                        np.savez_compressed(
                            file,
                            t=t,
                            rho_x=rho_x,
                            m_x=m_x,
                            t_snapshot=t_snapshot,
                            rho_snapshot=rho_snapshot,
                            m_snapshot=m_snapshot,
                            final_n_plus=checkpoint["n_plus"],
                            final_n_minus=checkpoint["n_minus"],
                            final_x_pos=checkpoint["x_pos"],
                            final_y_pos=checkpoint["y_pos"],
                            final_spins=checkpoint["spins"],
                            rng_state=json.dumps(
                                checkpoint["rng_state"]
                            ),
                            completed_sweeps=checkpoint[
                                "completed_sweeps"
                            ],
                            settings=json.dumps(settings),
                        )

                    temporary_path.replace(path)


save_dir = Path("AIM_phase160_data")
plot_dir = Path("AIM_phase160_equilibration")
plot_dir.mkdir(exist_ok=True)

runs_phase = {}
paths_phase = {}


def load_phase_file(path):
    with np.load(path, allow_pickle=False) as data:
        settings = json.loads(data["settings"].item())

        key = (
            float(settings["T"]),
            float(settings["rho0"]),
            float(settings["epsilon"]),
            settings["initial_spins"],
            int(settings["repeat"]),
        )

        if settings["Lx"] != 160 or settings["Ly"] != 10:
            raise ValueError(f"Unexpected lattice size: {path}")

        run = {
            "settings": settings,
            "t": data["t"].copy(),
            "rho_x": data["rho_x"].copy(),
            "m_x": data["m_x"].copy(),
        }

    if key in runs_phase:
        raise ValueError(
            f"Duplicate trajectory {key}:\n"
            f"  {paths_phase[key]}\n"
            f"  {path}"
        )

    if not np.all(np.diff(run["t"]) > 0):
        raise ValueError(f"Times are not strictly increasing: {path}")

    np.testing.assert_allclose(
        run["rho_x"].mean(axis=1),
        settings["N"] / (settings["Lx"] * settings["Ly"]),
    )

    runs_phase[key] = run
    paths_phase[key] = path


# New scan.
for path in sorted(save_dir.glob("*.npz")):
    load_phase_file(path)

# Reuse the old parameter point only when absent from the new folder.
old_dir = Path("AIMx160_data")

for path in sorted(old_dir.glob("*.npz")):
    with np.load(path, allow_pickle=False) as data:
        settings = json.loads(data["settings"].item())

    key = (
        float(settings["T"]),
        float(settings["rho0"]),
        float(settings["epsilon"]),
        settings["initial_spins"],
        int(settings["repeat"]),
    )

    if key[:3] == (0.5, 2.0, 0.5) and key not in runs_phase:
        load_phase_file(path)

print(f"Loaded {len(runs_phase)} trajectories.")

T_values = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75)
rho_values = (2.0, 3.5, 5.0)
epsilon_values = (0.5,)
initializations = ("random", "all_up")
repeat_ids = (0, 1)

expected_keys = set(product(
    T_values,
    rho_values,
    epsilon_values,
    initializations,
    repeat_ids,
))

missing = sorted(expected_keys - runs_phase.keys())

print(f"Expected: {len(expected_keys)}")
print(f"Missing:  {len(missing)}")

for key in missing:
    print("Missing:", key)

if "burnins_phase" not in globals():
    burnins_phase = {}

if "review_notes_phase" not in globals():
    review_notes_phase = {}


burnins_phase[(0.5, 2.0, 0.5, 'all_up', 0)] = 1500
review_notes_phase[(0.5, 2.0, 0.5, 'all_up', 0)] = "coexistence"

burnins_phase[(0.5, 2.0, 0.5, 'all_up', 1)] = 150
review_notes_phase[(0.5, 2.0, 0.5, 'all_up', 1)] = "coexistence"

burnins_phase[(0.5, 2.0, 0.5, 'random', 0)] = 150
review_notes_phase[(0.5, 2.0, 0.5, 'random', 0)] = "coexistence"

burnins_phase[(0.5, 2.0, 0.5, 'random', 1)] = 150
review_notes_phase[(0.5, 2.0, 0.5, 'random', 1)] = "coexistence"

burnins_phase[(0.5, 3.5, 0.5, 'all_up', 0)] = 40
review_notes_phase[(0.5, 3.5, 0.5, 'all_up', 0)] = "liquid"

burnins_phase[(0.5, 3.5, 0.5, 'all_up', 1)] = 40
review_notes_phase[(0.5, 3.5, 0.5, 'all_up', 1)] = "liquid"

burnins_phase[(0.5, 3.5, 0.5, 'random', 0)] = 6000
review_notes_phase[(0.5, 3.5, 0.5, 'random', 0)] = "liquid"

burnins_phase[(0.5, 3.5, 0.5, 'random', 1)] = 6000
review_notes_phase[(0.5, 3.5, 0.5, 'random', 1)] = "liquid"

burnins_phase[(0.5, 5.0, 0.5, 'all_up', 0)] = 40
review_notes_phase[(0.5, 5.0, 0.5, 'all_up', 0)] = "liquid"

burnins_phase[(0.5, 5.0, 0.5, 'all_up', 1)] = 40
review_notes_phase[(0.5, 5.0, 0.5, 'all_up', 1)] = "liquid"

burnins_phase[(0.5, 5.0, 0.5, 'random', 0)] = 1100
review_notes_phase[(0.5, 5.0, 0.5, 'random', 0)] = "liquid"

burnins_phase[(0.5, 5.0, 0.5, 'random', 1)] = 1100
review_notes_phase[(0.5, 5.0, 0.5, 'random', 1)] = "liquid"

burnins_phase[(0.55, 2.0, 0.5, 'all_up', 0)] = 600
review_notes_phase[(0.55, 2.0, 0.5, 'all_up', 0)] = "coexistence"

burnins_phase[(0.55, 2.0, 0.5, 'all_up', 1)] = 600
review_notes_phase[(0.55, 2.0, 0.5, 'all_up', 1)] = "coexistence"

burnins_phase[(0.55, 2.0, 0.5, 'random', 0)] = 600
review_notes_phase[(0.55, 2.0, 0.5, 'random', 0)] = "coexistence"

burnins_phase[(0.55, 2.0, 0.5, 'random', 1)] = 600
review_notes_phase[(0.55, 2.0, 0.5, 'random', 1)] = "coexistence"

burnins_phase[(0.55, 3.5, 0.5, 'all_up', 0)] = 6000
review_notes_phase[(0.55, 3.5, 0.5, 'all_up', 0)] = "coexistence"

burnins_phase[(0.55, 3.5, 0.5, 'all_up', 1)] = 600
review_notes_phase[(0.55, 3.5, 0.5, 'all_up', 1)] = "coexistence"

burnins_phase[(0.55, 3.5, 0.5, 'random', 0)] = 600
review_notes_phase[(0.55, 3.5, 0.5, 'random', 0)] = "coexistence"

burnins_phase[(0.55, 3.5, 0.5, 'random', 1)] = 600
review_notes_phase[(0.55, 3.5, 0.5, 'random', 1)] = "coexistence"

burnins_phase[(0.55, 5.0, 0.5, 'all_up', 0)] = 40
review_notes_phase[(0.55, 5.0, 0.5, 'all_up', 0)] = "liquid"

burnins_phase[(0.55, 5.0, 0.5, 'all_up', 1)] = 40
review_notes_phase[(0.55, 5.0, 0.5, 'all_up', 1)] = "liquid"

burnins_phase[(0.55, 5.0, 0.5, 'random', 0)] = 2000
review_notes_phase[(0.55, 5.0, 0.5, 'random', 0)] = "liquid"

burnins_phase[(0.55, 5.0, 0.5, 'random', 1)] = 2000
review_notes_phase[(0.55, 5.0, 0.5, 'random', 1)] = "liquid"

burnins_phase[(0.6, 2.0, 0.5, 'all_up', 0)] = 100
review_notes_phase[(0.6, 2.0, 0.5, 'all_up', 0)] = "gas"

burnins_phase[(0.6, 2.0, 0.5, 'all_up', 1)] = 100
review_notes_phase[(0.6, 2.0, 0.5, 'all_up', 1)] = "gas"

burnins_phase[(0.6, 2.0, 0.5, 'random', 0)] = 100
review_notes_phase[(0.6, 2.0, 0.5, 'random', 0)] = "gas"

burnins_phase[(0.6, 2.0, 0.5, 'random', 1)] = 100
review_notes_phase[(0.6, 2.0, 0.5, 'random', 1)] = "gas"

burnins_phase[(0.6, 3.5, 0.5, 'all_up', 0)] = 4000
review_notes_phase[(0.6, 3.5, 0.5, 'all_up', 0)] = "coexistence"

burnins_phase[(0.6, 3.5, 0.5, 'all_up', 1)] = 1500
review_notes_phase[(0.6, 3.5, 0.5, 'all_up', 1)] = "coexistence"

burnins_phase[(0.6, 3.5, 0.5, 'random', 0)] = 200
review_notes_phase[(0.6, 3.5, 0.5, 'random', 0)] = "coexistence"

burnins_phase[(0.6, 3.5, 0.5, 'random', 1)] = 200
review_notes_phase[(0.6, 3.5, 0.5, 'random', 1)] = "coexistence"

burnins_phase[(0.6, 5.0, 0.5, 'all_up', 0)] =100
review_notes_phase[(0.6, 5.0, 0.5, 'all_up', 0)] = "liquid"

burnins_phase[(0.6, 5.0, 0.5, 'all_up', 1)] = 100
review_notes_phase[(0.6, 5.0, 0.5, 'all_up', 1)] = "liquid"

burnins_phase[(0.6, 5.0, 0.5, 'random', 0)] = 6000
review_notes_phase[(0.6, 5.0, 0.5, 'random', 0)] = "liquid"

burnins_phase[(0.6, 5.0, 0.5, 'random', 1)] = 6000
review_notes_phase[(0.6, 5.0, 0.5, 'random', 1)] = "liquid"

burnins_phase[(0.65, 2.0, 0.5, 'all_up', 0)] = 40
review_notes_phase[(0.65, 2.0, 0.5, 'all_up', 0)] = "gas"

burnins_phase[(0.65, 2.0, 0.5, 'all_up', 1)] = 40
review_notes_phase[(0.65, 2.0, 0.5, 'all_up', 1)] = "gas"

burnins_phase[(0.65, 2.0, 0.5, 'random', 0)] = 40
review_notes_phase[(0.65, 2.0, 0.5, 'random', 0)] = "gas"

burnins_phase[(0.65, 2.0, 0.5, 'random', 1)] = 40
review_notes_phase[(0.65, 2.0, 0.5, 'random', 1)] = "gas"

burnins_phase[(0.65, 3.5, 0.5, 'all_up', 0)] = 600
review_notes_phase[(0.65, 3.5, 0.5, 'all_up', 0)] = "coexistence"

burnins_phase[(0.65, 3.5, 0.5, 'all_up', 1)] = 200
review_notes_phase[(0.65, 3.5, 0.5, 'all_up', 1)] = "coexistence"

burnins_phase[(0.65, 3.5, 0.5, 'random', 0)] = 150
review_notes_phase[(0.65, 3.5, 0.5, 'random', 0)] = "coexistence"

burnins_phase[(0.65, 3.5, 0.5, 'random', 1)] = 150
review_notes_phase[(0.65, 3.5, 0.5, 'random', 1)] = "coexistence"

burnins_phase[(0.65, 5.0, 0.5, 'all_up', 0)] = 4000
review_notes_phase[(0.65, 5.0, 0.5, 'all_up', 0)] = "coexistence"

burnins_phase[(0.65, 5.0, 0.5, 'all_up', 1)] = 3000
review_notes_phase[(0.65, 5.0, 0.5, 'all_up', 1)] = "coexistence"

burnins_phase[(0.65, 5.0, 0.5, 'random', 0)] = 500
review_notes_phase[(0.65, 5.0, 0.5, 'random', 0)] = "coexistence"

burnins_phase[(0.65, 5.0, 0.5, 'random', 1)] = 500
review_notes_phase[(0.65, 5.0, 0.5, 'random', 1)] = "coexistence"

burnins_phase[(0.7, 2.0, 0.5, 'all_up', 0)] = 40
review_notes_phase[(0.7, 2.0, 0.5, 'all_up', 0)] = "gas"

burnins_phase[(0.7, 2.0, 0.5, 'all_up', 1)] = 40
review_notes_phase[(0.7, 2.0, 0.5, 'all_up', 1)] = "gas"

burnins_phase[(0.7, 2.0, 0.5, 'random', 0)] = 40
review_notes_phase[(0.7, 2.0, 0.5, 'random', 0)] = "gas"

burnins_phase[(0.7, 2.0, 0.5, 'random', 1)] = 40
review_notes_phase[(0.7, 2.0, 0.5, 'random', 1)] = "gas"

burnins_phase[(0.7, 3.5, 0.5, 'all_up', 0)] = 500
review_notes_phase[(0.7, 3.5, 0.5, 'all_up', 0)] = "gas"

burnins_phase[(0.7, 3.5, 0.5, 'all_up', 1)] = 500
review_notes_phase[(0.7, 3.5, 0.5, 'all_up', 1)] = "gas"

burnins_phase[(0.7, 3.5, 0.5, 'random', 0)] = 500
review_notes_phase[(0.7, 3.5, 0.5, 'random', 0)] = "gas"

burnins_phase[(0.7, 3.5, 0.5, 'random', 1)] = 500
review_notes_phase[(0.7, 3.5, 0.5, 'random', 1)] = "gas"

burnins_phase[(0.7, 5.0, 0.5, 'all_up', 0)] = 200
review_notes_phase[(0.7, 5.0, 0.5, 'all_up', 0)] = "coexistence"

burnins_phase[(0.7, 5.0, 0.5, 'all_up', 1)] = 100
review_notes_phase[(0.7, 5.0, 0.5, 'all_up', 1)] = "coexistence"

burnins_phase[(0.7, 5.0, 0.5, 'random', 0)] = 200
review_notes_phase[(0.7, 5.0, 0.5, 'random', 0)] = "coexistence"

burnins_phase[(0.7, 5.0, 0.5, 'random', 1)] = 200
review_notes_phase[(0.7, 5.0, 0.5, 'random', 1)] = "coexistence"

burnins_phase[(0.75, 2.0, 0.5, 'all_up', 0)] = 40
review_notes_phase[(0.75, 2.0, 0.5, 'all_up', 0)] = "gas"

burnins_phase[(0.75, 2.0, 0.5, 'all_up', 1)] = 40
review_notes_phase[(0.75, 2.0, 0.5, 'all_up', 1)] = "gas"

burnins_phase[(0.75, 2.0, 0.5, 'random', 0)] = 40
review_notes_phase[(0.75, 2.0, 0.5, 'random', 0)] = "gas"

burnins_phase[(0.75, 2.0, 0.5, 'random', 1)] = 40
review_notes_phase[(0.75, 2.0, 0.5, 'random', 1)] = "gas"

burnins_phase[(0.75, 3.5, 0.5, 'all_up', 0)] = 40
review_notes_phase[(0.75, 3.5, 0.5, 'all_up', 0)] = "gas"

burnins_phase[(0.75, 3.5, 0.5, 'all_up', 1)] = 40
review_notes_phase[(0.75, 3.5, 0.5, 'all_up', 1)] = "gas"

burnins_phase[(0.75, 3.5, 0.5, 'random', 0)] = 40
review_notes_phase[(0.75, 3.5, 0.5, 'random', 0)] = "gas"

burnins_phase[(0.75, 3.5, 0.5, 'random', 1)] = 40
review_notes_phase[(0.75, 3.5, 0.5, 'random', 1)] = "gas"

burnins_phase[(0.75, 5.0, 0.5, 'all_up', 0)] = 500
review_notes_phase[(0.75, 5.0, 0.5, 'all_up', 0)] = "gas"

burnins_phase[(0.75, 5.0, 0.5, 'all_up', 1)] = 500
review_notes_phase[(0.75, 5.0, 0.5, 'all_up', 1)] = "gas"

burnins_phase[(0.75, 5.0, 0.5, 'random', 0)] = 500
review_notes_phase[(0.75, 5.0, 0.5, 'random', 0)] = "gas"

burnins_phase[(0.75, 5.0, 0.5, 'random', 1)] = 500
review_notes_phase[(0.75, 5.0, 0.5, 'random', 1)] = "gas"

target_time = 10000.0
unresolved_keys = sorted(
    key for key in runs_phase
    if burnins_phase[key] is None
)

print(f"{len(unresolved_keys)} unresolved trajectories")

for key in unresolved_keys:
    path = paths_phase[key]

    # Load the latest checkpoint directly from disk.
    with np.load(path, allow_pickle=False) as data:
        archive = {name: data[name].copy() for name in data.files}

    settings = json.loads(archive["settings"].item())
    dt = float(settings["dt"])
    completed = int(archive["completed_sweeps"].item())

    target_sweeps = int(np.ceil(target_time / dt))
    n_extra = target_sweeps - completed

    if n_extra <= 0:
        print(
            f"Already reached target: {path.name} "
            f"(t={completed * dt:.1f})"
        )
        continue

    checkpoint = {
        "n_plus": archive["final_n_plus"],
        "n_minus": archive["final_n_minus"],
        "x_pos": archive["final_x_pos"],
        "y_pos": archive["final_y_pos"],
        "spins": archive["final_spins"],
        "rng_state": deepcopy(
            json.loads(archive["rng_state"].item())
        ),
        "completed_sweeps": completed,
    }

    print(
        f"Extending {path.name}: "
        f"t={completed * dt:.1f} → {target_sweeps * dt:.1f}",
        flush=True,
    )

    output = N_particle_runner(
        settings["Lx"],
        settings["Ly"],
        settings["N"],
        settings["D"],
        settings["beta"],
        settings["epsilon"],
        n_extra,
        sample_every=settings["sample_every"],
        snapshot_every=settings["snapshot_every"],
        seed=settings["seed"],
        initial_spins=settings["initial_spins"],
        checkpoint=checkpoint,
    )

    (
        t_new, rho_new, m_new,
        ts_new, rho_snap_new, m_snap_new,
        final_checkpoint,
    ) = output

    np.testing.assert_allclose(
        rho_new.mean(axis=1),
        settings["N"] / (settings["Lx"] * settings["Ly"]),
    )
    np.testing.assert_array_equal(
        rho_snap_new.sum(axis=(1, 2)),
        np.full(len(ts_new), settings["N"]),
    )
    assert np.all(np.abs(m_snap_new) <= rho_snap_new)

    # Index 0 is the restart state, not a new measurement.
    additions = {
        "t": t_new,
        "rho_x": rho_new,
        "m_x": m_new,
        "t_snapshot": ts_new,
        "rho_snapshot": rho_snap_new,
        "m_snapshot": m_snap_new,
    }

    for name, values in additions.items():
        archive[name] = np.concatenate(
            (archive[name], values[1:]),
            axis=0,
        )

    for name in ("t", "t_snapshot"):
        if not np.all(np.diff(archive[name]) > 0):
            raise ValueError(f"Non-increasing {name}: {path}")

    for name in ("n_plus", "n_minus", "x_pos", "y_pos", "spins"):
        archive[f"final_{name}"] = final_checkpoint[name]

    archive["rng_state"] = json.dumps(
        final_checkpoint["rng_state"]
    )
    archive["completed_sweeps"] = final_checkpoint[
        "completed_sweeps"
    ]

    settings["n_sweeps"] = final_checkpoint["completed_sweeps"]
    settings["extension_target_time"] = target_time
    archive["settings"] = json.dumps(settings)

    # Save successfully before replacing the previous file.
    temporary_path = path.with_suffix(".tmp")

    with temporary_path.open("wb") as file:
        np.savez_compressed(file, **archive)

    temporary_path.replace(path)

    # Refresh the data used by the plotting code.
    runs_phase[key] = {
        "settings": settings,
        "t": archive["t"],
        "rho_x": archive["rho_x"],
        "m_x": archive["m_x"],
    }

print("Extensions finished.")











for key in sorted(runs_phase):
    burnins_phase.setdefault(key, None)
    review_notes_phase.setdefault(key, "")

parameter_points = sorted({
    key[:3] for key in runs_phase
})

for T, rho0, epsilon in parameter_points:
    keys = sorted(
        (
            key for key in runs_phase
            if key[:3] == (T, rho0, epsilon)
        ),
        key=lambda key: (
            initializations.index(key[3]),
            key[4],
        ),
    )

    selected = [runs_phase[key] for key in keys]

    rho_limit = max(run["rho_x"].max() for run in selected)
    m_limit = max(
        1.0,
        max(np.abs(run["m_x"]).max() for run in selected),
    )

    fig, axes = plt.subplots(
        len(keys), 2,
        figsize=(13, 2.5 * len(keys)),
        sharey=True,
        squeeze=False,
        constrained_layout=True,
    )

    for row, key in enumerate(keys):
        run = runs_phase[key]
        times = run["t"]
        x = np.arange(run["settings"]["Lx"])

        density_image = axes[row, 0].pcolormesh(
            times, x, run["rho_x"].T,
            shading="nearest",
            cmap="viridis",
            vmin=0,
            vmax=rho_limit,
            rasterized=True,
        )

        magnetization_image = axes[row, 1].pcolormesh(
            times, x, run["m_x"].T,
            shading="nearest",
            cmap="RdBu_r",
            vmin=-m_limit,
            vmax=m_limit,
            rasterized=True,
        )

        axes[row, 0].set_ylabel(
            f"{key[3]}, repeat {key[4]}\n$x$"
        )

        for ax in axes[row]:
            ax.set_xlim(times[0], times[-1])
            ax.set_ylim(-0.5, len(x) - 0.5)

            burnin = burnins_phase[key]
            if burnin is not None:
                ax.axvline(
                    burnin,
                    color="black",
                    linestyle=":",
                    linewidth=1.5,
                )

    axes[0, 0].set_title(r"$\bar{\rho}(x,t)$")
    axes[0, 1].set_title(r"$\bar{m}(x,t)$")

    for ax in axes[-1]:
        ax.set_xlabel("Physical time")

    fig.colorbar(
        density_image,
        ax=axes[:, 0],
        label=r"$\bar{\rho}$",
        pad=0.02,
    )
    fig.colorbar(
        magnetization_image,
        ax=axes[:, 1],
        label=r"$\bar{m}$",
        pad=0.02,
    )

    fig.suptitle(
        fr"$T={T:g},\ \rho_0={rho0:g},\ "
        fr"\epsilon={epsilon:g}$"
    )

    filename = (
        f"T{T:.3f}_rho{rho0:.3f}_eps{epsilon:.3f}.png"
    )
    fig.savefig(plot_dir / filename, dpi=200)
    plt.show()
    plt.close(fig)

n_blocks = 6
rows = []

for key in sorted(runs_phase):
    run = runs_phase[key]
    burnin = burnins_phase[key]

    if burnin is None:
        raise ValueError(f"Unresolved burn-in: {key}")

    keep = run["t"] >= burnin
    times = run["t"][keep]
    density = run["rho_x"][keep]
    magnetization = run["m_x"][keep]

    if len(times) < 2 * n_blocks:
        raise ValueError(
            f"Too few retained samples for {n_blocks} blocks: {key}"
        )

    density_std = density.std(axis=1)
    magnetization_rms = np.sqrt(
        np.mean(magnetization**2, axis=1)
    )

    blocks = np.array_split(np.arange(len(times)), n_blocks)

    for block_number, indices in enumerate(blocks, start=1):
        rows.append({
            "T": key[0],
            "rho0": key[1],
            "epsilon": key[2],
            "start": key[3],
            "repeat": key[4],
            "burnin": burnin,
            "block": block_number,
            "t_start": times[indices[0]],
            "t_end": times[indices[-1]],
            "t_mid": times[indices].mean(),
            "samples": len(indices),
            "density_std": density_std[indices].mean(),
            "magnetization_rms": magnetization_rms[indices].mean(),
        })

equilibration_blocks = pd.DataFrame(rows)

equilibration_blocks.to_csv(
    plot_dir / "equilibration_blocks.csv",
    index=False,
)

colors = {
    "random": "tab:blue",
    "all_up": "tab:orange",
}

styles = {
    0: "-",
    1: "--",
}

for T, rho0, epsilon in parameter_points:
    selected = equilibration_blocks[
        (equilibration_blocks["T"] == T)
        & (equilibration_blocks["rho0"] == rho0)
        & (equilibration_blocks["epsilon"] == epsilon)
    ]

    fig, axes = plt.subplots(
        1, 2,
        figsize=(11, 3.8),
        constrained_layout=True,
    )

    for (start, repeat), group in selected.groupby(
        ["start", "repeat"], sort=True
    ):
        group = group.sort_values("block")

        for ax, observable in zip(
            axes,
            ("density_std", "magnetization_rms"),
        ):
            ax.plot(
                group["t_mid"],
                group[observable],
                marker="o",
                color=colors[start],
                linestyle=styles.get(repeat, "-"),
                label=f"{start}, repeat {repeat}",
            )

    axes[0].set_ylabel(
        r"Block mean of $\mathrm{std}_x\,\bar{\rho}$"
    )
    axes[1].set_ylabel(
        r"Block mean of $\sqrt{\langle\bar{m}^{\,2}\rangle_x}$"
    )

    for ax in axes:
        ax.set_xlabel("Physical time")
        ax.grid(alpha=0.2)

    axes[1].legend(fontsize=9)

    fig.suptitle(
        fr"$T={T:g},\ \rho_0={rho0:g},\ "
        fr"\epsilon={epsilon:g}$"
    )

    fig.savefig(
        plot_dir / (
            f"blocks_T{T:.3f}_rho{rho0:.3f}_"
            f"eps{epsilon:.3f}.png"
        ),
        dpi=200,
    )

    plt.show()
    plt.close(fig)

T_check = 0.60
rho_check = 5
epsilon_check = 0.5

selected = equilibration_blocks[
    (equilibration_blocks["T"] == T_check)
    & (equilibration_blocks["rho0"] == rho_check)
    & (equilibration_blocks["epsilon"] == epsilon_check)
]

print(
    selected[[
        "start", "repeat", "block",
        "t_start", "t_end",
        "density_std", "magnetization_rms",
    ]].to_string(index=False, float_format=lambda x: f"{x:.3f}")
)

unresolved_points = {
    (0.5, 3.5, 0.5),
    (0.6, 5.0, 0.5),
}

valid_labels = {"gas", "coexistence", "liquid"}
expected_runs = {
    ("random", 0), ("random", 1),
    ("all_up", 0), ("all_up", 1),
}

parameter_points = sorted({key[:3] for key in runs_phase})
phase_rows = []

for point in parameter_points:
    keys = sorted(
        key for key in runs_phase
        if key[:3] == point
    )

    labels = [
        review_notes_phase.get(key, "").strip().lower()
        for key in keys
    ]

    complete = {
        (key[3], key[4]) for key in keys
    } == expected_runs

    reviewed = all(
        burnins_phase.get(key) is not None
        for key in keys
    )

    if point in unresolved_points:
        phase = "unresolved"
    elif (
        complete
        and reviewed
        and len(set(labels)) == 1
        and labels[0] in valid_labels
    ):
        phase = labels[0]
    else:
        phase = "unresolved"
        print(f"Check {point}: labels={labels}")

    phase_rows.append({
        "T": point[0],
        "rho0": point[1],
        "epsilon": point[2],
        "phase": phase,
    })

phase_table = pd.DataFrame(phase_rows)

print(phase_table.to_string(index=False))

phase_table.to_csv(
    plot_dir / "phase_classification.csv",
    index=False,
)

phase_styles = {
    "gas": {
        "color": "tab:blue",
        "marker": "o",
        "label": "Gas",
    },
    "coexistence": {
        "color": "tab:orange",
        "marker": "s",
        "label": "Coexistence",
    },
    "liquid": {
        "color": "tab:red",
        "marker": "^",
        "label": "Liquid",
    },
    "unresolved": {
        "color": "0.5",
        "marker": "x",
        "label": "Unresolved",
    },
}

epsilons = sorted(phase_table["epsilon"].unique())

fig, axes = plt.subplots(
    1, len(epsilons),
    figsize=(6 * len(epsilons), 4.5),
    sharey=True,
    squeeze=False,
    constrained_layout=True,
)

for ax, epsilon in zip(axes[0], epsilons):
    subset = phase_table[
        phase_table["epsilon"] == epsilon
    ]

    for phase, style in phase_styles.items():
        points = subset[subset["phase"] == phase]

        if points.empty:
            continue

        ax.scatter(
            points["T"],
            points["rho0"],
            s=85,
            linewidths=1.5,
            **style,
        )

    ax.set_xlabel(r"$T$")
    ax.set_title(fr"$\epsilon={epsilon:g}$")
    ax.set_xticks(sorted(subset["T"].unique()))
    ax.grid(alpha=0.2)
    ax.set_axisbelow(True)
    ax.legend(fontsize=9)

axes[0, 0].set_ylabel(r"$\rho_0$")

fig.savefig(
    plot_dir / "phase_diagram_classified.png",
    dpi=300,
    bbox_inches="tight",
)
fig.savefig(
    plot_dir / "phase_diagram_classified.pdf",
    bbox_inches="tight",
)

plt.show()
plt.close(fig)

phase_codes = {
    "gas": 0,
    "coexistence": 1,
    "liquid": 2,
    "unresolved": 3,
}

phase_colors = [
    "#79b8df",  # Gas
    "#f4bc68",  # Coexistence
    "#d97878",  # Liquid
    "#bdbdbd",  # Unresolved
]

cmap = ListedColormap(phase_colors)
cmap.set_bad("white")
norm = BoundaryNorm(np.arange(-0.5, 4.5, 1), cmap.N)


def cell_edges(values, single_width=0.1):
    values = np.asarray(values, dtype=float)

    if len(values) == 1:
        return np.array([
            values[0] - single_width / 2,
            values[0] + single_width / 2,
        ])

    midpoints = (values[:-1] + values[1:]) / 2

    return np.concatenate((
        [values[0] - (values[1] - values[0]) / 2],
        midpoints,
        [values[-1] + (values[-1] - values[-2]) / 2],
    ))


epsilons = sorted(phase_table["epsilon"].unique())

fig, axes = plt.subplots(
    1, len(epsilons),
    figsize=(6 * len(epsilons), 4.5),
    sharey=True,
    squeeze=False,
    constrained_layout=True,
)

for ax, epsilon in zip(axes[0], epsilons):
    subset = phase_table[
        phase_table["epsilon"] == epsilon
    ].copy()

    temperatures = np.sort(subset["T"].unique())
    densities = np.sort(subset["rho0"].unique())

    subset["code"] = subset["phase"].map(phase_codes)

    grid = subset.pivot(
        index="rho0",
        columns="T",
        values="code",
    ).reindex(
        index=densities,
        columns=temperatures,
    )

    ax.pcolormesh(
        cell_edges(temperatures),
        cell_edges(densities, single_width=1.0),
        np.ma.masked_invalid(grid.to_numpy(dtype=float)),
        cmap=cmap,
        norm=norm,
        shading="flat",
        edgecolors="white",
        linewidth=1,
        alpha=0.85,
    )

    resolved = subset["phase"] != "unresolved"

    ax.scatter(
        subset.loc[resolved, "T"],
        subset.loc[resolved, "rho0"],
        color="black",
        s=18,
        zorder=3,
    )

    ax.scatter(
        subset.loc[~resolved, "T"],
        subset.loc[~resolved, "rho0"],
        color="black",
        marker="x",
        s=55,
        zorder=3,
    )

    ax.set_xticks(temperatures)
    ax.set_yticks(densities)
    ax.set_xlabel(r"$T$")
    ax.set_title(fr"$\epsilon={epsilon:g}$")

axes[0, 0].set_ylabel(r"$\rho_0$")

legend_handles = [
    Patch(facecolor=color, label=phase.capitalize())
    for phase, color in zip(phase_codes, phase_colors)
]

fig.legend(
    handles=legend_handles,
    loc="outside upper center",
    ncol=4,
    frameon=False,
)

fig.savefig(
    plot_dir / "phase_diagram_colormap.png",
    dpi=300,
    bbox_inches="tight",
)

plt.show()
plt.close(fig)


coexistence_points = {
    (row.T, row.rho0, row.epsilon)
    for row in phase_table.itertuples(index=False)
    if row.phase == "coexistence"
}

coexistence_profiles = {}

for key in sorted(runs_phase):
    if key[:3] not in coexistence_points:
        continue

    run = runs_phase[key]
    burnin = burnins_phase[key]

    if burnin is None:
        raise ValueError(f"Unresolved burn-in: {key}")

    keep = run["t"] >= burnin
    times = run["t"][keep]
    density = run["rho_x"][keep]
    magnetization = run["m_x"][keep]

    Lx = density.shape[1]
    x = np.arange(Lx)
    relative_x = x - Lx // 2

    z = density @ np.exp(2j * np.pi * x / Lx)

    if np.any(np.abs(z) < 1e-12):
        raise ValueError(f"Undefined circular density center: {key}")

    phase = np.angle(z)
    center = (phase % (2 * np.pi)) * Lx / (2 * np.pi)
    unwrapped = np.unwrap(phase) * Lx / (2 * np.pi)

    speed = np.polyfit(times - times[0], unwrapped, 1)[0]

    shifts = Lx // 2 - np.rint(center).astype(int)

    rho_comoving = np.stack([
        np.roll(profile, shift)
        for profile, shift in zip(density, shifts)
    ])

    m_comoving = np.stack([
        np.roll(profile, shift)
        for profile, shift in zip(magnetization, shifts)
    ])

    # Orient every profile toward positive propagation.
    if speed < 0:
        reflection = (-np.arange(Lx)) % Lx
        rho_comoving = rho_comoving[:, reflection]
        m_comoving = -m_comoving[:, reflection]

    coexistence_profiles[key] = {
        "times": times,
        "relative_x": relative_x,
        "rho_comoving": rho_comoving,
        "m_comoving": m_comoving,
        "speed": speed,
    }


colors = {"random": "tab:blue", "all_up": "tab:orange"}
styles = {0: "-", 1: "--"}

for point in sorted(coexistence_points):
    fig, axes = plt.subplots(
        1, 2,
        figsize=(11, 3.8),
        constrained_layout=True,
    )

    for key, result in sorted(coexistence_profiles.items()):
        if key[:3] != point:
            continue

        for ax, field in zip(
            axes,
            ("rho_comoving", "m_comoving"),
        ):
            ax.plot(
                result["relative_x"],
                result[field].mean(axis=0),
                color=colors[key[3]],
                linestyle=styles.get(key[4], "-"),
                label=f"{key[3]}, repeat {key[4]}",
            )

    axes[0].set_ylabel(r"$\langle\bar{\rho}\rangle_{\mathrm{comoving}}$")
    axes[1].set_ylabel(r"$\langle\bar{m}\rangle_{\mathrm{comoving}}$")
    axes[1].axhline(0, color="0.5", linestyle=":", linewidth=1)

    for ax in axes:
        ax.set_xlabel("Position relative to band center")
        ax.grid(alpha=0.15)

    axes[1].legend(fontsize=9)

    T, rho0, epsilon = point
    fig.suptitle(
        fr"$T={T:g},\ \rho_0={rho0:g},\ \epsilon={epsilon:g}$"
    )

    fig.savefig(
        plot_dir / (
            f"profiles_T{T:.3f}_rho{rho0:.3f}_"
            f"eps{epsilon:.3f}.png"
        ),
        dpi=200,
    )

    plt.show()
    plt.close(fig)

if "plateau_windows" not in globals():
    plateau_windows = {}

for key in coexistence_profiles:
    plateau_windows.setdefault(key, {
        "gas": None,
        "liquid": None,
    })

plateau_windows[(0.5, 2.0, 0.5, "random", 0)] = {
    "gas": [(-80, -40), (30, 79)],
    "liquid": [(-2, 10)],
}

plateau_windows[(0.5, 2.0, 0.5, "random", 1)] = {
    "gas": [(-80, -40), (30, 79)],
    "liquid": [(-2, 10)],
}

plateau_windows[(0.5, 2.0, 0.5, "all_up", 0)] = {
    "gas": [(-80, -40), (30, 79)],
    "liquid": [(-2, 10)],
}

plateau_windows[(0.5, 2.0, 0.5, "all_up", 1)] = {
    "gas": [(-80, -40), (30, 79)],
    "liquid": [(-2, 10)],
}

plateau_windows[(0.55, 2.0, 0.5, "random", 0)] = {
    "gas": [(-80, -20), (20, 79)],
    "liquid": [(-2, 10)],
}

plateau_windows[(0.55, 2.0, 0.5, "random", 1)] = {
    "gas": [(-80, -20), (20, 79)],
    "liquid": [(-2, 10)],
}

plateau_windows[(0.55, 2.0, 0.5, "all_up", 0)] = {
    "gas": [(-80, -20), (20, 79)],
    "liquid": [(-2, 10)],
}

plateau_windows[(0.55, 2.0, 0.5, "all_up", 1)] = {
    "gas": [(-80, -20), (20, 79)],
    "liquid": [(-2, 10)],
}

plateau_windows[(0.55, 3.5, 0.5, "random", 0)] = {
    "gas": [(-80, -35), (40, 79)],
    "liquid": [(-20, 25)],
}

plateau_windows[(0.55, 3.5, 0.5, "random", 1)] = {
    "gas": [(-80, -35), (40, 79)],
    "liquid": [(-20, 25)],
}

plateau_windows[(0.55, 3.5, 0.5, "all_up", 0)] = {
    "gas": [(-80, -35), (40, 79)],
    "liquid": [(-20, 25)],
}

plateau_windows[(0.55, 3.5, 0.5, "all_up", 1)] = {
    "gas": [(-80, -35), (40, 79)],
    "liquid": [(-20, 25)],
}

plateau_windows[(0.6, 3.5, 0.5, "random", 0)] = {
    "gas": [(-80, -35), (35, 79)],
    "liquid": [(-20, 25)],
}

plateau_windows[(0.6, 3.5, 0.5, "random", 1)] = {
    "gas": [(-80, -35), (35, 79)],
    "liquid": [(-20, 25)],
}

plateau_windows[(0.6, 3.5, 0.5, "all_up", 0)] = {
    "gas": [(-80, -35), (35, 79)],
    "liquid": [(-20, 25)],
}

plateau_windows[(0.6, 3.5, 0.5, "all_up", 1)] = {
    "gas": [(-80, -35), (35, 79)],
    "liquid": [(-20, 25)],
}

plateau_windows[(0.65, 3.5, 0.5, "random", 0)] = {
    "gas": [(-80, -20), (20, 79)],
    "liquid": [(-10, 10)],
}

plateau_windows[(0.65, 3.5, 0.5, "random", 1)] = {
    "gas": [(-80, -20), (20, 79)],
    "liquid": [(-10, 10)],
}

plateau_windows[(0.65, 3.5, 0.5, "all_up", 0)] = {
    "gas": [(-80, -20), (20, 79)],
    "liquid": [(-10, 10)],
}

plateau_windows[(0.65, 3.5, 0.5, "all_up", 1)] = {
    "gas": [(-80, -20), (20, 79)],
    "liquid": [(-10, 10)],
}

plateau_windows[(0.65, 5.0, 0.5, "random", 0)] = {
    "gas": [(-80, -40), (40, 79)],
    "liquid": [(-20, 25)],
}

plateau_windows[(0.65, 5.0, 0.5, "random", 1)] = {
    "gas": [(-80, -40), (40, 79)],
    "liquid": [(-20, 25)],
}

plateau_windows[(0.65, 5.0, 0.5, "all_up", 0)] = {
    "gas": [(-80, -40), (40, 79)],
    "liquid": [(-20, 25)],
}

plateau_windows[(0.65, 5.0, 0.5, "all_up", 1)] = {
    "gas": [(-80, -40), (40, 79)],
    "liquid": [(-20, 25)],
}

plateau_windows[(0.7, 5.0, 0.5, "random", 0)] = {
    "gas": [(-80,-40), (30,79)],
    "liquid": [(-20,20)],
}

plateau_windows[(0.7, 5.0, 0.5, "random", 1)] = {
    "gas": None,
    "liquid": None,
}

plateau_windows[(0.7, 5.0, 0.5, "random", 0)] = {
    "gas": [(-80,-40), (30,79)],
    "liquid": [(-20,20)],
}

plateau_windows[(0.7, 5.0, 0.5, "all_up", 1)] = {
    "gas": None,
    "liquid": None,
}

for key in coexistence_profiles:
    if key[:3] == (0.55, 3.5, 0.5):
        plateau_windows[key] = {
            "gas": [(-80, -65), (65, 79)],
            "liquid": [(-10, 15)],
        }

    elif key[:3] == (0.55, 2.0, 0.5):
        # Exclude from paired plateau extraction.
        plateau_windows[key] = {
            "gas": None,
            "liquid": None,
        }


n_blocks = 6
plateau_rows = []

for key, result in sorted(coexistence_profiles.items()):
    windows = plateau_windows[key]

    # Keep profiles without measurable plateaus out of this calculation.
    if windows["gas"] is None or windows["liquid"] is None:
        print(f"Skipping plateau extraction: {key}")
        continue

    x = result["relative_x"]
    density = result["rho_comoving"]

    masks = {}

    for region in ("gas", "liquid"):
        mask = np.zeros(len(x), dtype=bool)

        for lower, upper in windows[region]:
            if lower > upper:
                raise ValueError(f"Reversed {region} interval: {key}")

            mask |= (x >= lower) & (x <= upper)

        if not mask.any():
            raise ValueError(f"Empty {region} window: {key}")

        masks[region] = mask

    if np.any(masks["gas"] & masks["liquid"]):
        raise ValueError(f"Gas and liquid windows overlap: {key}")

    if len(density) < 2 * n_blocks:
        raise ValueError(f"Too few retained samples: {key}")

    blocks = np.array_split(
        np.arange(len(density)), n_blocks
    )

    estimates = {}

    for region, mask in masks.items():
        block_values = np.array([
            density[indices][:, mask].mean()
            for indices in blocks
        ])

        estimates[region] = (
            block_values.mean(),
            block_values.std(ddof=1) / np.sqrt(n_blocks),
        )

    plateau_rows.append({
        "T": key[0],
        "rho0": key[1],
        "epsilon": key[2],
        "start": key[3],
        "repeat": key[4],
        "rho_g": estimates["gas"][0],
        "se_g": estimates["gas"][1],
        "rho_l": estimates["liquid"][0],
        "se_l": estimates["liquid"][1],
    })

plateau_table = pd.DataFrame(plateau_rows)

if plateau_table.empty:
    raise ValueError("No accepted plateau windows were found.")

print(plateau_table.round(4).to_string(index=False))

plateau_table.to_csv(
    plot_dir / "plateau_estimates_by_run.csv",
    index=False,
)

point_rows = []

for point, group in plateau_table.groupby(
    ["T", "rho0", "epsilon"], sort=True
):
    T, rho0, epsilon = point
    n_runs = len(group)

    row = {
        "T": T,
        "rho0": rho0,
        "epsilon": epsilon,
        "n_runs": n_runs,
    }

    for suffix in ("g", "l"):
        values = group[f"rho_{suffix}"].to_numpy()
        errors = group[f"se_{suffix}"].to_numpy()

        row[f"rho_{suffix}"] = values.mean()

        row[f"se_{suffix}_within"] = (
            np.sqrt(np.sum(errors**2)) / n_runs
        )

        row[f"se_{suffix}_between"] = (
            values.std(ddof=1) / np.sqrt(n_runs)
            if n_runs > 1 else np.nan
        )

    point_rows.append(row)

plateau_points = pd.DataFrame(point_rows)

print(plateau_points.round(4).to_string(index=False))

plateau_points.to_csv(
    plot_dir / "plateau_estimates_by_point.csv",
    index=False,
)

epsilons = sorted(plateau_points["epsilon"].unique())

markers = ["o", "s", "^", "D", "v", "P", "X"]

fig, axes = plt.subplots(
    1, len(epsilons),
    figsize=(6.5 * len(epsilons), 4.8),
    sharey=True,
    squeeze=False,
    constrained_layout=True,
)

for ax, epsilon in zip(axes[0], epsilons):
    selected = plateau_points[
        plateau_points["epsilon"] == epsilon
    ]

    for i, (rho0, group) in enumerate(
        selected.groupby("rho0", sort=True)
    ):
        group = group.sort_values("T")
        marker = markers[i % len(markers)]

        for suffix, color, phase_name in (
            ("g", "tab:blue", "Gas plateau"),
            ("l", "tab:red", "Liquid plateau"),
        ):
            # Between-run uncertainty.
            valid = group[f"se_{suffix}_between"].notna()

            ax.errorbar(
                group.loc[valid, "T"],
                group.loc[valid, f"rho_{suffix}"],
                yerr=group.loc[valid, f"se_{suffix}_between"],
                fmt="none",
                ecolor=color,
                elinewidth=5,
                alpha=0.25,
                zorder=2,
            )

            # Mean and propagated block uncertainty.
            ax.errorbar(
                group["T"],
                group[f"rho_{suffix}"],
                yerr=group[f"se_{suffix}_within"],
                fmt=marker,
                linestyle="none",
                color=color,
                markersize=6,
                capsize=4,
                label=fr"{phase_name}, $\rho_0={rho0:g}$",
                zorder=3,
            )

    ax.set_xlabel(r"$T$")
    ax.set_title(fr"$\epsilon={epsilon:g}$")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)

axes[0, 0].set_ylabel(
    r"Coexistence densities $\rho_g,\ \rho_l$"
)

fig.savefig(
    plot_dir / "coexistence_density_estimates.png",
    dpi=300,
    bbox_inches="tight",
)

plt.show()
plt.close(fig)

sensitivity_windows = {
    3.5: {
        "gas": [
            [(-80, -40), (40, 79)],
            [(-80, -50), (50, 79)],
            [(-80, -60), (60, 79)],
        ],
        "liquid": [
            [(-2, 10)],
            [(0, 8)],
            [(2, 6)],
        ],
    },
    5.0: {
        "gas": [
            [(-80, -45), (45, 79)],
            [(-80, -55), (55, 79)],
            [(-80, -65), (65, 79)],
        ],
        "liquid": [
            [(-20, 25)],
            [(-10, 15)],
            [(-5, 10)],
        ],
    },
}

rows = []

for key, result in sorted(coexistence_profiles.items()):
    if key[0] != 0.65 or key[1] not in sensitivity_windows:
        continue

    x = result["relative_x"]
    density = result["rho_comoving"]
    blocks = np.array_split(np.arange(len(density)), 6)

    for region, choices in sensitivity_windows[key[1]].items():
        for intervals in choices:
            mask = np.zeros(len(x), dtype=bool)

            for lower, upper in intervals:
                mask |= (x >= lower) & (x <= upper)

            values = np.array([
                density[indices][:, mask].mean()
                for indices in blocks
            ])

            rows.append({
                "rho0": key[1],
                "start": key[3],
                "repeat": key[4],
                "region": region,
                "windows": str(intervals),
                "density": values.mean(),
                "se": values.std(ddof=1) / np.sqrt(len(values)),
            })

window_check = pd.DataFrame(rows)

print(
    window_check.to_string(
        index=False,
        float_format=lambda value: f"{value:.4f}",
    )
)


plateau_quality = {
    (T, rho0, epsilon): "provisional"
    for T, rho0, epsilon in coexistence_points
}

# Accepted after the checks completed so far.
plateau_quality[(0.50, 2.0, 0.5)] = "accepted"
plateau_quality[(0.55, 3.5, 0.5)] = "accepted"

# No reliable paired plateau estimate from the narrow band.
plateau_quality[(0.55, 2.0, 0.5)] = "excluded"

# Remaining estimates need further checks.
plateau_quality[(0.65, 3.5, 0.5)] = "provisional"
plateau_quality[(0.65, 5.0, 0.5)] = "provisional"




phase_styles = {
    "gas": ("#79b8df", "o", "Gas"),
    "coexistence": ("#f4bc68", "s", "Coexistence"),
    "liquid": ("#d97878", "^", "Liquid"),
    "unresolved": ("0.6", "x", "Unresolved"),
}

epsilons = sorted(phase_table["epsilon"].unique())

fig, axes = plt.subplots(
    1, len(epsilons),
    figsize=(7 * len(epsilons), 5),
    sharey=True,
    squeeze=False,
    constrained_layout=True,
)

for ax, epsilon in zip(axes[0], epsilons):
    classified = phase_table[
        phase_table["epsilon"] == epsilon
    ]

    # Simulation points: vertical coordinate is average density rho0.
    for phase, (color, marker, label) in phase_styles.items():
        subset = classified[classified["phase"] == phase]

        ax.scatter(
            subset["T"],
            subset["rho0"],
            color=color,
            marker=marker,
            s=85,
            linewidths=1.5,
            zorder=2,
        )

    # Plateau estimates: vertical coordinate is rho_g or rho_l.
    estimates = plateau_points[
        plateau_points["epsilon"] == epsilon
    ]

    for row in estimates.itertuples(index=False):
        point = (row.T, row.rho0, row.epsilon)
        quality = plateau_quality.get(point, "provisional")

        if quality == "excluded":
            continue

        filled = quality == "accepted"

        for suffix, marker in (("g", "v"), ("l", "^")):
            density = getattr(row, f"rho_{suffix}")
            within = getattr(row, f"se_{suffix}_within")
            between = getattr(row, f"se_{suffix}_between")

            # Thick pale bar: variation between independent runs.
            if np.isfinite(between):
                ax.errorbar(
                    row.T, density,
                    yerr=between,
                    fmt="none",
                    ecolor="0.65",
                    elinewidth=5,
                    alpha=0.6,
                    zorder=3,
                )

            # Capped bar: propagated block uncertainty.
            ax.errorbar(
                row.T, density,
                yerr=within,
                fmt=marker,
                color="black",
                markerfacecolor="black" if filled else "white",
                markeredgecolor="black",
                markersize=7,
                capsize=4,
                zorder=4,
            )

    ax.set_xlabel(r"$T$")
    ax.set_title(fr"$\epsilon={epsilon:g}$")
    ax.set_xticks(sorted(classified["T"].unique()))
    ax.grid(alpha=0.2)
    ax.set_axisbelow(True)

axes[0, 0].set_ylabel(
    r"Density: $\rho_0$ for runs; $\rho_g,\rho_l$ for plateaus"
)

handles = [
    Line2D(
        [], [], linestyle="none",
        marker=marker, color=color,
        markersize=7, label=label,
    )
    for color, marker, label in phase_styles.values()
]

handles += [
    Line2D(
        [], [], linestyle="none",
        marker="v", color="black",
        label=r"Gas plateau $\rho_g$",
    ),
    Line2D(
        [], [], linestyle="none",
        marker="^", color="black",
        label=r"Liquid plateau $\rho_l$",
    ),
    Line2D(
        [], [], linestyle="none",
        marker="o", color="black",
        markerfacecolor="white",
        label="Open: provisional estimate",
    ),
]

axes[0, -1].legend(
    handles=handles,
    fontsize=8,
    loc="best",
)

fig.savefig(
    plot_dir / "phase_diagram_with_plateaus.png",
    dpi=300,
    bbox_inches="tight",
)
fig.savefig(
    plot_dir / "phase_diagram_with_plateaus.pdf",
    bbox_inches="tight",
)

plt.show()
plt.close(fig)


"""PARTICLE CONSERVATION"""

# Choose one representative trajectory.
key = (0.55, 3.5, 0.5, "random", 0)

with np.load(paths_phase[key], allow_pickle=False) as data:
    settings = json.loads(data["settings"].item())
    times = data["t_snapshot"].copy()
    snapshots = data["rho_snapshot"].copy()

N = int(settings["N"])
N_measured = snapshots.sum(axis=(1, 2), dtype=np.int64)
delta_N = N_measured - N

# Exact integer comparison.
assert np.all(delta_N == 0), "Particle number is not conserved!"

fig, ax = plt.subplots(figsize=(6, 2.8), constrained_layout=True)

ax.plot(times, delta_N, linewidth=1.5)
ax.set_xlabel("Physical time")
ax.set_ylabel(r"$N(t)-N(0)$")
ax.set_ylim(-1, 1)
ax.set_yticks([-1, 0, 1])
ax.grid(alpha=0.2)

fig.savefig(
    plot_dir / "particle_conservation.pdf",
    dpi=600,
)
plt.show()
plt.close(fig)

print(f"Maximum absolute particle-number error: {np.abs(delta_N).max()}")


figure_dir = Path("report_figures")
figure_dir.mkdir(exist_ok=True)

examples = [
    {
        "phase": "Gas",
        "folder": Path("AIM_data"),
        "key": (1.0, 0.5, 0.5, "random", 0),
        "burnin": 20.0,
        "center_band": False,
    },
    {
        "phase": "Coexistence",
        "folder": Path("AIMx160_data"),
        "key": (0.5, 2.0, 0.5, "random", 0),
        "burnin": 150.0,
        "center_band": True,
    },
    {
        "phase": "Liquid",
        "folder": Path("AIM_data"),
        "key": (0.5, 5.0, 0.5, "all_up", 0),
        "burnin": 20.0,
        "center_band": False,
    },
]


def find_trajectory(folder, requested_key):
    matches = []

    for path in sorted(folder.glob("*.npz")):
        # Exclude the earlier exploratory test file.
        if path.name.startswith("exploratory"):
            continue

        with np.load(path, allow_pickle=False) as data:
            settings = json.loads(data["settings"].item())

        key = (
            float(settings["T"]),
            float(settings["rho0"]),
            float(settings["epsilon"]),
            settings["initial_spins"],
            int(settings["repeat"]),
        )

        if key == requested_key:
            matches.append(path)

    if len(matches) != 1:
        raise ValueError(
            f"Expected one file for {requested_key} in {folder}; "
            f"found {matches}"
        )

    return matches[0]


fig, axes = plt.subplots(
    3, 2,
    figsize=(12, 5.5),
    constrained_layout=True,
)

for row, example in enumerate(examples):
    path = find_trajectory(example["folder"], example["key"])

    with np.load(path, allow_pickle=False) as data:
        settings = json.loads(data["settings"].item())
        times = data["t_snapshot"]

        valid = np.flatnonzero(times >= example["burnin"])

        if len(valid) == 0:
            raise ValueError(f"No post-burn-in snapshots: {path}")

        target_time = (
            times[valid[0]] + times[valid[-1]]
        ) / 2

        index = valid[
            np.argmin(np.abs(times[valid] - target_time))
        ]

        time = float(times[index])
        density = data["rho_snapshot"][index].copy()
        magnetization = data["m_snapshot"][index].copy()

    Ly, Lx = density.shape
    shift = 0

    if example["center_band"]:
        x = np.arange(Lx)
        profile = density.mean(axis=0)

        z = profile @ np.exp(2j * np.pi * x / Lx)

        if np.abs(z) < 1e-12:
            raise ValueError("Circular band center is undefined.")

        center = (
            np.angle(z) % (2 * np.pi)
        ) * Lx / (2 * np.pi)

        shift = Lx // 2 - int(np.rint(center))

        density = np.roll(density, shift, axis=1)
        magnetization = np.roll(magnetization, shift, axis=1)

    extent = (-0.5, Lx - 0.5, -0.5, Ly - 0.5)

    density_image = axes[row, 0].imshow(
        density,
        origin="lower",
        extent=extent,
        aspect="auto",
        interpolation="nearest",
        cmap="viridis",
        vmin=0,
        vmax=max(1, density.max()),
    )

    m_limit = max(1, np.abs(magnetization).max())

    magnetization_image = axes[row, 1].imshow(
        magnetization,
        origin="lower",
        extent=extent,
        aspect="auto",
        interpolation="nearest",
        cmap="RdBu_r",
        vmin=-m_limit,
        vmax=m_limit,
    )

    T, rho0, epsilon, start, repeat = example["key"]

    annotation = (
        fr"{example['phase']}: "
        fr"$T={T:g},\ \rho_0={rho0:g},\ t={time:.1f}$"
    )

    for col, field_name in enumerate(
        ("Density", "Magnetization")
    ):
        axes[row, col].set_title(
            f"{field_name} — {annotation}",
            fontsize=10,
        )
        axes[row, col].set_ylabel(r"$y$")
        axes[row, col].tick_params(labelsize=9)

    x_label = (
        r"$x$ (periodically shifted)"
        if example["center_band"] else r"$x$"
    )

    for ax in axes[row]:
        ax.set_xlabel(x_label)

    fig.colorbar(
        density_image,
        ax=axes[row, 0],
        label=r"$\rho$",
        fraction=0.035,
        pad=0.02,
    )
    fig.colorbar(
        magnetization_image,
        ax=axes[row, 1],
        label=r"$m$",
        fraction=0.035,
        pad=0.02,
    )

    print(
        f"{example['phase']}: {path.name}, "
        f"snapshot t={time:.3f}, shift={shift}"
    )

fig.savefig(
    figure_dir / "representative_phases.png",
    dpi=300,
    bbox_inches="tight",
)
fig.savefig(
    figure_dir / "representative_phases.pdf",
    bbox_inches="tight",
)

plt.show()
plt.close(fig)

point = (0.55, 3.5, 0.5)

keys = [
    (*point, start, repeat)
    for start in ("random", "all_up")
    for repeat in (0, 1)
]

n_blocks = 6

rho_means, m_means = [], []
rho_errors, m_errors = [], []

x = coexistence_profiles[keys[0]]["relative_x"]

for key in keys:
    result = coexistence_profiles[key]

    np.testing.assert_array_equal(result["relative_x"], x)

    rho = result["rho_comoving"]
    mag = result["m_comoving"]

    blocks = np.array_split(np.arange(len(rho)), n_blocks)

    rho_blocks = np.stack([
        rho[indices].mean(axis=0) for indices in blocks
    ])
    m_blocks = np.stack([
        mag[indices].mean(axis=0) for indices in blocks
    ])

    rho_means.append(rho_blocks.mean(axis=0))
    m_means.append(m_blocks.mean(axis=0))

    rho_errors.append(
        rho_blocks.std(axis=0, ddof=1) / np.sqrt(n_blocks)
    )
    m_errors.append(
        m_blocks.std(axis=0, ddof=1) / np.sqrt(n_blocks)
    )

n_runs = len(keys)

rho_mean = np.mean(rho_means, axis=0)
m_mean = np.mean(m_means, axis=0)

rho_se = np.sqrt(
    np.sum(np.asarray(rho_errors)**2, axis=0)
) / n_runs

m_se = np.sqrt(
    np.sum(np.asarray(m_errors)**2, axis=0)
) / n_runs

# Revised windows for this parameter point.
gas_windows = [(-80, -65), (65, 79)]
liquid_windows = [(-10, 15)]

fig, axes = plt.subplots(
    1, 2,
    figsize=(11, 4),
    constrained_layout=True,
)

for ax, mean, error, ylabel in zip(
    axes,
    (rho_mean, m_mean),
    (rho_se, m_se),
    (
        r"$\langle\bar{\rho}\rangle_{\mathrm{comoving}}$",
        r"$\langle\bar{m}\rangle_{\mathrm{comoving}}$",
    ),
):
    for lower, upper in gas_windows:
        ax.axvspan(lower, upper, color="0.8", alpha=0.25)

    for lower, upper in liquid_windows:
        ax.axvspan(
            lower, upper,
            color="tab:orange",
            alpha=0.15,
        )

    ax.plot(x, mean, color="tab:blue", linewidth=1.8)
    ax.fill_between(
        x,
        mean - error,
        mean + error,
        color="tab:blue",
        alpha=0.22,
        linewidth=0,
    )

    ax.set_xlabel("Position relative to band center")
    ax.set_ylabel(ylabel)
    ax.set_xlim(x[0], x[-1])

axes[1].axhline(
    0, color="0.5", linestyle=":", linewidth=1
)


plt.savefig(os.path.join(output_dir, "Comoving-profiles.pdf"), dpi=300, bbox_inches='tight')

plt.show()
plt.close(fig)


table_rows = []

def format_density(mean, within, between):
    between_text = (
        f"{between:.3f}" if np.isfinite(between)
        else r"\text{--}"
    )

    return (
        rf"${mean:.3f}"
        rf" \pm {within:.3f}"
        rf" \pm {between_text}$"
    )

for row in plateau_points.sort_values(
    ["epsilon", "T", "rho0"]
).itertuples(index=False):

    point = (row.T, row.rho0, row.epsilon)
    quality = plateau_quality.get(point, "provisional")

    if quality == "excluded":
        continue

    table_rows.append({
        r"$T$": f"{row.T:.2f}",
        r"$\rho_0$": f"{row.rho0:g}",
        r"$R$": int(row.n_runs),
        r"$\rho_g$": format_density(
            row.rho_g,
            row.se_g_within,
            row.se_g_between,
        ),
        r"$\rho_l$": format_density(
            row.rho_l,
            row.se_l_within,
            row.se_l_between,
        ),
        "Status": quality.capitalize(),
    })

report_plateaus = pd.DataFrame(table_rows)

print(report_plateaus.to_latex(
    index=False,
    escape=False,
    column_format="cccrrl",
))