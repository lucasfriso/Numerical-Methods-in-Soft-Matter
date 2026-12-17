import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.ticker as ticker
import os
import time

output_dir = "FigEx2"
os.makedirs(output_dir, exist_ok=True)

plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
"text.latex.preamble": r"\usepackage{amsfonts} \usepackage{amsmath}",
    "font.size": 20,
    "axes.labelsize": 30,
    "axes.titlesize": 30,
    "legend.fontsize": 18,
    "xtick.labelsize": 18,
    "ytick.labelsize": 18
})

master_seed = 42
rng = np.random.default_rng(master_seed)


a=3
b=2
c=1.4
al = 2.4
bl = 1.4

N=1000000

Vol_Q = 2 * a * 4 * b**2
Vol_Q_l = 8 * al * (bl**2)

Vol_Spheres_True = (8 / 3) * np.pi * (c**3) - (152 / 375) * np.pi
Vol_Omega_True = Vol_Q - Vol_Spheres_True


def sample_direct(N, a, b, c, rng):
    """Samples from the full bounding box Q and counts points in Omega."""
    s_time = time.process_time()


    sx = rng.uniform(-a, a, N)
    sy = rng.uniform(-b, b, N)
    sz = rng.uniform(-b, b, N)


    dist_to_S1_sq = (sx + 1) ** 2 + sy ** 2 + sz ** 2
    dist_to_S2_sq = (sx - 1) ** 2 + sy ** 2 + sz ** 2


    in_omega = (dist_to_S1_sq >= c ** 2) & (dist_to_S2_sq >= c ** 2)
    chi = np.sum(in_omega)

    e_time = time.process_time()

    return chi, (e_time - s_time)


def sample_tight(N, al, bl, c, rng):
    """Samples from the tight bounding box and counts points INSIDE the spheres."""
    s_time = time.process_time()

    sx = rng.uniform(-al, al, N)
    sy = rng.uniform(-bl, bl, N)
    sz = rng.uniform(-bl, bl, N)

    dist_to_S1_sq = (sx + 1) ** 2 + sy ** 2 + sz ** 2
    dist_to_S2_sq = (sx - 1) ** 2 + sy ** 2 + sz ** 2


    in_spheres = (dist_to_S1_sq < c ** 2) | (dist_to_S2_sq < c ** 2)
    chi_spheres = np.sum(in_spheres)

    e_time = time.process_time()

    return chi_spheres, (e_time - s_time)


x = rng.uniform(-a, a, (N, 1))


yz = rng.uniform(-b, b, (N, 2))


sample = np.hstack((x, yz))



sx = sample[:, 0]
sy = sample[:, 1]
sz = sample[:, 2]


dist_to_S1_sq = (sx + 1)**2 + sy**2 + sz**2
dist_to_S2_sq = (sx - 1)**2 + sy**2 + sz**2

in_omega = (dist_to_S1_sq >= c**2) & (dist_to_S2_sq >= c**2)

chi = np.sum(in_omega)

Vol_Omega_est=(Vol_Q)/(N)*chi

Vol_Omega=Vol_Q-8/3*np.pi*(c)**3+152/375*np.pi

err=Vol_Omega-Vol_Omega_est

print(Vol_Omega_est)
print(Vol_Omega)
print(err)



fig1 = plt.figure(figsize=(10, 8))
ax1 = fig1.add_subplot(111, projection='3d')


N_plot = 2500
idx = rng.choice(N, N_plot, replace=False)


sx_sub, sy_sub, sz_sub = sx[idx], sy[idx], sz[idx]
in_omega_sub = in_omega[idx]
ex_omega_sub = ~in_omega_sub


ax1.scatter(sx_sub[in_omega_sub], sy_sub[in_omega_sub], sz_sub[in_omega_sub],
            color='royalblue', s=5, alpha=0.5, label=r'Accessible ($\Omega$)')
ax1.scatter(sx_sub[ex_omega_sub], sy_sub[ex_omega_sub], sz_sub[ex_omega_sub],
            color='crimson', s=5, alpha=0.5, label=r'Excluded ($S_1 \cup S_2$)')


u = np.linspace(0, 2 * np.pi, 30)
v = np.linspace(0, np.pi, 30)
xs_surf = c * np.outer(np.cos(u), np.sin(v))
ys_surf = c * np.outer(np.sin(u), np.sin(v))
zs_surf = c * np.outer(np.ones(np.size(u)), np.cos(v))

ax1.plot_surface(xs_surf - 1, ys_surf, zs_surf, color='gray', alpha=0.2, edgecolor='none')
ax1.plot_surface(xs_surf + 1, ys_surf, zs_surf, color='gray', alpha=0.2, edgecolor='none')


ax1.set_xlim([-a, a])
ax1.set_ylim([-b, b])
ax1.set_zlim([-b, b])
ax1.set_xlabel('X',fontsize=12)
ax1.set_ylabel('Y',fontsize=12)
ax1.set_zlabel('Z',fontsize=12)
ax1.set_title(r'3D Monte Carlo Sampling',fontsize=20)

ax1.set_box_aspect((2*a, 2*b, 2*b))
ax1.legend(loc='upper right', bbox_to_anchor=(1.1, 0.98),fontsize=16)

plt.savefig(os.path.join(output_dir, "3D_Visualization.pdf"), dpi=300, bbox_inches='tight')

# Tight box limits
x_min, x_max = -(1 + c), (1 + c)
y_min, y_max = -c, c

# Number of points for the visualization
N_plot = 5000
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

# ==========================================
# PLOT 1: OLD SAMPLING (Full Box Q)
# ==========================================
x_old = np.random.uniform(-a, a, N_plot)
y_old = np.random.uniform(-b, b, N_plot)

dist_S1_old = (x_old + 1) ** 2 + y_old ** 2
dist_S2_old = (x_old - 1) ** 2 + y_old ** 2
in_omega_old = (dist_S1_old >= c ** 2) & (dist_S2_old >= c ** 2)

ax1.scatter(x_old[in_omega_old], y_old[in_omega_old],
            color='royalblue', s=4, alpha=0.5, label='Accessible Space')
ax1.scatter(x_old[~in_omega_old], y_old[~in_omega_old],
            color='crimson', s=4, alpha=0.5, label='Inside Spheres')

# ==========================================
# PLOT 2: NEW SAMPLING (Tight Bounding Box)
# ==========================================
x_new = np.random.uniform(x_min, x_max, N_plot)
y_new = np.random.uniform(y_min, y_max, N_plot)

dist_S1_new = (x_new + 1) ** 2 + y_new ** 2
dist_S2_new = (x_new - 1) ** 2 + y_new ** 2
in_spheres_new = (dist_S1_new < c ** 2) | (dist_S2_new < c ** 2)

ax2.scatter(x_new[~in_spheres_new], y_new[~in_spheres_new],
            color='royalblue', s=4, alpha=0.5, label='Outside Spheres (in Tight Box)')
ax2.scatter(x_new[in_spheres_new], y_new[in_spheres_new],
            color='crimson', s=4, alpha=0.5, label='Inside Spheres')

# ==========================================
# DRAW BOUNDARIES ON BOTH PLOTS
# ==========================================
for ax in [ax1, ax2]:

    ax.add_patch(plt.Circle((-1, 0), c, color='black', fill=False, lw=2, ls='--'))
    ax.add_patch(plt.Circle((1, 0), c, color='black', fill=False, lw=2, ls='--'))


    ax.add_patch(patches.Rectangle((-a, -b), 2 * a, 2 * b,
                                   lw=2, ec='black', fc='none', ls='-', label='Old Box Q'))

    ax.add_patch(patches.Rectangle((x_min, y_min), x_max - x_min, y_max - y_min,
                                   lw=2, ec='green', fc='none', ls='--', label='Tight Box'))


    ax.set_xlim([-a - 0.5, a + 0.5])
    ax.set_ylim([-b - 0.5, b + 0.5])
    ax.set_aspect('equal')
    ax.set_xlabel('X',fontsize=12)
    ax.set_ylabel('Y',fontsize=12)

ax1.set_title(rf'Old Sampling Strategy ($N={N_plot}$ over entire $Q$)',fontsize=18)
ax2.set_title(rf'Low-Variance Strategy ($N={N_plot}$ inside Tight Box)',fontsize=18)

ax1.legend(loc='upper right', bbox_to_anchor=(1.0, 1.0), framealpha=1,fontsize=16)
ax2.legend(loc='upper right', bbox_to_anchor=(1.0, 1.0), framealpha=1,fontsize=16)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, "2D_Slice.pdf"), dpi=300, bbox_inches='tight')
plt.show()

def run_convergence_study(N_list, M_realization, base_seed=12345):

    res_dir = {'rmse': [], 'rmse_95': [], 'var': [], 'se_var': [], 'eff': [], 'rel_err': [], 'rel_err_95': [],
               'vol': [], 'vol_95': []}
    res_tight = {'rmse': [], 'rmse_95': [], 'var': [], 'se_var': [], 'eff': [], 'rel_err': [], 'rel_err_95': [],
                 'vol': [], 'vol_95': []}

    ss = np.random.SeedSequence(base_seed)

    for N in N_list:
        child_seeds = ss.spawn(M_realization)


        vols_dir = np.zeros(M_realization)
        vols_tight = np.zeros(M_realization)
        times_dir = np.zeros(M_realization)
        times_tight = np.zeros(M_realization)

        for m in range(M_realization):
            child_rng = np.random.default_rng(child_seeds[m])


            chi_dir, t_dir = sample_direct(N, a, b, c, child_rng)
            vols_dir[m] = (Vol_Q / N) * chi_dir
            times_dir[m] = t_dir


            chi_tight, t_tight = sample_tight(N, al, bl, c, child_rng)
            vols_tight[m] = Vol_Q - ((Vol_Q_l / N) * chi_tight)
            times_tight[m] = t_tight


        for vols, times, res in [(vols_dir, times_dir, res_dir), (vols_tight, times_tight, res_tight)]:

            mean_vol = np.mean(vols)
            res['vol'].append(mean_vol)
            res['vol_95'].append([mean_vol - np.percentile(vols, 2.5), np.percentile(vols, 97.5) - mean_vol])


            sq_errors = (vols - Vol_Omega_True) ** 2
            mse = np.mean(sq_errors)
            rmse = np.sqrt(mse)
            res['rmse'].append(rmse)
            res['var'].append(mse)


            se_mse = np.std(sq_errors, ddof=1) / np.sqrt(M_realization)
            res['se_var'].append(se_mse)

            lower_rmse = np.sqrt(max(0, mse - 1.96 * se_mse))
            upper_rmse = np.sqrt(mse + 1.96 * se_mse)
            res['rmse_95'].append([rmse - lower_rmse, upper_rmse - rmse])


            rel_errors = np.abs(Vol_Omega_True - vols) / Vol_Omega_True
            mean_rel = np.mean(rel_errors)
            res['rel_err'].append(mean_rel)
            res['rel_err_95'].append(
                [mean_rel - np.percentile(rel_errors, 2.5), np.percentile(rel_errors, 97.5) - mean_rel])


            res['eff'].append(mse * np.mean(times))

    return res_dir, res_tight

N_list = np.logspace(2, 7, num=6, dtype=int)
M_realization = 200
res_dir, res_tight = run_convergence_study(N_list, M_realization, base_seed=42)


err = res_dir['rmse']
err95 = res_dir['rmse_95']
err_l = res_tight['rmse']
err95_l = res_tight['rmse_95']


var = res_dir['var']
se_var = res_dir['se_var']
efficiency = res_dir['eff']

var_l = res_tight['var']
se_var_l = res_tight['se_var']
efficiency_l = res_tight['eff']


err_rel = res_dir['rel_err']
err95_rel = res_dir['rel_err_95']
err_rel_l = res_tight['rel_err']
err95_rel_l = res_tight['rel_err_95']

vol = res_dir['vol']
vol95 = res_dir['vol_95']
vol_l = res_tight['vol']
vol95_l = res_tight['vol_95']


# =============================================================================
# PRE-PLOT CALCULATIONS (Error Propagation & Theoreticals)
# =============================================================================

Var_theory_std = Vol_Omega_True * (Vol_Q - Vol_Omega_True)
Var_theory_l = Vol_Spheres_True * (Vol_Q_l - Vol_Spheres_True)
theo_ratio = Var_theory_l / Var_theory_std


variance_ratio = np.array(var_l) / np.array(var)
rel_err_var = np.array(se_var) / np.array(var)
rel_err_var_l = np.array(se_var_l) / np.array(var_l)
ratio_err = variance_ratio * np.sqrt(rel_err_var**2 + rel_err_var_l**2)
ratio_95 = 1.96 * ratio_err


time_factor = np.array(efficiency) / np.array(var)
time_factor_l = np.array(efficiency_l) / np.array(var_l)
eff_err_95 = 1.96 * np.array(se_var) * time_factor
eff_err_95_l = 1.96 * np.array(se_var_l) * time_factor_l

# =============================================================================
# PLOT 1: RMSE
# =============================================================================
fig, ax = plt.subplots(figsize=(10, 8))

ax.errorbar(N_list, err, yerr=np.array(err95).T, fmt="o-", capsize=5,
            label="Direct Sampling w/ 95\% CI", markeredgecolor="black")
ax.errorbar(N_list, err_l, yerr=np.array(err95_l).T, fmt="o-", capsize=5,
            label="Tight-Box Sampling w/ 95\% CI", markeredgecolor="black")


xplot = np.logspace(2, 7, 100)
yplot = xplot**(-1/2) * np.sqrt(Var_theory_std)
yplot2 = xplot**(-1/2) * np.sqrt(Var_theory_l)
ax.plot(xplot, yplot, color='tab:blue', linewidth=2, linestyle='--', alpha=0.5, label="Theoretical Direct RMSE")
ax.plot(xplot, yplot2, color='tab:orange', linewidth=2, linestyle='--', alpha=0.5, label="Theoretical Tight-Box RMSE")

ax.set_xscale("log")
ax.set_yscale("log")
ax.set_title(r"Estimator Convergence: Root Mean Square Error (RMSE)")
ax.set_xlabel(r"Number of Samples ($N$)")
ax.set_ylabel(r"RMSE")
ax.grid(True, which="both", ls="--", alpha=0.5)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "RMSE.pdf"), dpi=300, bbox_inches='tight')
plt.show()

# =============================================================================
# PLOT 2: VARIANCE RATIO
# =============================================================================
fig, ax = plt.subplots(figsize=(10, 8))

ax.errorbar(N_list, variance_ratio, yerr=ratio_95, fmt="o-", linewidth=2, markersize=8,
            capsize=5, label="Empirical Variance Ratio w/ 95\% CI", markeredgecolor="black", color="purple")

ax.axhline(theo_ratio, color="black", linestyle="--", linewidth=2.5,
           label=rf"Theoretical Ratio ($\approx {theo_ratio:.3f}$)")

ax.set_xscale("log")
ax.set_ylim(0, 0.4)
ax.set_xlabel(r"Number of Samples ($N$)")
ax.set_ylabel(r"Variance Ratio ($\text{Var}_{\text{tight}} / \text{Var}_{\text{direct}}$)")
ax.set_title(r"Variance Reduction Efficiency")
ax.grid(True, which="both", ls="--", alpha=0.5)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "Variance_Reduction.pdf"), dpi=300, bbox_inches='tight')
plt.show()

# =============================================================================
# PLOT 3: EFFICIENCY (TIME x MSE)
# =============================================================================
fig, ax = plt.subplots(figsize=(10, 8))

ax.errorbar(N_list, efficiency, yerr=eff_err_95, fmt="o-", capsize=5,
            label="Direct Empirical Efficiency", markeredgecolor="black")
ax.errorbar(N_list, efficiency_l, yerr=eff_err_95_l, fmt="o-", capsize=5,
            label="Tight-Box Empirical Efficiency", markeredgecolor="black")

ax.set_xscale("log")
ax.set_xlabel(r"Number of Samples ($N$)")
ax.set_ylabel(r"Efficiency Metric (MSE $\times$ CPU Time)")
ax.set_title(r"Algorithmic Computational Efficiency")
ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%0.1e'))
ax.grid(True, which="both", ls="--", alpha=0.5)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "Efficiency.pdf"), dpi=300, bbox_inches='tight')
plt.show()

# =============================================================================
# PLOT 4: RELATIVE ERROR
# =============================================================================
fig, ax = plt.subplots(figsize=(10, 8))

# FIX: Changed 'err' to 'err_rel' to avoid overwriting the RMSE plot!
ax.errorbar(N_list, err_rel, yerr=np.array(err95_rel).T, fmt="o-", capsize=5,
            label="Direct Relative Error w/ 95\% CI", markeredgecolor="black")
ax.errorbar(N_list, err_rel_l, yerr=np.array(err95_rel_l).T, fmt="o-", capsize=5,
            label="Tight-Box Relative Error w/ 95\% CI", markeredgecolor="black")

ax.set_xscale("log")
ax.set_yscale("log")
ax.set_title(r"Estimator Convergence: Relative Error")
ax.set_xlabel(r"Number of Samples ($N$)")
ax.set_ylabel(r"Relative Error ($|\hat{V} - V| / V$)")
ax.grid(True, which="both", ls="--", alpha=0.5)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "Relative_error.pdf"), dpi=300, bbox_inches='tight')
plt.show()

# =============================================================================
# PLOT 5: VOLUME ESTIMATES
# =============================================================================
fig, ax = plt.subplots(figsize=(10, 8))

ax.errorbar(N_list, vol, yerr=np.array(vol95).T, fmt="o-", capsize=5, alpha=0.8,
            label=r"Direct Estimate $\hat{V}_{\Omega}$ w/ 95\% CI", markeredgecolor="black")
ax.errorbar(N_list, vol_l, yerr=np.array(vol95_l).T, fmt="s-", capsize=5, alpha=0.8,
            label=r"Tight-Box Estimate $\hat{V}_{\Omega}$ w/ 95\% CI", markeredgecolor="black")


ax.axhline(y=Vol_Omega_True, ls="--", color="black", linewidth=2,
           label=rf"Exact Volume $V \approx {Vol_Omega_True:.2f}$")

ax.set_xscale("log")

ax.set_xlabel(r"Number of Samples ($N$)")
ax.set_ylabel(r"Estimated Volume ($\hat{V}_{\Omega}$)")
ax.set_title(r"Volume Estimation vs. Sample Size")
ax.grid(True, which="both", ls="--", alpha=0.5)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "Volume.pdf"), dpi=300, bbox_inches='tight')
plt.show()


def plot_nested_convergence_errorbars(N_max=10 ** 7, num_points=6, output_dir="FigEx2"):
    """
    Runs a single nested Monte Carlo simulation using cumsum to track error
    evolution, and plots the relative error with 95% CI error bars.
    """
    os.makedirs(output_dir, exist_ok=True)
    rng = np.random.default_rng(42)

    a, b, c = 3, 2, 1.4
    Vol_Q = 2 * a * 2 * b * 2 * b
    Vol_Spheres_True = (8 / 3) * np.pi * (c ** 3) - (152 / 375) * np.pi
    Vol_Omega_True = Vol_Q - Vol_Spheres_True

    N_list = np.logspace(2, int(np.log10(N_max)), num=num_points, dtype=int)


    x = rng.uniform(-a, a, N_max)
    y = rng.uniform(-b, b, N_max)
    z = rng.uniform(-b, b, N_max)

    dist_to_S1_sq = (x + 1) ** 2 + y ** 2 + z ** 2
    dist_to_S2_sq = (x - 1) ** 2 + y ** 2 + z ** 2
    in_omega = (dist_to_S1_sq >= c ** 2) & (dist_to_S2_sq >= c ** 2)


    cumulative_hits = np.cumsum(in_omega)


    hits_N = cumulative_hits[N_list - 1]
    p_hat = hits_N / N_list
    Vol_est = Vol_Q * p_hat


    rel_errors = (Vol_est - Vol_Omega_True) / Vol_Omega_True
    se_p = np.sqrt(p_hat * (1 - p_hat) / N_list)
    ci_bounds = 1.96 * (Vol_Q * se_p) / Vol_Omega_True

    # 4. Plotting
    plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.size": 14})
    fig, ax = plt.subplots(figsize=(10, 6))


    ax.errorbar(N_list, rel_errors, yerr=ci_bounds, fmt='o-',
                linewidth=2, capsize=5, capthick=2, markeredgecolor='black',
                label=r"Measured Relative Error w/ 95\% CI")

    ax.axhline(0, color='black', linestyle='--', linewidth=1, label="Zero Error (True Value)")

    ax.set_xscale("log")
    ax.set_yscale("symlog", linthresh=1e-3)

    ax.set_title(r"Nested Monte Carlo Error Convergence vs. 95\% CI")
    ax.set_xlabel(r"Number of Samples ($N$)")
    ax.set_ylabel(r"Relative Error ($\frac{\hat{V} - V_{true}}{V_{true}}$)")
    ax.grid(True, which="both", ls="--", alpha=0.5)
    ax.legend(loc='upper right')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "Nested_Relative_Error_Bars.pdf"), dpi=300, bbox_inches='tight')
    plt.show()


# Run the function
plot_nested_convergence_errorbars(N_max=10 ** 7, num_points=6)
