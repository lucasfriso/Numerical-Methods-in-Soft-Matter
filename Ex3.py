import numpy as np
import scipy as sp
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.ticker as ticker
import os
import time

output_dir = "FigEx3"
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

U=lambda x: np.exp(-x**2/2-x**4/4)

Z=sp.integrate.quad(U,-np.inf,np.inf)

x2=lambda x:x**2*np.exp(-x**2/2-x**4/4)/Z[0]

x4=lambda x:x**4*np.exp(-x**2/2-x**4/4)/Z[0]

Ex2=sp.integrate.quad(x2,-np.inf,np.inf)

Ex4=sp.integrate.quad(x4,-np.inf,np.inf)

def Cs(s):
    s = np.array(s)
    return np.where(s < 1,
                    np.sqrt(2 * np.pi * s ** 2) * np.exp((1 - s ** 2) ** 2 / (4 * s ** 4)),
                    np.sqrt(2 * np.pi * s ** 2))



s_value = np.linspace(0.1, 1.5, 10000)
candidates = Cs(s_value)
index_min = np.argmin(candidates)
s_star = s_value[index_min]
C_star = candidates[index_min]

print(f"Theoretical Z:   {Z[0]:.6f} ± {Z[1]:.2e}")
print(f"Theoretical E[X^2]: {Ex2[0]:.6f} ± {Ex2[1]:.2e}")
print(f"Theoretical E[X^4]: {Ex4[0]:.6f} ± {Ex4[1]:.2e}")
print(f"Optimal s* = {s_star:.4f}, giving C(s*) = {C_star:.4f}")





def h(x):
    h=np.exp(-x**2/2-x**4/4)
    return h

def g(x,s):
    g=np.exp(-x**2/(2*s**2))/np.sqrt(2*np.pi*s**2)
    return g

def log_h(x):

    return -x**2 / 2 - x**4 / 4

def log_g(x, s):

    return -x**2 / (2 * s**2) - 0.5 * np.log(2 * np.pi * s**2)


def rejection_sampler(N, s, C_val, rng):

    x_cand = rng.normal(0, s, N)


    log_xi = np.log(rng.uniform(0, 1, N))


    log_ratio = log_h(x_cand) - log_g(x_cand, s) - np.log(C_val)


    x_acc = x_cand[log_xi <= log_ratio]

    return x_acc



N = 500000
x_acc_vectorized = rejection_sampler(N, s_star, C_star, rng)

print(f"Numerical acceptance rate: {len(x_acc_vectorized) / N}")

x_plot=np.linspace(-5,5,1000)


rho=h(x_plot)/Z[0]
N_acc=len(x_acc_vectorized)

fig, ax = plt.subplots()
ax.hist(x_acc_vectorized, bins=60, density=True, alpha=0.6, color='steelblue',edgecolor='black', label='Accepted Samples (Histogram)')
ax.plot(x_plot, rho, 'r-', linewidth=2.5, label=r"True Target Density $\rho$(x)")
plt.title('Rejection Sampling Verification')
plt.xlabel('x')
plt.ylabel('Density')
#plt.legend()

plt.savefig(os.path.join(output_dir, "density.pdf"), dpi=300, bbox_inches='tight')
plt.show()


predicted_acceptance = Z[0] / C_star
print(f"Normalizing constant (Z): {Z[0]:.4f}")
print(f"Predicted acceptance probability Z/C(s*): {predicted_acceptance:.4f}")

emp_E_x2 = np.mean(x_acc_vectorized**2)
err_emp_x2 = np.std(x_acc_vectorized**2, ddof=1) / np.sqrt(N_acc)


emp_E_x4 = np.mean(x_acc_vectorized**4)
err_emp_x4 = np.std(x_acc_vectorized**4, ddof=1) / np.sqrt(N_acc)

print("=== E[X^2] ===")
print(f"Empirical:   {emp_E_x2:.6f} ± {err_emp_x2:.6f}")
print(f"Theoretical: {Ex2[0]:.6f} ± {Ex2[1]:.2e}")
# Check how many standard errors away the empirical result is
sigma_diff_x2 = abs(emp_E_x2 - Ex2[0]) / err_emp_x2
print(f"Difference:  {sigma_diff_x2:.2f} standard errors\n")

print("=== E[X^4] ===")
print(f"Empirical:   {emp_E_x4:.6f} ± {err_emp_x4:.6f}")
print(f"Theoretical: {Ex4[0]:.6f} ± {Ex4[1]:.2e}")
sigma_diff_x4 = abs(emp_E_x4 - Ex4[0]) / err_emp_x4
print(f"Difference:  {sigma_diff_x4:.2f} standard errors")

s_test_values = [0.4, s_star, 1.5]
N = 500000

for s in s_test_values:
    C_val = Cs(s)
    x_acc = rejection_sampler(N, s, C_val, rng)

    N_acc = len(x_acc)
    acc_rate = N_acc / N


    cost_per_draw = N / N_acc


    emp_E_x2 = np.mean(x_acc ** 2)
    err_x2 = np.std(x_acc ** 2, ddof=1) / np.sqrt(N_acc)

    emp_E_x4 = np.mean(x_acc ** 4)
    err_x4 = np.std(x_acc ** 4, ddof=1) / np.sqrt(N_acc)


    label = "(Optimal)" if s == s_star else "(Suboptimal)"
    print(f"=== Testing s = {s:.3f} {label} ===")
    print(f"C(s) Envelope Size    : {C_val:.3f}")
    print(f"Acceptance Rate       : {acc_rate:.2%} (Theoretical: {Z[0] / C_val:.2%})")
    print(f"Cost per accepted draw: {cost_per_draw:.2f} candidates")
    print(f"E[X^2] Estimate       : {emp_E_x2:.5f} ± {err_x2:.5f}")
    print(f"E[X^4] Estimate       : {emp_E_x4:.5f} ± {err_x4:.5f}\n")


fig,axes = plt.subplots(3, 1, sharex=True, figsize=(8, 10))
for i, s in enumerate(s_test_values):
    envelope = Cs(s) * g(x_plot, s)

    # Shade the target for a cleaner look
    axes[i].fill_between(x_plot, 0, h(x_plot), color='indianred',alpha=1, label='h(x) Target')
    axes[i].plot(x_plot, envelope, 'b--', linewidth=2, label=f'C(s)g(x)')

    # Force all plots to the same linear scale to show the true shape
    axes[i].set_ylim(0, 1.2)

    axes[i].set_title(f'Proposal s = {s:.3f}')
    axes[i].legend(loc='upper right')
    axes[i].grid(True, alpha=0.3)

axes[2].set_xlabel('x')  # Only put x-label on the bottom plot

plt.tight_layout()
plt.savefig(os.path.join(output_dir, "h-envelopes.pdf"), dpi=300, bbox_inches='tight')
plt.show()

fig, axes = plt.subplots(3, 1, sharex=True, figsize=(8, 10))

for i, s in enumerate(s_test_values):

    log_ratio = np.log(h(x_plot) / g(x_plot, s))
    axes[i].plot(x_plot, log_ratio, 'b-', linewidth=2, label=f'log[h(x)/g(x)]')


    if s >= 1:

        x_max = np.array([0.0])
    else:

        peak_val = np.sqrt((1 / s ** 2) - 1)
        x_max = np.array([-peak_val, peak_val])


    y_max = np.log(h(x_max) / g(x_max, s))


    axes[i].scatter(x_max, y_max, color='tab:red', s=80, zorder=5, label='Maxima')


    axes[i].set_title(f'Log Ratio for s = {s:.3f}')
    axes[i].set_ylabel('Log Ratio')
    axes[i].legend(loc='lower center')


    axes[i].grid(True, alpha=0.3)

axes[2].set_xlabel('x')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "h-log.pdf"), dpi=300, bbox_inches='tight')
plt.show()


s_smooth = np.linspace(0.3, 2.0, 500)
C_smooth = Cs(s_smooth)
theoretical_acc = Z[0] / C_smooth
theoretical_cost = C_smooth / Z[0]


s_grid = np.linspace(0.3, 2.0, 20)
N_trials = 100000

# Storage arrays
meas_acc, err_acc = [], []
meas_cost, err_cost = [], []
emp_E_x2, err_emp_x2 = [], []
emp_E_x4, err_emp_x4 = [], []

# Master SeedSequence for the grid study to ensure independent experiments
ss = np.random.SeedSequence(12345)
child_seeds = ss.spawn(len(s_grid))

for i, s in enumerate(s_grid):
    # Spawn independent generator for this specific 's' test
    child_rng = np.random.default_rng(child_seeds[i])

    # 1. Sample using the pure log-space function from Step 3
    C_val = Cs(s)
    x_acc = rejection_sampler(N_trials, s, C_val, child_rng)
    N_acc = len(x_acc)

    # 2. Acceptance & Cost Metrics
    p = N_acc / N_trials
    p_err = np.sqrt(p * (1 - p) / N_trials)
    meas_acc.append(p)
    err_acc.append(p_err)

    if p > 0:
        meas_cost.append(1 / p)
        err_cost.append(p_err / (p ** 2))
    else:
        meas_cost.append(np.nan)
        err_cost.append(np.nan)

    # 3. Moment Metrics
    if N_acc > 1:
        emp_E_x2.append(np.mean(x_acc ** 2))
        err_emp_x2.append(np.std(x_acc ** 2, ddof=1) / np.sqrt(N_acc))

        emp_E_x4.append(np.mean(x_acc ** 4))
        err_emp_x4.append(np.std(x_acc ** 4, ddof=1) / np.sqrt(N_acc))
    else:
        emp_E_x2.append(np.nan)
        err_emp_x2.append(np.nan)

        emp_E_x4.append(np.nan)
        err_emp_x4.append(np.nan)


fig, axes = plt.subplots(1, 2, figsize=(14, 6))
s_star = np.sqrt((np.sqrt(5) - 1) / 2)


axes[0].plot(s_smooth, theoretical_acc, 'tab:green', linewidth=2, label='Theoretical $Z/C(s)$')
axes[0].errorbar(s_grid, meas_acc, yerr=err_acc, fmt='o', color='blue',markersize=2,
                 ecolor='tab:blue', elinewidth=2, capsize=4, label='Measured')

axes[0].axvline(s_star, color='tab:red', linestyle='--', alpha=0.7, label=f'Optimal s* = {s_star:.3f}')
axes[0].set_title('Acceptance Probability vs. s')
axes[0].set_xlabel('Proposal width (s)')
axes[0].set_ylabel('Acceptance Probability')
axes[0].grid(True, alpha=0.3)
axes[0].legend()


axes[1].plot(s_smooth, theoretical_cost, 'tab:green', linewidth=2, label='Theoretical $C(s)/Z$')
axes[1].errorbar(s_grid, meas_cost, yerr=err_cost, fmt='o', color='blue',markersize=2,
                 ecolor='tab:blue', elinewidth=2, capsize=4, label='Measured')

axes[1].axvline(s_star, color='tab:red', linestyle='--', alpha=0.7, label=f'Optimal s* = {s_star:.3f}')
axes[1].set_title('Computational Cost vs. s')
axes[1].set_xlabel('Proposal width (s)')
axes[1].set_ylabel('$C(s)/Z$')
axes[1].grid(True, alpha=0.3)
axes[1].set_ylim(0, 8)
axes[1].legend()

plt.tight_layout()
plt.savefig(os.path.join(output_dir, "Cs-and-Acceptance-with-data.pdf"), dpi=300, bbox_inches='tight')
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# --- Plot 1: 2nd Moment ---
axes[0].axhline(Ex2[0], color='tab:red', linestyle='--', linewidth=2, alpha=0.8,
                label=rf'Theoretical $\mathbb{{E}}[X^2] \approx {Ex2[0]:.3f}$')

axes[0].errorbar(s_grid, emp_E_x2, yerr=err_emp_x2, fmt='o', color='black',
                 ecolor='tab:blue', elinewidth=1.5, capsize=4, markersize=3,
                 label=r'Measured Estimate')

axes[0].set_title(r'Estimation of 2nd Moment ($\mathbb{E}[X^2]$)')
axes[0].set_ylabel(r'$\hat{\mathbb{E}}[X^2]$')
axes[0].set_xlabel(r'Proposal width $s$')
axes[0].legend(loc='upper right')
axes[0].grid(True, alpha=0.3, linestyle=':')

# --- Plot 2: 4th Moment ---
axes[1].axhline(Ex4[0], color='tab:red', linestyle='--', linewidth=2, alpha=0.8,
                label=rf'Theoretical $\mathbb{{E}}[X^4] \approx {Ex4[0]:.3f}$')

axes[1].errorbar(s_grid, emp_E_x4, yerr=err_emp_x4, fmt='o', color='black',
                 ecolor='tab:blue', elinewidth=1.5, capsize=4, markersize=3,
                 label=r'Measured Estimate')

axes[1].set_title(r'Estimation of 4th Moment ($\mathbb{E}[X^4]$)')
axes[1].set_ylabel(r'$\hat{\mathbb{E}}[X^4]$')
axes[1].set_xlabel(r'Proposal width $s$')
axes[1].legend(loc='upper right')
axes[1].grid(True, alpha=0.3, linestyle=':')

plt.tight_layout()
plt.savefig(os.path.join(output_dir, "Moments-vs-s.pdf"), dpi=300, bbox_inches='tight')
plt.show()