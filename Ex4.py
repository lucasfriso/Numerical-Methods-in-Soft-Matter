import numpy as np
import scipy as sp
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.ticker as ticker
import os
import time

output_dir = "FigEx4"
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


mu_trial=np.linspace(0,8,100000)
L=5
pL=sp.stats.norm.sf(L)
N_trial=10000


def th_variance(L,pL,mu_trial,N_trial):

    mu_trial=np.array(mu_trial)

    second_moment=np.exp(np.power(mu_trial,2))*sp.stats.norm.sf(L+mu_trial)

    return (second_moment-pL**2)/N_trial


variances = th_variance(L, pL, mu_trial, N_trial)
mu_index = np.argmin(variances)
mu_star = mu_trial[mu_index]
min_var = variances[mu_index]

print(f"True Probability pL: {pL:.4e}")
print(f"Optimal mu (mu*): {mu_star:.4f}")
print(f"Minimum Variance: {min_var:.4e}")


var_intuitive = th_variance(L, pL, L, N_trial)
print(f"\nVariance at intuitive mu=L=5: {var_intuitive:.4e}")
print(f"Efficiency Ratio (Var at L / Min Var): {var_intuitive / min_var:.4f}")


rel_error = np.sqrt(variances) / pL

plt.figure(figsize=(10, 8))

plt.plot(mu_trial, rel_error, label=rf'Theoretical Relative Error ($N={N_trial}$)', color='blue')
plt.axvline(mu_star, color='red', linestyle='--', label=rf'Optimal $\mu^* \approx {mu_star:.2f}$')
plt.axvline(L, color='green', linestyle='--', label=rf'Intuitive $\mu = {L}$')
plt.axvline(0,color='orange', linestyle='--', label=rf'Direct Sampling $\mu = 0$')

plt.yscale('log')

plt.xlabel(r'$\mu$')
plt.ylabel('Relative Error (Log Scale)')
plt.title(rf'Importance Sampling Theoretical Relative Error (L={L})')
plt.legend(loc='best')
plt.grid(True, which="both", ls="--", alpha=0.5)
plt.xlim(-0.1, 8)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "IS-relative-error.pdf"), dpi=300, bbox_inches='tight')
plt.show()



def sample_direct(N, L, rng):
    """Direct Monte Carlo estimator for P(X > L)."""
    samples = rng.normal(0, 1, N)
    return np.sum(samples > L) / N

def sample_is(N, L, mu, rng):
    """Importance Sampling estimator for P(X > L) using proposal N(mu, 1)."""
    samples = rng.normal(mu, 1, N)
    mask = samples > L
    # Vectorized weight calculation only on valid points (massive speedup)
    weights = np.exp(-mu * samples[mask] + (mu**2) / 2)
    return np.sum(weights) / N


def run_convergence_study(N_list, M_realization, L, mu_star, pL, base_seed=12345):
    estimates_direct = {}
    estimates_is = {}
    emp_zero_dir = []
    emp_zero_is = []

    # Master seed sequence for the entire study
    master_ss = np.random.SeedSequence(base_seed)

    # Spawn one distinct branch for each N tested
    n_seeds = master_ss.spawn(len(N_list))

    for i, N in enumerate(N_list):
        arr_dir = np.zeros(M_realization)
        arr_is = np.zeros(M_realization)

        # Spawn M independent child seeds for the replicas within this N
        child_seeds = n_seeds[i].spawn(M_realization)

        for m in range(M_realization):
            # Statistically independent generator for this exact replica
            child_rng = np.random.default_rng(child_seeds[m])

            arr_dir[m] = sample_direct(N, L, child_rng)
            arr_is[m] = sample_is(N, L, mu_star, child_rng)

        estimates_direct[N] = arr_dir
        estimates_is[N] = arr_is

        # Zero-estimate tracking
        frac_zero_dir = np.sum(arr_dir == 0.0) / M_realization
        frac_zero_is = np.sum(arr_is == 0.0) / M_realization
        emp_zero_dir.append(frac_zero_dir)
        emp_zero_is.append(frac_zero_is)

        # Print replica metrics
        emp_std_dir = np.std(arr_dir, ddof=1)
        emp_std_is = np.std(arr_is, ddof=1)
        pred_se_dir = np.sqrt((pL - pL ** 2) / N)
        pred_se_is = np.sqrt(th_variance(L, pL, mu_star, N))

        print(f"\nResults for N = {N}:")
        print(
            f"  Direct Sampling -> Bias: {np.mean(arr_dir) - pL:.4e} | Emp Std: {emp_std_dir:.4e} | Pred SE: {pred_se_dir:.4e} | Zeros: {frac_zero_dir:.1%}")
        print(
            f"  Imp Sampling    -> Bias: {np.mean(arr_is) - pL:.4e} | Emp Std: {emp_std_is:.4e} | Pred SE: {pred_se_is:.4e} | Zeros: {frac_zero_is:.1%}")

    return estimates_direct, estimates_is, emp_zero_dir, emp_zero_is



N_list = [10000, 100000, 1000000]
M_realization = 50

estimates_direct, estimates_is, emp_zero_dir, emp_zero_is = run_convergence_study(
    N_list, M_realization, L, mu_star, pL, base_seed=42
)

N_plot = 1000000
data_dir = estimates_direct[N_plot]
data_is = estimates_is[N_plot]
data_dir_nonzero = data_dir[data_dir > 0]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
#fig.suptitle(rf'Estimator Distributions ($N = 10^{{{int(np.log10(N_plot))}}}$)', fontsize=16)


ax1.violinplot(data_dir, positions=[1], showmeans=True)
ax1.violinplot(data_is, positions=[2], showmeans=True)

ax1.axhline(pL, color='red', linestyle='--', linewidth=2, label=rf'Exact $p_L \approx {pL:.2e}$')
ax1.set_xticks([1, 2])
ax1.set_xticklabels(['Direct\nSampling', 'Importance\nSampling'])
ax1.set_ylabel(r'Probability Estimate $\hat{p}_L$')
ax1.set_title('Linear Scale')
ax1.grid(True, linestyle='--', alpha=0.5)
ax1.legend(loc='upper right')


if len(data_dir_nonzero) > 0:
    ax2.violinplot(data_dir_nonzero, positions=[1], showmeans=True)
ax2.violinplot(data_is, positions=[2], showmeans=True)

ax2.set_yscale('log')
ax2.axhline(pL, color='red', linestyle='--', linewidth=2, label=rf'Exact $p_L \approx {pL:.2e}$')
ax2.set_xticks([1, 2])
ax2.set_xticklabels(['Direct Sampling\n(Non-zero)', 'Importance\nSampling'])
ax2.set_title('Log Scale Focus')
ax2.grid(True, which='both', linestyle='--', alpha=0.5)
ax2.legend(loc='upper right')

plt.tight_layout()
plt.savefig(os.path.join(output_dir, "Violin_plots.pdf"), dpi=300, bbox_inches='tight')
plt.show()

def Pzero_dir(N,pL):
    return (1-pL)**(N)

def Pzero_is(N,pL,L,mu):
    return (1-sp.stats.norm.sf(L-mu))**(N)


N_theory = np.logspace(4, 6, 500)

emp_zero_dir = np.array(emp_zero_dir)
emp_zero_is = np.array(emp_zero_is)


err_dir = np.sqrt(emp_zero_dir * (1 - emp_zero_dir) / M_realization)
err_is = np.sqrt(emp_zero_is * (1 - emp_zero_is) / M_realization)

fig, ax = plt.subplots(figsize=(10, 8))
ax.set_xscale('log')


ax.plot(N_theory, Pzero_dir(N_theory, pL), color='blue', linestyle='-',
        alpha=0.6, label="Theory: Direct Sampling")

ax.errorbar(N_list, emp_zero_dir, yerr=err_dir, fmt='o', color='blue',
            markeredgecolor='black', markersize=8, capsize=5, zorder=5,
            label="Empirical: Direct Sampling")


ax.plot(N_theory, Pzero_is(N_theory, pL, L, mu_star), color='red', linestyle='-',
        alpha=0.6, label="Theory: Importance Sampling")

ax.errorbar(N_list, emp_zero_is, yerr=err_is, fmt='o', color='red',
            markeredgecolor='black', markersize=8, capsize=5, zorder=5,
            label="Empirical: Importance Sampling")


ax.set_xlabel(r'Sample Size ($N$, log scale)')
ax.set_ylabel(r'Probability $\mathbb{P}(\hat{p}_L = 0)$')
ax.set_title('Zero-Estimate Probability vs. Sample Size')
ax.set_ylim(-0.05, 1.05)
ax.set_xlim(8000, 2000000)
ax.grid(True, which="both", linestyle="--", alpha=0.5)
ax.legend(loc='center right')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "Zero-Estimate-Probability-vs-Sample-Size.pdf"), dpi=300, bbox_inches='tight')
plt.show()

mu_list=[2,mu_star,7]
N_ess=1000000
ESS=[]

for mu in mu_list:
    samples=rng.normal(mu,1,N_ess)

    mask=samples>L
    weights = np.exp(-mu * samples + (mu ** 2) / 2)
    W=weights*mask

    if np.sum(W) == 0:
        ESS.append(0.0)
    else:
        num = np.sum(W) ** 2
        den = np.sum(W ** 2)
        ESS.append(num / den)

ESS = np.array(ESS)

print("ESS absolute values:")
for m, ess_val in zip(mu_list, ESS):
    print(f"  mu = {m:.2f} -> ESS = {ess_val:.1f}")

print("\nESS relative to N (Efficiency):")
for m, ess_rel in zip(mu_list, ESS / N_ess):
    print(f"  mu = {m:.2f} -> {ess_rel:.4%}")



x_plot=np.linspace(-3,11,1000)

def phi(x):

    return sp.stats.norm.pdf(x)

def g_mu(x,mu):

    return sp.stats.norm.pdf(x,mu,1)

fig, ax = plt.subplots(figsize=(10, 8))

ax.plot(x_plot,phi(x_plot),label=rf'$\phi(x)$ (Target / $\mu=0$)')

ax.plot(x_plot,g_mu(x_plot,2),label=rf'$g_{{{2}}}(x)$')

ax.plot(x_plot,g_mu(x_plot,mu_star),label=rf'$g_{{{mu_star:.2f}}}(x)$')

ax.plot(x_plot,g_mu(x_plot,7),label=rf'$g_{{{7}}}(x)$')

ax.axvspan(5,11,color='red',alpha=0.3,label=rf'Rare Event Region ($x > {L}$)')
ax.axvline(5,color='red',linestyle='--')
ax.set_xlabel('x')
ax.set_ylabel('Density')
ax.set_title('Target vs. Importance Sampling Proposals')

ax.set_ylim(bottom=0)
ax.set_xlim(-3, 11)

plt.legend()
ax.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "Target-vs-IS-proposals.pdf"), dpi=300, bbox_inches='tight')
plt.show()

N_logw = 100000
log_w = []

for mu in mu_list:
    samples_is = rng.normal(mu, 1, N_logw)

    filtered_samples = samples_is[samples_is > L]


    current_log_w = -mu * filtered_samples + (mu ** 2) / 2


    log_w.append(current_log_w)


fig, ax = plt.subplots(figsize=(10, 8))
bins = np.linspace(
    min(lw.min() for lw in log_w),
    max(lw.max() for lw in log_w),
    100
)

for mu, lw in zip(mu_list, log_w):
    ax.hist(
        lw,
        bins=bins,
        density=True,
        histtype="bar",
        edgecolor="black",
        linewidth=0.5,
        alpha=0.6,
        label=rf'$\mu={mu:.2f}$'
    )

ax.set_xlabel(r'$\log a_i$ conditional on $a_i>0$')
ax.set_ylabel(f'Probability density')
ax.set_title('Nonzero Event-Contribution Distributions')
ax.grid(True, linestyle='--', alpha=0.5)
plt.legend(loc='best')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "Log-weight-degeneracy.pdf"),
            bbox_inches='tight')

mu_range = np.linspace(3, 8, 100)
N_ess = 100000
ESS_N = []
rel_errors = []

for mu in mu_range:

    var = th_variance(L=L, pL=pL, N_trial=N_ess, mu_trial=mu)
    rel_errors.append(np.sqrt(var) / pL)


    samples = rng.normal(mu, 1, N_ess)
    mask = samples > L

    if np.sum(mask) == 0:
        ESS_N.append(0.0)
    else:

        weights = np.exp(-mu * samples[mask] + (mu ** 2) / 2)
        num = np.sum(weights) ** 2
        den = np.sum(weights ** 2)
        ESS_N.append((num / den) / N_ess)

rel_errors = np.array(rel_errors)
ESS_N = np.array(ESS_N)


mu_star_var = mu_range[np.argmin(rel_errors)]
mu_star_ess = mu_range[np.argmax(ESS_N)]


fig, ax1 = plt.subplots(figsize=(10, 8))
ax2 = ax1.twinx()


line1 = ax1.plot(mu_range, ESS_N, color='blue', label='Empirical ESS / N')
ax1.set_xlabel(r'$\mu$')
ax1.set_ylabel('ESS / N', color='blue')
ax1.tick_params(axis='y', labelcolor='blue')


line2 = ax2.plot(mu_range, rel_errors, color='red', label='Theoretical Rel. Error')
ax2.set_yscale('log')
ax2.set_ylabel('Relative Standard Error', color='red')
ax2.tick_params(axis='y', labelcolor='red')


vline1 = ax1.axvline(mu_star_var, color='red', linestyle='--', label=rf'Min Variance $\mu \approx {mu_star_var:.2f}$')
vline2 = ax1.axvline(mu_star_ess, color='blue', linestyle=':', label=rf'Max ESS $\mu \approx {mu_star_ess:.2f}$')


lines = line1 + line2 + [vline1, vline2]
labels = [l.get_label() for l in lines]
ax1.legend(lines, labels, loc='upper left')

plt.title('ESS and Theoretical RSE')
ax1.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "ESS-efficiency.pdf"), dpi=300, bbox_inches='tight')
plt.show()


N_run = 1000000
step_counts = np.arange(1, N_run + 1)

samples_dir = rng.normal(0, 1, N_run)
a_i_dir = (samples_dir > L).astype(float) # 1 if > L, else 0
running_est_dir = np.cumsum(a_i_dir) / step_counts


samples_is = rng.normal(mu_star, 1, N_run)
mask_is = samples_is > L


a_i_is = np.zeros(N_run)

weights_is = np.exp(-mu_star * samples_is[mask_is] + (mu_star**2) / 2)
a_i_is[mask_is] = weights_is

running_est_is = np.cumsum(a_i_is) / step_counts


fig, ax = plt.subplots(figsize=(10, 8))

ax.plot(step_counts, running_est_dir, color='blue', alpha=0.7, label='Direct Sampling')
ax.plot(step_counts, running_est_is, color='red', label='Importance Sampling')
ax.axhline(pL, color='black', linestyle='--', linewidth=2, label=rf'Exact $p_L \approx {pL:.2e}$')

ax.set_xscale('log')
ax.set_yscale('symlog', linthresh=1e-8)
ax.set_xlabel(r'Number of Samples ($N$)')
ax.set_ylabel(r'Running Probability Estimate $\hat{p}_L(n)$')
ax.set_title('Running Estimate Convergence')

ax.grid(True, which='both', linestyle='--', alpha=0.5)
ax.legend(loc='best')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "Convergence-running-estimate.pdf"), dpi=300, bbox_inches='tight')
plt.show()



var_direct = pL * (1 - pL) / N_trial


vrf = var_direct / variances

fig, ax = plt.subplots(figsize=(10, 8))


ax.plot(mu_trial, vrf, label=r'Variance Reduction Factor (VRF)', color='purple', linewidth=2.5)


ax.axvline(mu_star, color='red', linestyle='--', label=rf'Optimal $\mu^* \approx {mu_star:.2f}$')
ax.axvline(L, color='green', linestyle='--', label=rf'Intuitive $\mu = {L}$')

# Formatting
ax.set_yscale('log')
ax.set_xlabel(r'Shift Parameter ($\mu$)')
ax.set_ylabel('VRF (Log Scale)')
ax.set_title(r'Variance Reduction Factor vs. Proposal Shift ($\mu$)')


max_vrf = np.max(vrf)


ax.legend(loc='upper left')
ax.grid(True, which="both", ls="--", alpha=0.5)


plt.tight_layout()
plt.savefig(os.path.join(output_dir, "Variance-Reduction-Factor.pdf"), dpi=300, bbox_inches='tight')
plt.show()
















