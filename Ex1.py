import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.optimize import curve_fit

output_dir = "FigEx1"
os.makedirs(output_dir, exist_ok=True)

plt.rcParams.update({
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage{amsfonts}",
    "font.family": "serif",
    "font.size": 16,
    "axes.labelsize": 18,
    "axes.titlesize": 18,
    "legend.fontsize": 17,
    "xtick.labelsize": 17,
    "ytick.labelsize": 17
})

master_seed = 42
rng = np.random.default_rng(master_seed)


a=2
N=100000
n_bins=100

analytical_r = 4/5 * a
analytical_r2 = 2/3 * a**2
analytical_std_r = np.sqrt(2/75 * a**2)


def sample(a, N, rng):

    u = rng.uniform(low=0, high=1, size=N)
    r = (a ** 4 * u) ** (1 / 4)

    z = rng.standard_normal((N, 4))

    z_norms = np.sum(z ** 2, axis=1, keepdims=True) ** (1 / 2)

    n = z / z_norms
    R = r[:, np.newaxis] * n

    return R, r


def error_plot(N_list, M_realization, a, true_r2, base_seed=12345):
    final_r2_list, final_sr2_list, final_ssr2_list = [], [], []

    ss = np.random.SeedSequence(base_seed)

    for N in N_list:
        r2_real = np.zeros(M_realization)
        child_seeds = ss.spawn(M_realization)

        for m in range(M_realization):
            child_rng = np.random.default_rng(child_seeds[m])
            _, r_arr = sample(a, N, child_rng)
            r2_real[m] = np.mean(r_arr ** 2)

        d2 = (r2_real - true_r2) ** 2
        rmse = np.sqrt(np.mean(d2))

        final_r2_list.append(np.mean(r2_real))
        final_sr2_list.append(rmse)
        final_ssr2_list.append(np.std(d2, ddof=1) / (2 * rmse * np.sqrt(M_realization)))

    return final_r2_list, final_sr2_list, final_ssr2_list


arr, r_arr = sample(a, N, rng)

expected_r=np.float64(np.mean(r_arr))
std_r=np.float64(np.std(r_arr))
expected_r2=np.float64(np.std(r_arr)**2+expected_r**2)
E_r_num = np.mean(r_arr)
E_r2_num = np.mean(r_arr**2)
P_r_num = np.sum(r_arr >= 0.9 * a) / len(r_arr)

print(f"Numerical E[r]: {E_r_num:.4f}")
print(f"Numerical E[r^2]: {E_r2_num:.4f}")
print(f"Numerical P(r >= 0.9a): {P_r_num:.4f}")

N_list = (np.geomspace(10,1_000_00,20,dtype=int))
M_realization = 200


r2, sr2, ssr2 = error_plot(N_list, M_realization, a,true_r2=analytical_r2, base_seed=42)

def linear(x, m, q):
    return m*x + q

logN = np.log10(N_list)
logS = np.log10(sr2)
sigma = np.array(ssr2) / (np.array(sr2) * np.log(10))

popt, pcov = curve_fit(linear, logN, logS, sigma=sigma, absolute_sigma=True)
perr = np.sqrt(np.diag(pcov))

x=np.linspace(0,2,100)
p_r=4*x**3/a**4

fig, ax = plt.subplots(figsize=(8, 5))
ax.hist(r_arr, bins=100, density=True, alpha=0.6, color='steelblue', edgecolor='black', label='Empirical Histogram')
ax.plot(x, p_r, color='darkred', linewidth=2, label=r'Analytical PDF $\rho(r)$')


ax.axvline(analytical_r, color='darkgreen', linestyle='--', linewidth=2, label=r'Analytical Mean $\mu_r$')
ax.axvspan(analytical_r - analytical_std_r, analytical_r + analytical_std_r,
           color='darkgreen', alpha=0.15, label=r'Analytical $\pm 1\sigma$')

ax.set_title('4D Hypersphere: Radial Density Distribution')
ax.set_xlabel(r'Radial distance ($r$)')
ax.set_ylabel('Probability Density')
ax.legend(loc='upper left')
ax.grid(True, linestyle=':', alpha=0.6)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "Radial-density.pdf"), dpi=300, bbox_inches='tight')
plt.show()

print(f"Analytic >9/10a {1-(9/10)**4}",f"Sampled >9/10a {np.histogram(r_arr, bins=n_bins, density=True)[0][int(9/10*n_bins):].sum()*(a/n_bins)}")



fig, ax = plt.subplots( figsize=(8, 7))
ax.hist(r_arr, bins=n_bins, density=True, cumulative=True, alpha=0.6, color='steelblue', edgecolor='black', label='Empirical CDF')
ax.plot(x, x**4/a**4, color='darkred', linewidth=2, label='Analytical CDF')
ax.set_title('Standard Radial Domain')
ax.set_xlabel(r'Radial distance ($r$)')
ax.set_ylabel('Cumulative Probability')
ax.legend()
ax.grid(True, linestyle=':', alpha=0.6)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "CDF-1.pdf"), dpi=300, bbox_inches='tight')
plt.show()

fig, ax = plt.subplots( figsize=(8, 7))
ax.hist(r_arr**4/a**4, bins=n_bins, density=True, cumulative=True, alpha=0.6, color='mediumseagreen', edgecolor='black', label='Transformed Empirical CDF')
x_cdf = np.linspace(0, 1, 100)
ax.plot(x_cdf, x_cdf, color='darkred', linewidth=2, label=r'Uniform CDF $y=x$')
ax.set_title(r'Transformed Domain $(r/a)^4 \sim U(0,1)$')
ax.set_xlabel(r'Transformed variable ($u$)')
ax.legend()
ax.grid(True, linestyle=':', alpha=0.6)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "CDF-2.pdf"), dpi=300, bbox_inches='tight')
plt.show()

fig, ax = plt.subplots(figsize=(8, 7))
colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:purple']

for i in range(4):
    ax.hist(arr[:, i], bins=n_bins, density=True, alpha=0.4, color=colors[i], edgecolor='black', label=rf'Marginal PDF of $X_{{{i+1}}}$')

ax.set_title('1D Marginal Densities of 4D Cartesian Coordinates')
ax.set_xlabel('Coordinate value ($x$)')
ax.set_ylabel('Probability Density')
ax.legend(loc='upper right')
ax.grid(True, linestyle=':', alpha=0.6)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "Sampled-pdf.pdf"), dpi=300, bbox_inches='tight')
plt.show()


print(f"slope     = {popt[0]:.3f} ± {perr[0]:.3f}   (expected -0.5)")
print(f"intercept = {popt[1]:.3f} ± {perr[1]:.3f}")

xplot = np.linspace(1,10**5,10**5)
yplot = a**2/np.sqrt(18)*xplot**(-1/2)
yfit = 10**popt[1] * xplot**popt[0]


fig, ax = plt.subplots(figsize=(8, 7))


ax.errorbar(N_list, sr2, yerr=ssr2, fmt="o", color='blue', capsize=4,markersize=2,
            markeredgecolor='black', label="Empirical RMSE w/ $1\sigma$ err")

ax.plot(xplot, yplot, ls="solid", color='green', linewidth=2,
        label=r"Theoretical Rate $\mathcal{O}(N^{-1/2})$")

ax.plot(xplot, yfit, ls="--", color='red', linewidth=2,
        label=rf"Empirical Fit: $y \propto N^{{{popt[0]:.3f}}}$")

ax.set_xscale("log")
ax.set_yscale("log")
ax.set_title(r'Monte Carlo Convergence: Estimator of $\mathbb{E}[r^2]$')
ax.set_xlabel(r'Number of Samples ($N$)')
ax.set_ylabel('Root Mean Square Error (RMSE)')

ax.set_xlim(N_list[0] * 0.8, N_list[-1] * 1.2)

ax.grid(True, which="both", linestyle="--", alpha=0.5)
plt.legend(loc='upper right')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "fit.pdf"), dpi=300, bbox_inches='tight')
plt.show()


