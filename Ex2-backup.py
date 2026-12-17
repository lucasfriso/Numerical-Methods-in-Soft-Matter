def plot_nested_convergence_errorbars(N_max=10 ** 7, num_points=6, output_dir="FigEx2"):
    """
    Runs a single nested Monte Carlo simulation using cumsum to track error
    evolution, and plots the relative error with 95% CI error bars.
    """
    import numpy as np
    import matplotlib.pyplot as plt
    import os

    os.makedirs(output_dir, exist_ok=True)
    rng = np.random.default_rng(42)

    a, b, c = 3, 2, 1.4
    Vol_Q = 2 * a * 2 * b * 2 * b
    Vol_Spheres_True = (8 / 3) * np.pi * (c ** 3) - (152 / 375) * np.pi
    Vol_Omega_True = Vol_Q - Vol_Spheres_True

    N_list = np.logspace(2, int(np.log10(N_max)), num=num_points, dtype=int)

    # 1. Generate single nested sequence and evaluate hits
    x = rng.uniform(-a, a, N_max)
    y = rng.uniform(-b, b, N_max)
    z = rng.uniform(-b, b, N_max)

    dist_to_S1_sq = (x + 1) ** 2 + y ** 2 + z ** 2
    dist_to_S2_sq = (x - 1) ** 2 + y ** 2 + z ** 2
    in_omega = (dist_to_S1_sq >= c ** 2) & (dist_to_S2_sq >= c ** 2)

    # 2. Cumulative sum extracts the estimate for any subset N instantly
    cumulative_hits = np.cumsum(in_omega)

    # Extract data specifically for the N values we want to plot
    hits_N = cumulative_hits[N_list - 1]
    p_hat = hits_N / N_list
    Vol_est = Vol_Q * p_hat

    # 3. Calculate Error and Confidence Intervals
    rel_errors = (Vol_est - Vol_Omega_True) / Vol_Omega_True
    se_p = np.sqrt(p_hat * (1 - p_hat) / N_list)
    ci_bounds = 1.96 * (Vol_Q * se_p) / Vol_Omega_True

    # 4. Plotting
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
    fig, ax = plt.subplots(figsize=(10, 8))

    # Replaced envelope with error bars centered on the measured errors
    ax.errorbar(N_list, rel_errors, yerr=ci_bounds, fmt='o',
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