W = 250
rows = []

for key, data in retained.items():
    N, mode, shape, repeat = key

    if mode not in ("pivot", "mixed"):
        continue

    for observable in ("rg2", "re2"):
        values = data[observable]
        M = len(values)

        curve = acf_results[(*key, observable)]["tau_curve"]

        if W >= len(curve):
            raise ValueError(f"Integration window unavailable for {key}")

        tau = float(curve[W])
        observable_variance = float(values.var(ddof=1))

        # A nonpositive estimate cannot supply a variance correction.
        if np.isfinite(tau) and tau > 0:
            variance_mean = 2 * tau * observable_variance / M
            standard_error = np.sqrt(variance_mean)
            effective_samples = M / (2 * tau)
            status = "provisional"
        else:
            variance_mean = np.nan
            standard_error = np.nan
            effective_samples = np.nan
            status = "invalid_tau"

        rows.append({
            "N": N,
            "mode": mode,
            "initial_shape": shape,
            "repeat": repeat,
            "observable": observable,
            "burnin": burnin_common[(N, mode)],
            "n_retained": M,
            "W": W,
            "mean": values.mean(),
            "observable_variance": observable_variance,
            "tau_int": tau,
            "variance_mean": variance_mean,
            "standard_error": standard_error,
            "effective_samples": effective_samples,
            "tau_W200": float(curve[200]),
            "tau_W300": float(curve[300]),
            "status": status,
        })

per_run = pd.DataFrame(rows)
per_run.to_csv(save_dir / "results_per_run_W250.csv", index=False)

summary_rows = []

group_columns = ["N", "mode", "initial_shape", "observable"]

for group_key, group in per_run.groupby(group_columns):
    N, mode, shape, observable = group_key
    R = len(group)

    run_means = group["mean"].to_numpy()
    run_variances = group["variance_mean"].to_numpy()

    summary_rows.append({
        "N": N,
        "mode": mode,
        "initial_shape": shape,
        "observable": observable,
        "n_repeats": R,
        "mean": run_means.mean(),
        "se_from_autocorrelation": np.sqrt(run_variances.sum()) / R,
        "se_from_repeats": (
            run_means.std(ddof=1) / np.sqrt(R)
            if R > 1 else np.nan
        ),
        "mean_tau_int": group["tau_int"].mean(),
        "all_tau_positive": bool(
            (group["status"] == "provisional").all()
        ),
    })

summary = pd.DataFrame(summary_rows)
summary.to_csv(save_dir / "results_combined_W250.csv", index=False)

selection = summary[
    (summary["N"] == 32)
    & (summary["observable"] == "rg2")
]

print(selection.to_string(index=False, float_format="%.4f"))


assessment = per_run.copy()

statuses = []
reasons = []
sensitivities = []

for _, row in assessment.iterrows():
    taus = np.array([
        row["tau_W200"],
        row["tau_int"],       # W = 250
        row["tau_W300"],
    ], dtype=float)

    problems = []
    sensitivity = np.nan

    if not np.all(np.isfinite(taus)) or np.any(taus <= 0):
        problems.append("nonpositive or nonfinite integral")
    else:
        # SE is proportional to sqrt(tau), with all other factors fixed.
        sensitivity = np.max(
            np.abs(np.sqrt(taus / taus[1]) - 1)
        )

        if sensitivity > 0.10:
            problems.append("window-sensitive error")

        if row["n_retained"] < 50 * taus.max():
            problems.append("trajectory short relative to tau")

    statuses.append(
        "supported_provisionally" if not problems else "unresolved"
    )
    reasons.append("; ".join(problems))
    sensitivities.append(sensitivity)

assessment["assessment"] = statuses
assessment["reason"] = reasons
assessment["max_relative_SE_change"] = sensitivities

group_columns = ["N", "mode", "initial_shape", "observable"]

case_status = (
    assessment.groupby(group_columns)
    .agg(
        n_runs=("repeat", "size"),
        n_supported=(
            "assessment",
            lambda values: (values == "supported_provisionally").sum(),
        ),
        largest_SE_change=("max_relative_SE_change", "max"),
    )
    .reset_index()
)

case_status["assessment"] = np.where(
    case_status["n_supported"] == case_status["n_runs"],
    "supported_provisionally",
    "inspect_flagged_runs",
)
flagged = assessment[
    assessment["assessment"] == "unresolved"
]

print(flagged[
    [
        "N", "mode", "initial_shape", "repeat", "observable",
        "tau_W200", "tau_int", "tau_W300",
        "n_retained", "reason",
    ]
].to_string(index=False))

assessment.to_csv(save_dir / "tau_assessment_per_run.csv", index=False)
case_status.to_csv(save_dir / "tau_assessment_by_case.csv", index=False)


cases = [
    (16, "mixed", "straight", "re2"),
    (32, "mixed", "compact", "re2"),
]

fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)

for column, (N, mode, shape, observable) in enumerate(cases):
    ax_rho = axes[0, column]
    ax_tau = axes[1, column]

    for repeat in range(4):
        result = acf_results[(N, mode, shape, repeat, observable)]
        mask = result["lag"] <= 400
        color = f"C{repeat}"

        ax_rho.plot(
            result["lag"][mask],
            result["rho"][mask],
            color=color,
            label=f"Run {repeat}",
        )

        ax_tau.plot(
            result["lag"][mask],
            result["tau_curve"][mask],
            color=color,
            label=f"Run {repeat}",
        )

    ax_rho.axhline(0, color="black", linewidth=0.8)
    ax_rho.set_title(f"N={N}, {mode}, {shape}, {observable}")
    ax_rho.set_ylabel(r"$\widehat{\rho}(k)$")

    for W in (200, 250, 300):
        ax_tau.axvline(
            W,
            color="gray",
            linestyle="--",
            linewidth=0.8,
        )

    ax_tau.set_xlabel("Lag / integration upper limit (sweeps)")
    ax_tau.set_ylabel(r"$\widehat{\tau}_{\rm int}(W)$")
    ax_tau.legend(fontsize=9)

    ax_rho.grid(alpha=0.2)
    ax_tau.grid(alpha=0.2)

fig.tight_layout()
plt.show()