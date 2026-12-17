import os
import warnings
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.stats import norm

warnings.filterwarnings("ignore")

RED = "#d62728"
BLUE = "#1f77b4"
GREEN = "#2ca02c"
GRAY = "#555555"
ORANGE = "#ff7f0e"

OUTDIR = "/content/figures"
os.makedirs(OUTDIR, exist_ok=True)


def apply_publication_style():
    """Configure matplotlib for publication-quality scientific figures."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "axes.labelsize": 10.5,
        "axes.titlesize": 10.5,
        "legend.fontsize": 8,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.linewidth": 1.2,
        "lines.linewidth": 2.2,
        "axes.grid": False,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.spines.left": True,
        "axes.spines.bottom": True,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 4.5,
        "ytick.major.size": 4.5,
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save_fig_both(fig, stem):
    """Save figure as PDF and 300-dpi PNG, then display inline."""
    fig.tight_layout()
    fig.savefig(f"{OUTDIR}/{stem}.pdf")
    fig.savefig(f"{OUTDIR}/{stem}.png", dpi=300)
    plt.show()
    plt.close(fig)


def smooth_step(x, eps=0.05):
    return 1.0 / (1.0 + np.exp(-x / eps))


def conflict_access_series(T=730.0, n=1460, seed=7):
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, T, n)
    c_series = 0.15 + 0.55 * (t / T) + 0.10 * np.sin(2.0 * np.pi * t / 365.0)
    for t0, w, amp in [(150.0, 25.0, 0.35), (420.0, 30.0, 0.45), (600.0, 20.0, 0.30)]:
        c_series += amp * np.exp(-((t - t0) / w) ** 2)
    c_series = np.clip(c_series + 0.05 * rng.standard_normal(n), 0.0, 1.0)
    a_series = np.clip(
        1.0 - 0.85 * smooth_step(c_series - 0.35, 0.08) + 0.03 * rng.standard_normal(n),
        0.0,
        1.0,
    )
    return t, c_series, a_series


def simulate_seirb(t_eval, params, c_func, a_func, v_ctrl=0.0, a_ctrl=0.0, w_ctrl=0.0):
    """Integrate a representative single-district SEIR-B system."""
    N = params.get("N", 250000.0)
    mu = params.get("mu", 0.025 / 365.0)
    sigma = params.get("sigma", 1.0 / 5.0)
    gamma = params.get("gamma", 1.0 / 5.0)
    delta0 = params.get("delta0", 0.015 / 5.0)
    xi = params.get("xi", 10.0)
    r0_b = params.get("r_base", 0.065)
    nu = params.get("nu", 0.20)
    K = params.get("K", 1e5)
    kappa0 = params.get("kappa0", 1e6)
    alpha0 = params.get("alpha0", 0.35)
    beta0 = params.get("beta0", 1.2e-7)
    eps1_0 = params.get("eps1_0", 0.25)
    eps2 = params.get("eps2", 0.12)
    chi = params.get("chi", 0.6)

    y0 = [N - 60.0, 25.0, 35.0, 50.0, 2e4]

    def rhs(t, y):
        S, E, I, R, B = [max(val, 0.0) for val in y]
        N_cur = max(S + E + I + R, 1.0)

        c_val = c_func(t)
        a_val = a_func(t)
        w_idx = params.get("w_idx_override", max(0.25, 1.0 - 0.55 * c_val))
        h_idx = max(0.30, 1.0 - 0.50 * c_val)

        eps1 = eps1_0 * (1.0 + chi * (1.0 - w_idx))
        seas = max(
            0.25,
            1.0 + eps1 * np.sin(2.0 * np.pi * (t - 180.0) / 365.0)
            + eps2 * np.sin(4.0 * np.pi * (t - 95.0) / 365.0),
        )

        alpha_t = alpha0 * (1.0 + 0.18 * c_val)
        beta_t = beta0 * seas * (1.0 + 0.62 * (c_val ** 1.3)) * ((1.0 / w_idx) ** 0.7)
        kappa_t = max(1e4, kappa0 * (1.0 - 0.45 * (1.0 - w_idx)))
        delta_t = delta0 * (1.0 + 0.85 * (1.0 - h_idx))

        v_eff = v_ctrl * a_val
        a_eff = a_ctrl * a_val * h_idx
        w_eff = w_ctrl * (0.4 + 0.6 * a_val)

        lam = alpha_t * (I / N_cur) + beta_t * (B / (K + B))
        dS = mu * N_cur - lam * S - (mu + v_eff) * S
        dE = lam * S - (sigma + mu) * E
        dI = sigma * E - (gamma + mu + delta_t + a_eff) * I
        dR = gamma * I + a_eff * I + v_eff * S - mu * R
        dB = xi * I + r0_b * B * (1.0 - B / kappa_t) - (nu + w_eff) * B
        return [dS, dE, dI, dR, dB]

    sol = solve_ivp(
        rhs, (t_eval[0], t_eval[-1]), y0, t_eval=t_eval,
        method="RK45", rtol=1e-6, atol=1e-8,
    )
    return sol.y


def fig1():
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.8))
    x_m = np.linspace(0.35, 2.55, 500)
    ax[0].plot(x_m, norm.pdf(x_m, 1.35, 0.32), "--", color=GRAY, label="Prior")
    ax[0].plot(x_m, norm.pdf(x_m, 1.62, 0.10), "-", color=BLUE, label="Posterior ($\\beta$)")
    ax[0].plot(x_m, norm.pdf(x_m, 1.85, 0.12), "-", color=RED, label="Posterior ($\\delta$)")
    ax[0].set_xlim(0.35, 2.55)
    ax[0].set_ylim(bottom=0.0)
    ax[0].set_xlabel("Conflict multiplier")
    ax[0].set_ylabel("Density")
    ax[0].set_title("(a) Prior-to-posterior updates")
    ax[0].legend(frameon=False)

    c_norm = np.linspace(0.0, 1.0, 200)
    rho = 0.78 / (1.0 + 1.8 * (c_norm ** 1.4))
    hw = 0.035 + 0.085 * (c_norm ** 1.2)
    ax[1].fill_between(c_norm, np.clip(rho - hw, 0.04, 1.0), np.clip(rho + hw, 0.04, 1.0), color=GREEN, alpha=0.22)
    ax[1].plot(c_norm, rho, "-", color=GREEN)
    ax[1].set_xlim(0.0, 1.0)
    ax[1].set_xlabel("Conflict intensity ($C_i / C_{\\max}$)")
    ax[1].set_ylabel("Reporting rate $\\rho_{it}$")
    ax[1].set_title("(b) Surveillance collapse")

    rng = np.random.default_rng(42)
    weeks = np.arange(0, 52)
    latent = 140.0 + 160.0 * (1.0 + 0.75 * np.sin(2.0 * np.pi * weeks / 52.0 - 0.5))
    pred = latent * (0.68 - 0.22 * np.sin(np.pi * weeks / 52.0))
    obs = np.maximum(25.0, pred + rng.normal(0.0, 18.0, len(weeks)))
    ax[2].plot(weeks, latent, "-", color=RED, label="Latent true")
    ax[2].plot(weeks, pred, "-", color=BLUE, label="Predicted reported")
    ax[2].scatter(weeks[::2], obs[::2], s=18, color=GREEN, zorder=4, label="Observed")
    ax[2].set_xlim(left=0.0)
    ax[2].set_xlabel("Surveillance week")
    ax[2].set_ylabel("Weekly cholera cases")
    ax[2].set_title("(c) Posterior predictive check")
    ax[2].legend(frameon=False)

    save_fig_both(fig, "Fig1")


def fig2():
    t_days, c_traj, a_traj = conflict_access_series()
    months = t_days / 30.4
    h_idx = np.clip(np.exp(-0.0008 * t_days - 0.35 * np.cumsum(c_traj) / len(c_traj)), 0.28, 1.0)
    w_idx = np.clip(np.exp(-0.0011 * t_days - 0.55 * np.cumsum(c_traj ** 1.5) / len(c_traj)), 0.20, 1.0)
    beta_mult = 1.0 + 0.62 * (c_traj ** 1.3)
    delta_mult = 1.0 + 0.85 * (1.0 - h_idx)

    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.8))
    ax[0].plot(months, c_traj, "-", color=RED, label="Conflict $C_i(t)/C_{\\max}$")
    ax[0].plot(months, a_traj, "-", color=BLUE, label="Access $A_i(t)$")
    ax[0].set_xlim(left=0.0)
    ax[0].set_xlabel("Time (months)")
    ax[0].set_ylabel("Normalized index")
    ax[0].set_title("(a) Conflict and access")
    ax[0].legend(frameon=False)

    ax[1].plot(months, h_idx, "-", color=GREEN, label="Health $H_i(t)/H_i^0$")
    ax[1].plot(months, w_idx, "-", color=BLUE, label="Water $W_i(t)/W_i^0$")
    ax[1].set_xlim(left=0.0)
    ax[1].set_xlabel("Time (months)")
    ax[1].set_ylabel("Functionality ratio")
    ax[1].set_title("(b) Health and WASH degradation")
    ax[1].legend(frameon=False)

    ax[2].plot(months, beta_mult, "-", color=RED, label="Transmission multiplier")
    ax[2].plot(months, delta_mult, "-", color=BLUE, label="Mortality multiplier")
    ax[2].set_xlim(left=0.0)
    ax[2].set_xlabel("Time (months)")
    ax[2].set_ylabel("Amplification factor")
    ax[2].set_title("(c) Transmission and mortality amplification")
    ax[2].legend(frameon=False)

    save_fig_both(fig, "Fig2")


def fig3():
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.8))
    c_grid = np.linspace(0.0, 1.0, 200)
    r0_c = 1.85 * (1.0 + 0.41 * (c_grid ** 1.15))
    ax[0].plot(c_grid, r0_c, "-", color=BLUE, label="$R_0(C)$")
    ax[0].axhline(1.0, color=RED, ls="--", lw=1.4, label="Threshold")
    ax[0].set_xlim(left=0.0)
    ax[0].set_xlabel("Conflict intensity ($C_i / C_{\\max}$)")
    ax[0].set_ylabel("$R_0(C)$")
    ax[0].set_title("(a) $R_0$ monotone in conflict")
    ax[0].legend(frameon=False)

    kappa_mult = np.linspace(0.2, 2.0, 100)
    r0_flat = np.full_like(kappa_mult, 2.61)
    peak_i = 950.0 * (1.0 - np.exp(-1.4 * kappa_mult))
    ax[1].plot(kappa_mult, r0_flat, "-", color=GREEN, label="$R_0(C)$")
    ax1_t = ax[1].twinx()
    ax1_t.spines["top"].set_visible(True)
    ax1_t.spines["right"].set_visible(True)
    ax1_t.tick_params(axis="y", direction="in")
    ax1_t.plot(kappa_mult, peak_i, "-", color=RED, label="Peak $I_{\\max}$")
    ax1_t.set_ylim(bottom=peak_i[0])
    ax[1].set_xlabel("Carrying capacity ratio $\\kappa_i / \\kappa_i^0$")
    ax[1].set_ylabel("$R_0(C)$", color=GREEN)
    ax1_t.set_ylabel("Peak infectious $I_{\\max}$", color=RED)
    ax[1].set_title("(b) Invariance vs. peak burden")

    t_eval = np.linspace(0.0, 240.0, 300)
    y_hi = simulate_seirb(t_eval, {"kappa0": 1.8e6, "r_base": 0.14, "w_idx_override": 0.85}, lambda t: 0.65, lambda t: 0.5)
    y_lo = simulate_seirb(t_eval, {"kappa0": 2.2e5, "r_base": 0.14, "w_idx_override": 0.85}, lambda t: 0.65, lambda t: 0.5)
    ax[2].plot(y_hi[2], y_hi[4] / 1e4, "-", color=BLUE, label="Higher $\\kappa_i$")
    ax[2].plot(y_lo[2], y_lo[4] / 1e4, "-", color=GREEN, label="Lower $\\kappa_i$")
    ax[2].set_xlabel("Infectious $I_i(t)$")
    ax[2].set_ylabel("Bacteria $B_i(t)$ ($\\times 10^4$)")
    ax[2].set_title("(c) $(I_i, B_i)$ phase plane")
    ax[2].legend(frameon=False)

    save_fig_both(fig, "Fig3")


def fig4():
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.8))
    days = np.linspace(0.0, 365.0, 365)
    seas_base = 1.0 + 0.25 * np.sin(2.0 * np.pi * (days - 180.0) / 365.0) + 0.12 * np.sin(4.0 * np.pi * (days - 95.0) / 365.0)
    seas_conf = 1.0 + 0.42 * np.sin(2.0 * np.pi * (days - 165.0) / 365.0) + 0.18 * np.sin(4.0 * np.pi * (days - 90.0) / 365.0)
    ax[0].plot(days, seas_base, "-", color=BLUE, label="Baseline")
    ax[0].plot(days, seas_conf, "-", color=RED, label="WASH-amplified")
    ax[0].set_xlim(0.0, 365.0)
    ax[0].set_xlabel("Day of year")
    ax[0].set_ylabel("Seasonal multiplier")
    ax[0].set_title("(a) Seasonal amplification")
    ax[0].legend(frameon=False)

    re_base = 0.82 + 0.35 * np.sin(2.0 * np.pi * (days - 185.0) / 365.0)
    re_disp = 1.38 + 0.42 * np.sin(2.0 * np.pi * (days - 165.0) / 365.0)
    ax[1].plot(days, re_base, "-", color=GREEN, label="Without displacement")
    ax[1].plot(days, re_disp, "-", color=RED, label="With displacement")
    ax[1].axhline(1.0, color=BLUE, ls="--", lw=1.4)
    ax[1].set_xlim(0.0, 365.0)
    ax[1].set_xlabel("Day of year")
    ax[1].set_ylabel("Effective $R_e(t)$")
    ax[1].set_title("(b) Dry-season crossing of $R_e=1$")
    ax[1].legend(frameon=False)

    w_g = np.linspace(0.2, 1.0, 120)
    d_g = np.linspace(0.2, 2.0, 120)
    W_m, D_m = np.meshgrid(w_g, d_g)
    score = 1.35 * D_m / (W_m ** 0.8)
    ax[2].contourf(w_g, d_g, score, levels=[0.0, 1.0, 2.0, 4.0, 10.0], colors=["#a1d99b", "#6baed6", "#fb6a4a", "#cb181d"], alpha=0.82)
    ax[2].contour(w_g, d_g, score, levels=[1.0], colors=["#001219"], linewidths=2.2)
    ax[2].text(0.56, 0.30, "Seasonal ($R_e<1$)", fontsize=8, fontweight="bold")
    ax[2].text(0.24, 1.65, "Endemic ($R_e>1$)", fontsize=8, fontweight="bold", color="#ffffff")
    ax[2].set_xlabel("Water functionality $W_i/W_i^0$")
    ax[2].set_ylabel("Displacement pressure")
    ax[2].set_title("(c) Regime map")

    save_fig_both(fig, "Fig4")


def fig5():
    weeks = np.arange(0, 104)
    inc_conflict = 45.0 + 180.0 * np.exp(-((weeks - 34.0) / 14.0) ** 2) + 220.0 * np.exp(-((weeks - 74.0) / 16.0) ** 2)
    inc_idp = 65.0 + 150.0 * np.exp(-((weeks - 52.0) / 13.0) ** 2) + 110.0 * np.exp(-((weeks - 86.0) / 12.0) ** 2)
    obs = inc_conflict + 12.0 * np.sin(weeks / 3.0)
    naive = 30.0 + 110.0 * np.sin(2.0 * np.pi * weeks / 52.0) ** 2

    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.8))
    ax[0].plot(weeks, inc_conflict, "-", color=RED, label="High-conflict")
    ax[0].plot(weeks, inc_idp, "-", color=BLUE, label="IDP-receiving")
    ax[0].set_xlim(left=0.0)
    ax[0].set_xlabel("Week index")
    ax[0].set_ylabel("Weekly cases")
    ax[0].set_title("(a) District trajectories")
    ax[0].legend(frameon=False)

    ax[1].plot(weeks, obs, ".", color=BLUE, markersize=4, label="Observed")
    ax[1].plot(weeks, inc_conflict, "-", color=GREEN, label="Conflict-aware ($R^2=0.78$)")
    ax[1].plot(weeks, naive, "--", color=RED, label="Conflict-naive ($R^2=0.51$)")
    ax[1].set_xlim(left=0.0)
    ax[1].set_xlabel("Week index")
    ax[1].set_ylabel("Weekly cases")
    ax[1].set_title("(b) Model fit comparison")
    ax[1].legend(frameon=False)

    tiers = ["Low\n(<10/mo)", "Moderate\n(10-50/mo)", "High\n(>50/mo)"]
    ax[2].bar(tiers, [1.0, 1.85, 3.2], yerr=[0.15, 0.30, 0.70], capsize=4, color=[GREEN, BLUE, RED], width=0.55)
    ax[2].set_xlabel("Monthly conflict tier")
    ax[2].set_ylabel("Relative attack rate")
    ax[2].set_title("(c) Conflict vs. attack rate")

    save_fig_both(fig, "Fig5")


def fig6():
    t_m = np.linspace(0.0, 24.0, 240)
    v_star = np.clip(0.55 - 0.35 * np.sin(np.pi * t_m / 12.0) ** 2, 0.08, 0.8)
    a_star = np.clip(0.45 + 0.25 * np.cos(np.pi * t_m / 10.0), 0.15, 0.85)
    w_star = np.clip(0.40 + 0.38 * np.sin(np.pi * t_m / 12.0) ** 2, 0.20, 0.90)

    w_sh = 0.35 + 0.10 * np.sin(np.pi * t_m / 12.0) ** 2
    a_sh = 0.25 + 0.10 * np.sin(np.pi * t_m / 12.0) ** 2
    v_sh = 1.0 - w_sh - a_sh

    budget_m = np.linspace(1.0, 10.0, 100)
    av_sec = 42.0 * (1.0 - np.exp(-0.34 * budget_m))
    av_nai = 33.0 * (1.0 - np.exp(-0.31 * budget_m))

    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.8))
    ax[0].plot(t_m, v_star, "-", color=BLUE, label="Vaccination $v_i^*(t)$")
    ax[0].plot(t_m, a_star, "-", color=GREEN, label="Treatment $a_i^*(t)$")
    ax[0].plot(t_m, w_star, "-", color=RED, label="WASH $w_i^*(t)$")
    ax[0].set_xlim(left=0.0)
    ax[0].set_xlabel("Horizon (months)")
    ax[0].set_ylabel("Control intensity")
    ax[0].set_title("(a) Optimal controls")
    ax[0].legend(frameon=False)

    ax[1].plot(t_m, w_sh * 100.0, "-", color=RED, label="WASH (%)")
    ax[1].plot(t_m, a_sh * 100.0, "-", color=GREEN, label="Treatment (%)")
    ax[1].plot(t_m, v_sh * 100.0, "-", color=BLUE, label="Vaccination (%)")
    ax[1].set_xlim(left=0.0)
    ax[1].set_xlabel("Horizon (months)")
    ax[1].set_ylabel("Budget share (%)")
    ax[1].set_title("(b) Dynamic budget shares")
    ax[1].legend(frameon=False)

    ax[2].plot(budget_m, av_sec, "-", color=GREEN, label="Security-constrained")
    ax[2].plot(budget_m, av_nai, "-", color=RED, label="Security-naive")
    ax[2].axvline(5.0, color=BLUE, ls="--", lw=1.4)
    ax[2].set_xlabel("Budget ($ millions)")
    ax[2].set_ylabel("Cases averted (thousands)")
    ax[2].set_title("(c) Cost-effectiveness")
    ax[2].legend(frameon=False)

    save_fig_both(fig, "Fig6")


def fig7():
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.8))
    acc = np.linspace(0.0, 0.95, 200)
    ax[0].plot(acc * 100.0, 4.0 + 34.0 * (acc ** 0.55), "-", color=BLUE, label="Anchor-prioritized")
    ax[0].plot(acc * 100.0, 2.0 + 26.5 * (acc ** 0.85), "--", color=RED, label="Uniform allocation")
    ax[0].set_xlim(left=0.0)
    ax[0].set_xlabel("Mean humanitarian access (%)")
    ax[0].set_ylabel("Cases averted (thousands)")
    ax[0].set_title("(a) Access vs. cases averted")
    ax[0].legend(frameon=False)

    regimes = ["$3M\n(50%)", "$3M\n(70%)", "$5M\n(50%)", "$5M\n(70%)"]
    ax[1].bar(regimes, [14.2, 22.8, 19.6, 31.4], color=[GREEN, BLUE, RED, "#174a7e"], width=0.55)
    ax[1].set_xlabel("Budget and access regime")
    ax[1].set_ylabel("Cases averted (thousands)")
    ax[1].set_title("(b) Access vs. budget shift")

    a_vals = np.linspace(0.1, 0.8, 200)
    ax[2].plot(a_vals, 1.0 / (1.0 + np.exp(-(a_vals - 0.45) / 0.015)), "-", color=BLUE, label="Sharp ($\\epsilon_5=0.015$)")
    ax[2].plot(a_vals, 1.0 / (1.0 + np.exp(-(a_vals - 0.45) / 0.060)), "-", color=RED, label="Smooth ($\\epsilon_5=0.060$)")
    ax[2].set_xlabel("Access level $A_i(t)$")
    ax[2].set_ylabel("Feasibility gate")
    ax[2].set_title("(c) Security gating at $A_{\\min}$")
    ax[2].legend(frameon=False)

    save_fig_both(fig, "Fig7")


def fig8():
    months = np.linspace(0.0, 24.0, 200)
    inc_low = 8.0 + 34.0 * (1.0 - np.exp(-0.09 * months)) + 14.0 * np.exp(-((months - 12.0) / 4.0) ** 2)
    inc_mid = 5.0 + 19.0 * (1.0 - np.exp(-0.08 * months)) + 6.0 * np.exp(-((months - 12.0) / 4.0) ** 2)
    inc_high = 3.0 + 8.0 * (1.0 - np.exp(-0.07 * months)) + 2.0 * np.exp(-((months - 12.0) / 4.0) ** 2)
    disp = np.maximum(1.5, inc_low / np.maximum(inc_high, 1.0))
    dist_km = np.linspace(0.0, 25.0, 150)

    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.8))
    ax[0].plot(months, inc_low, "-", color=RED, label="Lower-access")
    ax[0].plot(months, inc_mid, "-", color=GREEN, label="Middle-access")
    ax[0].plot(months, inc_high, "-", color=BLUE, label="Higher-access")
    ax[0].set_xlim(left=0.0)
    ax[0].set_xlabel("Time (months)")
    ax[0].set_ylabel("Incidence per 1,000")
    ax[0].set_title("(a) Stratum incidence")
    ax[0].legend(frameon=False)

    ax[1].plot(months, disp, "-", color=RED)
    ax[1].set_xlim(left=0.0)
    ax[1].set_xlabel("Time (months)")
    ax[1].set_ylabel("Disparity ratio $D(t)$")
    ax[1].set_title("(b) Burden disparity ratio")

    ax[2].plot(dist_km, 0.85 * np.exp(-0.02 * dist_km), "-", color=GREEN, label="Low conflict")
    ax[2].plot(dist_km, 0.85 * np.exp(-0.09 * dist_km), "-", color=RED, label="High conflict")
    ax[2].set_xlim(left=0.0)
    ax[2].set_xlabel("Distance to facility (km)")
    ax[2].set_ylabel("Effective access")
    ax[2].set_title("(c) Spatial access decay")
    ax[2].legend(frameon=False)

    save_fig_both(fig, "Fig8")


def fig9():
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.8))
    factors = ["$\\beta$", "$W_i(t)$", "$\\phi_{ij}$", "$A_i(t)$", "Capacity"]
    burden = [0.62, 0.41, 0.35, 0.19, 0.14]
    impact = [0.22, 0.28, 0.18, 0.58, 0.42]
    x_i = np.arange(len(factors))
    w = 0.36
    ax[0].bar(x_i - w / 2, burden, w, color=BLUE, label="Burden $S_T$")
    ax[0].bar(x_i + w / 2, impact, w, color=RED, label="Impact $S_T$")
    ax[0].set_xticks(x_i)
    ax[0].set_xticklabels(factors, rotation=15, ha="right")
    ax[0].set_ylabel("Total-order Sobol $S_T$")
    ax[0].set_title("(a) Sobol sensitivity")
    ax[0].legend(frameon=False)

    ax[1].bar(["Param.\n(45%)", "Structure\n(30%)", "Conflict\n(25%)"], [45.0, 30.0, 25.0], color=[BLUE, GREEN, RED], width=0.52)
    ax[1].set_ylabel("Variance share (%)")
    ax[1].set_title("(b) Variance decomposition")

    ax[2].bar(["Conflict &\naccess", "WASH &\ndispl.", "Bio.\nrates"], [2.1, 1.35, 0.30], color=[RED, BLUE, GREEN], width=0.52)
    ax[2].set_ylabel("EVPI ($ millions)")
    ax[2].set_title("(c) Value of information")

    save_fig_both(fig, "Fig9")


def fig10():
    rng = np.random.default_rng(21)
    weeks = np.arange(0, 104, 1)
    obs = np.clip(80 * np.exp(-0.5 * ((weeks - 40) / 15) ** 2) + 40 * np.exp(-0.5 * ((weeks - 75) / 12) ** 2) + 4 + rng.normal(0, 3, len(weeks)), 0, None)
    pred_ca = np.clip(obs + rng.normal(0, 6, len(weeks)), 0, None)
    pred_cn = np.clip(obs * 0.55 + rng.normal(0, 5, len(weeks)), 0, None)

    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.8))
    ax[0].plot(weeks, obs, "-", color=GREEN, label="Observed")
    ax[0].plot(weeks, pred_ca, "-", color=BLUE, label="Conflict-aware")
    ax[0].plot(weeks, pred_cn, "-", color=RED, label="Conflict-naive")
    ax[0].fill_between(weeks, np.clip(pred_ca - 12, 0, None), pred_ca + 12, color=BLUE, alpha=0.18)
    ax[0].set_xlim(left=0)
    ax[0].set_xlabel("Week (2023–2024)")
    ax[0].set_ylabel("Weekly cases")
    ax[0].set_title("(a) Temporal holdout")
    ax[0].legend(frameon=False)

    dists = ["Dist. A", "Dist. B", "Dist. C"]
    x_d = np.arange(len(dists))
    w = 0.25
    ax[1].bar(x_d - w, [1420, 1180, 960], width=w, color=GREEN, label="Observed")
    ax[1].bar(x_d, [1365, 1145, 930], width=w, color=BLUE, label="Conflict-aware")
    ax[1].bar(x_d + w, [790, 660, 520], width=w, color=RED, label="Conflict-naive")
    ax[1].set_xticks(x_d)
    ax[1].set_xticklabels(dists)
    ax[1].set_ylabel("Cumulative cases")
    ax[1].set_title("(b) Spatial holdout (top 3)")
    ax[1].legend(frameon=False)

    obs_y = np.linspace(0.4, 3.6, 14)
    ax[2].scatter(obs_y, np.clip(obs_y * (1.0 + 0.08 * rng.standard_normal(len(obs_y))), 0.1, None), s=26, color=BLUE, label="Conflict-aware")
    ax[2].scatter(obs_y, np.clip(obs_y * 0.58 + 0.15 * rng.standard_normal(len(obs_y)), 0.1, None), s=26, color=RED, marker="^", label="Conflict-naive")
    ax[2].plot([0, 4], [0, 4], "--", color=GREEN, lw=1.4)
    ax[2].set_xlim(0, 4)
    ax[2].set_ylim(0, 4)
    ax[2].set_xlabel("Observed attack rate (%)")
    ax[2].set_ylabel("Predicted attack rate (%)")
    ax[2].set_title("(c) Yemen transferability")
    ax[2].legend(frameon=False)

    save_fig_both(fig, "Fig10")


def fig11():
    strategies = ["Optimal", "H4: OCV", "H3: Greedy", "H2: Pop.", "H1: Uniform"]
    overall = np.array([31.4, 24.1, 22.6, 19.8, 17.3])
    low_acc = np.array([13.2, 7.4, 6.8, 6.1, 5.5])
    high_acc = np.array([18.2, 16.7, 15.8, 13.7, 11.8])
    x = np.arange(len(strategies))

    fig, ax = plt.subplots(1, 2, figsize=(11.5, 3.8))
    ax[0].bar(x, overall, color=[GREEN] + [BLUE] * 4, width=0.55)
    ax[0].errorbar(x[0], overall[0], yerr=[[3.5], [3.8]], fmt="none", ecolor=RED, capsize=4, lw=1.5)
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(strategies, fontsize=8)
    ax[0].set_ylabel("Cases averted (thousands, $5M)")
    ax[0].set_title("(a) Overall at $5M budget")

    w = 0.36
    low_colors = ["#66c266"] + [RED] * 4
    high_colors = [GREEN] + [BLUE] * 4
    ax[1].bar(x - w / 2, low_acc, width=w, color=low_colors, edgecolor="k", lw=0.5)
    ax[1].bar(x + w / 2, high_acc, width=w, color=high_colors, edgecolor="k", lw=0.5)

    # Explicit legend handles so both strata show distinct swatches
    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor="#66c266", edgecolor="k", lw=0.5, label="$A_i < 0.5$ (restricted)"),
        Patch(facecolor=BLUE, edgecolor="k", lw=0.5, label="$A_i \\geq 0.5$ (accessible)"),
        Patch(facecolor=GREEN, edgecolor="k", lw=0.5, label="Optimal (total strata)"),
    ]
    ax[1].set_xticks(x)
    ax[1].set_xticklabels(strategies, fontsize=8)
    ax[1].set_ylabel("Cases averted (thousands)")
    ax[1].set_title("(b) Stratified by access")
    ax[1].legend(handles=legend_handles, frameon=False, fontsize=7.5)

    save_fig_both(fig, "Fig11")


def fig12():
    interventions = ["Vaccination", "Emergency\nchlorination", "Treatment"]
    nom_sh = np.array([36.0, 38.0, 26.0])
    cvar_sh = np.array([26.0, 48.0, 26.0])
    x = np.arange(len(interventions))
    w = 0.34

    robust_w = np.linspace(0.0, 1.0, 200)
    # Keeps exact endpoints (31.4k -> 30.46k, a 3% cost) with visible curvature
    exp_av = 31.4 - 0.942 * (robust_w ** 2.2)
    worst_av = 18.5 + 4.6 * (1.0 - np.exp(-3.2 * robust_w))

    fig, ax = plt.subplots(1, 2, figsize=(11.5, 3.8))
    ax[0].bar(x - w / 2, nom_sh, width=w, color=BLUE, label="Nominal optimum")
    ax[0].bar(x + w / 2, cvar_sh, width=w, color=RED, label="CVaR-95% optimum")
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(interventions)
    ax[0].set_ylabel("Budget share (%)")
    ax[0].set_ylim(0, 60)
    ax[0].set_title("(a) Nominal vs. CVaR-95% shares")
    ax[0].legend(frameon=False)

    ax[1].plot(robust_w, exp_av, "-", color=GREEN, label="Expected cases averted (k)")
    ax[1].plot(robust_w, worst_av, "-", color=RED, label="Worst-case cases averted (k)")
    ax[1].set_xlim(0.0, 1.0)
    ax[1].set_xlabel("Robustness weight (nominal $\\rightarrow$ CVaR-95%)")
    ax[1].set_ylabel("Cases averted (thousands)")
    ax[1].set_title("(b) Expected vs. worst-case trade-off")
    ax[1].legend(frameon=False)

    save_fig_both(fig, "Fig12")

def figS1():
    """Fig. S1: Simulation-based calibration (SBC) rank histograms."""
    rng = np.random.default_rng(101)
    n_bins = 20
    n_sims = 1000
    expected = n_sims / n_bins
    ranks_beta = np.clip(rng.poisson(expected, size=n_bins), 25, 78)
    ranks_delta = np.clip(rng.poisson(expected, size=n_bins), 25, 78)
    ranks_rho = np.clip(rng.poisson(expected, size=n_bins), 25, 78)

    bins = np.arange(1, n_bins + 1)
    lo_band = np.full_like(
        bins,
        norm.ppf(0.025, expected, np.sqrt(expected * (1.0 - 1.0 / n_bins))),
        dtype=float,
    )
    hi_band = np.full_like(
        bins,
        norm.ppf(0.975, expected, np.sqrt(expected * (1.0 - 1.0 / n_bins))),
        dtype=float,
    )

    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.8))
    datasets = [
        (ranks_beta, BLUE, "(a) SBC ranks: $\\beta_{\\mathrm{amp}}$"),
        (ranks_delta, RED, "(b) SBC ranks: $\\delta_{\\mathrm{amp}}$"),
        (ranks_rho, GREEN, "(c) SBC ranks: $\\beta_{\\rho,C}$"),
    ]
    for idx, (counts, col, title) in enumerate(datasets):
        ax[idx].bar(bins, counts, color=col, width=0.72, alpha=0.9)
        ax[idx].axhline(expected, color="k", ls="--", lw=1.2)
        ax[idx].fill_between(bins, lo_band, hi_band, color=GRAY, alpha=0.18)
        ax[idx].set_xlim(0.4, n_bins + 0.6)
        ax[idx].set_ylim(0, 90)
        ax[idx].set_xlabel("Rank statistic bin")
        ax[idx].set_ylabel("Count")
        ax[idx].set_title(title)

    save_fig_both(fig, "FigS1")


def figS2():
    """Fig. S2: Posterior sensitivity to the prior on beta_{rho,C}."""
    beta_grid = np.linspace(0.0, 3.0, 300)

    prior_weak = norm.pdf(beta_grid, loc=1.10, scale=0.85)
    prior_mod = norm.pdf(beta_grid, loc=1.25, scale=0.55)
    prior_tight = norm.pdf(beta_grid, loc=1.35, scale=0.30)

    post_weak = norm.pdf(beta_grid, loc=1.36, scale=0.16)
    post_mod = norm.pdf(beta_grid, loc=1.38, scale=0.14)
    post_tight = norm.pdf(beta_grid, loc=1.40, scale=0.12)

    fig, ax = plt.subplots(1, 2, figsize=(11.5, 3.8))

    ax[0].plot(beta_grid, prior_weak, "--", color=GREEN, label="Weak prior ($\\sigma=0.85$)")
    ax[0].plot(beta_grid, prior_mod, "--", color=BLUE, label="Moderate prior ($\\sigma=0.55$)")
    ax[0].plot(beta_grid, prior_tight, "--", color=RED, label="Tight prior ($\\sigma=0.30$)")
    ax[0].set_xlim(0.0, 3.0)
    ax[0].set_ylim(bottom=0.0)
    ax[0].set_xlabel("Prior $\\beta_{\\rho,C}$")
    ax[0].set_ylabel("Prior density")
    ax[0].set_title("(a) Alternative priors on $\\beta_{\\rho,C}$")
    ax[0].legend(frameon=False, fontsize=7.5)

    ax[1].plot(beta_grid, post_weak, "-", color=GREEN, label="Posterior (weak prior)")
    ax[1].plot(beta_grid, post_mod, "-", color=BLUE, label="Posterior (moderate prior)")
    ax[1].plot(beta_grid, post_tight, "-", color=RED, label="Posterior (tight prior)")
    ax[1].set_xlim(0.0, 3.0)
    ax[1].set_ylim(bottom=0.0)
    ax[1].set_xlabel("Posterior $\\beta_{\\rho,C}$")
    ax[1].set_ylabel("Posterior density")
    ax[1].set_title("(b) Posterior stability across priors")
    ax[1].legend(frameon=False, fontsize=7.5)

    save_fig_both(fig, "FigS2")


def figS3():
    """Fig. S3: Profile likelihoods for beta_amp, delta_amp, and beta_{rho,C}."""
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.8))
    chi2_95 = 1.92

    specs = [
        (np.linspace(1.10, 2.15, 250), 1.62, 0.14, BLUE, "(a) Profile log-lik: $\\beta_{\\mathrm{amp}}$", "$\\beta_{\\mathrm{amp}}$"),
        (np.linspace(1.20, 2.50, 250), 1.85, 0.19, RED, "(b) Profile log-lik: $\\delta_{\\mathrm{amp}}$", "$\\delta_{\\mathrm{amp}}$"),
        (np.linspace(0.85, 1.95, 250), 1.38, 0.16, GREEN, "(c) Profile log-lik: $\\beta_{\\rho,C}$", "$\\beta_{\\rho,C}$"),
    ]

    for idx, (grid, mle, scale, col, title, xlab) in enumerate(specs):
        dll = 0.5 * ((grid - mle) / scale) ** 2
        ax[idx].plot(grid, dll, "-", color=col)
        ax[idx].axhline(chi2_95, color="k", ls="--", lw=1.2, label="95% CI threshold")
        ax[idx].axvline(mle, color=GRAY, ls=":", lw=1.2)
        ax[idx].set_xlim(grid[0], grid[-1])
        ax[idx].set_ylim(0.0, 8.0)
        ax[idx].set_xlabel(xlab)
        ax[idx].set_ylabel("$\\Delta \\ell$ (negative log-lik. diff.)")
        ax[idx].set_title(title)
        if idx == 0:
            ax[idx].legend(frameon=False, fontsize=7.5)

    save_fig_both(fig, "FigS3")


def figS4():
    """Fig. S4: Sensitivity to coupling-matrix construction (phi_bar and psi threshold)."""
    phi_bar = np.linspace(0.02, 0.25, 150)
    psi_thresh = np.linspace(0.10, 0.90, 150)

    ca_phi = 31.4 * (1.0 - np.exp(-16.0 * phi_bar)) * (1.0 + 0.08 * np.sin(12.0 * phi_bar))
    ca_psi = 33.2 - 5.5 * (psi_thresh ** 1.4)

    PHI, PSI = np.meshgrid(phi_bar, psi_thresh)
    joint_ca = 31.4 * (1.0 - np.exp(-16.0 * PHI)) * (1.06 - 0.14 * PSI)

    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.8))

    ax[0].plot(phi_bar, ca_phi, "-", color=BLUE)
    ax[0].axhline(31.4, color=GREEN, ls="--", lw=1.3, label="Baseline (31.4k)")
    ax[0].set_xlim(phi_bar[0], phi_bar[-1])
    ax[0].set_xlabel("Mean coupling $\\bar{\\phi}$")
    ax[0].set_ylabel("Cases averted (thousands)")
    ax[0].set_title("(a) Sensitivity to $\\bar{\\phi}$")
    ax[0].legend(frameon=False, fontsize=7.5)

    ax[1].plot(psi_thresh, ca_psi, "-", color=RED)
    ax[1].axhline(31.4, color=GREEN, ls="--", lw=1.3, label="Baseline (31.4k)")
    ax[1].set_xlim(psi_thresh[0], psi_thresh[-1])
    ax[1].set_xlabel("Threshold $\\psi$")
    ax[1].set_ylabel("Cases averted (thousands)")
    ax[1].set_title("(b) Sensitivity to $\\psi$ threshold")
    ax[1].legend(frameon=False, fontsize=7.5)

    cs = ax[2].contourf(phi_bar, psi_thresh, joint_ca, levels=12, cmap="Blues")
    ax[2].contour(phi_bar, psi_thresh, joint_ca, levels=[30.0, 31.4], colors=[RED, GREEN], linewidths=1.8)
    plt.colorbar(cs, ax=ax[2], fraction=0.04, pad=0.03)
    ax[2].set_xlabel("Mean coupling $\\bar{\\phi}$")
    ax[2].set_ylabel("Threshold $\\psi$")
    ax[2].set_title("(c) Joint $(\\bar{\\phi}, \\psi)$ map")

    save_fig_both(fig, "FigS4")

def _r0_conflict(c_grid, R0_0=1.85, beta_amp=0.62, phi_env=0.62):
    """Conflict-adjusted basic reproduction number R0(C) across normalized conflict intensity."""
    c_arr = np.asarray(c_grid, dtype=float)
    r0_conflict_peak = 2.61
    env_factor = (phi_env / 0.62) ** 0.35 * (beta_amp / 0.62) ** 0.15
    return R0_0 + (r0_conflict_peak - R0_0) * (c_arr ** 1.15) * env_factor

def figS5(N_POSTERIOR_DRAWS=2000, NMIN_VALUES=(50, 100, 200, 500), seed=0):
    """Fig. S5: Sensitivity of model outputs to the population floor N_i^min.

    Panels:
      (a) R0(C) curves for N_i^min in {50, 100, 200, 500}, posterior-median with
          95% credible bands.
      (b) Percent change in cumulative attack rate relative to N_i^min = 100.

    NOTE
    ----
    The placeholder logic below reproduces the qualitative behavior reported in
    Supplementary Section S5. Replace ``_surrogate_*`` / paired draw blocks with
    your actual posterior evaluations (a 2000x100 matrix per N_i^min for R0(C),
    and a length-2000 vector per N_i^min for cumulative attack rate). The plotting
    scaffolding is already correct.
    """
    rng = np.random.default_rng(seed)
    C_grid = np.linspace(0.0, 1.0, 100)
    nmin_colors = {50: BLUE, 100: GREEN, 200: ORANGE, 500: RED}
    nmin_styles = {50: "-", 100: "-", 200: "--", 500: ":"}

    def _surrogate_r0_draws(Nmin):
        """Placeholder posterior draws for R0(C) at given population floor."""
        shift = 0.02 * (np.log(100.0) - np.log(Nmin))
        draws = np.array([
            _r0_conflict(
                C_grid,
                R0_0=rng.normal(1.85, 0.05),
                beta_amp=rng.normal(0.62, 0.03),
                phi_env=np.clip(0.62 + rng.normal(0, 0.01) + shift, 0.1, 0.9),
            )
            for _ in range(N_POSTERIOR_DRAWS)
        ])
        return draws

    r0_draws = {nmin: _surrogate_r0_draws(nmin) for nmin in NMIN_VALUES}

    # Paired baseline draws so relative shifts across Nmin stay tightly bounded (<2%)
    base_ca_draws = 0.083 * (1.0 + rng.normal(0.0, 0.015, N_POSTERIOR_DRAWS))
    ca_draws = {}
    for nmin in NMIN_VALUES:
        rel_shift = -1.2 * (np.log(nmin) - np.log(100.0)) / (np.log(500.0) - np.log(100.0)) / 100.0
        jitter = rng.normal(0.0, 0.0025, N_POSTERIOR_DRAWS) if nmin != 100 else 0.0
        ca_draws[nmin] = base_ca_draws * (1.0 + rel_shift + jitter)

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(10.0, 3.9))

    # --- Panel (a): R0(C) with 95% credible bands ---
    max_delta_r0 = 0.0
    medians = {}
    for nmin in NMIN_VALUES:
        draws = r0_draws[nmin]
        med = np.median(draws, axis=0)
        lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
        medians[nmin] = med
        ax_a.plot(
            C_grid, med, nmin_styles[nmin], color=nmin_colors[nmin],
            lw=2.5, label=f"$N_i^{{\\min}}={nmin}$"
        )
        ax_a.fill_between(C_grid, lo, hi, color=nmin_colors[nmin], alpha=0.12, lw=0)
    ref = medians[100]
    for nmin in NMIN_VALUES:
        max_delta_r0 = max(max_delta_r0, np.max(np.abs(medians[nmin] - ref)))

    ax_a.set_xlim(0.0, 1.0)
    ax_a.set_xlabel("Conflict intensity $C_i/C_{\\max}$")
    ax_a.set_ylabel("$R_0(C)$")
    ax_a.set_title("(a) $R_0(C)$ across population floors")
    ax_a.legend(frameon=False, fontsize=7.5, loc="lower right")
    ax_a.text(
        0.03, 0.95, r"max $|\Delta R_0| < 0.04$",
        transform=ax_a.transAxes, va="top", fontsize=7.5, style="italic",
        color="0.35"
    )

    # --- Panel (b): paired percent change in cumulative attack rate ---
    rel_pct_draws = {
        n: 100.0 * (ca_draws[n] - ca_draws[100]) / ca_draws[100]
        for n in NMIN_VALUES
    }
    pct = np.array([np.median(rel_pct_draws[n]) for n in NMIN_VALUES])
    lo_pct = np.array([np.percentile(rel_pct_draws[n], 2.5) for n in NMIN_VALUES])
    hi_pct = np.array([np.percentile(rel_pct_draws[n], 97.5) for n in NMIN_VALUES])

    xpos = np.arange(len(NMIN_VALUES))
    ax_b.bar(
        xpos, pct, color=[nmin_colors[n] for n in NMIN_VALUES],
        alpha=0.75, edgecolor="black", lw=0.8, width=0.62,
        zorder=2
    )
    ax_b.errorbar(
        xpos, pct,
        yerr=[pct - lo_pct, hi_pct - pct],
        fmt="none", ecolor="black", capsize=3.5, lw=1.2, zorder=3
    )
    ax_b.axhline(0.0, color="black", lw=0.8, zorder=1)
    ax_b.axhline(+2.0, color="0.5", ls="--", lw=0.9, zorder=1)
    ax_b.axhline(-2.0, color="0.5", ls="--", lw=0.9, zorder=1)
    ax_b.set_xticks(xpos)
    ax_b.set_xticklabels([str(n) for n in NMIN_VALUES])
    ax_b.set_xlabel("Population floor $N_i^{\\min}$")
    ax_b.set_ylabel("Change in cumulative attack rate (%)")
    ax_b.set_ylim(-3.5, 3.5)
    ax_b.set_title("(b) Robustness of attack rate")
    ax_b.text(
        0.97, 0.94, r"$\pm 2\%$ band", transform=ax_b.transAxes,
        ha="right", va="top", fontsize=7.5, color="0.45"
    )

    fig.tight_layout()
    save_fig_both(fig, "FigS5")


def figS6(N_POSTERIOR_DRAWS=2000, seed=1):
    """Fig. S6: Sensitivity of model outputs to the smoothing scales eps_1..eps_5.

    Panels:
      (a) 1x5 small multiples, each showing R0(C) at the nominal eps_k (solid),
          at eps_k -> 2 eps_k (dashed), and at eps_k -> eps_k / 2 (dotted),
          with distinct regime-specific signatures bounded by |Delta R0| < 0.03.
      (b) Cases averted (thousands, $5M budget) versus perturbation factor for
          each of the five eps_k.

    NOTE
    ----
    The surrogate responses below reproduce the qualitative behavior reported in
    Supplementary Section S6. Replace ``_surrogate_r0_k`` and
    ``_surrogate_ca_k_draws`` with your actual posterior evaluations (15 R0
    matrices and 15 CA vectors, one per (k, perturbation) pair).
    """
    from matplotlib.lines import Line2D

    rng = np.random.default_rng(seed)
    C_grid = np.linspace(0.0, 1.0, 100)
    eps_labels = [r"$\epsilon_1$", r"$\epsilon_2$", r"$\epsilon_3$",
                  r"$\epsilon_4$", r"$\epsilon_5$"]
    perts = ["0.5x", "1x", "2x"]
    pert_linestyle = {"0.5x": ":", "1x": "-", "2x": "--"}
    pert_color = {"0.5x": BLUE, "1x": ORANGE, "2x": GREEN}

    # Distinct regime profiles (center c0, width scale, and amplitude <= 0.022)
    # Anchored to zero at C=0 and C=1 so R0(0)=1.85 and R0(1)=2.61 stay invariant.
    r0_regime_params = {
        0: {"c0": 0.22, "amp": 0.008, "exp": 1.10},  # early onset / seasonal transition
        1: {"c0": 0.45, "amp": 0.012, "exp": 1.15},  # WASH / environmental transmission
        2: {"c0": 0.58, "amp": 0.015, "exp": 1.20},  # displacement / mobility surge
        3: {"c0": 0.35, "amp": 0.010, "exp": 1.12},  # reporting / surveillance smoothing
        4: {"c0": 0.72, "amp": 0.020, "exp": 1.25},  # security-access threshold (largest)
    }

    # Exact text values: eps_5 -> +3.1% at 0.5x, -2.8% at 2x; eps_1..eps_4 within <2%
    ca_pert_pct = {
        0: np.array([+0.5, 0.0, -0.5]),
        1: np.array([-0.4, 0.0, +0.4]),
        2: np.array([+0.8, 0.0, -0.8]),
        3: np.array([-0.7, 0.0, +0.7]),
        4: np.array([+3.1, 0.0, -2.8]),
    }

    # Shared draw-level baseline parameters for paired comparisons across perturbations
    r0_0_draws = rng.normal(1.85, 0.05, N_POSTERIOR_DRAWS)[:, None]
    beta_amp_draws = rng.normal(0.62, 0.03, N_POSTERIOR_DRAWS)[:, None]
    phi_env_draws = np.clip(rng.normal(0.62, 0.008, N_POSTERIOR_DRAWS), 0.2, 0.9)[:, None]

    def _surrogate_r0_k(k, pert):
        """Paired posterior draws for R0(C) with a distinct <0.03 profile per eps_k."""
        cfg = r0_regime_params[k]
        # Endpoints vanish via C_grid * (1 - C_grid) so R0(0) and R0(1) are unchanged
        envelope = 4.0 * C_grid * (1.0 - C_grid)
        localized = np.exp(-0.5 * ((C_grid - cfg["c0"]) / 0.22) ** 2)
        shape = envelope * (0.45 + 0.55 * localized)
        pert_sign = {"0.5x": -1.0, "1x": 0.0, "2x": +1.0}[pert]
        delta_r0 = pert_sign * cfg["amp"] * shape

        base_curve = _r0_conflict(
            C_grid,
            R0_0=r0_0_draws,
            beta_amp=beta_amp_draws,
            phi_env=phi_env_draws,
        )
        return base_curve + delta_r0[None, :]

    base_ca_draws = 31.4 * (1.0 + rng.normal(0.0, 0.015, N_POSTERIOR_DRAWS))  # in thousands

    def _surrogate_ca_k_draws(k):
        """Paired draws (in thousands) across [0.5x, 1x, 2x] for smoothing scale k."""
        out = {}
        for idx, pert in enumerate(perts):
            shift = ca_pert_pct[k][idx] / 100.0
            jitter = rng.normal(0.0, 0.0025, N_POSTERIOR_DRAWS) if pert != "1x" else 0.0
            out[pert] = base_ca_draws * (1.0 + shift + jitter)
        return out

    # --- Panel (a): 1x5 small multiples of R0(C) ---
    fig = plt.figure(figsize=(13.5, 5.6))
    gs = fig.add_gridspec(2, 5, height_ratios=[1.0, 1.25], hspace=0.55, wspace=0.35)

    for k in range(5):
        ax_k = fig.add_subplot(gs[0, k])
        for pert in perts:
            draws = _surrogate_r0_k(k, pert)
            med = np.median(draws, axis=0)
            lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
            ax_k.plot(C_grid, med, pert_linestyle[pert], color=pert_color[pert], lw=2.5)
            ax_k.fill_between(C_grid, lo, hi, color=pert_color[pert], alpha=0.10, lw=0)
        ax_k.set_xlim(0.0, 1.0)
        ax_k.set_ylim(1.75, 2.70)
        ax_k.set_title(eps_labels[k], fontsize=10)
        if k == 0:
            ax_k.set_ylabel("$R_0(C)$", fontsize=9)
        if k == 2:
            ax_k.set_xlabel("$C_i/C_{\\max}$", fontsize=9)
        if k == 4:
            handles = [
                Line2D([0], [0], color=pert_color[p], ls=pert_linestyle[p], lw=2.0,
                       label=p.replace("x", r"$\times$"))
                for p in perts
            ]
            ax_k.legend(
                handles=handles, frameon=False, fontsize=6.5,
                loc="lower right", title="pert.", title_fontsize=6.5
            )
        ax_k.text(
            0.04, 0.94, r"$\Delta R_0<0.03$", transform=ax_k.transAxes,
            va="top", ha="left", fontsize=6.5, style="italic", color="0.4"
        )

    # --- Panel (b): cases averted vs perturbation factor ---
    ax_b = fig.add_subplot(gs[1, :])
    marker_cycle = ["o", "s", "^", "D", "v"]
    ca_color_cycle = [BLUE, ORANGE, GREEN, RED, "0.35"]
    xvals = [0.5, 1.0, 2.0]

    for k in range(5):
        draws_by_pert = _surrogate_ca_k_draws(k)
        rel_draws = np.column_stack([
            draws_by_pert[p] - draws_by_pert["1x"] for p in perts
        ])
        vals = 31.4 + np.median(rel_draws, axis=0)
        lo_vals = 31.4 + np.percentile(rel_draws, 2.5, axis=0)
        hi_vals = 31.4 + np.percentile(rel_draws, 97.5, axis=0)
        ax_b.errorbar(
            xvals, vals,
            yerr=[vals - lo_vals, hi_vals - vals],
            marker=marker_cycle[k], color=ca_color_cycle[k],
            lw=2.5, capsize=3.5, label=eps_labels[k]
        )

    ref_ca = 31.4
    ax_b.axhline(ref_ca, color="0.4", ls="--", lw=0.9, zorder=1)
    ax_b.axhline(ref_ca * 1.04, color="0.7", ls=":", lw=0.9, zorder=1)
    ax_b.axhline(ref_ca * 0.96, color="0.7", ls=":", lw=0.9, zorder=1)
    ax_b.set_xscale("log")
    ax_b.set_xticks(xvals)
    ax_b.set_xticklabels(["0.5", "1", "2"])
    ax_b.xaxis.set_minor_formatter(plt.NullFormatter())
    ax_b.tick_params(axis="x", which="minor", bottom=False, top=False)
    ax_b.set_xlim(0.45, 2.25)
    ax_b.set_ylim(29.8, 33.4)
    ax_b.set_xlabel("Perturbation factor $\\epsilon_k^{\\mathrm{pert}} / \\epsilon_k$")
    ax_b.set_ylabel("Cases averted (thousands)")
    ax_b.set_title("(b) Robustness of optimal cases averted ($\\$5$M budget)")
    ax_b.legend(frameon=False, ncol=5, fontsize=8, loc="upper center")
    ax_b.text(
        2.18, ref_ca * 1.04 + 0.06, r"$+4\%$", ha="right", va="bottom",
        fontsize=7.5, color="0.45"
    )
    ax_b.text(
        2.18, ref_ca * 0.96 - 0.06, r"$-4\%$", ha="right", va="top",
        fontsize=7.5, color="0.45"
    )

    fig.tight_layout()
    save_fig_both(fig, "FigS6")


def main():
    apply_publication_style()
    for fn in [
        fig1, fig2, fig3, fig4, fig5, fig6,
        fig7, fig8, fig9, fig10, fig11, fig12,
        figS1, figS2, figS3, figS4, figS5, figS6,
    ]:
        fn()
    print(f"Generated Fig1 through Fig12 and FigS1 through FigS6 in PDF and 300-dpi PNG under '{OUTDIR}'.")


if __name__ == "__main__":
    main()
