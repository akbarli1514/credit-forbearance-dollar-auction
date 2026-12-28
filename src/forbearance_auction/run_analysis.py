"""Generate reproducible tables and charts for the forbearance auction."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from forbearance_auction.dollar_auction import (
    mixed_strategy_equilibrium,
    naive_escalation,
    oneill_opening_bid,
    solve_spe,
)
from forbearance_auction.zombie_lending import (
    ForbearanceParams,
    evaluate_regime,
    headroom_grid,
    solve_h_star,
)


PRIZE = 1.0
DELTA = 0.05
BASELINE_H_RATE = 0.10
SPE_BUDGETS = tuple(round(x, 2) for x in np.arange(0.25, 3.01, 0.25))
MIXED_BUDGETS = (1.00, 1.50, 2.00, 2.50, 3.00)
HEADROOMS = tuple(float(x) for x in headroom_grid())
V_REC_GRID = tuple(round(x, 2) for x in np.arange(0.80, 3.01, 0.20))
H_RATE_GRID = tuple(round(x, 3) for x in np.arange(0.00, 0.601, 0.025))


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#d0d5dd",
            "grid.linewidth": 0.6,
            "axes.axisbelow": True,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.labelsize": 10.5,
            "axes.titlesize": 12,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "savefig.bbox": "tight",
            "savefig.dpi": 160,
        }
    )


def build_spe_grid() -> pd.DataFrame:
    rows = []
    for budget in SPE_BUDGETS:
        spe = solve_spe(budget, DELTA, PRIZE)
        naive = naive_escalation(budget, DELTA, PRIZE)
        mixed = mixed_strategy_equilibrium(budget, DELTA, PRIZE)
        rows.append(
            {
                "prize": PRIZE,
                "budget": budget,
                "delta": DELTA,
                "spe_opening_bid": spe.opening_bid,
                "oneill_formula_bid": oneill_opening_bid(budget, DELTA, PRIZE),
                "spe_player2_enters": spe.player2_enters,
                "spe_outcome": spe.outcome,
                "spe_player1_payoff": spe.player1_payoff,
                "spe_player2_payoff": spe.player2_payoff,
                "naive_high_bid": naive.high_bid,
                "naive_total_bids": naive.total_bids,
                "naive_outcome": "full_escalation",
                "mixed_p_stop": mixed.p_stop,
                "mixed_expected_high_bid": mixed.expected_high_bid,
                "mixed_expected_total_bids": mixed.expected_total_bids,
                "mixed_prob_high_bid_exceeds_prize": mixed.prob_high_bid_exceeds_prize,
                "mixed_prob_total_bids_exceed_prize": mixed.prob_total_bids_exceed_prize,
                "mixed_indifference_residual": mixed.indifference_residual,
            }
        )
    return pd.DataFrame(rows)


def build_forbearance_statics(params: ForbearanceParams) -> pd.DataFrame:
    rows = []
    for headroom in HEADROOMS:
        for regime, h_rate in (("incurred_loss", 0.0), ("ifrs9", BASELINE_H_RATE)):
            result = evaluate_regime(regime, headroom, params, h_rate=h_rate)
            rows.append(
                {
                    "regime": regime,
                    "cet1_headroom": headroom,
                    "V_rec": params.V_rec,
                    "h_rate": h_rate,
                    "h_star": result.h_star,
                    "entered": result.entered,
                    "expected_rounds": result.expected_rounds,
                    "expected_fresh_credit": result.expected_fresh_credit,
                    "expected_credit_loss": result.expected_credit_loss,
                    "expected_breach_cost": result.expected_breach_cost,
                    "p_stop_open": result.p_stop_open,
                    "V_eff_open": result.V_eff_open,
                    "continue_cost_open": result.continue_cost_open,
                    "immediate_restructure_loss": result.immediate_restructure_loss,
                }
            )
    return pd.DataFrame(rows)


def build_ifrs9_intervention(params: ForbearanceParams) -> pd.DataFrame:
    rows = []
    h_star = solve_h_star(0.01, params)
    h_values = sorted(set(H_RATE_GRID + (round(h_star, 6), round(h_star + 0.01, 6))))
    for V_rec in V_REC_GRID:
        local_star = solve_h_star(0.01, params, V_rec=V_rec)
        for h_rate in h_values:
            result = evaluate_regime(
                "ifrs9", 0.01, params, V_rec=V_rec, h_rate=h_rate
            )
            rows.append(
                {
                    "cet1_headroom": 0.01,
                    "V_rec": V_rec,
                    "h_rate": h_rate,
                    "h_star": local_star,
                    "above_h_star": h_rate + 1e-12 >= local_star,
                    "entered": result.entered,
                    "expected_rounds": result.expected_rounds,
                    "expected_fresh_credit": result.expected_fresh_credit,
                    "expected_credit_loss": result.expected_credit_loss,
                    "p_stop_open": result.p_stop_open,
                    "V_eff_open": result.V_eff_open,
                    "continue_cost_open": result.continue_cost_open,
                }
            )
    # Keep the baseline h_star visible even if rounding moved it.
    _ = h_star
    return pd.DataFrame(rows)


def plot_escalation_trap(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    colors = ["#1f4e79", "#2a6f97", "#bc6c25", "#9b2226", "#6a4c93"]
    reference = mixed_strategy_equilibrium(MIXED_BUDGETS[-1], DELTA, PRIZE)
    ax.axvspan(1.0, 6.0, color="#f4d6d6", alpha=0.55, zorder=0)
    for budget, color in zip(MIXED_BUDGETS, colors):
        mixed = mixed_strategy_equilibrium(budget, DELTA, PRIZE)
        totals = np.asarray(mixed.total_bid_support, dtype=float) / mixed.prize
        probs = np.asarray(mixed.total_bid_probs, dtype=float)
        order = np.argsort(totals)
        totals = totals[order]
        probs = probs[order]
        survival = np.cumsum(probs[::-1])[::-1]
        # Stop at the last attainable total. A step past that point only
        # draws a vertical drop that hides the budget truncation.
        ax.step(
            totals,
            survival,
            where="post",
            color=color,
            linewidth=1.7,
            label=f"B = {budget:.2f}",
        )
        ax.plot(totals[-1], survival[-1], marker="o", color=color, markersize=4.5)
    ax.axvline(1.0, color="#333333", linestyle="--", linewidth=1.0)
    ax.text(
        1.08,
        0.06,
        (
            f"On these budgets, P(total bids > V) = "
            f"{reference.prob_total_bids_exceed_prize:.3f}.\n"
            f"Once B > V, P(high bid > V) = "
            f"{reference.prob_high_bid_exceeds_prize:.3f}."
        ),
        fontsize=8.5,
        color="#3d3d3d",
        va="bottom",
    )
    ax.set_xlim(0.0, 6.0)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Total bids paid by both players, relative to prize V = 1")
    ax.set_ylabel("Survival probability")
    ax.set_title("Mixed-strategy escalation: total bids routinely pass the prize")
    ax.legend(frameon=False, loc="upper right", title="Budget")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_cet1_headroom(statics: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.4), sharex=True)
    styles = {
        "incurred_loss": {"color": "#9b2226", "marker": "o", "label": "Incurred loss (IAS 39 style)"},
        "ifrs9": {"color": "#1f4e79", "marker": "s", "label": "IFRS 9 + calendar haircut h = 0.10"},
    }
    for regime, style in styles.items():
        block = statics.loc[statics["regime"] == regime].sort_values("cet1_headroom")
        x = 100.0 * block["cet1_headroom"].to_numpy()
        axes[0].plot(x, block["expected_rounds"], linewidth=1.8, markersize=5, **style)
        axes[1].plot(x, block["expected_credit_loss"], linewidth=1.8, markersize=5, **style)
    axes[0].set_ylabel("Expected forbearance rounds")
    axes[1].set_ylabel("Expected total credit loss")
    for ax in axes:
        ax.set_xlabel("CET1 headroom above k_min (percentage points)")
        ax.set_xticks([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0])
    axes[0].set_title("Tighter capital buffers lengthen evergreening")
    axes[1].set_title("Escalation raises unrecovered credit")
    axes[0].legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_calendar_breakout(intervention: pd.DataFrame, path: Path) -> None:
    pivot = intervention.pivot_table(
        index="V_rec", columns="h_rate", values="expected_rounds", aggfunc="mean"
    )
    # The intervention table includes two extra h_star columns; keep the regular grid.
    regular_h = [h for h in pivot.columns if h in set(H_RATE_GRID)]
    pivot = pivot.loc[:, regular_h]
    v_vals = pivot.index.to_numpy(dtype=float)
    h_vals = pivot.columns.to_numpy(dtype=float)
    z = pivot.to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    mesh = ax.pcolormesh(
        h_vals,
        v_vals,
        z,
        shading="nearest",
        cmap="YlOrRd",
    )
    cbar = fig.colorbar(mesh, ax=ax, pad=0.02)
    cbar.set_label("Expected forbearance rounds")

    stars = (
        intervention.groupby("V_rec", as_index=False)["h_star"].first().sort_values("V_rec")
    )
    ax.plot(
        stars["h_star"],
        stars["V_rec"],
        color="#1d3557",
        linewidth=2.0,
        marker="o",
        markersize=3.5,
        label="h* : escalation eliminated",
    )
    ax.set_xlim(float(h_vals.min()) - 0.0125, float(h_vals.max()) + 0.0125)
    ax.set_ylim(float(v_vals.min()) - 0.10, float(v_vals.max()) + 0.10)
    ax.set_xlabel("Calendar provisioning haircut rate h_t")
    ax.set_ylabel("Borrower recovery value V_rec")
    ax.set_title("Calendar provisioning breaks the zombie-lending trap")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def run(outdir: Path) -> dict[str, Path]:
    outdir.mkdir(parents=True, exist_ok=True)
    params = ForbearanceParams()
    spe = build_spe_grid()
    statics = build_forbearance_statics(params)
    intervention = build_ifrs9_intervention(params)

    paths = {
        "spe": outdir / "dollar_auction_spe_grid.csv",
        "statics": outdir / "forbearance_escalation_statics.csv",
        "intervention": outdir / "ifrs9_provisioning_intervention.csv",
        "trap": outdir / "dollar_auction_escalation_trap.png",
        "headroom": outdir / "zombie_lending_cet1_headroom.png",
        "breakout": outdir / "calendar_provisioning_breakout.png",
    }
    spe.to_csv(paths["spe"], index=False, float_format="%.10g")
    statics.to_csv(paths["statics"], index=False, float_format="%.10g")
    intervention.to_csv(paths["intervention"], index=False, float_format="%.10g")

    _style()
    plot_escalation_trap(paths["trap"])
    plot_cet1_headroom(statics, paths["headroom"])
    plot_calendar_breakout(intervention, paths["breakout"])
    return paths


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path("outputs"),
        help="Directory for CSV tables and PNG charts.",
    )
    args = parser.parse_args(argv)
    paths = run(args.outdir)
    for path in paths.values():
        print(path)


if __name__ == "__main__":
    main()
