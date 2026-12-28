"""Exact checks for the finite-budget dollar auction."""

import math

import pytest

from forbearance_auction.dollar_auction import (
    mixed_strategy_equilibrium,
    naive_escalation,
    oneill_opening_bid,
    solve_spe,
)


def test_oneill_classic_opening_bid_and_payoffs():
    # O'Neill (1986): budgets of $2.50, prize of $1, nickels, opening bid $0.60.
    spe = solve_spe(budget=2.50, delta=0.05, prize=1.0)
    assert spe.opening_bid == pytest.approx(0.60)
    assert spe.formula_opening_bid == pytest.approx(0.60)
    assert spe.player2_enters is False
    assert spe.outcome == "deter"
    assert spe.player1_payoff == pytest.approx(0.40)
    assert spe.player2_payoff == pytest.approx(0.0)
    assert spe.bid_path == pytest.approx((0.60,))


@pytest.mark.parametrize(
    "budget,delta,prize",
    [
        (2.50, 0.05, 1.0),
        (1.00, 0.05, 1.0),
        (0.50, 0.05, 1.0),
        (3.00, 0.10, 1.0),
        (10.0, 1.0, 4.0),
        (7.0, 1.0, 4.0),
        (25.0, 1.0, 20.0),
        (40.0, 1.0, 20.0),
    ],
)
def test_backward_induction_matches_oneill_formula(budget, delta, prize):
    spe = solve_spe(budget=budget, delta=delta, prize=prize)
    formula = oneill_opening_bid(budget, delta, prize)
    assert spe.opening_bid == pytest.approx(formula)
    assert spe.player2_enters is False
    assert spe.player1_payoff == pytest.approx(prize - spe.opening_bid)
    assert spe.player2_payoff == pytest.approx(0.0)
    assert spe.player1_payoff > 0 or spe.opening_bid == pytest.approx(prize)


def test_modular_opening_bid_sawtooth():
    # In unit increments with prize 20, the opening bid is ((b-1) mod 19) + 1.
    openings = [oneill_opening_bid(budget=b, delta=1.0, prize=20.0) for b in range(20, 40)]
    assert openings[0] == 1
    assert openings[-2] == 19
    assert openings[-1] == 1
    assert openings == [((b - 1) % 19) + 1 for b in range(20, 40)]


def test_naive_play_escalates_to_the_budget():
    naive = naive_escalation(budget=2.50, delta=0.05, prize=1.0)
    assert naive.high_bid == pytest.approx(2.50)
    assert naive.total_bids == pytest.approx(2.50 + 2.45)
    assert naive.high_bid > 1.0
    assert naive.winner_payoff < 0
    spe = solve_spe(budget=2.50, delta=0.05, prize=1.0)
    assert spe.outcome == "deter"
    assert naive.total_bids > spe.opening_bid


def test_mixed_strategy_indifference_and_overbidding():
    mixed = mixed_strategy_equilibrium(budget=2.50, delta=0.05, prize=1.0)
    assert mixed.p_stop == pytest.approx(0.05)
    assert mixed.indifference_residual == pytest.approx(0.0, abs=1e-12)
    # Incremental indifference: p * V - delta = 0.
    assert mixed.p_stop * mixed.prize - mixed.delta == pytest.approx(0.0, abs=1e-12)
    assert mixed.prob_high_bid_exceeds_prize > 0.0
    assert mixed.prob_total_bids_exceed_prize > 0.0
    assert math.isclose(sum(mixed.high_bid_probs), 1.0, rel_tol=0, abs_tol=1e-12)
    # Once the budget exceeds the prize, the probability of a high bid past V
    # is the probability of surviving the first V/delta rounds.
    assert mixed.prob_high_bid_exceeds_prize == pytest.approx((0.95) ** 20)


def test_mixed_strategy_probability_of_passing_prize_requires_budget_above_prize():
    tight = mixed_strategy_equilibrium(budget=1.0, delta=0.05, prize=1.0)
    wide = mixed_strategy_equilibrium(budget=2.5, delta=0.05, prize=1.0)
    assert tight.prob_high_bid_exceeds_prize == pytest.approx(0.0)
    assert wide.prob_high_bid_exceeds_prize > 0.0
    assert wide.prob_total_bids_exceed_prize > 0.0
