"""Comparative statics for zombie lending and calendar provisioning."""

import pytest

from forbearance_auction.zombie_lending import (
    ForbearanceParams,
    calendar_coverage,
    evaluate_regime,
    headroom_grid,
    solve_h_star,
)


def test_calendar_coverage_rises_with_forbearance_rounds():
    assert calendar_coverage(0, 0.10) == pytest.approx(0.10)
    assert calendar_coverage(1, 0.10) == pytest.approx(0.20)
    assert calendar_coverage(3, 0.10) == pytest.approx(0.40)
    assert calendar_coverage(20, 0.10) == pytest.approx(1.0)


def test_tighter_cet1_headroom_increases_incurred_loss_escalation():
    params = ForbearanceParams()
    rounds = []
    losses = []
    for headroom in headroom_grid():
        result = evaluate_regime("incurred_loss", float(headroom), params)
        rounds.append(result.expected_rounds)
        losses.append(result.expected_credit_loss)
        assert result.entered is True
    # headroom_grid is ascending, so tighter capital is earlier in the list.
    assert all(earlier > later for earlier, later in zip(rounds, rounds[1:]))
    assert all(earlier > later for earlier, later in zip(losses, losses[1:]))
    tight = evaluate_regime("incurred_loss", 0.005, params)
    ample = evaluate_regime("incurred_loss", 0.040, params)
    assert tight.expected_rounds > ample.expected_rounds
    assert tight.p_stop_open < ample.p_stop_open
    assert tight.V_eff_open > ample.V_eff_open


def test_ifrs9_calendar_provisioning_reduces_escalation_and_loss():
    params = ForbearanceParams()
    h_star = solve_h_star(0.01, params)
    incurred = evaluate_regime("incurred_loss", 0.01, params)
    moderate = evaluate_regime("ifrs9", 0.01, params, h_rate=0.10)
    just_below = evaluate_regime("ifrs9", 0.01, params, h_rate=max(h_star - 1e-4, 0.0))
    at_star = evaluate_regime("ifrs9", 0.01, params, h_rate=h_star)
    above = evaluate_regime("ifrs9", 0.01, params, h_rate=h_star + 0.02)

    assert moderate.expected_rounds < incurred.expected_rounds
    assert moderate.expected_credit_loss < incurred.expected_credit_loss
    assert moderate.expected_fresh_credit < incurred.expected_fresh_credit

    assert just_below.entered is True
    assert just_below.expected_rounds > 0.0
    assert at_star.entered is False
    assert at_star.expected_rounds == pytest.approx(0.0)
    assert above.entered is False
    assert above.expected_rounds == pytest.approx(0.0)
    assert above.expected_fresh_credit == pytest.approx(0.0)

    # Faster calendars weakly shorten escalation up to the break point.
    slow = evaluate_regime("ifrs9", 0.01, params, h_rate=0.05)
    fast = evaluate_regime("ifrs9", 0.01, params, h_rate=0.15)
    assert fast.expected_rounds < slow.expected_rounds
    assert fast.expected_credit_loss < slow.expected_credit_loss


def test_h_star_makes_continuation_cost_at_least_the_opening_advantage():
    params = ForbearanceParams()
    h_star = solve_h_star(0.01, params)
    below = evaluate_regime("ifrs9", 0.01, params, h_rate=h_star - 1e-4)
    at = evaluate_regime("ifrs9", 0.01, params, h_rate=h_star)
    assert below.V_eff_open > below.continue_cost_open
    assert at.V_eff_open <= at.continue_cost_open + 1e-9
    assert h_star > 0.0
