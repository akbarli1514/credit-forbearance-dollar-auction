"""Credit-forbearance adaptation of the dollar auction.

Two co-lending banks face a distressed corporate borrower. At each
stage a bank can evergreen the loan by injecting fresh liquidity
``delta_L``, or recognise the loss and exit. Prior rolled-over credit
is sunk if the borrower later defaults. The bank that stays in control
recovers ``V_rec``; the bank that exits recovers ``R_exit``.

Under incurred-loss (IAS 39 style) accounting, the CET1 hit is booked
only when the bank exits. Exiting close to a binding CET1 threshold
``k_min`` therefore carries a breach penalty that rises as CET1
headroom shrinks. That penalty is the banking counterpart of the
dollar-auction prize: the bank keeps rolling the loan in order not to
be the first to recognise. Delayed recognition turns a negative-NPV
zombie loan into an escalation trap.

IFRS 9 Stage 2/3 lifetime ECL and EBA-style calendar provisioning
replace that delay with a mandatory haircut ``h_t`` that rises with
the number of forbearance rounds. The haircut is booked even if the
bank continues, so the CET1 cost of evergreening arrives on a
calendar rather than at default. There is a critical provisioning
speed ``h_star`` above which early restructuring strictly dominates
and the escalation trap disappears.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ForbearanceParams:
    """Baseline calibration, with exposures in currency units and RWA fixed."""

    L0: float = 4.0
    delta_L: float = 0.20
    V_rec: float = 1.60
    R_exit: float = 0.40
    RWA: float = 100.0
    kappa: float = 6.0
    delay_weight: float = 0.30
    stage2_coverage: float = 0.10
    max_rounds: int = 400
    k_min: float = 0.105

    def __post_init__(self) -> None:
        if self.L0 <= 0 or self.delta_L <= 0 or self.RWA <= 0:
            raise ValueError("L0, delta_L, and RWA must be positive")
        if self.max_rounds < 1:
            raise ValueError("max_rounds must be at least 1")
        if not 0.0 <= self.delay_weight <= 1.0:
            raise ValueError("delay_weight must lie in [0, 1]")


@dataclass(frozen=True)
class RegimeResult:
    """Expected outcome of the forbearance game under one accounting regime."""

    regime: str
    cet1_headroom: float
    V_rec: float
    h_rate: float
    h_star: float
    entered: bool
    expected_rounds: float
    expected_fresh_credit: float
    expected_credit_loss: float
    expected_breach_cost: float
    p_stop_open: float
    V_eff_open: float
    continue_cost_open: float
    immediate_restructure_loss: float


def calendar_coverage(t: int, h_rate: float, stage2_coverage: float = 0.10) -> float:
    """Mandatory IFRS 9 / calendar coverage after ``t`` forbearance rounds.

    Stage 2 lifetime ECL applies as soon as the exposure is forborne.
    Each additional round raises the haircut by ``h_rate``, capped at 1:

        h_t = min(1, stage2_coverage + h_rate * t)    for t >= 1
        h_0 = stage2_coverage
    """

    if t < 0:
        raise ValueError("t must be non-negative")
    if h_rate < 0:
        raise ValueError("h_rate must be non-negative")
    return float(min(1.0, stage2_coverage + h_rate * t))


def exposure(params: ForbearanceParams, rounds: int) -> float:
    return params.L0 + rounds * params.delta_L


def recognised_loss(exposure_amount: float, recovery: float) -> float:
    return max(0.0, exposure_amount - recovery)


def breach_penalty(
    loss: float,
    cet1_headroom: float,
    params: ForbearanceParams,
    weight: float,
) -> float:
    """Franchise cost of a CET1 shortfall relative to ``k_min``.

    Headroom is ``CET1 - k_min``. A recognised loss consumes
    ``loss / RWA`` of the CET1 ratio. Any excess over headroom is a
    breach, penalised at rate ``kappa`` per unit of capital shortfall.
    """

    capital_headroom = max(0.0, cet1_headroom) * params.RWA
    shortfall = max(0.0, loss - capital_headroom)
    return weight * params.kappa * shortfall


def exit_cost(
    exposure_amount: float,
    recovery: float,
    cet1_headroom: float,
    params: ForbearanceParams,
    weight: float,
) -> float:
    loss = recognised_loss(exposure_amount, recovery)
    return loss + breach_penalty(loss, cet1_headroom, params, weight)


def immediate_restructure_loss(params: ForbearanceParams) -> float:
    """Combined credit loss if both banks recognise immediately."""

    return 2.0 * recognised_loss(params.L0, params.R_exit)


def _provision(params: ForbearanceParams, rounds: int, h_rate: float) -> float:
    return calendar_coverage(rounds, h_rate, params.stage2_coverage) * exposure(params, rounds)


def incurred_effective_prize(
    cet1_headroom: float,
    params: ForbearanceParams,
    V_rec: float | None = None,
) -> tuple[float, float, float]:
    """Dollar-auction prize under delayed loss recognition.

    ``V_eff = C_exit - C_win``, where ``C_exit`` is the cost of
    recognising now and ``C_win`` is the cost of injecting one
    increment and winning because the rival exits. Delayed recognition
    scales the winner's breach penalty by ``delay_weight < 1``.
    Tighter headroom raises ``C_exit`` by more than ``C_win``, so
    ``V_eff`` rises and the stopping probability falls.
    """

    v_rec = params.V_rec if V_rec is None else V_rec
    c_exit = exit_cost(params.L0, params.R_exit, cet1_headroom, params, 1.0)
    c_win = exit_cost(
        exposure(params, 1),
        v_rec,
        cet1_headroom,
        params,
        params.delay_weight,
    )
    return c_exit - c_win, c_exit, c_win


def ifrs9_opening_terms(
    cet1_headroom: float,
    h_rate: float,
    params: ForbearanceParams,
    V_rec: float | None = None,
) -> tuple[float, float, float]:
    """Opening advantage and continuation cost under IFRS 9 calendar provisioning.

    Stage 2 coverage is booked before the rollover decision, which
    reduces remaining headroom. Continuing one round books the
    incremental calendar provision immediately. Lifetime ECL removes
    the delay benefit, so the winner's breach weight equals 1.
    """

    v_rec = params.V_rec if V_rec is None else V_rec
    prov0 = _provision(params, 0, h_rate)
    prov1 = _provision(params, 1, h_rate)
    incr = max(0.0, prov1 - prov0)
    headroom0 = cet1_headroom - prov0 / params.RWA
    headroom1 = cet1_headroom - prov1 / params.RWA
    c_exit = exit_cost(params.L0, params.R_exit, headroom0, params, 1.0)
    c_win = exit_cost(exposure(params, 1), v_rec, headroom1, params, 1.0)
    advantage = c_exit - c_win
    continue_cost = params.delta_L + incr
    # Booking the incremental provision can itself breach a thin buffer.
    continue_cost += breach_penalty(incr, headroom0, params, 1.0)
    return advantage, continue_cost, incr


def stopping_probability(advantage: float, continue_cost: float) -> float:
    """Mixed-strategy stop probability that keeps the rival indifferent.

    The rival continues only if ``p_stop * advantage`` covers the cost
    of one more round. If the advantage does not cover that cost even
    when the rival stops for sure, stopping is strictly dominant and
    ``p_stop = 1``.
    """

    if continue_cost <= 0:
        raise ValueError("continue_cost must be positive")
    if advantage <= continue_cost:
        return 1.0
    return float(continue_cost / advantage)


def _ifrs9_round_probability(
    rounds_so_far: int,
    cet1_headroom: float,
    h_rate: float,
    params: ForbearanceParams,
    V_rec: float,
) -> tuple[float, float, float]:
    """Stop probability when the leader has already supported ``rounds_so_far`` times."""

    prov_now = _provision(params, rounds_so_far, h_rate)
    prov_next = _provision(params, rounds_so_far + 1, h_rate)
    incr = max(0.0, prov_next - prov_now)
    headroom_now = cet1_headroom - prov_now / params.RWA
    headroom_next = cet1_headroom - prov_next / params.RWA
    own_rounds = max(rounds_so_far - 1, 0)
    c_exit = exit_cost(exposure(params, own_rounds), params.R_exit, headroom_now, params, 1.0)
    c_win = exit_cost(exposure(params, rounds_so_far + 1), V_rec, headroom_next, params, 1.0)
    advantage = c_exit - c_win
    continue_cost = params.delta_L + incr + breach_penalty(incr, headroom_now, params, 1.0)
    return stopping_probability(advantage, continue_cost), advantage, continue_cost


def _terminal_credit_loss(params: ForbearanceParams, leader_rounds: int, V_rec: float) -> float:
    trailer_rounds = max(leader_rounds - 1, 0)
    loser = recognised_loss(exposure(params, trailer_rounds), params.R_exit)
    winner = recognised_loss(exposure(params, leader_rounds), V_rec)
    return loser + winner


def _terminal_fresh_credit(params: ForbearanceParams, leader_rounds: int) -> float:
    trailer_rounds = max(leader_rounds - 1, 0)
    return (leader_rounds + trailer_rounds) * params.delta_L


def _terminal_breach_cost(
    params: ForbearanceParams,
    leader_rounds: int,
    cet1_headroom: float,
    V_rec: float,
    regime: str,
    h_rate: float,
) -> float:
    trailer_rounds = max(leader_rounds - 1, 0)
    if regime == "incurred_loss":
        loser_loss = recognised_loss(exposure(params, trailer_rounds), params.R_exit)
        winner_loss = recognised_loss(exposure(params, leader_rounds), V_rec)
        return breach_penalty(loser_loss, cet1_headroom, params, 1.0) + breach_penalty(
            winner_loss, cet1_headroom, params, params.delay_weight
        )
    prov_trailer = _provision(params, trailer_rounds, h_rate)
    prov_leader = _provision(params, leader_rounds, h_rate)
    headroom_trailer = cet1_headroom - prov_trailer / params.RWA
    headroom_leader = cet1_headroom - prov_leader / params.RWA
    loser_loss = recognised_loss(exposure(params, trailer_rounds), params.R_exit)
    winner_loss = recognised_loss(exposure(params, leader_rounds), V_rec)
    # Provisions already absorbed part of the loss; penalise residual shortfall.
    loser_residual = max(0.0, loser_loss - prov_trailer)
    winner_residual = max(0.0, winner_loss - prov_leader)
    return breach_penalty(loser_residual, headroom_trailer, params, 1.0) + breach_penalty(
        winner_residual, headroom_leader, params, 1.0
    )


def _expected_from_stop_path(
    p_stop_at: list[float],
    params: ForbearanceParams,
    cet1_headroom: float,
    V_rec: float,
    regime: str,
    h_rate: float,
) -> tuple[float, float, float, float]:
    """Exact expectation over the mixed escalation path.

    ``p_stop_at[m]`` is the probability that the responder exits when
    the leader has supported ``m`` times. Index 0 is unused.
    """

    max_rounds = params.max_rounds
    survival = 1.0
    e_rounds = 0.0
    e_fresh = 0.0
    e_loss = 0.0
    e_breach = 0.0
    for m in range(1, max_rounds + 1):
        p_stop = 1.0 if m == max_rounds else p_stop_at[m]
        mass = survival * p_stop
        e_rounds += mass * m
        e_fresh += mass * _terminal_fresh_credit(params, m)
        e_loss += mass * _terminal_credit_loss(params, m, V_rec)
        e_breach += mass * _terminal_breach_cost(
            params, m, cet1_headroom, V_rec, regime, h_rate
        )
        survival *= 1.0 - p_stop
        if survival <= 1e-15:
            break
    return e_rounds, e_fresh, e_loss, e_breach


def evaluate_regime(
    regime: str,
    cet1_headroom: float,
    params: ForbearanceParams | None = None,
    *,
    V_rec: float | None = None,
    h_rate: float = 0.0,
) -> RegimeResult:
    """Solve the mixed escalation equilibrium under one accounting regime."""

    params = ForbearanceParams() if params is None else params
    v_rec = params.V_rec if V_rec is None else V_rec
    if regime not in {"incurred_loss", "ifrs9"}:
        raise ValueError("regime must be 'incurred_loss' or 'ifrs9'")
    if cet1_headroom < 0:
        raise ValueError("cet1_headroom must be non-negative")

    h_star = solve_h_star(cet1_headroom, params, V_rec=v_rec)
    restructure_loss = immediate_restructure_loss(params)

    if regime == "incurred_loss":
        advantage, _, _ = incurred_effective_prize(cet1_headroom, params, v_rec)
        continue_cost = params.delta_L
        p_open = stopping_probability(advantage, continue_cost)
        entered = advantage > continue_cost
        if not entered:
            return RegimeResult(
                regime=regime,
                cet1_headroom=cet1_headroom,
                V_rec=v_rec,
                h_rate=0.0,
                h_star=h_star,
                entered=False,
                expected_rounds=0.0,
                expected_fresh_credit=0.0,
                expected_credit_loss=restructure_loss,
                expected_breach_cost=2.0
                * breach_penalty(
                    recognised_loss(params.L0, params.R_exit),
                    cet1_headroom,
                    params,
                    1.0,
                ),
                p_stop_open=1.0,
                V_eff_open=advantage,
                continue_cost_open=continue_cost,
                immediate_restructure_loss=restructure_loss,
            )
        p_path = [0.0] + [p_open] * params.max_rounds
        e_rounds, e_fresh, e_loss, e_breach = _expected_from_stop_path(
            p_path, params, cet1_headroom, v_rec, regime, 0.0
        )
        return RegimeResult(
            regime=regime,
            cet1_headroom=cet1_headroom,
            V_rec=v_rec,
            h_rate=0.0,
            h_star=h_star,
            entered=True,
            expected_rounds=e_rounds,
            expected_fresh_credit=e_fresh,
            expected_credit_loss=e_loss,
            expected_breach_cost=e_breach,
            p_stop_open=p_open,
            V_eff_open=advantage,
            continue_cost_open=continue_cost,
            immediate_restructure_loss=restructure_loss,
        )

    advantage, continue_cost, _ = ifrs9_opening_terms(cet1_headroom, h_rate, params, v_rec)
    p_open = stopping_probability(advantage, continue_cost)
    entered = advantage > continue_cost
    if not entered:
        # Early restructuring is strictly dominant: no fresh credit is injected.
        headroom_after = cet1_headroom - _provision(params, 0, h_rate) / params.RWA
        return RegimeResult(
            regime=regime,
            cet1_headroom=cet1_headroom,
            V_rec=v_rec,
            h_rate=h_rate,
            h_star=h_star,
            entered=False,
            expected_rounds=0.0,
            expected_fresh_credit=0.0,
            expected_credit_loss=restructure_loss,
            expected_breach_cost=2.0
            * breach_penalty(
                recognised_loss(params.L0, params.R_exit),
                headroom_after,
                params,
                1.0,
            ),
            p_stop_open=1.0,
            V_eff_open=advantage,
            continue_cost_open=continue_cost,
            immediate_restructure_loss=restructure_loss,
        )

    p_path = [0.0]
    for m in range(1, params.max_rounds + 1):
        p_m, _, _ = _ifrs9_round_probability(m, cet1_headroom, h_rate, params, v_rec)
        p_path.append(p_m)
    e_rounds, e_fresh, e_loss, e_breach = _expected_from_stop_path(
        p_path, params, cet1_headroom, v_rec, regime, h_rate
    )
    return RegimeResult(
        regime=regime,
        cet1_headroom=cet1_headroom,
        V_rec=v_rec,
        h_rate=h_rate,
        h_star=h_star,
        entered=True,
        expected_rounds=e_rounds,
        expected_fresh_credit=e_fresh,
        expected_credit_loss=e_loss,
        expected_breach_cost=e_breach,
        p_stop_open=p_open,
        V_eff_open=advantage,
        continue_cost_open=continue_cost,
        immediate_restructure_loss=restructure_loss,
    )


def solve_h_star(
    cet1_headroom: float,
    params: ForbearanceParams | None = None,
    *,
    V_rec: float | None = None,
    tol: float = 1e-10,
) -> float:
    """Critical calendar speed at which early restructuring strictly dominates.

    ``h_star`` is the smallest haircut rate such that the opening
    advantage of continuing no longer covers the cash injection plus
    the incremental calendar provision. Above this rate the first bank
    does not enter, expected forbearance rounds are zero, and the
    dollar-auction trap is broken.
    """

    params = ForbearanceParams() if params is None else params
    v_rec = params.V_rec if V_rec is None else V_rec

    def dominates(h_rate: float) -> bool:
        advantage, continue_cost, _ = ifrs9_opening_terms(
            cet1_headroom, h_rate, params, v_rec
        )
        return advantage <= continue_cost + 1e-12

    if dominates(0.0):
        return 0.0
    # Coverage saturates at 1, so search up to the rate that reaches full
    # coverage in one round, with a margin for the breach-cost term.
    hi = 1.0
    while not dominates(hi) and hi < 5.0:
        hi *= 2.0
    if not dominates(hi):
        return float(hi)
    lo = 0.0
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if dominates(mid):
            hi = mid
        else:
            lo = mid
    return float(hi)


def headroom_grid(start: float = 0.005, stop: float = 0.040, step: float = 0.005) -> np.ndarray:
    n = int(round((stop - start) / step)) + 1
    return np.round(np.linspace(start, stop, n), 10)
