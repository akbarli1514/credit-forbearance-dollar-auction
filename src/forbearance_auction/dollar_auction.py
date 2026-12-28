"""Finite-budget Shubik (1971) dollar auction.

Two players bid for a prize of value ``V``. The highest bidder wins the
prize, but both the winner and the runner-up pay their own highest bid.
Bids lie on the grid ``delta, 2*delta, ..., B``. Jump bids are allowed in
the complete-information game solved by backward induction.

O'Neill (1986) showed that when both players have the same finite budget
and an indifferent player does not bid, the unique subgame-perfect
opening bid is the modular quantity

    ((B_units - 1) mod (V_units - 1) + 1) * delta

and the second player never enters. Escalation is therefore not an
equilibrium of the fully rational finite game. It appears under myopic
best replies and under the symmetric mixed-strategy equilibrium of the
discrete escalation stage, where each player stops with probability
``delta / V`` and total bids exceed ``V`` with positive probability.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable

import numpy as np


Number = float


@dataclass(frozen=True)
class DollarAuctionSpec:
    """Parameters of a two-player finite-budget dollar auction."""

    prize: float = 1.0
    budget: float = 2.5
    delta: float = 0.05

    def __post_init__(self) -> None:
        if self.prize <= 0 or self.budget <= 0 or self.delta <= 0:
            raise ValueError("prize, budget, and delta must be positive")
        _to_units(self.prize, self.delta, "prize")
        _to_units(self.budget, self.delta, "budget")


@dataclass(frozen=True)
class SPEResult:
    """Subgame-perfect equilibrium of the finite-budget auction."""

    prize: float
    budget: float
    delta: float
    opening_bid: float
    formula_opening_bid: float
    player2_response: float | None
    player2_enters: bool
    player1_payoff: float
    player2_payoff: float
    outcome: str
    bid_path: tuple[float, ...]
    safe_bids: tuple[float, ...]


@dataclass(frozen=True)
class MixedStrategyResult:
    """Symmetric mixed-strategy equilibrium of the discrete escalation stage."""

    prize: float
    budget: float
    delta: float
    p_stop: float
    p_continue: float
    high_bid_support: tuple[float, ...]
    high_bid_probs: tuple[float, ...]
    total_bid_support: tuple[float, ...]
    total_bid_probs: tuple[float, ...]
    expected_high_bid: float
    expected_total_bids: float
    prob_high_bid_exceeds_prize: float
    prob_total_bids_exceed_prize: float
    indifference_residual: float
    expected_payoff_entrant: float


@dataclass(frozen=True)
class NaiveEscalationResult:
    """Myopic escalation path in which the player who is behind always raises."""

    prize: float
    budget: float
    delta: float
    high_bid: float
    runner_up_bid: float
    total_bids: float
    winner_payoff: float
    loser_payoff: float
    bid_path: tuple[float, ...]


def _to_units(amount: float, delta: float, name: str) -> int:
    units = amount / delta
    rounded = int(round(units))
    if abs(units - rounded) > 1e-8:
        raise ValueError(f"{name}={amount} is not an integer multiple of delta={delta}")
    return rounded


def _from_units(units: int, delta: float) -> float:
    return round(float(units) * float(delta), 10)


def oneill_opening_bid(budget: float, delta: float, prize: float = 1.0) -> float:
    """O'Neill (1986) opening bid for equal budgets.

    With prize and budget measured in bid increments, and with the
    convention that an indifferent player does not bid, the first player
    opens at

        ((b - 1) mod (v - 1) + 1) * delta

    whenever ``b >= v`` and ``v >= 2``. If the budget is smaller than the
    prize, bidding the entire budget wins the prize at a profit and
    cannot be raised, so the opening bid equals the budget.
    """

    b = _to_units(budget, delta, "budget")
    v = _to_units(prize, delta, "prize")
    if b <= 0:
        return 0.0
    if v <= 1:
        return _from_units(min(b, 1), delta)
    if b < v:
        return _from_units(b, delta)
    opening_units = ((b - 1) % (v - 1)) + 1
    return _from_units(opening_units, delta)


def safe_bids(budget: float, delta: float, prize: float = 1.0) -> tuple[float, ...]:
    """Bids that deter any profitable raise under O'Neill's tie-break rule.

    Safe bids are the budget and every bid below it by a multiple of
    ``prize - delta``. A standing safe bid is never answered.
    """

    b = _to_units(budget, delta, "budget")
    v = _to_units(prize, delta, "prize")
    if b <= 0:
        return tuple()
    step = max(v - 1, 1)
    units = []
    current = b
    while current >= 1:
        units.append(current)
        current -= step
    units.sort()
    return tuple(_from_units(u, delta) for u in units)


def solve_spe(
    budget: float,
    delta: float,
    prize: float = 1.0,
    *,
    indifferent_bids: bool = False,
) -> SPEResult:
    """Exact backward-induction SPE for arbitrary budget and increment.

    The state is the mover's own last bid and the opponent's standing
    bid. The mover may stop or jump to any higher legal bid. By default
    an indifferent player stops, which is O'Neill's convention and
    reproduces the modular opening bid. Setting ``indifferent_bids``
    switches the period from ``prize - delta`` to ``prize``.
    """

    spec = DollarAuctionSpec(prize=prize, budget=budget, delta=delta)
    b = _to_units(spec.budget, spec.delta, "budget")
    v = _to_units(spec.prize, spec.delta, "prize")

    @lru_cache(maxsize=None)
    def value(own: int, opp: int) -> tuple[float, float, int | None]:
        """Payoffs for (mover, opponent) and the mover's bid, or None to stop."""

        best_m = -float(own)
        best_o = (float(v - opp) if opp > 0 else 0.0)
        best_act: int | None = None

        if opp < b:
            for bid in range(opp + 1, b + 1):
                if bid >= b:
                    mover_pay, opp_pay = float(v - bid), -float(opp)
                else:
                    opp_m, opp_o, _ = value(opp, bid)
                    mover_pay, opp_pay = opp_o, opp_m
                if mover_pay > best_m + 1e-12:
                    best_m, best_o, best_act = mover_pay, opp_pay, bid
                elif abs(mover_pay - best_m) <= 1e-12:
                    if indifferent_bids:
                        if best_act is None or bid < best_act:
                            best_m, best_o, best_act = mover_pay, opp_pay, bid
                    elif best_act is not None and bid < best_act:
                        best_m, best_o, best_act = mover_pay, opp_pay, bid
        return best_m, best_o, best_act

    def opening(second_chance: bool) -> tuple[float, float, int | None]:
        # If the first player passes, the second player may open. If both
        # pass, the prize is unsold and both payoffs are zero.
        if second_chance:
            best_m, best_o, best_act = 0.0, 0.0, None
        else:
            other_m, other_o, _ = opening(True)
            best_m, best_o, best_act = other_o, other_m, None

        for bid in range(1, b + 1):
            if bid >= b:
                mover_pay, opp_pay = float(v - bid), 0.0
            else:
                opp_m, opp_o, _ = value(0, bid)
                mover_pay, opp_pay = opp_o, opp_m
            if mover_pay > best_m + 1e-12:
                best_m, best_o, best_act = mover_pay, opp_pay, bid
            elif abs(mover_pay - best_m) <= 1e-12:
                if indifferent_bids:
                    if best_act is None or bid < best_act:
                        best_m, best_o, best_act = mover_pay, opp_pay, bid
                elif best_act is not None and bid < best_act:
                    best_m, best_o, best_act = mover_pay, opp_pay, bid
        return best_m, best_o, best_act

    p1, p2, opening_units = opening(False)
    response_units: int | None = None
    path: list[int] = []
    if opening_units is not None:
        path.append(opening_units)
        if opening_units < b:
            _, _, response_units = value(0, opening_units)
            if response_units is not None:
                path.append(response_units)
                own, opp = opening_units, response_units
                # Follow the SPE path until someone stops or the budget binds.
                while opp < b:
                    _, _, nxt = value(own, opp)
                    if nxt is None:
                        break
                    path.append(nxt)
                    own, opp = opp, nxt

    opening_bid = _from_units(opening_units, delta) if opening_units is not None else 0.0
    response_bid = _from_units(response_units, delta) if response_units is not None else None
    enters = response_units is not None
    outcome = "full_escalation" if enters else "deter"
    formula = oneill_opening_bid(budget, delta, prize) if not indifferent_bids else float("nan")

    return SPEResult(
        prize=prize,
        budget=budget,
        delta=delta,
        opening_bid=opening_bid,
        formula_opening_bid=formula,
        player2_response=response_bid,
        player2_enters=enters,
        player1_payoff=p1 * delta,
        player2_payoff=p2 * delta,
        outcome=outcome,
        bid_path=tuple(_from_units(u, delta) for u in path),
        safe_bids=safe_bids(budget, delta, prize),
    )


def naive_escalation(budget: float, delta: float, prize: float = 1.0) -> NaiveEscalationResult:
    """Myopic path: the player who is behind always raises by ``delta``.

    Each raise is a best reply only to the belief that the opponent will
    stop next. Because that belief is false at every step, bidding
    continues until the budget binds. The winner pays ``B`` and the
    runner-up pays ``B - delta``.
    """

    b = _to_units(budget, delta, "budget")
    v = _to_units(prize, delta, "prize")
    if b < 1:
        raise ValueError("budget must allow at least one bid")
    path = list(range(1, b + 1))
    high = b
    runner = b - 1
    winner_payoff = (v - high) * delta
    loser_payoff = -runner * delta
    return NaiveEscalationResult(
        prize=prize,
        budget=budget,
        delta=delta,
        high_bid=_from_units(high, delta),
        runner_up_bid=_from_units(runner, delta),
        total_bids=_from_units(high + runner, delta),
        winner_payoff=winner_payoff,
        loser_payoff=loser_payoff,
        bid_path=tuple(_from_units(u, delta) for u in path),
    )


def mixed_strategy_equilibrium(
    budget: float,
    delta: float,
    prize: float = 1.0,
) -> MixedStrategyResult:
    """Symmetric mixed-strategy Nash equilibrium of the escalation stage.

    Once both players have entered, the player who is behind is
    indifferent between stopping and raising by ``delta`` when the
    opponent stops with probability

        p_stop = delta / prize.

    Past bids are sunk, so the same stopping probability applies at
    every interior round. With finite budget ``B``, play is truncated
    when the next raise would exceed ``B``: a player who can raise to
    ``B`` does so, because the opponent cannot answer. The terminal
    distribution is computed exactly, not by simulation.

    Indifference (incremental payoffs, sunk bids ignored):

        p_stop * (prize - delta) + (1 - p_stop) * (-delta) = 0
        <=>  p_stop * prize - delta = 0.
    """

    spec = DollarAuctionSpec(prize=prize, budget=budget, delta=delta)
    n = _to_units(spec.budget, spec.delta, "budget")
    p_stop = min(1.0, spec.delta / spec.prize)
    p_continue = 1.0 - p_stop

    # Player 1 opens at delta. The responder is then the first player who
    # can stop. High-bid level m means the auction ends at m increments.
    high_probs = np.zeros(n + 1)
    survival = 1.0
    for m in range(1, n):
        high_probs[m] = survival * p_stop
        survival *= p_continue
    high_probs[n] = survival

    high_support = tuple(_from_units(m, delta) for m in range(1, n + 1))
    high_prob_t = tuple(float(high_probs[m]) for m in range(1, n + 1))

    total_support = []
    total_probs = []
    for m in range(1, n + 1):
        total_support.append(_from_units(m + (m - 1), delta))
        total_probs.append(float(high_probs[m]))

    expected_high = float(sum(h * p for h, p in zip(high_support, high_prob_t)))
    expected_total = float(sum(t * p for t, p in zip(total_support, total_probs)))
    prob_high_exceeds = float(
        sum(p for h, p in zip(high_support, high_prob_t) if h > prize + 1e-12)
    )
    prob_total_exceeds = float(
        sum(p for t, p in zip(total_support, total_probs) if t > prize + 1e-12)
    )

    residual = p_stop * prize - delta
    expected_payoff = _entrant_expected_payoff(
        n=n, prize_units=_to_units(prize, delta, "prize"), p_stop=p_stop, delta=delta
    )

    return MixedStrategyResult(
        prize=prize,
        budget=budget,
        delta=delta,
        p_stop=p_stop,
        p_continue=p_continue,
        high_bid_support=high_support,
        high_bid_probs=high_prob_t,
        total_bid_support=tuple(total_support),
        total_bid_probs=tuple(total_probs),
        expected_high_bid=expected_high,
        expected_total_bids=expected_total,
        prob_high_bid_exceeds_prize=prob_high_exceeds,
        prob_total_bids_exceed_prize=prob_total_exceeds,
        indifference_residual=residual,
        expected_payoff_entrant=expected_payoff,
    )


def _entrant_expected_payoff(n: int, prize_units: int, p_stop: float, delta: float) -> float:
    """Expected payoff of the opening bidder under the mixed profile.

    The opener bids one increment. Thereafter each player who is behind
    stops with probability ``p_stop``. If the standing bid reaches the
    budget, the opponent cannot raise and the player who bid the budget
    wins.
    """

    # Work in currency units. State: current high-bid units, and whose
    # turn it is relative to the opener. Compute opener payoff by
    # backward recursion on the high bid.
    prize = prize_units * delta
    p_cont = 1.0 - p_stop

    # value_for_opener[m] = expected opener payoff when the standing bid
    # is m units and the opener is NOT the standing high bidder, so it is
    # the opener's turn. Defined for m = 1..n-1 when the opener's own bid
    # is m-1, except the opener's first bid is 1 and then it is the
    # responder's turn. Use two arrays.
    # opener_turn[m]: standing bid m, opener to move, opener's bid = m-1
    # responder_turn[m]: standing bid m, responder to move, responder's bid = m-1

    opener_turn = [0.0] * (n + 1)
    responder_turn = [0.0] * (n + 1)

    # Terminal: standing bid n. The player who did not bid n cannot move.
    # If opener bid n, opener payoff = prize - n*delta, else opener bid n-1
    # and payoff = -(n-1)*delta.
    # These terminals are applied when a raise to n occurs.

    for m in range(n - 1, 0, -1):
        # Responder to move, standing bid m, responder bid m-1.
        # Stop: responder payoff = -(m-1)*delta, opener payoff = prize - m*delta
        # Raise to m+1:
        stop_opener = prize - m * delta
        if m + 1 == n:
            # Responder bids n and wins. Opener bid m, payoff = -m*delta
            raise_opener = -m * delta
        else:
            # Responder bids m+1, then opener faces standing bid m+1.
            raise_opener = opener_turn[m + 1]
        responder_turn[m] = p_stop * stop_opener + p_cont * raise_opener

        # Opener to move, standing bid m, opener bid m-1.
        stop_opener_own = -(m - 1) * delta
        if m + 1 == n:
            raise_opener_own = prize - n * delta
        else:
            raise_opener_own = responder_turn[m + 1]
        # On the equilibrium path the opener mixes with the same p_stop
        # whenever indifferent. At the budget boundary the opener raises
        # for sure if that wins, which is already encoded by m+1==n.
        if m + 1 == n:
            opener_turn[m] = raise_opener_own
        else:
            # Interior mixed play: opener stops w.p. p_stop.
            opener_turn[m] = p_stop * stop_opener_own + p_cont * raise_opener_own

    # After the opening bid of 1, it is the responder's turn.
    if n == 1:
        return prize - delta
    return float(responder_turn[1])


def survival_curve(result: MixedStrategyResult, grid: Iterable[float] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Survival function of total bids relative to the prize."""

    totals = np.asarray(result.total_bid_support, dtype=float) / result.prize
    probs = np.asarray(result.total_bid_probs, dtype=float)
    if grid is None:
        xs = np.unique(np.concatenate([[0.0], totals, [totals.max() + result.delta / result.prize]]))
    else:
        xs = np.asarray(list(grid), dtype=float)
    survival = np.array([probs[totals >= x - 1e-12].sum() for x in xs], dtype=float)
    return xs, survival
