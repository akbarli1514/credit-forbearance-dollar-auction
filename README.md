# Credit forbearance as a dollar auction

I built this to put two facts next to each other. Shubik's dollar auction is an all-pay contest in which the loser also pays, and banks that evergreen a zombie loan are in something very close to that contest. The fresh liquidity is the bid. The recovery from staying in control is the prize. The loan already on the book is sunk. Under incurred-loss accounting the CET1 hit arrives only when someone stops, so the bank that recognises first is the one that pays the regulatory cost now. That is the trap.

The code solves the auction exactly, then uses the same stopping logic for two co-lending banks. The numbers below are from the run in `outputs/`.

## The auction

Two players bid for a prize of value \(V\). Bids are multiples of an increment \(\delta\), up to a common budget \(B\). The high bidder gets the prize. Both the winner and the runner-up pay their own highest bid:

\[
u_W = V - b_W, \qquad u_L = -b_L.
\]

With common knowledge of \(B\) and the rule that an indifferent player does not bid, backward induction has a closed form. O'Neill (1986) showed that the first player opens at

\[
b_1^\star = \left(\left(\frac{B}{\delta}-1\right) \bmod \left(\frac{V}{\delta}-1\right) + 1\right)\delta
\]

when \(B \ge V\) and the prize covers at least two increments. If \(B < V\), bidding the whole budget wins and cannot be raised, so the opening bid is \(B\). The second player does not enter. I check this by solving the game tree, not by plugging the formula in and stopping. For \(V = 1\), \(\delta = 0.05\) and \(B = 2.50\) (O'Neill's nickel example, scaled), both the tree and the formula open at \(0.60\). Player 1's payoff is \(0.40\). Player 2's payoff is \(0\).

The modular part is a sawtooth. With \(V = 1\) and \(\delta = 0.05\), the period is \(0.95\). The opening bid is \(0.05\) at \(B = 1.00\), climbs to \(0.85\) at \(B = 2.75\), and drops back to \(0.15\) at \(B = 3.00\). In every case on the grid the second player stays out. Full foresight deters.

A player who only looks one move ahead does the opposite. Stopping loses the sunk bid. Raising by \(\delta\) wins \(V\) if the other player then stops. That comparison keeps saying "raise" until the budget binds. At \(B = 2.50\) the winner pays \(2.50\) and the runner-up pays \(2.45\). Together they pay \(4.95\) for a prize of \(1\), and the winner's payoff is \(-1.50\).

There is also a symmetric mixed equilibrium of the discrete escalation stage, the one in which each player who is behind is kept indifferent. Ignoring sunk bids, stopping is worth \(0\) and raising is worth

\[
p_{\text{stop}}(V - \delta) + (1-p_{\text{stop}})(-\delta).
\]

Indifference requires

\[
p_{\text{stop}} = \frac{\delta}{V}.
\]

With \(V = 1\) and \(\delta = 0.05\), that probability is \(0.05\) at every interior round. The residual \(p_{\text{stop}} V - \delta\) is zero. Because the probability does not fall as the bids rise, the auction crosses the prize with positive probability whenever the budget allows it. On the grids I ran:

| Budget \(B\) | SPE opening bid | Naive total bids | \(P(\text{high bid} > V)\) | \(P(\text{total bids} > V)\) | Expected total bids |
|---:|---:|---:|---:|---:|---:|
| 1.00 | 0.05 | 1.95 | 0 | 0.599 | 1.233 |
| 1.50 | 0.55 | 2.95 | 0.358 | 0.599 | 1.521 |
| 2.50 | 0.60 | 4.95 | 0.358 | 0.599 | 1.796 |
| 3.00 | 0.15 | 5.95 | 0.358 | 0.599 | 1.858 |

Once \(B > V\), the probability that the high bid itself exceeds the prize is \((1 - \delta/V)^{V/\delta} = 0.95^{20} \approx 0.358\). It does not shrink as the budget gets larger. The dots on the chart are where each budget truncates the same survival curve.

![Survival of total bids under the mixed equilibrium](outputs/dollar_auction_escalation_trap.png)

## The bank version

Two banks each have an exposure \(L_0\) to the same distressed borrower. In a round a bank can inject fresh liquidity \(\Delta L\), or exit and recognise. The bank that stays in control recovers \(V_{\text{rec}}\). The bank that exits recovers \(R_{\text{exit}}\). Prior rolled-over credit is sunk if the borrower does not pay it back.

I use this calibration, in currency units, with risk-weighted assets fixed:

| | |
|---|---|
| Initial exposure \(L_0\) | 4.0 |
| Fresh credit per round \(\Delta L\) | 0.20 |
| Recovery if the bank stays in control \(V_{\text{rec}}\) | 1.60 |
| Recovery on exit \(R_{\text{exit}}\) | 0.40 |
| RWA | 100 |
| CET1 minimum \(k_{\min}\) | 10.5% |
| Breach penalty \(\kappa\) | 6 per unit of capital shortfall |
| Delay weight on the winner's breach | 0.30 |
| Stage 2 coverage, before any extra calendar step | 10% |

Headroom is \(\text{CET1} - k_{\min}\). A recognised loss \(L\) consumes \(L / \text{RWA}\) of the ratio. Anything beyond headroom is a shortfall, and I charge \(\kappa\) times that shortfall. Immediate recognition of both books, with no fresh credit, loses \(2(L_0 - R_{\text{exit}}) = 7.2\).

Under incurred-loss accounting the winner can postpone the breach. The cost of exiting now, and the cost of injecting once and winning because the other bank exits, are

\[
\begin{aligned}
C_{\text{exit}} &= (L_0 - R_{\text{exit}}) + \kappa \max(0,\; L_0 - R_{\text{exit}} - \text{headroom}\cdot\text{RWA}), \\
C_{\text{win}} &= (L_0 + \Delta L - V_{\text{rec}}) + 0.30\,\kappa \max(0,\; L_0 + \Delta L - V_{\text{rec}} - \text{headroom}\cdot\text{RWA}).
\end{aligned}
\]

The effective prize is \(V_{\text{eff}} = C_{\text{exit}} - C_{\text{win}}\). The mixed stopping probability is \(\Delta L / V_{\text{eff}}\) when that ratio is below one, and one otherwise. Tighter headroom raises \(C_{\text{exit}}\) by more than \(C_{\text{win}}\), so \(V_{\text{eff}}\) rises and the bank stops less often. That is the evergreening comparative static.

| CET1 headroom | \(V_{\text{eff}}\) | \(p_{\text{stop}}\) | Expected rounds | Expected credit loss |
|---:|---:|---:|---:|---:|
| 0.5% | 15.82 | 0.0126 | 78.61 | 37.24 |
| 1.0% | 13.72 | 0.0146 | 68.41 | 33.16 |
| 2.0% | 9.52 | 0.0210 | 47.59 | 24.84 |
| 4.0% | 1.00 | 0.2000 | 5.00 | 7.80 |

At 0.5% headroom the two banks expect to sink about 31.2 of fresh credit and to book a combined credit loss of 37.2, against 7.2 if both had restructured at once. At 4.0% headroom the same loan is rolled for 5 rounds and the credit loss is 7.8. The breach-cost column in the CSV is larger still, because a shortfall is penalised on top of the accounting loss. I do not treat that penalty as recovered credit.

## IFRS 9 and the calendar

IFRS 9 Stage 2 books lifetime expected credit loss when the exposure is forborne. I put a 10% coverage on the book at that point. EBA-style calendar provisioning then raises the haircut with the forbearance vintage:

\[
h_t = \min\bigl(1,\; 0.10 + h \cdot t\bigr), \qquad t \ge 0.
\]

The provision hits CET1 whether or not the bank exits, and the delay weight goes to 1. Continuing one more round therefore costs \(\Delta L\) plus the incremental provision, plus a breach charge if that provision itself uses up the remaining headroom. Early restructuring is strictly dominant when this continuation cost is at least the opening advantage. I call that critical speed \(h^\star\) and solve it by bisection.

At 1% CET1 headroom and \(V_{\text{rec}} = 1.60\), \(h^\star = 0.2265\). A calendar rate of \(h = 0.10\), below that threshold, cuts expected rounds from 68.41 to 1.62 and expected credit loss from 33.16 to 6.45. At \(h^\star\) and above, the first bank does not enter. Expected forbearance rounds are 0 and the credit loss is the immediate-restructuring figure, 7.2. Just below \(h^\star\) the auction still opens and then stops, so the loss is 6.2 rather than 7.2: one bank stays in control and recovers \(V_{\text{rec}}\). The thing the calendar removes is the long escalation, not every difference between \(V_{\text{rec}}\) and \(R_{\text{exit}}\).

\(h^\star\) rises with the borrower's recovery value, because a larger prize makes the bank more willing to pay the provision. At 1% headroom it is 0.036 when \(V_{\text{rec}} = 0.80\) and 0.560 when \(V_{\text{rec}} = 3.00\). To the right of that line the heatmap is the no-escalation region.

![Forbearance rounds and credit loss against CET1 headroom](outputs/zombie_lending_cet1_headroom.png)

![Escalation depth against recovery value and the calendar rate](outputs/calendar_provisioning_breakout.png)

## How to run it

```bash
pip install -e ".[dev]"
python -m forbearance_auction.run_analysis --outdir outputs
pytest
```

`run_analysis` writes three CSV tables and the three charts:

- `outputs/dollar_auction_spe_grid.csv`
- `outputs/forbearance_escalation_statics.csv`
- `outputs/ifrs9_provisioning_intervention.csv`
- `outputs/dollar_auction_escalation_trap.png`
- `outputs/zombie_lending_cet1_headroom.png`
- `outputs/calendar_provisioning_breakout.png`

The solvers live in `src/forbearance_auction/`. `solve_spe` is the backward induction. `mixed_strategy_equilibrium` is the discrete mixed equilibrium. `evaluate_regime` and `solve_h_star` are the banking calculations.

## What I am not claiming

O'Neill's equilibrium does not escalate. The escalation in the first chart is the mixed equilibrium, and the escalation in the banking charts is the same equilibrium with a CET1-adjusted prize. A bank that actually solved the finite game by backward induction, and believed the other bank had too, would open with a deterring exposure and stop. I do not think that is what weakly capitalised banks were doing in Japan in the 1990s or in the euro area after OMT. The mixed profile is the one that matches the evergreening facts. It is an equilibrium of the escalation stage, not a proof that every rational bank must roll the loan.

The calendar is a straight line in the forbearance vintage, capped at full coverage. The EBA and ECB schedules are vintage buckets, different for secured and unsecured exposures, and they are prudential backstops rather than the IFRS 9 number itself. I use the line because it has an exact \(h^\star\). It is not a transcription of Regulation (EU) 2019/630.

\(\kappa\) and the delay weight are not estimated. They are large enough that a 0.5% to 4.0% headroom range moves the stopping probability. A smaller penalty shortens the incurred-loss path and lowers \(h^\star\). Recovery is deterministic. There is no deposit run, no supervisor who forces recognition before \(h_t\) binds, and no third bank. Two symmetric books with a known budget is the O'Neill setting; real headroom is private and can be refilled.

## References

Shubik, M. (1971). The dollar auction game: A paradox in noncooperative behavior and escalation. *Journal of Conflict Resolution*, 15(1), 109–111.

O'Neill, B. (1986). International escalation and the dollar auction. *Journal of Conflict Resolution*, 30(1), 33–50.

Caballero, R. J., Hoshi, T., & Kashyap, A. K. (2008). Zombie lending and depressed restructuring in Japan. *American Economic Review*, 98(5), 1943–1977.

Acharya, V. V., Eisert, T., Eufinger, C., & Hirsch, C. (2019). Whatever it takes: The real effects of unconventional monetary policy. *Review of Financial Studies*, 32(9), 3366–3411.

IFRS 9, Financial Instruments. IASB, effective 2018. Lifetime expected credit losses in Stage 2 and Stage 3.

ECB (2018). Addendum to the ECB guidance to banks on non-performing loans: supervisory expectations for prudential provisioning of non-performing exposures. Calendar coverage of NPEs.

Regulation (EU) 2019/630 of 17 April 2019, the Pillar 1 backstop for non-performing exposures.
