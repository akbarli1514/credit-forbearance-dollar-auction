"""End-to-end generation of tables and charts."""

from pathlib import Path

from forbearance_auction.run_analysis import main


EXPECTED = [
    "dollar_auction_spe_grid.csv",
    "forbearance_escalation_statics.csv",
    "ifrs9_provisioning_intervention.csv",
    "dollar_auction_escalation_trap.png",
    "zombie_lending_cet1_headroom.png",
    "calendar_provisioning_breakout.png",
]


def test_run_analysis_writes_expected_outputs(tmp_path: Path):
    main(["--outdir", str(tmp_path)])
    for name in EXPECTED:
        path = tmp_path / name
        assert path.exists(), name
        assert path.stat().st_size > 0
    spe = (tmp_path / "dollar_auction_spe_grid.csv").read_text(encoding="utf-8")
    assert "spe_opening_bid" in spe
    assert "oneill_formula_bid" in spe
