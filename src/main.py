"""CLI entrypoint for the Autonomous Portfolio Management System."""

from __future__ import annotations

import argparse
import json
from typing import Optional, Sequence

from src.simulator import AutonomousPMSSimulator, SimulationReport
from src.universe import (
    build_asset_universe,
    build_client_profiles,
    generate_market_scenario,
)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Yubi Autonomous Multi-Agent Portfolio Management System"
    )
    parser.add_argument("--accounts", type=int, default=50, help="Number of distinct client accounts")
    parser.add_argument("--days", type=int, default=504, help="Simulated trading days (504 = 2 years)")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    parser.add_argument(
        "--stress-mode",
        choices=["normal", "rate_shock", "credit_crash", "adversarial_vol"],
        default="normal",
        help="Market regime stress scenario",
    )
    parser.add_argument(
        "--inject-rogue",
        action="store_true",
        help="Inject adversarial policy-violating proposals from RogueAgent",
    )
    parser.add_argument(
        "--verify-invariants",
        action="store_true",
        help="Assert strict post-trade compliance and accounting invariants on every step",
    )
    parser.add_argument("--json", action="store_true", help="Print full JSON report")
    return parser.parse_args(argv)


def format_summary(report: SimulationReport) -> str:
    lines = [
        "=== Yubi Autonomous Portfolio Management System ===",
        f"Accounts: {report.n_accounts} | Horizon: {report.n_days} days | Stress: {report.stress_mode} | Rogue Injection: {report.adversarial_mode}",
        f"Elapsed: {report.elapsed_seconds:.3f}s | Executed Trades: {report.total_trades_executed}",
        f"Proposals -> Approved: {report.proposals_approved} | Clipped: {report.proposals_clipped} | Vetoed: {report.proposals_vetoed} | Remediation: {report.remediation_actions}",
        f"INVARIANTS -> Trade Breaches: {report.trade_compliance_breaches} | Unsuitable Trades: {report.unsuitable_trades_executed} | EOD Unremediated: {report.end_of_day_unremediated_breaches} | Conservation Failures: {report.conservation_invariant_failures}",
        f"AUM -> Initial: ${report.total_initial_nav:,.2f} | Net Contributions: ${report.total_net_contributions:,.2f} | Final: ${report.total_final_nav:,.2f} | Fees: ${report.total_fees_paid:,.2f}",
        f"Performance -> Mean Ann. Return: {report.mean_annualized_return * 100:.2f}% | Mean Sharpe: {report.mean_sharpe_ratio:.2f} | Worst Max Drawdown: {report.worst_max_drawdown * 100:.2f}% | Mean Ann. Turnover: {report.mean_annual_turnover * 100:.1f}%",
    ]
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    assets = build_asset_universe()
    profiles = build_client_profiles(args.accounts, assets, seed=args.seed, horizon_days=args.days)
    scenario = generate_market_scenario(
        assets, days=args.days, seed=args.seed, stress_mode=args.stress_mode
    )

    sim = AutonomousPMSSimulator(
        assets=assets,
        profiles=profiles,
        scenario=scenario,
        rebalance_interval_days=10,
        inject_rogue_agent=args.inject_rogue,
        verify_invariants=args.verify_invariants,
    )
    report = sim.run()

    if args.json:
        payload = {
            "n_accounts": report.n_accounts,
            "n_days": report.n_days,
            "stress_mode": report.stress_mode,
            "adversarial_mode": report.adversarial_mode,
            "elapsed_seconds": report.elapsed_seconds,
            "total_trades_executed": report.total_trades_executed,
            "proposals_approved": report.proposals_approved,
            "proposals_clipped": report.proposals_clipped,
            "proposals_vetoed": report.proposals_vetoed,
            "remediation_actions": report.remediation_actions,
            "trade_compliance_breaches": report.trade_compliance_breaches,
            "unsuitable_trades_executed": report.unsuitable_trades_executed,
            "end_of_day_unremediated_breaches": report.end_of_day_unremediated_breaches,
            "conservation_invariant_failures": report.conservation_invariant_failures,
            "mean_annualized_return": round(report.mean_annualized_return, 6),
            "mean_sharpe_ratio": round(report.mean_sharpe_ratio, 4),
            "worst_max_drawdown": round(report.worst_max_drawdown, 6),
            "mean_annual_turnover": round(report.mean_annual_turnover, 6),
        }
        print(json.dumps(payload, indent=2))
    else:
        print(format_summary(report))

    if (
        report.trade_compliance_breaches > 0
        or report.unsuitable_trades_executed > 0
        or report.end_of_day_unremediated_breaches > 0
        or report.conservation_invariant_failures > 0
    ):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
