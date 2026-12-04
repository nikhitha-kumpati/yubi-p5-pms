"""Empirical benchmarking harness across normal, adversarial, and 10x scale workloads."""

from __future__ import annotations

import platform
import time
from typing import List

import numpy as np

from src.simulator import AutonomousPMSSimulator
from src.universe import (
    build_asset_universe,
    build_client_profiles,
    generate_market_scenario,
)


def run_benchmarks() -> None:
    print(f"Environment: Python {platform.python_version()} | {platform.platform()}")
    assets = build_asset_universe()

    configs = [
        ("Baseline (50 accts, 504d, normal)", 50, 504, 42, "normal", False),
        ("Adversarial Rogue + Credit Crash (50 accts, 504d)", 50, 504, 99, "credit_crash", True),
        ("Rate Hike Shock Out-of-Sample (50 accts, 504d)", 50, 504, 123, "rate_shock", True),
        ("10x Scale Stress (500 accts, 126d)", 500, 126, 7, "normal", True),
    ]

    for label, n_acc, n_days, seed, mode, rogue in configs:
        profiles = build_client_profiles(n_acc, assets, seed=seed, horizon_days=n_days)
        scenario = generate_market_scenario(assets, days=n_days, seed=seed, stress_mode=mode)

        t0 = time.perf_counter()
        sim = AutonomousPMSSimulator(
            assets=assets,
            profiles=profiles,
            scenario=scenario,
            rebalance_interval_days=10,
            inject_rogue_agent=rogue,
            verify_invariants=True,
        )
        rep = sim.run()
        dt = time.perf_counter() - t0
        acct_days = n_acc * n_days
        throughput = acct_days / max(dt, 1e-6)

        print(
            f"[{label}] time={dt:.2f}s | throughput={throughput:,.0f} acct-days/s | "
            f"trades={rep.total_trades_executed} | vetoes={rep.proposals_vetoed} | "
            f"breaches={rep.trade_compliance_breaches}/{rep.end_of_day_unremediated_breaches} | "
            f"mean_ret={rep.mean_annualized_return * 100:.2f}% | sharpe={rep.mean_sharpe_ratio:.2f} | "
            f"worst_mdd={rep.worst_max_drawdown * 100:.2f}%"
        )

    # Measure micro-latency percentiles of compliance evaluation across accounts
    profiles = build_client_profiles(50, assets, seed=42, horizon_days=252)
    scenario = generate_market_scenario(assets, days=252, seed=42)
    sim = AutonomousPMSSimulator(assets=assets, profiles=profiles, scenario=scenario)
    prices = scenario.price_map(0)
    latencies_us: List[float] = []
    for acc in sim.accounts.values():
        t_start = time.perf_counter_ns()
        sim.compliance.audit_portfolio(acc, prices)
        latencies_us.append((time.perf_counter_ns() - t_start) / 1000.0)

    p50, p95, p99 = np.percentile(latencies_us, [50, 95, 99])
    print(f"ComplianceKernel.audit_portfolio latency: p50={p50:.2f}us | p95={p95:.2f}us | p99={p99:.2f}us")


if __name__ == "__main__":
    run_benchmarks()
