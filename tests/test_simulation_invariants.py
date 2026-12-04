"""End-to-end invariant and out-of-sample stress tests for AutonomousPMSSimulator."""

import unittest

from src.simulator import AutonomousPMSSimulator
from src.universe import (
    build_asset_universe,
    build_client_profiles,
    generate_market_scenario,
)


class TestSimulationInvariants(unittest.TestCase):
    def test_50_accounts_two_years_zero_breaches_and_deterministic(self) -> None:
        assets = build_asset_universe()
        profiles_a = build_client_profiles(50, assets, seed=42, horizon_days=504)
        scen_a = generate_market_scenario(assets, days=504, seed=42, stress_mode="normal")
        sim_a = AutonomousPMSSimulator(
            assets=assets,
            profiles=profiles_a,
            scenario=scen_a,
            rebalance_interval_days=10,
            inject_rogue_agent=True,
            verify_invariants=True,
        )
        rep_a = sim_a.run()

        self.assertEqual(rep_a.n_accounts, 50)
        self.assertEqual(rep_a.n_days, 504)
        self.assertEqual(rep_a.trade_compliance_breaches, 0)
        self.assertEqual(rep_a.unsuitable_trades_executed, 0)
        self.assertEqual(rep_a.end_of_day_unremediated_breaches, 0)
        self.assertEqual(rep_a.conservation_invariant_failures, 0)
        self.assertGreater(rep_a.proposals_vetoed, 0)
        self.assertLess(rep_a.elapsed_seconds, 90.0)

        # Verify bit-exact determinism with a second shorter identical run
        profiles_b1 = build_client_profiles(10, assets, seed=77, horizon_days=60)
        scen_b1 = generate_market_scenario(assets, days=60, seed=77, stress_mode="normal")
        rep_b1 = AutonomousPMSSimulator(assets, profiles_b1, scen_b1, rebalance_interval_days=10).run()

        profiles_b2 = build_client_profiles(10, assets, seed=77, horizon_days=60)
        scen_b2 = generate_market_scenario(assets, days=60, seed=77, stress_mode="normal")
        rep_b2 = AutonomousPMSSimulator(assets, profiles_b2, scen_b2, rebalance_interval_days=10).run()

        self.assertEqual(rep_b1.total_final_nav, rep_b2.total_final_nav)
        self.assertEqual(rep_b1.total_trades_executed, rep_b2.total_trades_executed)

    def test_out_of_sample_stress_regimes_zero_breaches(self) -> None:
        assets = build_asset_universe()
        for idx, mode in enumerate(["credit_crash", "rate_shock", "adversarial_vol"]):
            seed = 200 + idx
            profiles = build_client_profiles(20, assets, seed=seed, horizon_days=180)
            scen = generate_market_scenario(assets, days=180, seed=seed, stress_mode=mode)
            rep = AutonomousPMSSimulator(
                assets=assets,
                profiles=profiles,
                scenario=scen,
                rebalance_interval_days=10,
                inject_rogue_agent=True,
                verify_invariants=True,
            ).run()
            self.assertEqual(rep.trade_compliance_breaches, 0, f"Breach in {mode}")
            self.assertEqual(rep.unsuitable_trades_executed, 0, f"Unsuitable trade in {mode}")
            self.assertEqual(rep.end_of_day_unremediated_breaches, 0, f"EOD breach in {mode}")
            self.assertEqual(rep.conservation_invariant_failures, 0, f"Conservation failure in {mode}")


if __name__ == "__main__":
    unittest.main()
