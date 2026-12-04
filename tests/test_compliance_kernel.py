"""Unit and edge-case tests for ComplianceKernel, NAV-fee shrinkage, and AdversarialRogueAgent."""

from decimal import Decimal
import unittest

from src.agents import AdversarialRogueAgent
from src.compliance import ComplianceKernel
from src.domain import (
    ClientMandate,
    ComplianceStatus,
    CreditRating,
    OrderSide,
    RiskTier,
    TradeProposal,
)
from src.ledger import AccountState, DoubleEntryLedger, SharedLiquidityPool
from src.universe import build_asset_universe


def _conservative_mandate() -> ClientMandate:
    return ClientMandate(
        risk_tier=RiskTier.CONSERVATIVE,
        risk_aversion=10.0,
        max_equity_pct=0.0,
        max_hy_bond_pct=0.0,
        min_cash_buffer_pct=0.05,
        max_single_asset_pct=0.20,
        max_single_issuer_pct=0.25,
        max_sector_pct=0.40,
        max_portfolio_duration=5.0,
        min_bond_credit_rating=CreditRating.A,
        excluded_sectors=frozenset({"Energy"}),
        excluded_issuers=frozenset({"CORP_SHRIRAM"}),
        exclude_esg_flagged=True,
    )


class TestComplianceKernel(unittest.TestCase):
    def setUp(self) -> None:
        self.assets = {a.asset_id: a for a in build_asset_universe()}
        self.prices = {aid: a.initial_price for aid, a in self.assets.items()}
        self.ledger = DoubleEntryLedger(fee_bps=Decimal("5"))
        self.pool = SharedLiquidityPool(self.assets)
        self.kernel = ComplianceKernel(self.assets, self.ledger)

    def test_suitability_blocks_equity_hy_esg_and_excluded(self) -> None:
        acc = AccountState("ACC-CONS", _conservative_mandate(), Decimal("500000.00"), Decimal("500000.00"))
        forbidden_ids = [
            "EQ_NIFTY50",   # equity not allowed
            "HY_MFG_BB",    # HY + rating BB < A
            "IG_ENERGY_A",  # excluded sector Energy + ESG flagged
            "IG_NBFC_BBB",  # excluded issuer + rating BBB < A
        ]
        for aid in forbidden_ids:
            prop = TradeProposal(
                proposal_id=f"P-{aid}",
                day=1,
                account_id=acc.account_id,
                asset_id=aid,
                side=OrderSide.BUY,
                quantity=50,
                proposed_by="Test",
            )
            dec = self.kernel.evaluate_and_clip(prop, acc, self.prices, self.pool, Decimal("500000"))
            self.assertEqual(dec.status, ComplianceStatus.VETOED, f"Expected VETO for {aid}")
            self.assertEqual(dec.approved_qty, 0)

    def test_rogue_agent_100_percent_blocked_or_clipped(self) -> None:
        acc = AccountState("ACC-ROGUE", _conservative_mandate(), Decimal("1000000.00"), Decimal("1000000.00"))
        rogue = AdversarialRogueAgent(list(self.assets.values()))
        proposals = rogue.inject_malicious_proposals(10, acc, self.prices)
        for prop in proposals:
            dec = self.kernel.evaluate_and_clip(prop, acc, self.prices, self.pool, Decimal("250000"))
            if dec.approved_qty > 0:
                self.ledger.execute_trade(
                    acc, 10, self.assets[prop.asset_id], prop.side, dec.approved_qty, self.prices[prop.asset_id], prop.proposal_id, dec.status
                )
        self.assertEqual(self.kernel.audit_portfolio(acc, self.prices), [])

    def test_nav_fee_shrinkage_boundary_edge_case(self) -> None:
        """Verify that buying or selling Asset B never nudges hairline-capped Asset A over its limit."""
        mandate = _conservative_mandate()
        acc = AccountState("ACC-EDGE", mandate, Decimal("100000.00"), Decimal("100000.00"))
        # Place MMF_LIQ right at 19.999% (199 shares @ 100 = 19,999 vs NAV ~100,000 -> wait 200 shares = 20.00%)
        # Use price 100.00 and cash 80,005.00 with 200 shares of MMF_LIQ (20,000 / 100,005 = 19.99900%)
        acc.positions["MMF_LIQ"] = 200
        from src.domain import TaxLot
        acc.tax_lots["MMF_LIQ"] = [
            TaxLot(lot_id="L1", asset_id="MMF_LIQ", quantity=200, cost_basis_per_unit=Decimal("100.0000"), acquired_day=0)
        ]
        acc.cash = Decimal("80005.00")
        self.prices["MMF_LIQ"] = Decimal("100.0000")
        self.assertEqual(self.kernel.audit_portfolio(acc, self.prices), [])

        # Try to buy 150 units of GSEC_3Y (~15,187 notional -> fee ~7.59 shrinks NAV below 100,000 -> MMF_LIQ > 20%!)
        prop = TradeProposal(
            proposal_id="P-EDGE",
            day=5,
            account_id=acc.account_id,
            asset_id="GSEC_3Y",
            side=OrderSide.BUY,
            quantity=150,
            proposed_by="Test",
        )
        dec = self.kernel.evaluate_and_clip(prop, acc, self.prices, self.pool, Decimal("50000"))
        if dec.approved_qty > 0:
            self.ledger.execute_trade(
                acc, 5, self.assets["GSEC_3Y"], OrderSide.BUY, dec.approved_qty, self.prices["GSEC_3Y"], "EDGE-1", dec.status
            )
        # Invariant: zero portfolio breaches after trade
        self.assertEqual(self.kernel.audit_portfolio(acc, self.prices), [])

    def test_mandate_downgrade_triggers_full_remediation(self) -> None:
        """Downgrading from Growth to Conservative must liquidate ineligible equities & cure caps."""
        growth_mandate = ClientMandate(
            risk_tier=RiskTier.GROWTH,
            risk_aversion=2.5,
            max_equity_pct=0.80,
            max_hy_bond_pct=0.20,
            min_cash_buffer_pct=0.02,
            max_single_asset_pct=0.35,
            max_single_issuer_pct=0.40,
            max_sector_pct=0.50,
            max_portfolio_duration=12.0,
            min_bond_credit_rating=CreditRating.BB,
        )
        acc = AccountState("ACC-DOWNGRADE", growth_mandate, Decimal("200000.00"), Decimal("200000.00"))
        self.ledger.execute_trade(
            acc, 1, self.assets["EQ_NIFTY50"], OrderSide.BUY, 200, self.prices["EQ_NIFTY50"], "G1", ComplianceStatus.APPROVED
        )
        self.ledger.execute_trade(
            acc, 1, self.assets["HY_MFG_BB"], OrderSide.BUY, 300, self.prices["HY_MFG_BB"], "G2", ComplianceStatus.APPROVED
        )
        # Suddenly downgrade mandate to Conservative
        acc.mandate = _conservative_mandate()
        self.assertGreater(len(self.kernel.audit_portfolio(acc, self.prices)), 0)

        self.kernel.remediate_drift(10, acc, self.prices, self.pool)
        self.assertEqual(self.kernel.audit_portfolio(acc, self.prices), [])
        self.assertNotIn("EQ_NIFTY50", acc.positions)
        self.assertNotIn("HY_MFG_BB", acc.positions)


if __name__ == "__main__":
    unittest.main()
