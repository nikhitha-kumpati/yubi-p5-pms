"""Unit tests for DoubleEntryLedger, tax-lot accounting, and SharedLiquidityPool."""

from decimal import Decimal
import unittest

from src.domain import (
    AssetClass,
    ClientMandate,
    ComplianceStatus,
    CreditRating,
    OrderSide,
    RiskTier,
)
from src.ledger import (
    AccountState,
    DoubleEntryLedger,
    LedgerInvariantError,
    SharedLiquidityPool,
)
from src.universe import build_asset_universe


def _default_mandate() -> ClientMandate:
    return ClientMandate(
        risk_tier=RiskTier.BALANCED,
        risk_aversion=4.0,
        max_equity_pct=0.60,
        max_hy_bond_pct=0.10,
        min_cash_buffer_pct=0.05,
        max_single_asset_pct=0.25,
        max_single_issuer_pct=0.30,
        max_sector_pct=0.40,
        max_portfolio_duration=8.0,
        min_bond_credit_rating=CreditRating.BBB,
        tax_sensitive=True,
    )


class TestLedgerAndLiquidity(unittest.TestCase):
    def setUp(self) -> None:
        self.assets = {a.asset_id: a for a in build_asset_universe()}
        self.ledger = DoubleEntryLedger(fee_bps=Decimal("10"))
        self.account = AccountState(
            account_id="ACC-TEST",
            mandate=_default_mandate(),
            cash=Decimal("100000.00"),
            initial_capital=Decimal("100000.00"),
        )

    def test_idempotency_prevents_double_allocation(self) -> None:
        asset = self.assets["GSEC_3Y"]
        px = Decimal("100.0000")
        self.ledger.execute_trade(
            account=self.account,
            day=1,
            asset=asset,
            side=OrderSide.BUY,
            quantity=100,
            price=px,
            idempotency_key="UNIQUE-KEY-1",
            status=ComplianceStatus.APPROVED,
        )
        with self.assertRaises(LedgerInvariantError):
            self.ledger.execute_trade(
                account=self.account,
                day=1,
                asset=asset,
                side=OrderSide.BUY,
                quantity=100,
                price=px,
                idempotency_key="UNIQUE-KEY-1",
                status=ComplianceStatus.APPROVED,
            )

    def test_hifo_tax_lot_consumption_and_nav_conservation(self) -> None:
        asset = self.assets["EQ_NIFTY50"]
        # Buy 10 shares at 200 and 10 shares at 250
        self.ledger.execute_trade(
            self.account, 1, asset, OrderSide.BUY, 10, Decimal("200.0000"), "K1", ComplianceStatus.APPROVED, True
        )
        self.ledger.execute_trade(
            self.account, 2, asset, OrderSide.BUY, 10, Decimal("250.0000"), "K2", ComplianceStatus.APPROVED, True
        )
        # Sell 10 shares at 230 with HIFO -> consumes 250 lot -> realized PnL = -200.00
        trade = self.ledger.execute_trade(
            self.account, 3, asset, OrderSide.SELL, 10, Decimal("230.0000"), "K3", ComplianceStatus.APPROVED, True
        )
        self.assertEqual(trade.realized_pnl, Decimal("-200.00"))
        self.assertEqual(self.account.positions["EQ_NIFTY50"], 10)
        self.assertEqual(self.account.tax_lots["EQ_NIFTY50"][0].cost_basis_per_unit, Decimal("200.0000"))

        prices = {aid: a.initial_price for aid, a in self.assets.items()}
        prices["EQ_NIFTY50"] = Decimal("230.0000")
        self.account.assert_conservation(prices)

    def test_insufficient_cash_and_short_sell_rejected(self) -> None:
        asset = self.assets["EQ_NIFTY50"]
        with self.assertRaises(LedgerInvariantError):
            self.ledger.execute_trade(
                self.account, 1, asset, OrderSide.BUY, 1000, Decimal("200.0000"), "BIG-BUY", ComplianceStatus.APPROVED
            )
        with self.assertRaises(LedgerInvariantError):
            self.ledger.execute_trade(
                self.account, 1, asset, OrderSide.SELL, 10, Decimal("200.0000"), "SHORT", ComplianceStatus.APPROVED
            )

    def test_shared_liquidity_pool_prevents_adv_overallocation(self) -> None:
        pool = SharedLiquidityPool(self.assets)
        pool.reset_day(5)
        asset = self.assets["HY_ENERGY_B"]
        cap = int(asset.daily_adv_units * asset.max_adv_participation)
        first = pool.reserve(5, asset.asset_id, cap - 100)
        second = pool.reserve(5, asset.asset_id, 500)
        third = pool.reserve(5, asset.asset_id, 100)
        self.assertEqual(first, cap - 100)
        self.assertEqual(second, 100)
        self.assertEqual(third, 0)


if __name__ == "__main__":
    unittest.main()
