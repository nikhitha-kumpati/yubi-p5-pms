"""Atomic double-entry ledger, tax-lot accounting, and shared market liquidity pool."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Dict, List, Set, Tuple

from src.domain import (
    Asset,
    ClientMandate,
    ComplianceStatus,
    ExecutedTrade,
    OrderSide,
    TaxLot,
    to_money,
)


class LedgerInvariantError(RuntimeError):
    """Raised immediately if an accounting or conservation invariant is violated."""


@dataclass
class AccountState:
    """Mutable ledger-backed state of a single client portfolio."""

    account_id: str
    mandate: ClientMandate
    cash: Decimal
    initial_capital: Decimal
    net_contributions: Decimal = Decimal("0.00")
    positions: Dict[str, int] = field(default_factory=dict)
    tax_lots: Dict[str, List[TaxLot]] = field(default_factory=dict)
    realized_pnl: Decimal = Decimal("0.00")
    total_fees_paid: Decimal = Decimal("0.00")
    nav_history: List[Decimal] = field(default_factory=list)
    trade_count: int = 0
    last_rebalance_day: int = -999
    _lot_seq: int = 0

    def market_value(self, prices: Dict[str, Decimal]) -> Decimal:
        """Compute exact mark-to-market value of all asset holdings."""
        total = Decimal("0.00")
        for asset_id, qty in self.positions.items():
            if qty > 0:
                total += to_money(Decimal(qty) * prices[asset_id])
        return to_money(total)

    def nav(self, prices: Dict[str, Decimal]) -> Decimal:
        """Compute exact total Net Asset Value (cash + holdings)."""
        return to_money(self.cash + self.market_value(prices))

    def weights(self, prices: Dict[str, Decimal]) -> Dict[str, float]:
        """Return portfolio weights by asset_id relative to total NAV."""
        total_nav = self.nav(prices)
        if total_nav <= Decimal("0.00"):
            return {}
        out: Dict[str, float] = {}
        for asset_id, qty in self.positions.items():
            if qty > 0:
                mv = to_money(Decimal(qty) * prices[asset_id])
                out[asset_id] = float(mv / total_nav)
        return out

    def assert_conservation(self, prices: Dict[str, Decimal]) -> None:
        """Verify fundamental accounting invariants for this account."""
        if self.cash < Decimal("0.00"):
            raise LedgerInvariantError(
                f"Negative cash balance in {self.account_id}: {self.cash}"
            )
        for asset_id, qty in self.positions.items():
            if qty < 0:
                raise LedgerInvariantError(
                    f"Negative position (short) in {self.account_id} for {asset_id}: {qty}"
                )
            lots = self.tax_lots.get(asset_id, [])
            lot_sum = sum(lot.quantity for lot in lots)
            if lot_sum != qty:
                raise LedgerInvariantError(
                    f"Tax lot mismatch in {self.account_id}/{asset_id}: lots={lot_sum}, pos={qty}"
                )
        expected_nav = to_money(self.cash + self.market_value(prices))
        if expected_nav < Decimal("0.00"):
            raise LedgerInvariantError(
                f"Negative NAV in {self.account_id}: {expected_nav}"
            )


class SharedLiquidityPool:
    """Tracks aggregate daily order volume across all client accounts per asset.

    Prevents cross-account double-allocation of scarce daily market liquidity (ADV).
    """

    def __init__(self, assets: Dict[str, Asset]) -> None:
        self._assets = assets
        self._current_day: int = -1
        self._used_units: Dict[str, int] = {}

    def reset_day(self, day: int) -> None:
        self._current_day = day
        self._used_units.clear()

    def remaining_capacity(self, asset_id: str) -> int:
        asset = self._assets[asset_id]
        max_units = max(
            asset.lot_size,
            int(asset.daily_adv_units * asset.max_adv_participation),
        )
        max_units = (max_units // asset.lot_size) * asset.lot_size
        used = self._used_units.get(asset_id, 0)
        return max(0, max_units - used)

    def reserve(self, day: int, asset_id: str, requested_qty: int) -> int:
        if day != self._current_day:
            self.reset_day(day)
        if requested_qty <= 0:
            return 0
        lot = self._assets[asset_id].lot_size
        avail = self.remaining_capacity(asset_id)
        granted = min(requested_qty, avail)
        granted = (granted // lot) * lot
        if granted > 0:
            self._used_units[asset_id] = self._used_units.get(asset_id, 0) + granted
        return granted


class DoubleEntryLedger:
    """Idempotent settlement engine enforcing atomic cash/position/tax-lot updates."""

    def __init__(self, fee_bps: Decimal = Decimal("5")) -> None:
        self.fee_bps = fee_bps
        self._committed_keys: Set[str] = set()
        self.trade_log: List[ExecutedTrade] = []

    def estimate_fee(self, notional: Decimal) -> Decimal:
        """Compute exact transaction fee in currency units."""
        return to_money((notional * self.fee_bps) / Decimal("10000"))

    def deposit_cash(self, account: AccountState, amount: Decimal) -> None:
        amount_q = to_money(amount)
        if amount_q <= Decimal("0.00"):
            raise LedgerInvariantError(f"Deposit must be positive, got {amount_q}")
        account.cash = to_money(account.cash + amount_q)
        account.net_contributions = to_money(account.net_contributions + amount_q)

    def withdraw_cash(self, account: AccountState, amount: Decimal) -> Decimal:
        """Withdraw up to available cash without violating non-negative cash invariant."""
        amount_q = to_money(amount)
        if amount_q <= Decimal("0.00"):
            return Decimal("0.00")
        actual = min(amount_q, account.cash)
        account.cash = to_money(account.cash - actual)
        account.net_contributions = to_money(account.net_contributions - actual)
        return actual

    def execute_trade(
        self,
        account: AccountState,
        day: int,
        asset: Asset,
        side: OrderSide,
        quantity: int,
        price: Decimal,
        idempotency_key: str,
        status: ComplianceStatus,
        tax_sensitive: bool = False,
    ) -> ExecutedTrade:
        """Atomically settle an approved trade with idempotency and conservation checks."""
        if idempotency_key in self._committed_keys:
            raise LedgerInvariantError(
                f"Duplicate idempotency key rejected (double-allocation guard): {idempotency_key}"
            )
        if quantity <= 0 or quantity % asset.lot_size != 0:
            raise LedgerInvariantError(
                f"Invalid trade quantity {quantity} for lot_size={asset.lot_size}"
            )
        if price <= Decimal("0"):
            raise LedgerInvariantError(f"Non-positive execution price: {price}")

        notional = to_money(Decimal(quantity) * price)
        fee = self.estimate_fee(notional)
        realized = Decimal("0.00")

        if side == OrderSide.BUY:
            total_debit = to_money(notional + fee)
            if account.cash < total_debit:
                raise LedgerInvariantError(
                    f"Insufficient cash in {account.account_id}: cash={account.cash}, needed={total_debit}"
                )
            account.cash = to_money(account.cash - total_debit)
            account.positions[asset.asset_id] = account.positions.get(asset.asset_id, 0) + quantity
            account._lot_seq += 1
            lot = TaxLot(
                lot_id=f"{account.account_id}-{day}-{account._lot_seq}",
                asset_id=asset.asset_id,
                quantity=quantity,
                cost_basis_per_unit=price,
                acquired_day=day,
            )
            account.tax_lots.setdefault(asset.asset_id, []).append(lot)
        else:
            held = account.positions.get(asset.asset_id, 0)
            if held < quantity:
                raise LedgerInvariantError(
                    f"Insufficient holdings in {account.account_id} for {asset.asset_id}: held={held}, sell={quantity}"
                )
            net_credit = to_money(notional - fee)
            if net_credit < Decimal("0.00"):
                net_credit = Decimal("0.00")
            account.cash = to_money(account.cash + net_credit)
            new_qty = held - quantity
            if new_qty == 0:
                account.positions.pop(asset.asset_id, None)
            else:
                account.positions[asset.asset_id] = new_qty
            realized = self._consume_tax_lots(
                account=account,
                asset_id=asset.asset_id,
                sell_qty=quantity,
                sell_price=price,
                prefer_hifo=tax_sensitive,
            )
            account.realized_pnl = to_money(account.realized_pnl + realized)

        account.total_fees_paid = to_money(account.total_fees_paid + fee)
        account.trade_count += 1
        account.last_rebalance_day = day

        self._committed_keys.add(idempotency_key)
        trade = ExecutedTrade(
            idempotency_key=idempotency_key,
            day=day,
            account_id=account.account_id,
            asset_id=asset.asset_id,
            side=side,
            quantity=quantity,
            execution_price=price,
            gross_notional=notional,
            transaction_fee=fee,
            realized_pnl=realized,
            status=status,
        )
        self.trade_log.append(trade)
        return trade

    @staticmethod
    def _consume_tax_lots(
        account: AccountState,
        asset_id: str,
        sell_qty: int,
        sell_price: Decimal,
        prefer_hifo: bool,
    ) -> Decimal:
        """Consume tax lots using HIFO (tax-sensitive) or FIFO and compute realized PnL."""
        lots = account.tax_lots.get(asset_id, [])
        if prefer_hifo:
            # Highest-cost first minimizes realized taxable gains / harvests losses
            lots.sort(key=lambda lot: (-lot.cost_basis_per_unit, lot.acquired_day))
        else:
            lots.sort(key=lambda lot: lot.acquired_day)

        remaining = sell_qty
        realized = Decimal("0.00")
        kept: List[TaxLot] = []

        for lot in lots:
            if remaining == 0:
                kept.append(lot)
                continue
            take = min(remaining, lot.quantity)
            pnl = to_money(Decimal(take) * (sell_price - lot.cost_basis_per_unit))
            realized = to_money(realized + pnl)
            leftover = lot.quantity - take
            if leftover > 0:
                kept.append(
                    TaxLot(
                        lot_id=lot.lot_id,
                        asset_id=lot.asset_id,
                        quantity=leftover,
                        cost_basis_per_unit=lot.cost_basis_per_unit,
                        acquired_day=lot.acquired_day,
                    )
                )
            remaining -= take

        if kept:
            account.tax_lots[asset_id] = kept
        else:
            account.tax_lots.pop(asset_id, None)
        return realized
