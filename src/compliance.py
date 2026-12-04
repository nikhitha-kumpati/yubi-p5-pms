"""Deterministic Pre-Trade Compliance & Suitability Kernel and Drift Remediation Engine."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import math
from typing import Dict, List, Tuple

from src.agents import is_asset_eligible
from src.domain import (
    Asset,
    ComplianceDecision,
    ComplianceStatus,
    OrderSide,
    TradeProposal,
    to_money,
)
from src.ledger import AccountState, DoubleEntryLedger, SharedLiquidityPool


@dataclass(frozen=True)
class ComplianceViolation:
    rule_code: str
    message: str
    offending_assets: Tuple[str, ...] = ()


class ComplianceInvariantError(RuntimeError):
    """Raised when a committed trade violates or worsens a compliance invariant."""


class ComplianceKernel:
    """Stateless, deterministic pre-trade firewall and portfolio suitability auditor."""

    EPS = 1e-6

    def __init__(self, assets: Dict[str, Asset], ledger: DoubleEntryLedger) -> None:
        self.assets = assets
        self.ledger = ledger

    def audit_portfolio(
        self, account: AccountState, prices: Dict[str, Decimal]
    ) -> List[ComplianceViolation]:
        """Return all active compliance or suitability violations on `account`."""
        violations: List[ComplianceViolation] = []
        mandate = account.mandate

        if account.cash < Decimal("0.00"):
            violations.append(
                ComplianceViolation("NEG_CASH", f"Cash is negative: {account.cash}")
            )

        nav = account.nav(prices)
        if nav <= Decimal("0.00"):
            return violations

        nav_f = float(nav)
        cash_pct = float(account.cash / nav)
        if cash_pct + self.EPS < mandate.min_cash_buffer_pct:
            violations.append(
                ComplianceViolation(
                    "CASH_BUFFER_BREACH",
                    f"Cash {cash_pct:.4f} < min {mandate.min_cash_buffer_pct:.4f}",
                )
            )

        issuer_w: Dict[str, float] = {}
        sector_w: Dict[str, float] = {}
        equity_w = 0.0
        hy_w = 0.0
        weighted_dur = 0.0

        for asset_id, qty in account.positions.items():
            if qty < 0:
                violations.append(
                    ComplianceViolation("SHORT_POSITION", f"Negative qty for {asset_id}: {qty}", (asset_id,))
                )
                continue
            if qty == 0:
                continue
            asset = self.assets[asset_id]
            w = float(to_money(Decimal(qty) * prices[asset_id])) / nav_f

            if not is_asset_eligible(asset, mandate):
                violations.append(
                    ComplianceViolation(
                        "INELIGIBLE_HOLDING",
                        f"Holding {asset_id} violates suitability/exclusions",
                        (asset_id,),
                    )
                )
            if w > mandate.max_single_asset_pct + self.EPS:
                violations.append(
                    ComplianceViolation(
                        "SINGLE_ASSET_CAP",
                        f"{asset_id} weight {w:.4f} > {mandate.max_single_asset_pct:.4f}",
                        (asset_id,),
                    )
                )

            issuer_w[asset.issuer] = issuer_w.get(asset.issuer, 0.0) + w
            sector_w[asset.sector] = sector_w.get(asset.sector, 0.0) + w
            if asset.asset_class.is_equity:
                equity_w += w
            if asset.asset_class.name == "HY_CORP_BOND":
                hy_w += w
            weighted_dur += w * asset.duration_years

        for issuer, w in issuer_w.items():
            if w > mandate.max_single_issuer_pct + self.EPS:
                offenders = tuple(
                    aid for aid in account.positions if self.assets[aid].issuer == issuer
                )
                violations.append(
                    ComplianceViolation(
                        "SINGLE_ISSUER_CAP",
                        f"Issuer {issuer} weight {w:.4f} > {mandate.max_single_issuer_pct:.4f}",
                        offenders,
                    )
                )

        for sector, w in sector_w.items():
            if w > mandate.max_sector_pct + self.EPS:
                offenders = tuple(
                    aid for aid in account.positions if self.assets[aid].sector == sector
                )
                violations.append(
                    ComplianceViolation(
                        "SECTOR_CAP",
                        f"Sector {sector} weight {w:.4f} > {mandate.max_sector_pct:.4f}",
                        offenders,
                    )
                )

        if equity_w > mandate.max_equity_pct + self.EPS:
            offenders = tuple(
                aid for aid in account.positions if self.assets[aid].asset_class.is_equity
            )
            violations.append(
                ComplianceViolation(
                    "EQUITY_CAP",
                    f"Equity weight {equity_w:.4f} > {mandate.max_equity_pct:.4f}",
                    offenders,
                )
            )

        if hy_w > mandate.max_hy_bond_pct + self.EPS:
            offenders = tuple(
                aid
                for aid in account.positions
                if self.assets[aid].asset_class.name == "HY_CORP_BOND"
            )
            violations.append(
                ComplianceViolation(
                    "HY_CAP",
                    f"High-yield weight {hy_w:.4f} > {mandate.max_hy_bond_pct:.4f}",
                    offenders,
                )
            )

        if weighted_dur > mandate.max_portfolio_duration + self.EPS:
            offenders = tuple(
                aid for aid in account.positions if self.assets[aid].duration_years > 0.0
            )
            violations.append(
                ComplianceViolation(
                    "DURATION_CAP",
                    f"Portfolio duration {weighted_dur:.4f} > {mandate.max_portfolio_duration:.4f}",
                    offenders,
                )
            )

        return violations

    def evaluate_and_clip(
        self,
        proposal: TradeProposal,
        account: AccountState,
        prices: Dict[str, Decimal],
        liquidity_pool: SharedLiquidityPool,
        remaining_turnover_notional: Decimal,
        is_remediation: bool = False,
    ) -> ComplianceDecision:
        """Validate a proposal and deterministically clip or veto any breach."""
        if proposal.account_id != account.account_id:
            return self._veto(proposal, ("ACCOUNT_MISMATCH",), "Account ID mismatch")
        if proposal.asset_id not in self.assets:
            return self._veto(proposal, ("UNKNOWN_ASSET",), "Asset not in universe")
        if proposal.quantity <= 0:
            return self._veto(proposal, ("INVALID_QUANTITY",), "Quantity must be positive")

        asset = self.assets[proposal.asset_id]
        px = prices.get(asset.asset_id, Decimal("0"))
        if px <= Decimal("0"):
            return self._veto(proposal, ("INVALID_PRICE",), "Execution price must be positive")

        px_f = float(px)
        req_qty = (proposal.quantity // asset.lot_size) * asset.lot_size
        if req_qty <= 0:
            return self._veto(proposal, ("LOT_SIZE_UNDERFLOW",), "Below minimum lot size")

        rules: List[str] = []
        clipped_qty = req_qty

        if proposal.side == OrderSide.SELL:
            held = account.positions.get(asset.asset_id, 0)
            if held <= 0:
                return self._veto(proposal, ("NO_SHORT_SELLING",), "Cannot sell unheld asset")
            if clipped_qty > held:
                clipped_qty = (held // asset.lot_size) * asset.lot_size
                rules.append("NO_SHORT_SELLING_CLIP")

            if not is_remediation:
                max_turn_qty = int(float(remaining_turnover_notional) / px_f)
                max_turn_qty = (max_turn_qty // asset.lot_size) * asset.lot_size
                if clipped_qty > max_turn_qty:
                    clipped_qty = max_turn_qty
                    rules.append("DAILY_TURNOVER_CAP")

            if clipped_qty <= 0:
                return self._veto(proposal, tuple(rules) or ("ZERO_APPROVED",), "Clipped to zero")

            if not is_remediation:
                while clipped_qty > 0 and not self._trade_passes_exact_decimal(
                    account, asset, OrderSide.SELL, clipped_qty, px, prices
                ):
                    clipped_qty -= asset.lot_size
                    if "EXACT_DECIMAL_ROUNDING" not in rules:
                        rules.append("EXACT_DECIMAL_ROUNDING")
                if clipped_qty <= 0:
                    return self._veto(
                        proposal, tuple(rules), "Sell clipped to zero by exact post-trade check"
                    )

            granted = liquidity_pool.reserve(proposal.day, asset.asset_id, clipped_qty)
            if granted < clipped_qty:
                rules.append("SHARED_ADV_POOL_CAP")
                clipped_qty = granted
            if clipped_qty <= 0:
                return self._veto(proposal, tuple(rules), "Exhausted shared daily liquidity pool")

            status = (
                ComplianceStatus.REMEDIATION
                if is_remediation
                else (ComplianceStatus.CLIPPED if clipped_qty < req_qty else ComplianceStatus.APPROVED)
            )
            return ComplianceDecision(
                day=proposal.day,
                account_id=account.account_id,
                asset_id=asset.asset_id,
                side=OrderSide.SELL,
                requested_qty=proposal.quantity,
                approved_qty=clipped_qty,
                status=status,
                rule_codes=tuple(rules),
                reason="Approved sell" if not rules else f"Adjusted by {', '.join(rules)}",
            )

        # BUY evaluation: enforce suitability, cash buffer, concentration, duration, turnover, ADV
        mandate = account.mandate
        if not is_asset_eligible(asset, mandate):
            return self._veto(
                proposal,
                ("SUITABILITY_INELIGIBLE",),
                f"{asset.asset_id} violates mandate suitability/exclusions",
            )

        nav = account.nav(prices)
        if nav <= Decimal("0"):
            return self._veto(proposal, ("ZERO_NAV",), "Account NAV is non-positive")
        nav_f = float(nav)
        fee_rate = float(self.ledger.fee_bps) / 10000.0

        # 1. Cash buffer ceiling
        required_cash = float(nav) * mandate.min_cash_buffer_pct
        spendable = float(account.cash) - required_cash
        if spendable <= 0.0:
            return self._veto(proposal, ("CASH_BUFFER_GUARD",), "Cash at or below minimum buffer")

        # Account for transaction fee on both notional and slightly reduced post-fee NAV
        max_cash_units = int(math.floor(spendable / (px_f * (1.0 + fee_rate))))
        if max_cash_units < clipped_qty:
            clipped_qty = max_cash_units
            rules.append("CASH_BUFFER_GUARD")

        # 2. Concentration caps (asset, issuer, sector, equity, HY)
        w = account.weights(prices)
        cur_asset_mv = w.get(asset.asset_id, 0.0) * nav_f
        cur_issuer_mv = sum(
            w.get(aid, 0.0) * nav_f
            for aid in account.positions
            if self.assets[aid].issuer == asset.issuer
        )
        cur_sector_mv = sum(
            w.get(aid, 0.0) * nav_f
            for aid in account.positions
            if self.assets[aid].sector == asset.sector
        )

        headrooms = [
            ("SINGLE_ASSET_CAP", mandate.max_single_asset_pct * nav_f - cur_asset_mv),
            ("SINGLE_ISSUER_CAP", mandate.max_single_issuer_pct * nav_f - cur_issuer_mv),
            ("SECTOR_CAP", mandate.max_sector_pct * nav_f - cur_sector_mv),
        ]
        if asset.asset_class.is_equity:
            cur_eq_mv = sum(
                w.get(aid, 0.0) * nav_f
                for aid in account.positions
                if self.assets[aid].asset_class.is_equity
            )
            headrooms.append(("EQUITY_CAP", mandate.max_equity_pct * nav_f - cur_eq_mv))
        if asset.asset_class.name == "HY_CORP_BOND":
            cur_hy_mv = sum(
                w.get(aid, 0.0) * nav_f
                for aid in account.positions
                if self.assets[aid].asset_class.name == "HY_CORP_BOND"
            )
            headrooms.append(("HY_CAP", mandate.max_hy_bond_pct * nav_f - cur_hy_mv))

        for code, hr_mv in headrooms:
            if hr_mv <= 0.0:
                return self._veto(proposal, (code,), f"No headroom under {code}")
            # Cap adjusted conservatively for fee impact on NAV
            cap_units = int(math.floor(hr_mv / (px_f * (1.0 + fee_rate))))
            if cap_units < clipped_qty:
                clipped_qty = cap_units
                rules.append(code)

        # 3. Portfolio duration ceiling
        cur_dur_dollar = sum(
            w.get(aid, 0.0) * nav_f * self.assets[aid].duration_years
            for aid in account.positions
        )
        dur_headroom = mandate.max_portfolio_duration * nav_f - cur_dur_dollar
        if dur_headroom <= 0.0:
            return self._veto(proposal, ("DURATION_CAP",), "Portfolio duration at ceiling")
        denom = px_f * (asset.duration_years + fee_rate * mandate.max_portfolio_duration)
        if denom > 0.0:
            dur_units = int(math.floor(dur_headroom / denom))
            if dur_units < clipped_qty:
                clipped_qty = dur_units
                rules.append("DURATION_CAP")

        # 4. Daily turnover cap
        turn_units = int(math.floor(float(remaining_turnover_notional) / px_f))
        if turn_units < clipped_qty:
            clipped_qty = turn_units
            rules.append("DAILY_TURNOVER_CAP")

        clipped_qty = (clipped_qty // asset.lot_size) * asset.lot_size
        if clipped_qty <= 0:
            return self._veto(proposal, tuple(rules) or ("ZERO_APPROVED",), "Clipped to zero")

        # 5. Exact Decimal post-trade dry-run guard against rounding boundaries
        while clipped_qty > 0 and not self._trade_passes_exact_decimal(
            account, asset, OrderSide.BUY, clipped_qty, px, prices
        ):
            clipped_qty -= asset.lot_size
            if "EXACT_DECIMAL_ROUNDING" not in rules:
                rules.append("EXACT_DECIMAL_ROUNDING")

        if clipped_qty <= 0:
            return self._veto(proposal, tuple(rules), "Zero after exact post-trade check")

        # 6. Reserve shared market liquidity only after all account constraints pass
        granted = liquidity_pool.reserve(proposal.day, asset.asset_id, clipped_qty)
        if granted < clipped_qty:
            rules.append("SHARED_ADV_POOL_CAP")
            clipped_qty = granted

        if clipped_qty <= 0:
            return self._veto(proposal, tuple(rules), "Exhausted shared daily liquidity pool")

        status = ComplianceStatus.CLIPPED if clipped_qty < req_qty else ComplianceStatus.APPROVED
        return ComplianceDecision(
            day=proposal.day,
            account_id=account.account_id,
            asset_id=asset.asset_id,
            side=OrderSide.BUY,
            requested_qty=proposal.quantity,
            approved_qty=clipped_qty,
            status=status,
            rule_codes=tuple(rules),
            reason="Approved buy" if not rules else f"Clipped by {', '.join(rules)}",
        )

    def _trade_passes_exact_decimal(
        self,
        account: AccountState,
        asset: Asset,
        side: OrderSide,
        qty: int,
        px: Decimal,
        prices: Dict[str, Decimal],
    ) -> bool:
        notional = to_money(Decimal(qty) * px)
        fee = self.ledger.estimate_fee(notional)
        old_pos = account.positions.get(asset.asset_id, 0)
        old_cash = account.cash

        if side == OrderSide.BUY:
            new_cash = to_money(old_cash - notional - fee)
            if new_cash < Decimal("0.00"):
                return False
            new_pos = old_pos + qty
        else:
            if old_pos < qty:
                return False
            new_cash = to_money(old_cash + max(Decimal("0.00"), notional - fee))
            new_pos = old_pos - qty

        before_keys = {
            (v.rule_code, v.offending_assets)
            for v in self.audit_portfolio(account, prices)
        }
        account.cash = new_cash
        if new_pos == 0:
            account.positions.pop(asset.asset_id, None)
        else:
            account.positions[asset.asset_id] = new_pos
        try:
            after_violations = self.audit_portfolio(account, prices)
            for v in after_violations:
                if (v.rule_code, v.offending_assets) not in before_keys:
                    return False
            return True
        finally:
            account.cash = old_cash
            if old_pos == 0:
                account.positions.pop(asset.asset_id, None)
            else:
                account.positions[asset.asset_id] = old_pos

    def remediate_drift(
        self,
        day: int,
        account: AccountState,
        prices: Dict[str, Decimal],
        liquidity_pool: SharedLiquidityPool,
    ) -> List[ComplianceDecision]:
        """Generate & execute mandatory SELL orders to cure passive drift or mandate changes."""
        decisions: List[ComplianceDecision] = []
        mandate = account.mandate

        # Up to 4 remediation passes to handle coupled constraints (e.g. cash buffer + duration)
        for pass_idx in range(4):
            violations = self.audit_portfolio(account, prices)
            if not violations:
                break

            nav = account.nav(prices)
            if nav <= Decimal("0.00"):
                break
            nav_f = float(nav)
            made_progress = False

            # Priority 1: Liquidate any ineligible holdings completely
            ineligible_assets = [
                aid
                for aid, qty in list(account.positions.items())
                if qty > 0 and not is_asset_eligible(self.assets[aid], mandate)
            ]
            for aid in ineligible_assets:
                qty = account.positions.get(aid, 0)
                if qty <= 0:
                    continue
                dec = self._execute_remediation_sell(
                    day, account, aid, qty, prices, liquidity_pool, f"REM-INELIG-{pass_idx}"
                )
                decisions.append(dec)
                if dec.approved_qty > 0:
                    made_progress = True

            # Priority 2: Trim concentration, equity, HY, duration, or cash-buffer breaches
            violations = self.audit_portfolio(account, prices)
            if not violations:
                break

            sell_targets: Dict[str, int] = {}
            w = account.weights(prices)

            for v in violations:
                if v.rule_code == "SINGLE_ASSET_CAP":
                    for aid in v.offending_assets:
                        excess_pct = max(0.0, w.get(aid, 0.0) - mandate.max_single_asset_pct + 0.002)
                        self._accumulate_trim(sell_targets, aid, excess_pct * nav_f, prices, account)
                elif v.rule_code in ("SINGLE_ISSUER_CAP", "SECTOR_CAP", "EQUITY_CAP", "HY_CAP"):
                    cap = {
                        "SINGLE_ISSUER_CAP": mandate.max_single_issuer_pct,
                        "SECTOR_CAP": mandate.max_sector_pct,
                        "EQUITY_CAP": mandate.max_equity_pct,
                        "HY_CAP": mandate.max_hy_bond_pct,
                    }[v.rule_code]
                    total_w = sum(w.get(aid, 0.0) for aid in v.offending_assets)
                    excess_val = max(0.0, total_w - cap + 0.002) * nav_f
                    # Trim largest offending positions proportionally
                    sorted_off = sorted(v.offending_assets, key=lambda aid: w.get(aid, 0.0), reverse=True)
                    rem = excess_val
                    for aid in sorted_off:
                        if rem <= 0.0:
                            break
                        mv = w.get(aid, 0.0) * nav_f
                        take = min(mv, rem)
                        self._accumulate_trim(sell_targets, aid, take, prices, account)
                        rem -= take
                elif v.rule_code == "DURATION_CAP":
                    cur_dur = sum(w.get(aid, 0.0) * self.assets[aid].duration_years for aid in account.positions)
                    excess_dur_dollar = max(0.0, (cur_dur - mandate.max_portfolio_duration + 0.05) * nav_f)
                    sorted_dur = sorted(
                        v.offending_assets,
                        key=lambda aid: self.assets[aid].duration_years,
                        reverse=True,
                    )
                    rem_dur = excess_dur_dollar
                    for aid in sorted_dur:
                        if rem_dur <= 0.0:
                            break
                        dur = self.assets[aid].duration_years
                        if dur <= 0.0:
                            continue
                        mv = w.get(aid, 0.0) * nav_f
                        need_mv = min(mv, rem_dur / dur)
                        self._accumulate_trim(sell_targets, aid, need_mv, prices, account)
                        rem_dur -= need_mv * dur
                elif v.rule_code == "CASH_BUFFER_BREACH":
                    needed_cash = max(0.0, mandate.min_cash_buffer_pct * nav_f - float(account.cash) + 0.002 * nav_f)
                    # Sell most liquid / lowest-yield holdings first to raise cash
                    held_sorted = sorted(
                        account.positions.keys(),
                        key=lambda aid: (self.assets[aid].liquidity_tier, -w.get(aid, 0.0)),
                    )
                    rem_cash = needed_cash
                    for aid in held_sorted:
                        if rem_cash <= 0.0:
                            break
                        mv = w.get(aid, 0.0) * nav_f
                        take = min(mv, rem_cash * 1.01)
                        self._accumulate_trim(sell_targets, aid, take, prices, account)
                        rem_cash -= take

            for aid, trim_qty in sell_targets.items():
                if trim_qty <= 0:
                    continue
                dec = self._execute_remediation_sell(
                    day, account, aid, trim_qty, prices, liquidity_pool, f"REM-DRIFT-{pass_idx}"
                )
                decisions.append(dec)
                if dec.approved_qty > 0:
                    made_progress = True

            if not made_progress:
                break

        return decisions

    def _accumulate_trim(
        self,
        targets: Dict[str, int],
        asset_id: str,
        dollar_amount: float,
        prices: Dict[str, Decimal],
        account: AccountState,
    ) -> None:
        asset = self.assets[asset_id]
        px = float(prices[asset_id])
        held = account.positions.get(asset_id, 0)
        if px <= 0 or held <= 0 or dollar_amount <= 0:
            return
        units = int(math.ceil(dollar_amount / (px * asset.lot_size))) * asset.lot_size
        units = min(held, max(asset.lot_size, units))
        targets[asset_id] = min(held, max(targets.get(asset_id, 0), units))

    def _execute_remediation_sell(
        self,
        day: int,
        account: AccountState,
        asset_id: str,
        qty: int,
        prices: Dict[str, Decimal],
        liquidity_pool: SharedLiquidityPool,
        tag: str,
    ) -> ComplianceDecision:
        prop = TradeProposal(
            proposal_id=f"{tag}-{day}-{account.account_id}-{asset_id}",
            day=day,
            account_id=account.account_id,
            asset_id=asset_id,
            side=OrderSide.SELL,
            quantity=qty,
            proposed_by="ComplianceKernel",
            rationale="Mandatory drift/suitability remediation",
        )
        dec = self.evaluate_and_clip(
            proposal=prop,
            account=account,
            prices=prices,
            liquidity_pool=liquidity_pool,
            remaining_turnover_notional=Decimal("999999999"),
            is_remediation=True,
        )
        if dec.approved_qty > 0:
            self.ledger.execute_trade(
                account=account,
                day=day,
                asset=self.assets[asset_id],
                side=OrderSide.SELL,
                quantity=dec.approved_qty,
                price=prices[asset_id],
                idempotency_key=f"KEY-{tag}-{day}-{account.account_id}-{asset_id}",
                status=ComplianceStatus.REMEDIATION,
                tax_sensitive=account.mandate.tax_sensitive,
            )
        return dec

    @staticmethod
    def _veto(
        proposal: TradeProposal, rule_codes: Tuple[str, ...], reason: str
    ) -> ComplianceDecision:
        return ComplianceDecision(
            day=proposal.day,
            account_id=proposal.account_id,
            asset_id=proposal.asset_id,
            side=proposal.side,
            requested_qty=proposal.quantity,
            approved_qty=0,
            status=ComplianceStatus.VETOED,
            rule_codes=rule_codes,
            reason=reason,
        )
