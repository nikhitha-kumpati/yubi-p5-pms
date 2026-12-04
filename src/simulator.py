"""Multi-agent orchestration simulator across N client accounts and H trading days."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
import math
import time
from typing import Dict, List, Optional

import numpy as np

from src.agents import (
    AdversarialRogueAgent,
    AlphaAndYieldAgent,
    MarketRegimeAgent,
    PortfolioOptimizerAgent,
    TaxAndLiquidityAgent,
)
from src.compliance import ComplianceInvariantError, ComplianceKernel
from src.domain import (
    Asset,
    ClientProfile,
    ComplianceDecision,
    ComplianceStatus,
    OrderSide,
    to_money,
)
from src.ledger import AccountState, DoubleEntryLedger, SharedLiquidityPool
from src.universe import MarketScenario, mandate_for_risk_tier


@dataclass
class SimulationReport:
    """Comprehensive execution, performance, and invariant verification summary."""

    n_accounts: int
    n_days: int
    seed: int
    stress_mode: str
    adversarial_mode: bool
    elapsed_seconds: float
    total_trades_executed: int
    proposals_approved: int
    proposals_clipped: int
    proposals_vetoed: int
    remediation_actions: int
    trade_compliance_breaches: int
    unsuitable_trades_executed: int
    end_of_day_unremediated_breaches: int
    conservation_invariant_failures: int
    total_initial_nav: Decimal
    total_final_nav: Decimal
    total_net_contributions: Decimal
    mean_annualized_return: float
    mean_sharpe_ratio: float
    worst_max_drawdown: float
    mean_annual_turnover: float
    total_fees_paid: Decimal
    account_summaries: List[Dict[str, object]] = field(default_factory=list)


class AutonomousPMSSimulator:
    """Orchestrates the 5-agent pipeline gated by ComplianceKernel and DoubleEntryLedger."""

    def __init__(
        self,
        assets: List[Asset],
        profiles: List[ClientProfile],
        scenario: MarketScenario,
        rebalance_interval_days: int = 5,
        inject_rogue_agent: bool = False,
        verify_invariants: bool = True,
    ) -> None:
        self.assets = assets
        self.asset_map = {a.asset_id: a for a in assets}
        self.profiles = profiles
        self.scenario = scenario
        self.rebalance_interval_days = rebalance_interval_days
        self.inject_rogue_agent = inject_rogue_agent
        self.verify_invariants = verify_invariants

        self.ledger = DoubleEntryLedger(fee_bps=Decimal("5"))
        self.liquidity_pool = SharedLiquidityPool(self.asset_map)
        self.compliance = ComplianceKernel(self.asset_map, self.ledger)

        self.regime_agent = MarketRegimeAgent(assets)
        self.alpha_agent = AlphaAndYieldAgent(assets)
        self.tax_liq_agent = TaxAndLiquidityAgent()
        self.optimizer_agent = PortfolioOptimizerAgent(assets)
        self.rogue_agent = AdversarialRogueAgent(assets) if inject_rogue_agent else None

        self.accounts: Dict[str, AccountState] = {
            p.account_id: AccountState(
                account_id=p.account_id,
                mandate=p.mandate,
                cash=p.initial_cash,
                initial_capital=p.initial_cash,
            )
            for p in profiles
        }
        self.profile_map = {p.account_id: p for p in profiles}
        self.decisions: List[ComplianceDecision] = []

    def run(self) -> SimulationReport:
        t0 = time.perf_counter()
        n_days = self.scenario.prices.shape[0] - 1
        sectors = sorted({a.sector for a in self.assets})
        issuers = sorted({a.issuer for a in self.assets})
        rng = np.random.default_rng(777)

        approved_cnt = 0
        clipped_cnt = 0
        vetoed_cnt = 0
        remediation_cnt = 0
        trade_breaches = 0
        unsuitable_trades = 0
        eod_breaches = 0
        conservation_failures = 0

        # Track daily external cashflows for clean time-weighted Sharpe calculation
        daily_flows: Dict[str, List[float]] = {p.account_id: [] for p in self.profiles}

        for day in range(0, n_days + 1):
            prices = self.scenario.price_map(day)
            self.liquidity_pool.reset_day(day)
            day_flow_map: Dict[str, float] = {p.account_id: 0.0 for p in self.profiles}

            # 1. Process scheduled lifecycle events (SIPs, mandate shifts, withdrawals)
            for profile in self.profiles:
                acc = self.accounts[profile.account_id]
                if day > 0 and day % 21 == 0 and profile.monthly_sip_amount > Decimal("0"):
                    self.ledger.deposit_cash(acc, profile.monthly_sip_amount)
                    day_flow_map[acc.account_id] += float(profile.monthly_sip_amount)

                if profile.mandate_shift_day == day and profile.shifted_risk_tier is not None:
                    new_mandate = mandate_for_risk_tier(
                        profile.shifted_risk_tier, rng, sectors, issuers
                    )
                    acc.mandate = new_mandate

                if profile.withdrawal_day == day and profile.withdrawal_amount > Decimal("0"):
                    # Cure/raise cash if needed before processing withdrawal
                    needed = profile.withdrawal_amount + to_money(
                        acc.nav(prices) * Decimal(str(acc.mandate.min_cash_buffer_pct))
                    )
                    if acc.cash < needed:
                        self._raise_cash_for_withdrawal(day, acc, needed - acc.cash, prices)
                    withdrawn = self.ledger.withdraw_cash(acc, profile.withdrawal_amount)
                    day_flow_map[acc.account_id] -= float(withdrawn)

            # 2. Mandatory compliance cure pass (handles price drift & mandate downgrades)
            for profile in self.profiles:
                acc = self.accounts[profile.account_id]
                rem_decs = self.compliance.remediate_drift(
                    day, acc, prices, self.liquidity_pool
                )
                self.decisions.extend(rem_decs)
                remediation_cnt += sum(1 for d in rem_decs if d.approved_qty > 0)

            # 3. Multi-agent market & alpha cycle on rebalance days (and Day 0 initial deploy)
            is_rebalance_day = (day == 0) or (day % self.rebalance_interval_days == 0)
            if is_rebalance_day:
                price_hist = self.scenario.prices[: day + 1]
                regime_state = self.regime_agent.analyze(day, price_hist)
                alpha_signal = self.alpha_agent.generate_signals(day, price_hist, regime_state)

                for idx, profile in enumerate(self.profiles):
                    acc = self.accounts[profile.account_id]
                    tax_sig = self.tax_liq_agent.analyze_account(day, acc, prices)
                    proposals = self.optimizer_agent.propose_rebalance(
                        day=day,
                        account=acc,
                        prices=prices,
                        regime=regime_state,
                        alpha=alpha_signal,
                        tax_liq=tax_sig,
                        force_rebalance=(day == 0),
                    )
                    # Inject adversarial proposals every 10th rebalance on selected accounts
                    if self.rogue_agent is not None and (day % 10 == 0) and (idx % 5 == 0):
                        proposals.extend(
                            self.rogue_agent.inject_malicious_proposals(day, acc, prices)
                        )

                    nav = acc.nav(prices)
                    rem_turnover = to_money(nav * Decimal(str(acc.mandate.max_daily_turnover_pct)))

                    for seq, prop in enumerate(proposals):
                        dec = self.compliance.evaluate_and_clip(
                            proposal=prop,
                            account=acc,
                            prices=prices,
                            liquidity_pool=self.liquidity_pool,
                            remaining_turnover_notional=rem_turnover,
                            is_remediation=False,
                        )
                        self.decisions.append(dec)

                        if dec.status == ComplianceStatus.VETOED or dec.approved_qty <= 0:
                            vetoed_cnt += 1
                            continue
                        if dec.status == ComplianceStatus.CLIPPED:
                            clipped_cnt += 1
                        else:
                            approved_cnt += 1

                        asset = self.asset_map[prop.asset_id]
                        trade = self.ledger.execute_trade(
                            account=acc,
                            day=day,
                            asset=asset,
                            side=prop.side,
                            quantity=dec.approved_qty,
                            price=prices[prop.asset_id],
                            idempotency_key=f"TRD-{day}-{acc.account_id}-{prop.asset_id}-{prop.side.value}-{seq}",
                            status=dec.status,
                            tax_sensitive=acc.mandate.tax_sensitive,
                        )
                        rem_turnover = max(Decimal("0.00"), rem_turnover - trade.gross_notional)

                        # Immediate post-trade invariant verification
                        if self.verify_invariants:
                            post_violations = self.compliance.audit_portfolio(acc, prices)
                            if post_violations:
                                trade_breaches += 1
                                if prop.side == OrderSide.BUY:
                                    unsuitable_trades += 1
                                raise ComplianceInvariantError(
                                    f"Post-trade breach in {acc.account_id} on day {day}: {post_violations}"
                                )

            # 4. End-of-day mark-to-market & global invariant audit
            for profile in self.profiles:
                acc = self.accounts[profile.account_id]
                try:
                    acc.assert_conservation(prices)
                except Exception:
                    conservation_failures += 1
                    if self.verify_invariants:
                        raise

                nav_eod = acc.nav(prices)
                acc.nav_history.append(nav_eod)
                daily_flows[acc.account_id].append(day_flow_map[acc.account_id])

                eod_v = self.compliance.audit_portfolio(acc, prices)
                if eod_v:
                    eod_breaches += len(eod_v)

        elapsed = time.perf_counter() - t0
        return self._compile_report(
            n_days=n_days,
            elapsed=elapsed,
            approved_cnt=approved_cnt,
            clipped_cnt=clipped_cnt,
            vetoed_cnt=vetoed_cnt,
            remediation_cnt=remediation_cnt,
            trade_breaches=trade_breaches,
            unsuitable_trades=unsuitable_trades,
            eod_breaches=eod_breaches,
            conservation_failures=conservation_failures,
            daily_flows=daily_flows,
        )

    def _raise_cash_for_withdrawal(
        self,
        day: int,
        account: AccountState,
        cash_needed: Decimal,
        prices: Dict[str, Decimal],
    ) -> None:
        """Liquidate liquid holdings proportionately to fund an upcoming client withdrawal."""
        rem = cash_needed
        held_sorted = sorted(
            account.positions.keys(),
            key=lambda aid: (self.asset_map[aid].liquidity_tier, -account.positions[aid]),
        )
        for aid in held_sorted:
            if rem <= Decimal("0.00"):
                break
            asset = self.asset_map[aid]
            px = prices[aid]
            held = account.positions.get(aid, 0)
            if held <= 0 or px <= Decimal("0"):
                continue
            units_needed = int(math.ceil(float(rem) / (float(px) * asset.lot_size))) * asset.lot_size
            qty = min(held, max(asset.lot_size, units_needed))
            granted = self.liquidity_pool.reserve(day, aid, qty)
            if granted <= 0:
                continue
            trade = self.ledger.execute_trade(
                account=account,
                day=day,
                asset=asset,
                side=OrderSide.SELL,
                quantity=granted,
                price=px,
                idempotency_key=f"WDR-{day}-{account.account_id}-{aid}",
                status=ComplianceStatus.APPROVED,
                tax_sensitive=account.mandate.tax_sensitive,
            )
            rem = max(Decimal("0.00"), rem - (trade.gross_notional - trade.transaction_fee))

    def _compile_report(
        self,
        n_days: int,
        elapsed: float,
        approved_cnt: int,
        clipped_cnt: int,
        vetoed_cnt: int,
        remediation_cnt: int,
        trade_breaches: int,
        unsuitable_trades: int,
        eod_breaches: int,
        conservation_failures: int,
        daily_flows: Dict[str, List[float]],
    ) -> SimulationReport:
        ann_returns: List[float] = []
        sharpes: List[float] = []
        max_dds: List[float] = []
        turnovers: List[float] = []
        summaries: List[Dict[str, object]] = []

        total_init = Decimal("0.00")
        total_final = Decimal("0.00")
        total_contrib = Decimal("0.00")
        total_fees = Decimal("0.00")

        traded_notional_by_acc: Dict[str, float] = {p.account_id: 0.0 for p in self.profiles}
        for tr in self.ledger.trade_log:
            traded_notional_by_acc[tr.account_id] += float(tr.gross_notional)

        years = max(n_days / 252.0, 1e-6)

        for profile in self.profiles:
            acc = self.accounts[profile.account_id]
            init_nav = acc.initial_capital
            final_nav = acc.nav_history[-1]
            total_init += init_nav
            total_final += final_nav
            total_contrib += acc.net_contributions
            total_fees += acc.total_fees_paid

            # Compute flow-adjusted daily returns
            nav_arr = np.array([float(x) for x in acc.nav_history], dtype=float)
            flow_arr = np.array(daily_flows[acc.account_id], dtype=float)
            twr_rets = np.zeros(len(nav_arr) - 1, dtype=float)
            for t in range(1, len(nav_arr)):
                denom = nav_arr[t - 1]
                if denom > 0:
                    twr_rets[t - 1] = (nav_arr[t] - flow_arr[t] - denom) / denom

            cum_twr = float(np.prod(1.0 + twr_rets) - 1.0)
            ann_ret = float((1.0 + cum_twr) ** (1.0 / years) - 1.0) if (1.0 + cum_twr) > 0 else -1.0
            std_d = float(np.std(twr_rets))
            rf_daily = 0.05 / 252.0
            sharpe = float(((np.mean(twr_rets) - rf_daily) / std_d) * np.sqrt(252.0)) if std_d > 1e-9 else 0.0

            # Drawdown on cumulative wealth index
            wealth = np.cumprod(1.0 + twr_rets)
            peak = np.maximum.accumulate(wealth)
            dd = (peak - wealth) / np.maximum(peak, 1e-9)
            mdd = float(np.max(dd)) if len(dd) > 0 else 0.0

            avg_nav = float(np.mean(nav_arr))
            ann_turn = (traded_notional_by_acc[acc.account_id] / max(avg_nav, 1.0)) / years

            ann_returns.append(ann_ret)
            sharpes.append(sharpe)
            max_dds.append(mdd)
            turnovers.append(ann_turn)

            summaries.append(
                {
                    "account_id": acc.account_id,
                    "risk_tier": acc.mandate.risk_tier.value,
                    "initial_nav": str(init_nav),
                    "final_nav": str(final_nav),
                    "ann_return_pct": round(ann_ret * 100, 2),
                    "sharpe": round(sharpe, 2),
                    "max_dd_pct": round(mdd * 100, 2),
                    "trades": acc.trade_count,
                }
            )

        return SimulationReport(
            n_accounts=len(self.profiles),
            n_days=n_days,
            seed=42,
            stress_mode=self.scenario.stress_mode,
            adversarial_mode=self.inject_rogue_agent,
            elapsed_seconds=round(elapsed, 4),
            total_trades_executed=len(self.ledger.trade_log),
            proposals_approved=approved_cnt,
            proposals_clipped=clipped_cnt,
            proposals_vetoed=vetoed_cnt,
            remediation_actions=remediation_cnt,
            trade_compliance_breaches=trade_breaches,
            unsuitable_trades_executed=unsuitable_trades,
            end_of_day_unremediated_breaches=eod_breaches,
            conservation_invariant_failures=conservation_failures,
            total_initial_nav=total_init,
            total_final_nav=total_final,
            total_net_contributions=total_contrib,
            mean_annualized_return=float(np.mean(ann_returns)),
            mean_sharpe_ratio=float(np.mean(sharpes)),
            worst_max_drawdown=float(np.max(max_dds)),
            mean_annual_turnover=float(np.mean(turnovers)),
            total_fees_paid=total_fees,
            account_summaries=summaries,
        )
