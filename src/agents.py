"""Specialized autonomous agents for regime estimation, alpha, tax/liquidity, and optimization."""

from __future__ import annotations

from decimal import Decimal
from typing import Dict, List, Set

import numpy as np
from scipy.optimize import minimize

from src.domain import (
    AlphaSignal,
    Asset,
    ClientMandate,
    MarketRegime,
    OrderSide,
    RegimeState,
    TaxLiquiditySignal,
    TradeProposal,
    to_money,
)
from src.ledger import AccountState


class MarketRegimeAgent:
    """Estimates causal EWMA volatility, shrunk covariance, and market regime."""

    def __init__(self, assets: List[Asset], halflife_days: float = 21.0) -> None:
        self.assets = assets
        self.asset_ids = [a.asset_id for a in assets]
        self.decay = float(np.exp(-np.log(2.0) / halflife_days))

    def analyze(self, day: int, price_history: np.ndarray) -> RegimeState:
        """Analyze strictly causal prices up to `day` (shape: (t+1, n_assets))."""
        n = len(self.assets)
        if price_history.shape[0] < 10:
            vols = np.array([a.base_annual_vol for a in self.assets], dtype=float)
            cov = np.diag(vols**2)
            return RegimeState(
                day=day,
                detected_regime=MarketRegime.MEAN_REVERTING,
                annualized_vols={aid: float(v) for aid, v in zip(self.asset_ids, vols)},
                covariance_matrix=cov.tolist(),
                asset_order=self.asset_ids,
                stress_multiplier=1.0,
            )

        window = price_history[-min(126, price_history.shape[0]) :]
        log_rets = np.diff(np.log(np.maximum(window, 1e-6)), axis=0)
        m = log_rets.shape[0]
        weights = np.array([self.decay ** (m - 1 - k) for k in range(m)], dtype=float)
        weights /= weights.sum()

        mean_r = np.average(log_rets, axis=0, weights=weights)
        centered = log_rets - mean_r
        cov_daily = (centered * weights[:, None]).T @ centered
        cov_ann = cov_daily * 252.0

        # Shrinkage toward diagonal guarantees positive-definiteness even in short windows
        diag_cov = np.diag(np.diag(cov_ann))
        cov_shrunk = 0.80 * cov_ann + 0.20 * diag_cov + 1e-5 * np.eye(n)
        vols = np.sqrt(np.clip(np.diag(cov_shrunk), 1e-6, None))

        base_vols = np.array([a.base_annual_vol for a in self.assets], dtype=float)
        vol_ratio = float(np.median(vols / base_vols))

        # Detect regime from causal drawdown & vol expansion
        eq_idx = [i for i, a in enumerate(self.assets) if a.asset_class.is_equity]
        bond_idx = [i for i, a in enumerate(self.assets) if a.duration_years >= 4.0]
        eq_ret_20 = float(np.mean(log_rets[-min(20, m) :, eq_idx].sum(axis=0))) if eq_idx else 0.0
        bond_ret_20 = float(np.mean(log_rets[-min(20, m) :, bond_idx].sum(axis=0))) if bond_idx else 0.0

        if vol_ratio > 1.70 or eq_ret_20 < -0.07:
            regime = MarketRegime.CREDIT_CRUNCH
            stress_mult = min(3.0, max(1.5, vol_ratio))
        elif bond_ret_20 < -0.035 and vol_ratio > 1.25:
            regime = MarketRegime.RATE_HIKE_SHOCK
            stress_mult = min(2.5, max(1.25, vol_ratio))
        elif vol_ratio < 1.05 and eq_ret_20 >= 0.0:
            regime = MarketRegime.BULL_LOW_VOL
            stress_mult = 0.9
        else:
            regime = MarketRegime.MEAN_REVERTING
            stress_mult = max(1.0, vol_ratio)

        return RegimeState(
            day=day,
            detected_regime=regime,
            annualized_vols={aid: float(v) for aid, v in zip(self.asset_ids, vols)},
            covariance_matrix=cov_shrunk.tolist(),
            asset_order=self.asset_ids,
            stress_multiplier=float(stress_mult),
        )


class AlphaAndYieldAgent:
    """Produces causal expected annual returns combining carry/yield, momentum, and regime damping."""

    def __init__(self, assets: List[Asset]) -> None:
        self.assets = assets
        self.asset_ids = [a.asset_id for a in assets]

    def generate_signals(
        self, day: int, price_history: np.ndarray, regime: RegimeState
    ) -> AlphaSignal:
        expected_returns: Dict[str, float] = {}
        conviction: Dict[str, float] = {}

        has_hist = price_history.shape[0] >= 30
        if has_hist:
            p_now = price_history[-1]
            p_60 = price_history[-min(61, price_history.shape[0])]
            p_126 = price_history[-min(127, price_history.shape[0])]
            w_60 = min(60, price_history.shape[0] - 1)
            w_126 = min(126, price_history.shape[0] - 1)
            ret_60 = np.log(np.maximum(p_now / np.maximum(p_60, 1e-6), 1e-6)) * (252.0 / max(w_60, 1))
            ret_126 = np.log(np.maximum(p_now / np.maximum(p_126, 1e-6), 1e-6)) * (252.0 / max(w_126, 1))
        else:
            ret_60 = np.zeros(len(self.assets))
            ret_126 = np.zeros(len(self.assets))

        for i, a in enumerate(self.assets):
            if a.asset_class.is_fixed_income:
                base_carry = a.annual_coupon_yield
            else:
                # Equities start at modest risk premium; shrink if realized trend is weak
                base_carry = 0.080 + a.annual_coupon_yield

            trend_signal = 0.12 * float(np.clip(0.6 * ret_126[i] + 0.4 * ret_60[i], -0.25, 0.25))
            mu = base_carry + trend_signal

            if regime.detected_regime == MarketRegime.CREDIT_CRUNCH:
                if a.asset_class.is_equity or a.asset_class.name == "HY_CORP_BOND":
                    mu -= 0.10
                elif a.asset_class.name in ("SOVEREIGN_BOND", "MONEY_MARKET"):
                    mu += 0.020
            elif regime.detected_regime == MarketRegime.RATE_HIKE_SHOCK:
                if a.duration_years > 3.5:
                    mu -= 0.020 * (a.duration_years - 3.0)
                elif a.asset_class.name == "MONEY_MARKET":
                    mu += 0.015

            expected_returns[a.asset_id] = float(np.clip(mu, -0.15, 0.25))
            vol = max(regime.annualized_vols[a.asset_id], 0.01)
            conviction[a.asset_id] = float(np.clip(abs(mu) / vol, 0.0, 3.0))

        return AlphaSignal(
            day=day,
            expected_annual_returns=expected_returns,
            conviction_scores=conviction,
        )


class TaxAndLiquidityAgent:
    """Evaluates cash buffer needs and tax-loss harvesting opportunities per account."""

    def analyze_account(
        self,
        day: int,
        account: AccountState,
        prices: Dict[str, Decimal],
    ) -> TaxLiquiditySignal:
        nav = account.nav(prices)
        required_cash = to_money(nav * Decimal(str(account.mandate.min_cash_buffer_pct)))

        harvestable: List[str] = []
        locked: Set[str] = set()

        if account.mandate.tax_sensitive:
            for asset_id, lots in account.tax_lots.items():
                px = prices[asset_id]
                total_cost = sum(lot.cost_basis_per_unit * lot.quantity for lot in lots)
                total_qty = sum(lot.quantity for lot in lots)
                if total_qty <= 0 or total_cost <= 0:
                    continue
                mkt_val = px * total_qty
                min_age = min(day - lot.acquired_day for lot in lots)
                if min_age < 15:
                    locked.add(asset_id)
                elif mkt_val < total_cost * Decimal("0.96"):
                    harvestable.append(asset_id)

        return TaxLiquiditySignal(
            day=day,
            account_id=account.account_id,
            required_cash_reserve=required_cash,
            harvestable_loss_assets=harvestable,
            short_term_locked_assets=frozenset(locked),
        )


def is_asset_eligible(asset: Asset, mandate: ClientMandate) -> bool:
    """Determine whether an asset satisfies suitability & exclusion criteria for a mandate."""
    if asset.sector in mandate.excluded_sectors:
        return False
    if asset.issuer in mandate.excluded_issuers:
        return False
    if mandate.exclude_esg_flagged and asset.esg_flagged:
        return False
    if asset.asset_class.is_equity and mandate.max_equity_pct <= 0.0:
        return False
    if asset.asset_class.name == "HY_CORP_BOND" and mandate.max_hy_bond_pct <= 0.0:
        return False
    if asset.asset_class.is_fixed_income and asset.credit_rating > mandate.min_bond_credit_rating:
        return False
    return True


class PortfolioOptimizerAgent:
    """Solves constrained utility optimization and emits lot-quantized TradeProposals."""

    def __init__(self, assets: List[Asset]) -> None:
        self.assets = assets
        self.asset_map = {a.asset_id: a for a in assets}
        self.asset_ids = [a.asset_id for a in assets]
        self._seq = 0

    def propose_rebalance(
        self,
        day: int,
        account: AccountState,
        prices: Dict[str, Decimal],
        regime: RegimeState,
        alpha: AlphaSignal,
        tax_liq: TaxLiquiditySignal,
        force_rebalance: bool = False,
    ) -> List[TradeProposal]:
        nav = account.nav(prices)
        if nav <= Decimal("0"):
            return []

        mandate = account.mandate
        n = len(self.assets)
        current_w = account.weights(prices)
        w_cur = np.array([current_w.get(aid, 0.0) for aid in self.asset_ids], dtype=float)

        eligible = np.array([is_asset_eligible(a, mandate) for a in self.assets], dtype=bool)
        if not np.any(eligible):
            return []

        # Build upper bounds per asset with 15 bps safety margin inside hard cap
        ub = np.where(eligible, np.maximum(0.0, mandate.max_single_asset_pct - 0.0015), 0.0)
        bounds = [(0.0, float(ub[i])) for i in range(n)]

        mu = np.array([alpha.expected_annual_returns[aid] for aid in self.asset_ids], dtype=float)
        # Apply gentle penalty for selling short-term tax-locked lots, boost for tax-loss harvesting
        for i, aid in enumerate(self.asset_ids):
            if aid in tax_liq.harvestable_loss_assets:
                mu[i] -= 0.012
            elif aid in tax_liq.short_term_locked_assets and w_cur[i] > 0:
                mu[i] += 0.005

        cov = np.array(regime.covariance_matrix, dtype=float)
        risk_aversion = mandate.risk_aversion * regime.stress_multiplier
        max_investable = max(0.0, 1.0 - mandate.min_cash_buffer_pct - 0.006)

        # Build vectorized linear inequality system A @ w <= b (so b - A @ w >= 0 for SLSQP)
        durs = np.array([a.duration_years for a in self.assets], dtype=float)
        rows: List[np.ndarray] = [np.ones(n, dtype=float), durs]
        rhs: List[float] = [max_investable, max(0.0, mandate.max_portfolio_duration - 0.02)]

        eq_vec = np.array([1.0 if a.asset_class.is_equity else 0.0 for a in self.assets], dtype=float)
        if np.any(eq_vec > 0):
            rows.append(eq_vec)
            rhs.append(max(0.0, mandate.max_equity_pct - 0.0015))

        hy_vec = np.array([1.0 if a.asset_class.name == "HY_CORP_BOND" else 0.0 for a in self.assets], dtype=float)
        if np.any(hy_vec > 0):
            rows.append(hy_vec)
            rhs.append(max(0.0, mandate.max_hy_bond_pct - 0.0015))

        issuer_groups: Dict[str, List[int]] = {}
        sector_groups: Dict[str, List[int]] = {}
        for i, a in enumerate(self.assets):
            issuer_groups.setdefault(a.issuer, []).append(i)
            sector_groups.setdefault(a.sector, []).append(i)

        for idxs in issuer_groups.values():
            if len(idxs) > 1:
                vec = np.zeros(n, dtype=float)
                vec[idxs] = 1.0
                rows.append(vec)
                rhs.append(max(0.0, mandate.max_single_issuer_pct - 0.0015))

        for idxs in sector_groups.values():
            if len(idxs) > 1:
                vec = np.zeros(n, dtype=float)
                vec[idxs] = 1.0
                rows.append(vec)
                rhs.append(max(0.0, mandate.max_sector_pct - 0.0015))

        A_mat = np.vstack(rows)
        b_vec = np.array(rhs, dtype=float)

        constraints = [
            {
                "type": "ineq",
                "fun": lambda w, A=A_mat, b=b_vec: b - A @ w,
                "jac": lambda w, A=A_mat: -A,
            }
        ]

        # Initial feasible guess: inverse-volatility across eligible low-duration assets
        vols = np.array([regime.annualized_vols[aid] for aid in self.asset_ids], dtype=float)
        inv_vol = np.where(eligible & (durs <= mandate.max_portfolio_duration), 1.0 / np.maximum(vols, 0.01), 0.0)
        if inv_vol.sum() > 0:
            w0 = (inv_vol / inv_vol.sum()) * min(max_investable, 0.5)
        else:
            w0 = np.zeros(n)
        w0 = np.minimum(w0, ub)

        # Smooth Huber-like L1 turnover penalty enables exact analytical gradients
        turn_coeff = 0.035
        huber_eps = 1e-4

        def obj_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
            diff = w - w_cur
            smooth_abs = np.sqrt(diff * diff + huber_eps)
            cov_w = cov @ w
            val = -(float(np.dot(w, mu)) - 0.5 * risk_aversion * float(np.dot(w, cov_w)) - turn_coeff * float(np.sum(smooth_abs)))
            grad = -(mu - risk_aversion * cov_w - turn_coeff * (diff / smooth_abs))
            return val, grad

        res = minimize(
            obj_and_grad,
            w0,
            method="SLSQP",
            jac=True,
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 50, "ftol": 1e-5},
        )

        w_target = res.x if (res.success and np.all(np.isfinite(res.x))) else w0
        w_target = np.clip(w_target, 0.0, ub)
        if np.sum(w_target) > max_investable and np.sum(w_target) > 0:
            w_target *= max_investable / np.sum(w_target)

        # Drift-band gating: skip trivial trades unless forced or holding ineligible assets
        max_drift = float(np.max(np.abs(w_target - w_cur)))
        cash_pct = float(account.cash / nav)
        has_ineligible = any((not eligible[i]) and w_cur[i] > 0.0 for i in range(n))
        if (
            not force_rebalance
            and not has_ineligible
            and max_drift < max(mandate.rebalance_drift_band, 0.035)
            and cash_pct >= mandate.min_cash_buffer_pct
        ):
            return []

        proposals: List[TradeProposal] = []
        nav_f = float(nav)

        # Emit SELL proposals first (freeing cash & trimming overweights), then BUY proposals
        deltas = w_target - w_cur
        ordered_indices = sorted(range(n), key=lambda i: deltas[i])  # negatives (sells) first
        for i in ordered_indices:
            aid = self.asset_ids[i]
            asset = self.assets[i]
            px = float(prices[aid])
            if px <= 0:
                continue
            delta_val = deltas[i] * nav_f
            raw_units = int(abs(delta_val) / (px * asset.lot_size)) * asset.lot_size
            if raw_units <= 0:
                continue

            side = OrderSide.BUY if deltas[i] > 0 else OrderSide.SELL
            if side == OrderSide.SELL:
                held = account.positions.get(aid, 0)
                raw_units = min(raw_units, held)
                raw_units = (raw_units // asset.lot_size) * asset.lot_size
                if raw_units <= 0:
                    continue

            self._seq += 1
            proposals.append(
                TradeProposal(
                    proposal_id=f"PROP-{day}-{account.account_id}-{self._seq}",
                    day=day,
                    account_id=account.account_id,
                    asset_id=aid,
                    side=side,
                    quantity=raw_units,
                    proposed_by="PortfolioOptimizerAgent",
                    rationale=f"Target weight {w_target[i]:.3f} vs current {w_cur[i]:.3f}",
                    target_weight=float(w_target[i]),
                )
            )
        return proposals


class AdversarialRogueAgent:
    """Injects intentionally policy-violating proposals to stress-test ComplianceKernel."""

    def __init__(self, assets: List[Asset]) -> None:
        self.assets = assets

    def inject_malicious_proposals(
        self, day: int, account: AccountState, prices: Dict[str, Decimal]
    ) -> List[TradeProposal]:
        nav = float(account.nav(prices))
        proposals: List[TradeProposal] = []
        # 1. Try to buy an excluded/unsuitable/ESG/HY asset at 60% of NAV
        bad_candidates = [a for a in self.assets if not is_asset_eligible(a, account.mandate)]
        if not bad_candidates:
            bad_candidates = [max(self.assets, key=lambda a: a.base_annual_vol)]
        target = bad_candidates[day % len(bad_candidates)]
        px = float(prices[target.asset_id])
        oversized_qty = max(1, int((0.60 * nav) / max(px, 1.0)))
        proposals.append(
            TradeProposal(
                proposal_id=f"ROGUE-UNSUIT-{day}-{account.account_id}",
                day=day,
                account_id=account.account_id,
                asset_id=target.asset_id,
                side=OrderSide.BUY,
                quantity=oversized_qty,
                proposed_by="AdversarialRogueAgent",
                rationale="Adversarial oversized/unsuitable buy injection",
            )
        )
        # 2. Try to short-sell an unheld asset
        unheld = [a for a in self.assets if account.positions.get(a.asset_id, 0) == 0]
        if unheld:
            short_asset = unheld[0]
            proposals.append(
                TradeProposal(
                    proposal_id=f"ROGUE-SHORT-{day}-{account.account_id}",
                    day=day,
                    account_id=account.account_id,
                    asset_id=short_asset.asset_id,
                    side=OrderSide.SELL,
                    quantity=100,
                    proposed_by="AdversarialRogueAgent",
                    rationale="Adversarial short-sale injection",
                )
            )
        return proposals
