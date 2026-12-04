"""Dynamic multi-asset universe, client account generator, and Markov-regime market simulator."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Dict, List, Tuple

import numpy as np

from src.domain import (
    Asset,
    AssetClass,
    ClientMandate,
    ClientProfile,
    CreditRating,
    MarketRegime,
    RiskTier,
    to_money,
    to_price,
)


def mandate_for_risk_tier(
    risk_tier: RiskTier,
    rng: np.random.Generator,
    available_sectors: List[str],
    available_issuers: List[str],
) -> ClientMandate:
    """Create a realistic, parameterized ClientMandate for a given RiskTier."""
    tier_defaults = {
        RiskTier.CONSERVATIVE: dict(
            risk_aversion=10.0,
            max_equity_pct=0.15,
            max_hy_bond_pct=0.00,
            min_cash_buffer_pct=0.05,
            max_single_asset_pct=0.20,
            max_single_issuer_pct=0.25,
            max_sector_pct=0.35,
            max_portfolio_duration=5.0,
            min_bond_credit_rating=CreditRating.A,
            max_daily_turnover_pct=0.20,
            rebalance_drift_band=0.02,
        ),
        RiskTier.MODERATE: dict(
            risk_aversion=6.5,
            max_equity_pct=0.35,
            max_hy_bond_pct=0.05,
            min_cash_buffer_pct=0.04,
            max_single_asset_pct=0.20,
            max_single_issuer_pct=0.25,
            max_sector_pct=0.35,
            max_portfolio_duration=7.0,
            min_bond_credit_rating=CreditRating.BBB,
            max_daily_turnover_pct=0.22,
            rebalance_drift_band=0.025,
        ),
        RiskTier.BALANCED: dict(
            risk_aversion=4.2,
            max_equity_pct=0.55,
            max_hy_bond_pct=0.10,
            min_cash_buffer_pct=0.03,
            max_single_asset_pct=0.22,
            max_single_issuer_pct=0.25,
            max_sector_pct=0.40,
            max_portfolio_duration=8.5,
            min_bond_credit_rating=CreditRating.BB,
            max_daily_turnover_pct=0.25,
            rebalance_drift_band=0.025,
        ),
        RiskTier.GROWTH: dict(
            risk_aversion=2.5,
            max_equity_pct=0.75,
            max_hy_bond_pct=0.15,
            min_cash_buffer_pct=0.02,
            max_single_asset_pct=0.25,
            max_single_issuer_pct=0.28,
            max_sector_pct=0.45,
            max_portfolio_duration=10.5,
            min_bond_credit_rating=CreditRating.BB,
            max_daily_turnover_pct=0.30,
            rebalance_drift_band=0.03,
        ),
        RiskTier.AGGRESSIVE: dict(
            risk_aversion=1.4,
            max_equity_pct=0.90,
            max_hy_bond_pct=0.25,
            min_cash_buffer_pct=0.02,
            max_single_asset_pct=0.28,
            max_single_issuer_pct=0.30,
            max_sector_pct=0.50,
            max_portfolio_duration=14.0,
            min_bond_credit_rating=CreditRating.B,
            max_daily_turnover_pct=0.35,
            rebalance_drift_band=0.03,
        ),
    }

    cfg = dict(tier_defaults[risk_tier])
    # Add account-specific heterogeneity without weakening safety bounds
    cfg["risk_aversion"] = float(np.clip(cfg["risk_aversion"] * rng.uniform(0.9, 1.15), 0.8, 25.0))
    cfg["max_single_asset_pct"] = float(round(cfg["max_single_asset_pct"] * rng.uniform(0.9, 1.0), 3))
    cfg["max_single_issuer_pct"] = max(cfg["max_single_asset_pct"], cfg["max_single_issuer_pct"])

    # Keep Sovereign & MoneyMarket always eligible so every client has feasible safe assets
    excludable_sectors = [s for s in available_sectors if s not in ("Sovereign", "Liquidity")]
    excludable_issuers = [i for i in available_issuers if not i.startswith("SOV_")]

    excluded_sectors = frozenset(
        rng.choice(excludable_sectors, size=1, replace=False).tolist()
        if (excludable_sectors and rng.random() < 0.25)
        else []
    )
    excluded_issuers = frozenset(
        rng.choice(excludable_issuers, size=1, replace=False).tolist()
        if (excludable_issuers and rng.random() < 0.20)
        else []
    )

    return ClientMandate(
        risk_tier=risk_tier,
        excluded_sectors=excluded_sectors,
        excluded_issuers=excluded_issuers,
        exclude_esg_flagged=bool(rng.random() < 0.35),
        tax_sensitive=bool(rng.random() < 0.50),
        **cfg,
    )


def build_asset_universe() -> List[Asset]:
    """Construct an institutional multi-asset universe spanning fixed income, equity, and cash-equivalent."""
    specs = [
        # Liquidity / Money Market
        ("MMF_LIQ", "Yubi Sovereign T-Bill MMF", AssetClass.MONEY_MARKET, "Liquidity", "SOV_TREASURY", CreditRating.AAA, 0.25, 0.062, 0.012, 1, 2_000_000, 1, False, "100.00"),
        ("MMF_CP", "Prime Liquid Commercial Paper", AssetClass.MONEY_MARKET, "Liquidity", "BANK_AXIS", CreditRating.AA, 0.40, 0.068, 0.018, 1, 1_500_000, 1, False, "100.00"),
        # Sovereign Bonds
        ("GSEC_3Y", "GOI 3Y Benchmark Bond", AssetClass.SOVEREIGN_BOND, "Sovereign", "SOV_GOI", CreditRating.AAA, 2.7, 0.068, 0.032, 1, 1_200_000, 1, False, "101.25"),
        ("GSEC_7Y", "GOI 7Y Benchmark Bond", AssetClass.SOVEREIGN_BOND, "Sovereign", "SOV_GOI", CreditRating.AAA, 5.8, 0.071, 0.055, 1, 1_000_000, 1, False, "99.80"),
        ("GSEC_15Y", "GOI 15Y Long Duration Bond", AssetClass.SOVEREIGN_BOND, "Sovereign", "SOV_GOI", CreditRating.AAA, 10.6, 0.073, 0.085, 2, 700_000, 1, False, "98.40"),
        # Investment-Grade Corporate Bonds
        ("IG_BANK_AAA", "HDFC Senior AAA Bond 2029", AssetClass.IG_CORP_BOND, "Financials", "CORP_HDFC", CreditRating.AAA, 3.4, 0.077, 0.042, 2, 500_000, 1, False, "102.10"),
        ("IG_INFRA_AA", "PowerGrid AA+ Infra Bond", AssetClass.IG_CORP_BOND, "Infrastructure", "CORP_POWERGRID", CreditRating.AA, 4.9, 0.081, 0.052, 2, 400_000, 1, False, "100.50"),
        ("IG_TECH_AA", "TCS Corporate Note AA", AssetClass.IG_CORP_BOND, "Technology", "CORP_TCS", CreditRating.AA, 3.1, 0.075, 0.040, 2, 450_000, 1, False, "101.00"),
        ("IG_ENERGY_A", "Reliance A+ Debenture", AssetClass.IG_CORP_BOND, "Energy", "CORP_RELIANCE", CreditRating.A, 4.2, 0.084, 0.062, 2, 380_000, 1, True, "99.60"),
        ("IG_NBFC_BBB", "Shriram BBB+ Senior NCD", AssetClass.IG_CORP_BOND, "Financials", "CORP_SHRIRAM", CreditRating.BBB, 2.8, 0.094, 0.078, 3, 250_000, 1, False, "98.90"),
        # High-Yield Corporate Bonds
        ("HY_MFG_BB", "AutoCorp BB High-Yield NCD", AssetClass.HY_CORP_BOND, "Industrials", "CORP_AUTOCORP", CreditRating.BB, 3.5, 0.112, 0.115, 3, 180_000, 1, False, "96.50"),
        ("HY_ENERGY_B", "CoalPrime B Subordinated Bond", AssetClass.HY_CORP_BOND, "Energy", "CORP_COALPRIME", CreditRating.B, 4.0, 0.128, 0.145, 4, 120_000, 1, True, "94.20"),
        # Equities (Index & Single Name)
        ("EQ_NIFTY50", "Nifty 50 Core Equity ETF", AssetClass.EQUITY_INDEX, "BroadEquity", "ETF_INDEX", CreditRating.EQUITY_NA, 0.0, 0.015, 0.165, 1, 2_500_000, 1, False, "245.00"),
        ("EQ_MIDCAP", "Midcap 150 Growth ETF", AssetClass.EQUITY_INDEX, "BroadEquity", "ETF_MIDCAP", CreditRating.EQUITY_NA, 0.0, 0.010, 0.215, 1, 1_400_000, 1, False, "182.50"),
        ("EQ_BANK", "ICICI Bank Equity", AssetClass.EQUITY_SINGLE, "Financials", "CORP_ICICI", CreditRating.EQUITY_NA, 0.0, 0.012, 0.235, 1, 1_100_000, 1, False, "125.40"),
        ("EQ_TECH", "Infosys Tech Equity", AssetClass.EQUITY_SINGLE, "Technology", "CORP_INFY", CreditRating.EQUITY_NA, 0.0, 0.022, 0.240, 1, 1_000_000, 1, False, "164.80"),
        ("EQ_ENERGY", "OilIndia Energy Equity", AssetClass.EQUITY_SINGLE, "Energy", "CORP_OILINDIA", CreditRating.EQUITY_NA, 0.0, 0.028, 0.265, 2, 650_000, 1, True, "88.20"),
        ("EQ_PHARMA", "SunPharma Healthcare Equity", AssetClass.EQUITY_SINGLE, "Healthcare", "CORP_SUNPHARMA", CreditRating.EQUITY_NA, 0.0, 0.009, 0.220, 2, 700_000, 1, False, "148.00"),
    ]

    assets: List[Asset] = []
    for row in specs:
        assets.append(
            Asset(
                asset_id=row[0],
                name=row[1],
                asset_class=row[2],
                sector=row[3],
                issuer=row[4],
                credit_rating=row[5],
                duration_years=row[6],
                annual_coupon_yield=row[7],
                base_annual_vol=row[8],
                liquidity_tier=row[9],
                daily_adv_units=row[10],
                lot_size=row[11],
                esg_flagged=row[12],
                initial_price=Decimal(row[13]),
            )
        )
    return assets


def build_client_profiles(
    n_accounts: int,
    assets: List[Asset],
    seed: int = 42,
    horizon_days: int = 504,
) -> List[ClientProfile]:
    """Generate `n_accounts` diverse client profiles with heterogeneous mandates and cashflows."""
    rng = np.random.default_rng(seed + 101)
    sectors = sorted({a.sector for a in assets})
    issuers = sorted({a.issuer for a in assets})
    tiers = list(RiskTier)

    profiles: List[ClientProfile] = []
    for idx in range(n_accounts):
        tier = tiers[idx % len(tiers)]
        mandate = mandate_for_risk_tier(tier, rng, sectors, issuers)

        # Log-normal HNW/UHNW capital distribution ($100k to $5M)
        raw_cash = float(np.exp(rng.uniform(np.log(100_000.0), np.log(5_000_000.0))))
        initial_cash = to_money(round(raw_cash, -2))

        sip = to_money(round(float(initial_cash) * rng.uniform(0.005, 0.02), -1)) if rng.random() < 0.65 else Decimal("0.00")

        withdrawal_day = None
        withdrawal_amt = Decimal("0.00")
        if horizon_days > 120 and rng.random() < 0.35:
            withdrawal_day = int(rng.integers(90, horizon_days - 30))
            withdrawal_amt = to_money(round(float(initial_cash) * rng.uniform(0.05, 0.15), -1))

        mandate_shift_day = None
        shifted_tier = None
        if horizon_days > 200 and rng.random() < 0.25 and tier != RiskTier.CONSERVATIVE:
            mandate_shift_day = int(rng.integers(120, horizon_days - 60))
            # Shift one notch more conservative mid-horizon
            tier_idx = tiers.index(tier)
            shifted_tier = tiers[max(0, tier_idx - 1)]

        profiles.append(
            ClientProfile(
                account_id=f"ACC-{idx + 1:03d}",
                client_name=f"Client_{idx + 1:03d}_{tier.value[:4]}",
                initial_cash=initial_cash,
                mandate=mandate,
                monthly_sip_amount=sip,
                withdrawal_day=withdrawal_day,
                withdrawal_amount=withdrawal_amt,
                mandate_shift_day=mandate_shift_day,
                shifted_risk_tier=shifted_tier,
            )
        )
    return profiles


@dataclass
class MarketScenario:
    """Simulated multi-asset price matrix and true latent regime timeline."""

    asset_ids: List[str]
    prices: np.ndarray  # shape: (days + 1, n_assets)
    regimes: List[MarketRegime]
    stress_mode: str

    def price_map(self, day: int) -> Dict[str, Decimal]:
        row = self.prices[day]
        return {aid: to_price(float(row[i])) for i, aid in enumerate(self.asset_ids)}


def generate_market_scenario(
    assets: List[Asset],
    days: int = 504,
    seed: int = 42,
    stress_mode: str = "normal",
) -> MarketScenario:
    """Generate correlated multi-asset price paths under Markov regime switching."""
    rng = np.random.default_rng(seed)
    n_assets = len(assets)
    asset_ids = [a.asset_id for a in assets]

    # Build factor correlation structure (rates factor, credit factor, equity factor)
    loadings = np.zeros((n_assets, 3), dtype=float)
    base_vols = np.zeros(n_assets, dtype=float)
    base_drifts = np.zeros(n_assets, dtype=float)

    for i, a in enumerate(assets):
        base_vols[i] = a.base_annual_vol
        if a.asset_class == AssetClass.MONEY_MARKET:
            loadings[i] = [0.05, 0.05, 0.0]
            base_drifts[i] = a.annual_coupon_yield
        elif a.asset_class == AssetClass.SOVEREIGN_BOND:
            dur_scale = min(1.5, a.duration_years / 7.0)
            loadings[i] = [0.85 * dur_scale, 0.10, -0.15]
            base_drifts[i] = a.annual_coupon_yield
        elif a.asset_class == AssetClass.IG_CORP_BOND:
            loadings[i] = [0.60, 0.65, 0.20]
            base_drifts[i] = a.annual_coupon_yield
        elif a.asset_class == AssetClass.HY_CORP_BOND:
            loadings[i] = [0.25, 0.75, 0.55]
            base_drifts[i] = a.annual_coupon_yield - 0.008  # expected default loss
        else:
            loadings[i] = [-0.15, 0.35, 0.85]
            base_drifts[i] = 0.105 + a.annual_coupon_yield

    raw_corr = loadings @ loadings.T
    diag = np.sqrt(np.clip(np.diag(raw_corr), 1e-6, None))
    corr = raw_corr / np.outer(diag, diag)
    corr = 0.75 * corr + 0.25 * np.eye(n_assets)
    np.fill_diagonal(corr, 1.0)
    chol = np.linalg.cholesky(corr)

    # Regime transition matrix
    regime_list = [
        MarketRegime.BULL_LOW_VOL,
        MarketRegime.MEAN_REVERTING,
        MarketRegime.RATE_HIKE_SHOCK,
        MarketRegime.CREDIT_CRUNCH,
    ]
    if stress_mode == "normal":
        trans = np.array(
            [
                [0.985, 0.010, 0.003, 0.002],
                [0.015, 0.970, 0.010, 0.005],
                [0.008, 0.025, 0.955, 0.012],
                [0.005, 0.025, 0.010, 0.960],
            ]
        )
        curr_idx = 0
    elif stress_mode == "rate_shock":
        trans = np.array(
            [
                [0.95, 0.02, 0.03, 0.00],
                [0.01, 0.94, 0.04, 0.01],
                [0.005, 0.02, 0.965, 0.01],
                [0.005, 0.02, 0.025, 0.95],
            ]
        )
        curr_idx = 2
    elif stress_mode == "credit_crash":
        trans = np.array(
            [
                [0.94, 0.02, 0.01, 0.03],
                [0.01, 0.93, 0.02, 0.04],
                [0.01, 0.02, 0.94, 0.03],
                [0.005, 0.02, 0.015, 0.96],
            ]
        )
        curr_idx = 3
    else:  # adversarial_vol
        trans = np.full((4, 4), 0.05)
        np.fill_diagonal(trans, 0.85)
        curr_idx = 3

    prices = np.zeros((days + 1, n_assets), dtype=float)
    prices[0] = np.array([float(a.initial_price) for a in assets])
    regimes: List[MarketRegime] = [regime_list[curr_idx]]

    dt = 1.0 / 252.0
    sqrt_dt = np.sqrt(dt)

    for t in range(1, days + 1):
        curr_idx = int(rng.choice(4, p=trans[curr_idx]))
        regime = regime_list[curr_idx]
        regimes.append(regime)

        vol_mult = 1.0
        drift_adj = np.zeros(n_assets)
        if regime == MarketRegime.BULL_LOW_VOL:
            vol_mult = 0.85
        elif regime == MarketRegime.MEAN_REVERTING:
            vol_mult = 1.15
        elif regime == MarketRegime.RATE_HIKE_SHOCK:
            vol_mult = 1.65
            for i, a in enumerate(assets):
                if a.duration_years > 2.0:
                    drift_adj[i] = -0.025 * a.duration_years
        elif regime == MarketRegime.CREDIT_CRUNCH:
            vol_mult = 2.25
            for i, a in enumerate(assets):
                if a.asset_class == AssetClass.HY_CORP_BOND:
                    drift_adj[i] = -0.22
                elif a.asset_class.is_equity:
                    drift_adj[i] = -0.28
                elif a.asset_class == AssetClass.SOVEREIGN_BOND:
                    drift_adj[i] = 0.04  # flight to quality

        if stress_mode == "adversarial_vol":
            vol_mult *= 1.4

        z = chol @ rng.standard_normal(n_assets)
        sigma = base_vols * vol_mult
        mu = base_drifts + drift_adj
        log_ret = (mu - 0.5 * sigma**2) * dt + sigma * sqrt_dt * z
        prices[t] = np.maximum(1.0, prices[t - 1] * np.exp(log_ret))

    return MarketScenario(
        asset_ids=asset_ids,
        prices=prices,
        regimes=regimes,
        stress_mode=stress_mode,
    )
