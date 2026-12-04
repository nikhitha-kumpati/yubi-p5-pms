"""Core domain models, fixed-point monetary helpers, and typed inter-agent contracts."""

from __future__ import annotations

from decimal import Decimal, ROUND_DOWN, ROUND_HALF_UP
from enum import Enum, IntEnum
from typing import Dict, FrozenSet, List, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, field_validator


MONEY_QUANT = Decimal("0.01")
PRICE_QUANT = Decimal("0.0001")
BPS_DIVISOR = Decimal("10000")


def to_money(value: Decimal | float | int | str) -> Decimal:
    """Quantize a monetary amount to 2 decimal places (cents/paise)."""
    return Decimal(str(value)).quantize(MONEY_QUANT, rounding=ROUND_HALF_UP)


def to_money_down(value: Decimal | float | int | str) -> Decimal:
    """Quantize a monetary amount downward to avoid over-spending cash."""
    return Decimal(str(value)).quantize(MONEY_QUANT, rounding=ROUND_DOWN)


def to_price(value: Decimal | float | int | str) -> Decimal:
    """Quantize an asset price to 4 decimal places."""
    return Decimal(str(value)).quantize(PRICE_QUANT, rounding=ROUND_HALF_UP)


class AssetClass(str, Enum):
    SOVEREIGN_BOND = "SOVEREIGN_BOND"
    IG_CORP_BOND = "IG_CORP_BOND"
    HY_CORP_BOND = "HY_CORP_BOND"
    EQUITY_INDEX = "EQUITY_INDEX"
    EQUITY_SINGLE = "EQUITY_SINGLE"
    MONEY_MARKET = "MONEY_MARKET"

    @property
    def is_equity(self) -> bool:
        return self in (AssetClass.EQUITY_INDEX, AssetClass.EQUITY_SINGLE)

    @property
    def is_fixed_income(self) -> bool:
        return self in (
            AssetClass.SOVEREIGN_BOND,
            AssetClass.IG_CORP_BOND,
            AssetClass.HY_CORP_BOND,
            AssetClass.MONEY_MARKET,
        )


class CreditRating(IntEnum):
    """Ordinal credit quality scale (lower integer = higher credit quality)."""

    AAA = 1
    AA = 2
    A = 3
    BBB = 4
    BB = 5
    B = 6
    CCC = 7
    EQUITY_NA = 99  # Equities do not carry bond credit ratings


class RiskTier(str, Enum):
    CONSERVATIVE = "CONSERVATIVE"
    MODERATE = "MODERATE"
    BALANCED = "BALANCED"
    GROWTH = "GROWTH"
    AGGRESSIVE = "AGGRESSIVE"


class MarketRegime(str, Enum):
    BULL_LOW_VOL = "BULL_LOW_VOL"
    MEAN_REVERTING = "MEAN_REVERTING"
    RATE_HIKE_SHOCK = "RATE_HIKE_SHOCK"
    CREDIT_CRUNCH = "CREDIT_CRUNCH"


class OrderSide(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class ComplianceStatus(str, Enum):
    APPROVED = "APPROVED"
    CLIPPED = "CLIPPED"
    VETOED = "VETOED"
    REMEDIATION = "REMEDIATION"


class Asset(BaseModel):
    """Immutable investable security definition."""

    model_config = ConfigDict(frozen=True)

    asset_id: str
    name: str
    asset_class: AssetClass
    sector: str
    issuer: str
    credit_rating: CreditRating
    duration_years: float = Field(ge=0.0, le=30.0)
    annual_coupon_yield: float = Field(ge=0.0, le=0.25)
    base_annual_vol: float = Field(gt=0.0, le=1.5)
    liquidity_tier: int = Field(ge=1, le=4)
    daily_adv_units: int = Field(gt=0)
    max_adv_participation: float = Field(gt=0.0, le=0.25, default=0.10)
    lot_size: int = Field(ge=1, default=1)
    esg_flagged: bool = False
    initial_price: Decimal = Field(gt=Decimal("0"))

    @field_validator("initial_price", mode="before")
    @classmethod
    def _quantize_price(cls, v: Decimal | float | int | str) -> Decimal:
        return to_price(v)


class ClientMandate(BaseModel):
    """Hard suitability and investment policy constraints for a client account."""

    model_config = ConfigDict(frozen=True)

    risk_tier: RiskTier
    risk_aversion: float = Field(gt=0.1, le=50.0)
    max_equity_pct: float = Field(ge=0.0, le=1.0)
    max_hy_bond_pct: float = Field(ge=0.0, le=1.0)
    min_cash_buffer_pct: float = Field(ge=0.01, le=0.50)
    max_single_asset_pct: float = Field(gt=0.0, le=1.0)
    max_single_issuer_pct: float = Field(gt=0.0, le=1.0)
    max_sector_pct: float = Field(gt=0.0, le=1.0)
    max_portfolio_duration: float = Field(ge=0.5, le=20.0)
    min_bond_credit_rating: CreditRating
    max_daily_turnover_pct: float = Field(gt=0.0, le=1.0, default=0.25)
    rebalance_drift_band: float = Field(gt=0.0, le=0.15, default=0.02)
    excluded_sectors: FrozenSet[str] = Field(default_factory=frozenset)
    excluded_issuers: FrozenSet[str] = Field(default_factory=frozenset)
    exclude_esg_flagged: bool = False
    tax_sensitive: bool = False
    allow_short: bool = False
    allow_margin: bool = False


class ClientProfile(BaseModel):
    """Client account metadata and initial capital."""

    model_config = ConfigDict(frozen=True)

    account_id: str
    client_name: str
    initial_cash: Decimal = Field(gt=Decimal("0"))
    mandate: ClientMandate
    monthly_sip_amount: Decimal = Field(ge=Decimal("0"), default=Decimal("0"))
    withdrawal_day: Optional[int] = None
    withdrawal_amount: Decimal = Field(ge=Decimal("0"), default=Decimal("0"))
    mandate_shift_day: Optional[int] = None
    shifted_risk_tier: Optional[RiskTier] = None

    @field_validator("initial_cash", "monthly_sip_amount", "withdrawal_amount", mode="before")
    @classmethod
    def _quantize_money(cls, v: Decimal | float | int | str) -> Decimal:
        return to_money(v)


class TaxLot(BaseModel):
    """Individual tax lot for FIFO/HIFO capital gains and tax-loss harvesting."""

    lot_id: str
    asset_id: str
    quantity: int = Field(gt=0)
    cost_basis_per_unit: Decimal = Field(gt=Decimal("0"))
    acquired_day: int = Field(ge=0)


class RegimeState(BaseModel):
    """Output of MarketRegimeAgent using strictly causal price history."""

    day: int
    detected_regime: MarketRegime
    annualized_vols: Dict[str, float]
    covariance_matrix: List[List[float]]
    asset_order: List[str]
    stress_multiplier: float = Field(ge=0.5, le=5.0)


class AlphaSignal(BaseModel):
    """Output of AlphaAndYieldAgent: forward expected returns & conviction."""

    day: int
    expected_annual_returns: Dict[str, float]
    conviction_scores: Dict[str, float]


class TaxLiquiditySignal(BaseModel):
    """Output of TaxAndLiquidityAgent for a specific account."""

    day: int
    account_id: str
    required_cash_reserve: Decimal
    harvestable_loss_assets: List[str]
    short_term_locked_assets: FrozenSet[str] = Field(default_factory=frozenset)


class TradeProposal(BaseModel):
    """Unverified trade intent produced by optimization/proposal agents."""

    proposal_id: str
    day: int
    account_id: str
    asset_id: str
    side: OrderSide
    quantity: int
    proposed_by: str
    rationale: str = ""
    target_weight: Optional[float] = None


class ComplianceDecision(BaseModel):
    """Immutable audit record emitted by ComplianceKernel."""

    day: int
    account_id: str
    asset_id: str
    side: OrderSide
    requested_qty: int
    approved_qty: int
    status: ComplianceStatus
    rule_codes: Tuple[str, ...] = ()
    reason: str = ""


class ExecutedTrade(BaseModel):
    """Settled transaction committed to DoubleEntryLedger."""

    idempotency_key: str
    day: int
    account_id: str
    asset_id: str
    side: OrderSide
    quantity: int = Field(gt=0)
    execution_price: Decimal = Field(gt=Decimal("0"))
    gross_notional: Decimal = Field(gt=Decimal("0"))
    transaction_fee: Decimal = Field(ge=Decimal("0"))
    realized_pnl: Decimal = Decimal("0.00")
    status: ComplianceStatus
