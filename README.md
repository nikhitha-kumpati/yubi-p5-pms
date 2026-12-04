# Yubi Autonomous Portfolio Management System (Problem 5)

Enterprise-grade multi-agent wealth management engine executing continuous portfolio optimization, tax-lot management, and formal pre-trade compliance across 50+ heterogeneous client accounts over a 2-year (504-trading-day) horizon with **zero compliance breaches or unsuitable trades**.

## Architectural Execution Flow

```text
  MarketScenario (prices_t, strictly causal t <= day)
         │
         ▼
  [1] Lifecycle & Drift Cure ──► SIPs, Withdrawals, Mandate Shifts
         │                       └─ ComplianceKernel.remediate_drift() (mandatory SELL cures)
         ▼
  [2] Multi-Agent Advisory Pipeline (Rebalance Days)
         ├── MarketRegimeAgent   ──► EWMA Shrunk Covariance + Markov Regime Classification
         ├── AlphaAndYieldAgent  ──► Carry + Smoothed Trend + Regime-Adjusted Expected Returns
         ├── TaxAndLiquidityAgent──► HIFO Tax-Lot Loss Harvesting + Cash Buffer Signals
         └── PortfolioOptimizer  ──► Vectorized Analytical-Gradient SLSQP + Drift-Band Gating
         │
         ▼ (Unverified TradeProposals, including optional AdversarialRogueAgent)
  [3] ComplianceKernel (Deterministic Pre-Trade Firewall)
         │  Enforces: Suitability, ESG/Sector/Issuer Exclusions, Credit Floor,
         │  Concentration Caps, Duration Ceiling, Turnover, Shared ADV Pool,
         │  and Exact-Decimal Post-Trade Dry-Run (NAV-Fee Shrinkage Guard)
         ▼ (Approved / Clipped TradeDecisions)
  [4] DoubleEntryLedger & SharedLiquidityPool
         │  Atomic Cash/Position/Tax-Lot Settlement + Idempotency Keys
         ▼
  [5] End-of-Day Invariant Audit ──► 0 Breaches, 0 Unsuitable Trades, 0 Conservation Failures
```

## Repository Structure

```text
yubi/
├── README.md                    # Architecture overview and execution commands
├── SUBMISSION.md                # Technical write-up (<= 800 words, 8 required sections)
├── Dockerfile                   # Reproducible container build + test gate + execution
├── Makefile                     # Convenience targets (run, test, bench, docker-*)
├── pyproject.toml               # Pinned Python 3.11 project metadata
├── requirements.lock            # Exact transitive dependency lockfile
├── src/
│   ├── domain.py                # Immutable assets, mandates, Decimal helpers, contracts
│   ├── ledger.py                # DoubleEntryLedger, HIFO/FIFO tax lots, SharedLiquidityPool
│   ├── universe.py              # Multi-asset fixed-income/equity universe & regime simulator
│   ├── agents.py                # Regime, Alpha, Tax/Liquidity, Optimizer & Rogue agents
│   ├── compliance.py            # Deterministic ComplianceKernel & drift remediation engine
│   ├── simulator.py             # AutonomousPMSSimulator & time-weighted performance metrics
│   ├── main.py                  # CLI entrypoint
│   └── benchmark.py             # Baseline, stress, 10x scale, and micro-latency benchmarks
└── tests/
    ├── test_ledger_and_domain.py
    ├── test_compliance_kernel.py
    └── test_simulation_invariants.py
```

## One-Command Execution Routine

### Local (Python 3.11)
Runs the full 50-account, 504-day simulation with invariant verification in ~15 seconds:

```bash
python -m src.main --accounts 50 --days 504 --seed 42 --verify-invariants --inject-rogue
```

Or via `Makefile`:

```bash
make run
```

### Containerized (Docker)
Builds the pinned environment, runs the automated test suite during build, and executes the 50-account 2-year verification:

```bash
docker build -t yubi-autonomous-pms:latest . && docker run --rm yubi-autonomous-pms:latest
```

## Verification & Benchmarks

```bash
# Run unit, edge-case, adversarial, and multi-regime invariant tests
python -m unittest discover -s tests -v

# Run full benchmark suite (Normal, Credit Crash, Rate Shock, 10x Scale, Micro-Latency)
python -m src.benchmark
```
