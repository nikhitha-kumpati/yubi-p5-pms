**Submission Header:** Problem 5 – Autonomous Portfolio Management System  
**Candidate Name:** Kumpati Nikhitha  
**Institution & Roll Identifier:** College of Engineering, Guindy | 2023103628  
**GitHub Repository Link:** https://github.com/nikhitha-kumpati/yubi-p5-pms  
**Target Commit Hash:** 0934c35900cc826b59b4b4f635d135a4b91bf959

## 1. Problem Definition
Autonomous wealth management across heterogeneous accounts requires continuous portfolio adaptation under shifting market regimes, client cashflows, and mandate updates without violating suitability or regulatory limits. Over two years (504 trading days) across 50 accounts, unconstrained optimization or faulty multi-agent coordination causes concentration breaches, unsuitable credit/equity exposure, double-allocated liquidity, and rounding-induced NAV errors. The core challenge is decoupling fallible advisory intelligence from an unbreakable deterministic compliance and settlement boundary.

## 2. Solution Approach with Usecase
A wealth manager runs 50 distinct clients spanning Conservative to Aggressive mandates, ESG/sector/issuer exclusions, tax sensitivity, SIP inflows, withdrawals, and mid-horizon risk downgrades:
1. **Lifecycle & Cure:** Daily cashflows/mandate shifts apply, followed by mandatory `ComplianceKernel` drift remediation (`SELL` cures).
2. **Multi-Agent Advisory:** Every 10 days, `MarketRegimeAgent`, `AlphaAndYieldAgent`, and `TaxAndLiquidityAgent` feed strictly causal signals to `PortfolioOptimizerAgent`, emitting lot-quantized `TradeProposal`s.
3. **Firewall:** All proposals—including `AdversarialRogueAgent` injections—must clear `ComplianceKernel.evaluate_and_clip()` before settling atomically in `DoubleEntryLedger`.

**Trade-off:** Separating advisory agents from a stateless pre-trade compliance firewall guarantees zero breaches even under solver non-convergence or compromised agents.

## 3. User Interface Design
The CLI (`python -m src.main`) supports `--accounts`, `--days`, `--seed`, `--stress-mode`, `--inject-rogue`, `--verify-invariants`, and `--json`, outputting decision counts (`Approved/Clipped/Vetoed/Remediation`), invariant checks, AUM reconciliation, and risk-adjusted returns.

## 4. System Architecture & Technical Approach
- **Universe & Simulator (`src/universe.py`):** 18 fixed-income/equity securities evolving under a 4-state Markov regime process (`BULL_LOW_VOL`, `MEAN_REVERTING`, `RATE_HIKE_SHOCK`, `CREDIT_CRUNCH`).
- **Causal Estimation (`src/agents.py`):** `MarketRegimeAgent` computes 21-day EWMA covariance with 20% diagonal shrinkage (guaranteed positive-definite). `AlphaAndYieldAgent` blends coupon carry with 60/126-day smoothed momentum and regime duration/credit shifts.
- **Optimization (`PortfolioOptimizerAgent`):** Maximizes mean-variance utility minus smooth Huber-L1 turnover cost via analytical-gradient SLSQP over vectorized constraints (`A @ w <= b`), 3.5% drift-band gating, and inverse-volatility fallback.
- **Accounting (`src/ledger.py`):** Fixed-point `Decimal` (`0.01` currency, `0.0001` price) double-entry ledger with HIFO/FIFO tax lots.

## 5. Invariants, Concurrency & Edge Conditions
**Guaranteed Invariants:**
- **Zero Breaches / Unsuitable Trades:** Enforced pre-trade via suitability gates, closed-form duration/concentration bounds, and exact-`Decimal` full-portfolio dry-run (`_trade_passes_exact_decimal`).
- **Zero Double-Allocation:** Unique per-trade idempotency keys plus daily `SharedLiquidityPool` capping cross-account ADV participation.
- **Conservation:** Non-negative cash, zero shorts, exact lot-to-position parity, and exact NAV identity.

**Tested Edge Cases:** NAV-fee shrinkage nudging unrelated hairline-capped assets over limits, Growth-to-Conservative mandate downgrades triggering full ineligible liquidation, short-sell/overdraft attempts, duplicate idempotency keys, and adversarial rogue proposals.

## 6. Empirical Benchmarks & Performance Metrics
**Environment:** Python 3.11.8 (`numpy==2.4.4`, `scipy==1.17.1`, `pydantic==2.12.5`), Windows 10, 5 bps fee, 10-day rebalance, `verify_invariants=True`.

- **Baseline (50 accts, 504d, normal):** 22.02s | 1,144 acct-d/s | 9,256 trades, 1,122 vetoes | 0/0 breaches | -2.53% ann. return, -1.26 Sharpe, 24.29% worst MDD.
- **Rogue + Credit Crash (50 accts, 504d):** 14.78s | 1,705 acct-d/s | 6,479 trades, 1,714 vetoes | 0/0 breaches | +7.91% ann. return, +0.53 Sharpe, 8.01% worst MDD.
- **Rate Shock OOS (50 accts, 504d):** 14.63s | 1,722 acct-d/s | 8,216 trades, 1,720 vetoes | 0/0 breaches | +6.68% ann. return, +0.26 Sharpe, 13.34% worst MDD.
- **10x Scale (500 accts, 126d, rogue):** 55.93s | 1,126 acct-d/s | 60,056 trades, 20,899 vetoes | 0/0 breaches | +3.93% ann. return, -0.26 Sharpe, 9.74% worst MDD.

`ComplianceKernel.audit_portfolio` latency: `p50=5.45us`, `p95=10.31us`, `p99=19.94us`. All 10 automated tests pass in `18.75s`.

## 7. Trade-Off Analysis & Scalability Limits
Per-account SLSQP with `Decimal` accounting trades raw vectorized throughput for exact auditability and bespoke mandate constraints. At 10x scale (500 accounts), sequential SLSQP solves dominate CPU time (55.93s for 126 days) and shared `SharedLiquidityPool` creates contention if naively parallelized. **10x Remediation:** Shard SLSQP optimization across worker processes by `account_id`, and cross-net `BUY`/`SELL` orders at a central coordinator before hitting the ledger.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Used:** Gemini 4 Hydrogen (High) via Antigravity IDE.
- **Diagnosed Flaw & Fix:** Initial AI-generated code used finite-difference Python lambdas in SLSQP (`292.6s` runtime—exceeding the 3-minute limit) and checked post-trade breaches only on `prop.asset_id`. During 50-account testing, a 5 bps transaction fee on a secondary trade shrank total `NAV`, nudging an unrelated hairline-capped position (`Liquidity` sector in `ACC-033`, Day 350) above `0.4000`, causing `791` EOD breaches. Replacing lambdas with a vectorized Jacobian matrix cut runtime to `14.8s–22.0s`, and unifying `_trade_passes_exact_decimal` to diff full-portfolio `audit_portfolio` violations eliminated all breaches (`0/0`).
