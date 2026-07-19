# FPGA-Accelerated Statistical Arbitrage Signal Engine — Project Context

*(Not "HFT" — see Section 5, Terminology.)*

**Major revision note:** this version replaces the earlier tick-level,
asynchronous-arrival ingestion design with a **1-minute kline, synchronized-
bar architecture**, and replaces the earlier ad hoc "three market regime"
dataset split with proper use of a **chronological train/validation/test
split** to avoid data leakage. See Section 7.2 and Section 3 respectively
for what changed and why.

## 1. Project Summary

This project presents a hardware–software implementation of a **low-latency
statistical arbitrage signal engine** for BTC/USDT and ETH/USDT crypto
markets. The core deliverable is a streaming signal-processing pipeline
implemented on a **Nexys A7 (Artix-7 XC7A100T) FPGA**, benchmarked against
equivalent implementations in **Python (Numba), C++, Julia, and Vitis HLS**.

**Data:** 2 years of **1-minute kline (OHLCV) data** for BTC/USDT and
ETH/USDT, already split chronologically into **train / validation / test**
sets (train = earliest period, validation = middle period, test = latest,
held-out period — see Section 7.1 if this assumption doesn't match how the
split was actually made).

The pipeline reads synchronized 1-minute bars for both symbols, computes a
log-price spread between them, models that spread with an
**Ornstein-Uhlenbeck (OU) mean-reversion process**, tracks a robust
(clipped-EWMA) variance estimate, computes a z-score, and emits a discrete
trading signal (entry/hold/exit) with position-state awareness.

Before any hardware work, the strategy itself is **statistically validated**
using the train/validation splits only (cointegration, half-life, backtested
thresholds, a baseline comparison against simpler alternatives, and Monte
Carlo robustness checks) — the test split is touched exactly once, at the
end, for final reported numbers.

The study then evaluates the implementation across three distinct axes:
**(A) Strategy validity (on the held-out test split), (B) Numerical
fidelity of the fixed-point hardware vs. the floating-point reference, and
(C) Cross-platform performance** (execution time, latency, throughput,
resource utilization, power, development complexity) — each with
statistical confidence attached, not just point estimates.

### Design Philosophy
- **Offline calibration, online inference.** All statistical model
  parameters (θ, μ, σ, β, gap-tolerance, entry/exit z-thresholds) are
  estimated once, offline, on train/validation data — validated via
  backtest *and* Monte Carlo robustness analysis — then loaded as fixed
  constants. The FPGA never learns or re-estimates on-chip.
- **Synchronized-bar ingestion, not asynchronous event-driven ingestion
  (revised).** Because 1-minute klines arrive on the same regular grid for
  both symbols, ingestion is a simple per-minute update of both symbols
  together, not an asynchronous per-symbol race (see Section 7.2 for the
  full reasoning — this replaces the project's original tick-level design).
- **Train/validation/test discipline, not hand-picked "regimes."**
  Calibration happens on train, tuning on validation, and every reported
  headline number comes from the test split, touched once. Volatility-
  regime discussion, if wanted, is a post-hoc stratified breakdown *within*
  the already-frozen test set, never a way to select which data is used.
- **Fair, isolated benchmarking.** Ingestion/I-O overhead is deliberately
  kept out of the cross-platform benchmark: all five implementations run
  the identical algorithm on the identical preprocessed test-split dataset,
  and latency is measured from the same reference point in every
  implementation.
- **Algorithmic identity across all five implementations (hard constraint).**
  Same dataset, same OU parameters, same hedge ratio, same thresholds, same
  gap-tolerance, same fixed-point arithmetic where applicable.
- **Model choice is justified, not assumed.** OU mean-reversion is compared
  against a simpler baseline strategy (Section 2.7).
- **Honesty about scope.** A dedicated Limitations section (Section 11)
  and a Research Roadmap (Section 12) keep claims bounded to what was
  actually built and validated.
- **Two datasets, two distinct jobs (revised — both are now available).**
  2 years of 1-minute klines (train/validation/test) do all the
  statistically rigorous strategy work (Section 2, Section 3 Parts A–C).
  2 months of raw tick data are used separately, for a **hardware
  ingestion stress test only** (Section 3 Part D, Section 7.2b) — this is
  what actually stress-tests FPGA ingestion throughput/latency, which the
  1-minute-only version of this plan explicitly could not claim. The tick
  demonstration does **not** re-validate the OU model's statistical
  assumptions at tick resolution (its parameters are calibrated for a
  fixed 1-minute step) — it is scoped honestly as an engineering/latency
  demonstration of the same downstream compute pipeline under realistic
  asynchronous load, not a second independent strategy validation.

---

## 2. Strategy Validation (precedes FPGA architecture discussion)

Must be resolved before the RTL/HLS work is framed as "the project."
**All of the following use the TRAIN split for fitting and the VALIDATION
split for tuning — the TEST split is not touched until Section 3's final
reporting.**

1. **Cointegration test** — Engle-Granger two-step test (or ADF on the
   log-price spread), run on the **train split's** 1-minute Close prices.
2. **Offline OU parameter estimation** — θ, μ, σ via AR(1)/MLE on the
   train-split log-price spread.
3. **Mean-reversion half-life** — `half_life = ln(2) / θ` (in units of
   1-minute bars now, not raw ticks — e.g. "reverts halfway in ~X minutes").
4. **Offline threshold selection via backtesting** — sweep entry/exit
   z-score thresholds on the **validation split**.
5. **Profitability summary** — computed on validation during tuning, then
   finally on test (Section 3) for the reported headline numbers: return,
   win rate, profit factor, maximum drawdown, number of trades.
6. **Sensitivity analysis** — sweep entry threshold, exit threshold, EWMA
   λ, and **gap-tolerance (max consecutive missing bars)** on the
   **validation split**; report effect on trade count, win rate, return,
   drawdown.

### 2.7 Baseline Strategy Comparison
Compare OU mean-reversion against at least one simpler baseline — rolling
z-score mean reversion, or a simple moving-average spread strategy — using
the same train/validation/test discipline (any baseline hyperparameters,
e.g. lookback window, tuned on validation, never test). Report side by
side, final numbers on test only:

| Strategy | Return | Win Rate | Profit Factor | Max Drawdown |
|---|---|---|---|---|
| Rolling Z-score | ... | ... | ... | ... |
| Moving-Average Spread | ... | ... | ... | ... |
| OU Mean Reversion | ... | ... | ... | ... |

### 2.8 Monte Carlo Robustness Analysis
After fitting θ, μ, σ, β on train, run Monte Carlo simulations **entirely
offline in Python** to select validation-tuned parameters that generalize,
rather than parameters that simply maximize in-sample return. The FPGA
never performs Monte Carlo. Sweep: entry threshold, exit threshold, EWMA λ,
clip multiplier k, gap-tolerance, different simulated volatility regimes
and mean-reversion speeds, synthetic shock scenarios (reuse these same
simulated scenarios for Section 11's stress-analysis discussion). All
Monte Carlo work uses train/validation data or fully synthetic simulated
paths — never the test split.

### 2.9 Statistical Confidence on Results
Report mean, standard deviation, and 95% confidence intervals (bootstrap
resampling is the simplest route) for the profitability summary and the
Monte Carlo sweep outputs — not point estimates alone.

---

## 3. Evaluation Plan (3 Parts, Train/Validation/Test Discipline)

### A. Strategy Validation
Section 2 in full. **Final numbers reported only on the test split**,
computed once, after all calibration (train) and tuning (validation) is
frozen.

### B. Numerical Validation

**Gold-standard reference: plain Python, double precision (NumPy
`float64`)** is the ground-truth implementation — chosen because it
already anchors the offline strategy validation (Section 2), so the same
language/precision class carries through to the reference online-
inference implementation rather than re-deriving the math a second time.

Validation hierarchy:
1. **Python (double precision) — the reference.**
2. **Python/Numba, C++ (`double`), Julia (`Float64`)** — same IEEE-754
   double precision, expected near-exact agreement with the reference;
   disable compiler fast-math flags for this specific comparison, since
   the point is confirming numerical equivalence, not a faster
   approximation. Python/Numba is also one of the five *benchmarked*
   implementations in Part C, so this comparison doubles as a sanity check
   on the Numba implementation.
3. **Vitis HLS and RTL (Q8.24 fixed-point)** — expected to show a real,
   quantifiable deviation, characterized by:
   - **Mean Absolute Error (MAE)** between reference and fixed-point
     z-scores, bar-by-bar, over the **test split**.
   - **Maximum Error** (worst-case single-bar deviation).
   - **Signal Agreement (%)** — fraction of bars where the discrete FSM
     state matches between reference and fixed-point implementations.

Run on the test split only, computed once.

### C. Performance Benchmark (Klines, Bar-Mode)
Cross-platform (Python/Numba, C++, Julia, Vitis HLS, RTL) on the **test
split**: latency (same reference point: bar-deserialization-complete →
signal-valid), throughput, FPGA resource utilization, power, normalized
efficiency metrics (throughput/LUT, throughput/DSP, throughput/Watt), and
engineering metrics (Section 6).

### D. Hardware Ingestion Stress Test (New — Tick-Level, Engineering Demonstration Only)
Uses the **2-month raw tick dataset**, replayed through the tick-mode
ingestion front-end (Section 7.2b), feeding the *same* downstream
spread/OU/variance/z-score/FSM pipeline used in Parts A–C. Purpose: give
this project a genuine ingestion-throughput/latency stress test, which the
1-minute-only version of this plan explicitly could not provide (see
Section 10's honesty caveat).

**Scope boundary (important, state this explicitly in the writeup):**
this part reports **latency and throughput under realistic asynchronous
tick arrival** — it does **not** re-validate the OU model's statistical
correctness at tick resolution, since θ/μ/σ were fit assuming a fixed
1-minute step (Section 7.2b explains why and what the correct treatment
would require). Report:
- Ingestion-stage latency/throughput specifically (register update, gap/
  staleness handling) under real tick inter-arrival distributions —
  something Parts A–C's synchronized bar-mode cannot exercise, since bars
  never arrive out of order or at variable intervals.
- End-to-end pipeline latency when driven by ticks instead of bars, for
  comparison against the bar-mode numbers in Part C — expect this to
  differ (likely to differ favorably for RTL, given tighter control over
  irregular-arrival handling than software) and discuss why, architecturally.
- **Not required, but worth noting as a stretch/roadmap item:** a
  variable-`dt` OU discretization (`e^{-θ·dt}` computed per actual
  inter-tick gap via a small exponential LUT, rather than assuming a fixed
  step) would allow this part to become a genuine second statistical
  validation at tick resolution rather than an engineering demo only — see
  Section 12.

**Dataset sizing note:** 2 months of raw ticks is likely tens of millions
of records (hundreds of MB packed) — too large for a full DDR2-resident
replay alongside the kline dataset. Downsample to a representative slice
(e.g., a few hours to a day) purely for this ingestion demo. **This is not
the same leakage risk as the earlier rejected "regime" datasets** (Section
3's Volatility-Regime Discussion below) — no statistical/strategy claims
are being drawn from this slice, only an engineering throughput/latency
measurement, so hand-picking a representative (even a deliberately busy)
tick window here is legitimate and does not need train/validation/test
discipline the way Parts A–C do.

### Volatility-Regime Discussion (Parts A–C only — post-hoc, no separate datasets)
**Do not construct separate "high-volatility" / "low-volatility" benchmark
datasets** for the kline-based strategy validation (Parts A–C) — selecting
time windows based on observed volatility is look-ahead bias, and if any
statistic used to define "high-vol" touches data outside the train split,
it's direct leakage into calibration. If volatility-regime behavior is
worth discussing, do it as a **stratified breakdown within the
already-frozen test split** (e.g., "here's how the strategy performed
during the test split's most volatile week") — a reporting lens applied
after all parameters are frozen, never a way to select or construct data.
(Part D's tick-slice selection above is a different situation — see its
note on why that's not the same leakage concern.)

---

## 4. Hardware Arithmetic Specification — Z-Score Datapath

### 4.0 Spread Definition — Log-Price Spread on 1-Minute Close Prices

The spread is `log(Close_BTC) − β·log(Close_ETH)`, computed per 1-minute
bar. Reasons unchanged from the earlier tick-level analysis (cointegration
methodology conventionally uses log-prices; small, roughly zero-centered
magnitude regardless of BTC's price level; the log transform happens
**once, offline, in double precision** during preprocessing — the FPGA
never computes `log()`/`exp()`).

**Fixed-point format: Q8.24** (8 integer / 24 fractional bits, 32-bit
signed), uniformly across log-price bars, spread, OU prediction, residual,
variance, and z-score. Chosen because preserving the original price's
relative resolution (~$0.01 on a $50,000 price ≈ 2×10⁻⁷) through the log
transform requires ~24 fractional bits, while 8 integer bits comfortably
covers ln-price range (~8–11) with margin. Confirmed empirically per
Section 4.2 using the **train split** (not test, to avoid any chance of
tuning the format to the held-out data).

### 4.1 Datapath (bit-growth handling, sqrt, divide-avoidance)
- **Squaring for variance (residual²):** wider intermediate (e.g. 64-bit
  signed product), explicitly truncated/rounded and saturated back to
  Q8.24 before re-entering the EWMA recursion. Round-to-nearest, saturate
  on overflow.
- **Clip comparison (`residual² > k² · variance_old`):** stays in
  variance-space — single comparator, no sqrt or divide.
- **Std-dev (sqrt) for the actual z-score value:** LUT-based approximation
  (piecewise-linear or one-step Newton-Raphson refinement).
- **Division:** reciprocal LUT on std_dev, then multiply with the residual
  (`z = residual * reciprocal(std_dev)`) — no hardware divider.
- **Saturation:** z clamped to a defined range (e.g., ±8.0) before
  threshold comparison.

### 4.2 Empirical Fixed-Point Validation
Measure, **on the train split only**: maximum observed spread, residual,
variance, and z-score magnitude. Confirm no overflow in Q8.24, and that
quantization error (from Section 3B's MAE/max-error, computed later on
test) is small relative to threshold spacing. This confirms the Q8.24
split (or refines it, e.g. to Q4.28) with evidence before it's locked in
for the RTL build — deliberately done on train, not test, so the format
choice itself can't leak information from the held-out evaluation set.

### 4.3 Hardware Design Space Exploration
A small, explicit trade-off study (2–3 configurations):

**Sqrt method comparison:**

| Design | Latency (cycles) | LUTs | DSPs |
|---|---|---|---|
| LUT-only sqrt | ... | ... | ... |
| LUT + 1-step Newton-Raphson refinement | ... | ... | ... |

**Precision comparison** (informed by Section 4.2's train-split
measurement):

| Precision | MAE vs. float reference (test split) | LUTs | DSPs |
|---|---|---|---|
| Q8.24 (baseline) | ... | ... | ... |
| Alternative split from 4.2's observed ranges | ... | ... | ... |

**Effort note:** this requires actually synthesizing 2–3 RTL variants —
budget real time for it; it reuses the Stage 3 module with parameter
swaps, not a from-scratch rebuild.

---

## 5. Terminology Note

Avoid "High-Frequency Trading Engine" / "Production HFT Platform" — not
accurate to the hardware (no live ingestion; data replayed from DDR2/BRAM)
or the scope (no live order execution). Use instead:
- **FPGA-Accelerated Statistical Arbitrage Signal Engine**
- **Low-Latency Mean-Reversion Signal Processor**
- **FPGA-Based Statistical Arbitrage Accelerator**

"Jump-Infused OU model" / "jump-aware" is renamed (mechanism unchanged —
clipped EWMA) to:
- **OU Mean-Reversion with Robust Variance Estimation**, or
- **OU Mean-Reversion with Clipped EWMA Variance**

---

## 6. Metrics (Categorized, Comprehensive)

**Strategy Metrics** (test split, Section 2/3A): Return, Win Rate, Profit
Factor, Maximum Drawdown, Number of Trades — with mean/std-dev/95% CI, and
against baseline strategies (2.7).

**Numerical Metrics** (test split, Section 3B): Mean Absolute Error,
Maximum Error, Signal Agreement (%).

**Performance Metrics** (test split, Section 3C): Latency, Throughput.

**FPGA Metrics:** LUTs, Flip-Flops, DSP slices, BRAM utilization, Maximum
frequency (post-synthesis/place-and-route), Estimated power.

**Resource Efficiency Metrics (normalized):** Throughput per LUT,
Throughput per DSP, Throughput per Watt.

**Engineering Metrics:** Development effort, code size (optional),
timing-closure difficulty, debug effort, resource-optimization
flexibility (specifically for the HLS-vs-RTL comparison).

---

## 7. Locked-In Architecture Decisions

### 7.1 Data Pipeline & Ingestion (Revised for 1-Minute Klines)

- **Raw source:** 1-minute kline (OHLCV) data for BTC/USDT and ETH/USDT,
  2 years, already split into **train / validation / test** — assumed
  **chronological** (train earliest, validation middle, test latest,
  no shuffling). **Confirm this assumption** — a random/shuffled split
  would leak future information via minute-to-minute autocorrelation and
  invalidate the OU fit; if the split isn't chronological, it needs to be
  redone before Section 2 proceeds.
- **Columns used:** Close price per bar per symbol is the primary input
  (matches "core computations: spread, mean, variance, signal" from the
  original project scope). Open/High/Low/Volume are not required for the
  core signal engine; keep them out of the on-chip record to keep it
  minimal (Volume could be a future-work addition for a volume-weighted
  spread — see Section 12).
- **Preprocessing (offline, per split, not part of the benchmark):**
  1. Load train/validation/test kline files for both symbols.
  2. Verify the two symbols' bars are aligned to the same minute grid
     (they should be, both being 1m klines from the same exchange) —
     flag any symbol-specific gaps rather than silently assuming alignment.
  3. Compute `log(Close)` per symbol, per bar, in double precision.
  4. Quantize to Q8.24 fixed-point (Section 4.0).
  5. Pack into a **9-byte-per-minute record** (see below) — no
     interleaving step needed anymore, since both symbols share one
     synchronized timeline instead of arriving as separate asynchronous
     event streams.
- **Packed record (9 bytes, per 1-minute bar, both symbols together):**

  | Field | Bits | Notes |
  |---|---|---|
  | BTC valid flag | 1 | 0 = missing/gap bar for BTC this minute |
  | ETH valid flag | 1 | 0 = missing/gap bar for ETH this minute |
  | (reserved) | 6 | padding to byte boundary |
  | BTC log-price (Q8.24) | 32 | |
  | ETH log-price (Q8.24) | 32 | |

  No per-record timestamp is carried on-chip — since bars are on a
  regular grid, the replay engine's own bar-index counter *is* the
  timestamp. (Timestamps are still kept in the offline preprocessing
  files for bookkeeping and split-boundary tracking.)
- **Dataset size:** 2 years ≈ 1,051,200 one-minute bars per symbol. At 9
  bytes/record, the **full 2-year dataset is under 10MB** — a dramatic
  reduction from the earlier tick-level estimate (hundreds of MB). This
  comfortably fits the Nexys A7's **DDR2 (128MB)**, which is now the
  **primary** replay path rather than a stretch goal. Nexys A7's on-chip
  BRAM (~613KB) still can't hold the full multi-year dataset, but could
  hold a short slice (e.g., a few days of the test split) for quick
  simulation/bring-up before full DDR2/MIG integration is ready.
- **Replay mechanism:** a synchronous DDR2 (via MIG) or BRAM tick-replay
  engine advances **one minute for both symbols simultaneously** each
  replay cycle — no asynchronous race between symbols, since klines are
  synchronized by construction.

### 7.2 Bar Ingestion & Gap Handling (Replaces the earlier asynchronous, tick-driven, forward-fill/staleness design — for kline/bar-mode only)

**This section supersedes an early "locked" decision** (event-driven,
per-symbol forward-fill with a millisecond staleness threshold), because
that design was built for asynchronous trade ticks, which no longer apply
to the **kline data path**. With synchronized 1-minute bars:

- Each replay cycle reads **one packed record** containing both symbols'
  log-price and valid flag for that minute.
- **Update-then-compute ordering retained:** update both symbols'
  registers together → check valid flags → compute spread → OU prediction
  → variance/z-score → signal. There is no cross-symbol race to resolve
  anymore, since both update in the same cycle.
- **Gap handling (replaces the old millisecond-based staleness check):**
  if a symbol's valid flag is 0 for a bar (exchange data gap), maintain a
  **per-symbol consecutive-gap counter**. Two thresholds, both bar-counts,
  not milliseconds, and both tuned on the validation split (Section 2.6):
  - Up to `max_forward_fill_bars` consecutive missing bars: forward-fill
    (zero-order hold) the last known price and continue normally.
  - Beyond `max_forward_fill_bars`: mark **STALE/INVALID**, suppress the
    signal, and do not update position state — reusing the existing
    6-state FSM's STALE/INVALID state (Section 7.5) rather than
    introducing a new one.
- This is a strictly simpler mechanism than the old design: no
  configurable millisecond threshold, no "data-time vs. cycle-time"
  distinction needed (there's no variable arrival time left to measure —
  a bar is either present or it's a counted gap on a fixed grid).

### 7.2b Tick-Mode Ingestion (New — revives the original async design, scoped to Section 3 Part D only)

**This is the design from the very first pass of this project**, restored
now that real 2-month tick data is confirmed available, and explicitly
scoped to the hardware ingestion stress test (Section 3 Part D) only — it
does not feed Sections 2/3A–C, which remain kline-only.

- **Preprocessing (offline, double precision, same log-transform +
  Q8.24 quantization as the kline path, so the downstream pipeline is
  byte-for-byte identical regardless of ingestion mode):** parse raw
  Binance tick CSV (Trade ID, Price, Quantity, Quote Quantity, Trade Time,
  Buyer Maker Flag, Best Match Flag) → drop irrelevant columns → compute
  `log(Price)` per tick → quantize to Q8.24 → convert Trade Time to a
  relative timestamp (ms offset from the first tick in the demo window) →
  interleave BTC/ETH by timestamp (needed here, unlike bar-mode, since
  ticks genuinely arrive asynchronously) → pack into a per-tick record:
  `[symbol_id: 1b][log_price Q8.24: 32b][timestamp_relative: 32b]`
  (9 bytes, padded).
- **Ingestion logic (restored from the original design):** per-symbol
  registers (latest log-price, latest timestamp, valid bit). Event-driven
  — react on every incoming tick from either symbol, not synchronized.
  Update-then-compute ordering: update the arriving symbol's registers →
  check both valid → **staleness check using the timestamp embedded in
  the tick data** (data-time, never an FPGA cycle counter — this is where
  the original millisecond-threshold design correctly applies, since
  ticks genuinely have variable inter-arrival gaps) → spread → downstream
  pipeline (identical hardware to bar-mode from this point on).
- **Downstream reuse:** spread calculation, OU prediction, clipped-EWMA
  variance, z-score, and the 6-state FSM (Sections 7.3–7.5) are used
  **unmodified** — they only require a log-price-domain spread value and
  a valid bit each event, regardless of whether that event was a
  synchronized bar or an asynchronous tick. This is why the dual-front-end
  design is a bounded addition, not a second full pipeline.
- **OU parameter caveat (state explicitly in the writeup):** θ, μ, σ were
  fit assuming a fixed 1-minute step. Reusing them directly against
  variable-`dt` tick gaps is not statistically correct — this mode is an
  **ingestion/latency engineering demonstration**, not a re-validation of
  the OU model at tick resolution (Section 3 Part D). A statistically
  correct tick-level treatment would compute `e^{-θ·dt}` per actual
  inter-tick gap (small exponential LUT) rather than assuming a fixed
  step — noted as a roadmap item (Section 12), not required for this demo.
- **Dataset sizing:** downsample the 2-month tick stream to a
  representative slice for replay (Section 3 Part D) — this is an
  engineering-demo dataset choice, not a statistical one, so it doesn't
  carry the same leakage concern as the rejected kline "regime" split.

### 7.3 OU Model (Offline Calibration → Online Inference)
θ, μ, σ, β estimated offline on the **train split** (validated via Monte
Carlo on train/validation), loaded as Q8.24 fixed-point constants. FPGA
only executes the prediction/update equation per bar.

### 7.4 Robust (Clipped EWMA) Variance
```
residual        = spread - predicted_spread
threshold_sq    = k^2 * variance_old              (k ≈ 3, tuned on validation)
contribution    = min(residual^2, threshold_sq)    // variance-space, no sqrt
variance_new    = (1 - λ) * variance_old + λ * contribution
```
Bit-growth from squaring handled per Section 4.1. `k` and `λ` finalized via
sensitivity analysis + Monte Carlo on train/validation only.

### 7.5 Six-State Signal Generator (Position-Aware FSM)
| State | Condition | Meaning |
|---|---|---|
| **ENTER_LONG** | `z < -entry_threshold` AND `position == FLAT` | Enter long spread |
| **ENTER_SHORT** | `z > +entry_threshold` AND `position == FLAT` | Enter short spread |
| **HOLD_LONG** | `position == LONG` AND `z < +exit_threshold` | Stay long |
| **HOLD_SHORT** | `position == SHORT` AND `z > -exit_threshold` | Stay short |
| **EXIT** | Position open AND z crossed back through `exit_threshold` | Close position |
| **STALE/INVALID** | Consecutive-gap counter exceeds `max_forward_fill_bars` for either symbol | Overrides all other states; position not updated |

### 7.6 Latency Benchmark Definition
Start: bar deserialization complete. End: signal register valid.
(Terminology updated from "tick" to "bar" throughout — same principle.)

---

## 8. Full Architecture (Data Flow)

```
2 Years of 1-Minute Klines, BTC/USDT + ETH/USDT
(pre-split: TRAIN / VALIDATION / TEST, chronological)
        │
        ▼
Offline Preprocessing — verify bar alignment, log(Close) in double
precision, Q8.24 quantization, pack into 9-byte per-minute records
(no interleaving needed — bars are already synchronized)
        │
        ▼
Strategy Validation — cointegration test (TRAIN), OU fit θ,μ,σ,β (TRAIN),
half-life, baseline comparison, threshold backtest + sensitivity analysis
+ Monte Carlo robustness (VALIDATION)
        │
        ├── Fixed-point coefficients + thresholds ───┐
        │                                             ▼
        ▼                                    FPGA Coefficient ROM/Registers
TEST split dataset (held out, touched once)                    │
        │                                                      │
        ▼                                                      │
DDR2 (MIG) / BRAM Bar Replay Engine ─────────────────────────────┤
        │                                                       │
        ▼                                                       │
Synchronized Bar Ingestion (both symbols update together) ◄──────┘
        │
        ▼
Per-Symbol Valid Flags + Consecutive-Gap Counters
        │
        ▼
Spread Calculator (log-price, β-weighted)
        │
        ▼
OU Prediction Engine (θ, μ)
        │
        ▼
Clipped EWMA Variance Tracker (widen→round/saturate→accumulate)
        │
        ▼
Z-Score Calculator (LUT sqrt → LUT reciprocal → multiply → saturate)
        │
        ▼
6-State Position-Aware Signal FSM
        │
        ▼
Signal Out
        │
        ├──▶ Numerical Validation (vs. Python float, TEST split): MAE,
        │    Max Error, Signal Agreement %
        │
        └──▶ Performance Benchmark (vs. Python/C++/Julia/HLS, TEST split):
             Latency, Throughput, FPGA resource/power, normalized
             efficiency, engineering metrics, hardware design-space
             exploration
```

**Second, separate front-end (Section 3 Part D only — not shown merged
above to keep the primary kline flow readable):**

```
2 Months of Raw Ticks, BTC/USDT + ETH/USDT (downsampled to a demo slice)
        │
        ▼
Offline Preprocessing — log(Price) in double precision, Q8.24
quantization, relative timestamping, BTC/ETH interleaving by timestamp
        │
        ▼
Tick-Mode Ingestion (Section 7.2b) — per-symbol registers, event-driven,
forward-fill, timestamp-based staleness comparator
        │
        ▼
[ same Spread → OU → Variance → Z-Score → FSM hardware as above ]
        │
        ▼
Ingestion + End-to-End Latency/Throughput (Section 3 Part D) —
engineering demonstration only, not a statistical re-validation
```

---

## 9. Build Plan (RTL, staged for independent verification)

| Stage | Block | Est. Cycles | Key Assertions |
|---|---|---|---|
| 1 | Bar ingestion (kline path): register update + gap counters | 1 (simpler than before — a valid-bit check + counter compare, not a timestamp subtraction) | Gap counters increment/reset correctly; forward-fill applied only within tolerance; STALE correctly triggered beyond tolerance |
| 1b | *(optional, Part D only)* Tick ingestion: per-symbol registers + timestamp-based staleness | 1–2 | Staleness correctly computed from embedded tick timestamps, not a cycle counter; identical downstream interface (log-price Q8.24 + valid bit) as Stage 1 |
| 2 | Spread calc + OU prediction | 2–4 | Spread matches reference model bit-exact |
| 3 | Variance update + z-score (LUT sqrt, LUT reciprocal, mult) | 4–8 | No sqrt of negative variance; z saturates correctly |
| 4 | Signal FSM | 1 | Exactly one state asserted per cycle; STALE overrides all; no ENTER while position≠FLAT |
| 5 | Top-level integration | Sum + handshake overhead | End-to-end latency counter matches sum of per-stage counters |

1. **Stage 1 — Bar ingestion primitives (kline path, required)**:
   synchronized register update for both symbols, per-symbol consecutive-
   gap counters, forward-fill logic, standalone testbench with synthetic
   gap patterns.
2. **Stage 1b — Tick ingestion primitives (tick path, Part D only,
   scope-dependent on timeline)**: revived per-symbol async registers,
   timestamp-based staleness comparator (Section 7.2b), standalone
   testbench with synthetic interleaved tick streams. Must produce the
   same log-price Q8.24 + valid-bit output interface as Stage 1, so Stages
   2–4 are reused unmodified.
3. **Stage 2 — Spread + OU prediction engine** (shared by both ingestion
   modes).
4. **Stage 3 — Robust variance + z-score unit** (shared), parameterizable
   Q-format and sqrt method for Section 4.3's design-space exploration.
5. **Stage 4 — Six-state signal FSM** (shared).
6. **Stage 5 — Top-level integration**: kline path replaying the TEST
   split via DDR2/MIG (primary path) or a BRAM slice (bring-up only); tick
   path (if pursued) replaying the downsampled tick demo slice.
7. **Stage 6 — Cross-platform benchmark harness**: Section 3B/3C
   comparisons (kline, TEST split) and Section 3 Part D (tick ingestion
   demo), plus Section 4.3's design-space sweep and Section 6's normalized
   efficiency metrics.

### Immediate next step
Stage 1 RTL (synchronized register update + gap counters) with
assertions, in parallel with the offline strategy validation (Section 2)
on the TRAIN split — using placeholder constants until that completes.
Confirm the train/validation/test split is chronological before either
starts in earnest. Stage 1b (tick ingestion) can start independently
whenever convenient, since it only needs to match Stage 1's output
interface — it's not on the critical path for the core strategy-validation
deliverable.

---

## 10. Discussion Guidance: Explaining FPGA Performance

Don't stop at "the FPGA is faster" — explain the architectural reasons:
- Deep pipelining across the 5 stages vs. sequential software execution
- Parallel/concurrent arithmetic units across in-flight bars
- Deterministic, cycle-accurate execution vs. OS scheduling jitter
- Streaming architecture (no batch/interpreter overhead per bar)
- Absence of cache-hierarchy and OS-scheduling effects
- **Honesty caveat, now partially addressed:** at a 1-minute bar cadence
  (Section 3 Parts A–C), none of the five implementations are under real
  throughput pressure — a 1-minute period is enormous relative to any of
  their per-bar compute times, so that comparison is about deterministic,
  low, consistent per-bar latency and resource efficiency, not "keeping
  up." **The tick-mode ingestion demo (Section 3 Part D)** is what
  actually stress-tests ingestion throughput/latency under realistic
  asynchronous arrival — keep these two claims separate in the writeup
  rather than implying the kline benchmark alone proves a throughput story
  it doesn't.

---

## 11. Limitations

- Offline calibration only — no adaptive/online parameter re-estimation
- Single trading pair (BTC/ETH only)
- Historical replay via DDR2/BRAM, not live market data ingestion
- **Statistical strategy validation is at 1-minute bar resolution only**
  (Sections 2, 3A–C) — the tick-mode demonstration (Section 3 Part D,
  Section 7.2b) exercises the hardware's ingestion latency/throughput
  under real asynchronous arrival, but explicitly does **not** re-validate
  the OU model's statistical assumptions at tick resolution, since θ/μ/σ
  are fit for a fixed 1-minute step, not a variable inter-tick `dt`
- No transaction cost modeling
- No slippage modeling
- No adaptive/dynamic thresholds at runtime
- At 1-minute cadence specifically (Parts A–C), the FPGA's throughput
  headroom is not stress-tested — that claim is addressed separately by
  the tick-mode demo (Part D), not by the kline benchmark

Discuss failure/stress conditions explicitly here too: flash-crash-style
shocks, long gap runs beyond `max_forward_fill_bars`, and temporary
breakdown of cointegration — reuse Section 2.8's Monte Carlo shock
scenarios rather than building a separate study.

---

## 12. Research Roadmap

```
Current Work
→ Offline-validated, 1-minute-bar FPGA signal engine, plus a tick-level
  hardware ingestion demonstration (engineering-only, not yet a
  statistically validated tick-resolution model)
        │
        ▼
Variable-dt OU discretization (e^{-θ·dt} via exponential LUT), turning
the tick-mode demo into a genuine second statistical validation at tick
resolution
        │
        ▼
Adaptive OU parameter estimation
        │
        ▼
Live market data ingestion (replacing DDR2/BRAM replay)
        │
        ▼
Order execution engine
        │
        ▼
Multi-asset statistical arbitrage
```

---

## 13. Dissertation Narrative Outline

1. Why statistical arbitrage?
2. Why OU mean reversion — and why not a simpler baseline (Section 2.7)?
3. Why BTC–ETH specifically?
4. Why FPGA acceleration, given the strategy's latency sensitivity — and
   an honest note on what a 1-minute bar cadence does and doesn't stress
   (Section 10)?
5. How was the strategy validated, with proper train/validation/test
   discipline? (Section 2)
6. How was it implemented in hardware? (Sections 4, 7, 8, 9)
7. How does it compare, numerically and in performance, with software
   implementations, on the held-out test split? (Section 3)
8. Why does the FPGA perform the way it does, architecturally? (Section 10)
9. What are the current limitations, and what's the roadmap beyond them?
   (Sections 11, 12)

---

## 14. Reusable Context Prompt (paste this anywhere to resume work)

```
PROJECT CONTEXT — FPGA-Accelerated Statistical Arbitrage Signal Engine
(paste as-is for context; do not call this "HFT")

Hardware–software comparison study: a low-latency statistical-arbitrage
signal-processing pipeline for BTC/USDT and ETH/USDT, implemented in five
ways — Python (Numba), C++, Julia, Vitis HLS, and RTL (SystemVerilog) —
targeting a Nexys A7 (Artix-7 XC7A100T) FPGA. Preferred terminology:
"FPGA-Accelerated Statistical Arbitrage Signal Engine" — NOT "HFT engine."

DATA (TWO DATASETS, TWO SEPARATE JOBS): 
(1) 2 years of 1-MINUTE KLINE (OHLCV) data for BTC/USDT and ETH/USDT,
already split into TRAIN / VALIDATION / TEST — ASSUMED CHRONOLOGICAL
(train earliest, validation middle, test latest, no shuffling; a shuffled
split would leak future bars into training via minute-to-minute
autocorrelation and must be fixed before proceeding). Only Close price per
bar per symbol is used (matches the core spread/mean/variance/signal
computations; Volume/OHLC range are future-work only). Bars for both
symbols are SYNCHRONIZED (same 1-minute grid). Used EXCLUSIVELY for all
statistically rigorous strategy validation and cross-platform performance
benchmarking (Sections 2, 3 Parts A-C).
(2) 2 MONTHS OF RAW TICK DATA for BTC/USDT and ETH/USDT (genuinely
asynchronous, irregular arrival) — used SEPARATELY and ONLY for a hardware
ingestion stress test (Section 3 Part D, Section 7.2b), demonstrating real
throughput/latency under asynchronous load. Does NOT feed the statistical
strategy validation and does NOT re-validate the OU model at tick
resolution (θ/μ/σ are fit for a fixed 1-minute step; tick-mode is an
engineering/latency demo only, not a second independent statistical test
— see the OU parameter caveat below). Downsampled to a representative
slice for this demo; that downsampling is NOT a leakage risk since no
statistical claims are drawn from it, unlike the kline "regime" idea
rejected below.

PREPROCESSING (kline path): verify BTC/ETH bars align to the same minute
grid; compute log(Close) per symbol in double precision; quantize to
Q8.24 fixed-point; pack into a 9-byte-per-minute record: [BTC valid flag:
1b][ETH valid flag: 1b][reserved: 6b][BTC log-price Q8.24: 32b][ETH
log-price Q8.24: 32b]. No per-record timestamp needed on-chip (regular
grid — the replay engine's bar-index counter is the timestamp). Full
2-year dataset (~1,051,200 bars/symbol) packs to under 10MB — fits Nexys
A7's DDR2 (128MB) easily; DDR2/MIG is the PRIMARY replay path (not a
stretch goal). BRAM (~613KB) can hold only a short slice, useful for early
bring-up/simulation only.

PREPROCESSING (tick path, Part D only): same log-transform + Q8.24
quantization as kline path (so downstream hardware is identical), plus
relative-ms timestamping and BTC/ETH interleaving by timestamp (needed
here since ticks are genuinely asynchronous, unlike synchronized bars).
Packed per-tick record: [symbol_id: 1b][log_price Q8.24: 32b]
[timestamp_relative: 32b] (9 bytes, padded).

TRAIN/VALIDATION/TEST DISCIPLINE (replaces an earlier, rejected "three
market regime" dataset-splitting idea — hand-picking high-vol/low-vol
windows after seeing the data is look-ahead bias / leakage): cointegration
test + OU fit (θ,μ,σ,β) on TRAIN. Threshold backtest, sensitivity analysis,
Monte Carlo robustness, baseline-strategy comparison, and empirical
fixed-point (Q8.24) validation all on VALIDATION (or TRAIN for the Q8.24
check specifically, to keep test fully unseen). ALL headline numbers —
strategy profitability, numerical validation (MAE/max-error/signal-
agreement), and performance benchmark (latency/throughput/resource/power)
— computed ONCE on the held-out TEST split. If volatility-regime behavior
is discussed at all, it's a POST-HOC stratified breakdown within the
already-frozen TEST split only, never a separate constructed dataset.

LOCKED ARCHITECTURE DECISIONS:

1. BAR INGESTION (revised from an earlier asynchronous-tick design that no
   longer applies): each replay cycle reads one packed record and updates
   BOTH symbols' registers TOGETHER (synchronized, not an asynchronous
   race). Order: update both registers → check valid flags/gap counters →
   spread → OU prediction → variance/z-score → signal.

2. GAP HANDLING (replaces the old millisecond-based staleness threshold,
   which no longer applies to a regular bar grid): per-symbol consecutive-
   gap counter. Up to `max_forward_fill_bars` consecutive missing bars:
   zero-order-hold forward-fill and continue. Beyond that: STALE/INVALID
   (reuses the existing FSM state), signal suppressed, position not
   updated. `max_forward_fill_bars` tuned on VALIDATION via sensitivity
   analysis — a bar-count, not a time duration.

3. OU MODEL: Offline calibration on TRAIN, online inference ONLY. θ, μ, σ,
   β via AR(1)/MLE on the TRAIN log-price spread, validated via Monte
   Carlo (TRAIN/VALIDATION or synthetic paths only), loaded as Q8.24
   fixed-point constants. FPGA never re-fits online.

4. ROBUST VARIANCE — "Clipped EWMA Variance" / "OU Mean-Reversion with
   Robust Variance Estimation." NOT "jump-aware"/"jump-infused." Formula:
     residual = spread - predicted_spread
     threshold_sq = k^2 * variance_old      (k starts at 3, tuned on VALIDATION)
     contribution = min(residual^2, threshold_sq)  // variance-space, no sqrt
     variance_new = (1-λ)*variance_old + λ*contribution
   λ starts 0.94-0.99; k and λ finalized via sensitivity analysis + Monte
   Carlo on VALIDATION. Squaring residual produces a wider intermediate,
   explicitly truncated/rounded/saturated back to Q8.24 before re-entering
   the EWMA accumulator (round-to-nearest, saturate on overflow).

5. Z-SCORE DATAPATH: clip-comparison stays in variance-space (no sqrt/
   divide). Actual z-score value requires: LUT-based square-root
   approximation (piecewise-linear or 1-step Newton-Raphson) to get
   std_dev from variance; a RECIPROCAL LUT on std_dev (not a hardware
   divider); z = residual * reciprocal(std_dev); saturate to a defined
   range (e.g. ±8.0) before threshold comparison. FIXED-POINT FORMAT:
   Q8.24 (8 integer / 24 fractional bits, 32-bit signed) uniformly across
   log-price bars, spread, OU, residual, variance, z-score — chosen
   because the log-price spread is small-magnitude but needs ~24
   fractional bits to preserve the original price's relative resolution
   through the log transform. Confirmed empirically on TRAIN (Section 4.2)
   before being locked in, and explored via a small hardware design-space
   study (2-3 sqrt-method configs, 2-3 precision configs near Q8.24)
   reusing the same parameterizable Stage 3 RTL module.

6. SIGNAL GENERATOR: Six states, position-aware FSM (FLAT/LONG/SHORT).
   ENTER_LONG (z < -entry_thr AND position==FLAT), ENTER_SHORT (z >
   +entry_thr AND position==FLAT), HOLD_LONG (position==LONG AND z <
   +exit_thr), HOLD_SHORT (position==SHORT AND z > -exit_thr), EXIT
   (position open, z crossed back through exit_thr), STALE/INVALID
   (consecutive-gap counter exceeds max_forward_fill_bars for either
   symbol — OVERRIDES ALL, position NOT updated). Thresholds finalized via
   VALIDATION backtest + Monte Carlo.

7. ALGORITHMIC IDENTITY ACROSS ALL 5 IMPLEMENTATIONS (hard constraint):
   identical TEST dataset, OU parameters, hedge ratio, thresholds, gap
   tolerance, fixed-point arithmetic where applicable.

8. LATENCY BENCHMARK DEFINITION: START = bar deserialization complete.
   END = signal register valid. Same across all 5 implementations, on the
   TEST split.

9. PIPELINE STAGE ORDER: Synchronized Bar Ingestion → Update Registers
   (both symbols together) → Gap-Counter Check / Forward-Fill →
   Spread Calculation → OU Prediction → Clipped-EWMA Variance → Z-Score →
   6-State Signal FSM → Signal Out. Ready/valid handshaking between every
   stage. Latency counters/ILA probes at each stage boundary.

10. VERIFICATION: dedicated testbench per block with explicit assertions —
    no signal when STALE; exactly one position state at a time; signal
    always in the defined 6-state enum; z-score saturates rather than
    overflows; gap counters behave correctly under synthetic gap patterns.

11. RESULTS REPORTING: strategy metrics reported with mean/std-dev/95% CI
    on TEST, not point estimates alone. Performance results include
    normalized efficiency metrics in addition to raw resource counts.
    "Why FPGA is faster" discussion is architectural, with an explicit
    honesty caveat that 1-minute cadence doesn't stress-test throughput
    (Section 10).

12. LIMITATIONS (state explicitly, separate from roadmap): offline
    calibration only, single pair (BTC/ETH), historical replay not live
    data, 1-minute bar resolution only, no transaction costs, no slippage,
    no adaptive thresholds, throughput headroom not stress-tested at this
    cadence.

13. ROADMAP (not limitations — plausible next steps): tick-level/sub-
    minute resolution → adaptive/online OU re-estimation → live market
    data ingestion → order execution engine → multi-asset arbitrage.

14. GOLD-STANDARD REFERENCE: plain Python, double precision (NumPy
    float64), is ground truth — anchors the offline strategy validation,
    so the same language/precision class carries through. Validation
    hierarchy: Python (double, reference) → {Python/Numba, C++ double,
    Julia Float64} expected near-exact agreement (disable fast-math flags)
    → {Vitis HLS, RTL} (Q8.24) expected to show real, characterized
    deviation (MAE/max-error/signal-agreement). Python/Numba is both a
    reference-adjacent sanity check AND one of the five benchmarked
    implementations.

15. DUAL-DATASET / DUAL-INGESTION ARCHITECTURE (new): the kline (bar-mode,
    Section 7.2) and tick (tick-mode, Section 7.2b) ingestion front-ends
    are SEPARATE, but both produce the identical output interface
    (log-price Q8.24 + valid bit per event), so Stages 2-4 (spread, OU,
    variance, z-score, FSM) are REUSED UNMODIFIED by both. Bar-mode feeds
    Sections 2/3A-C (statistical validation, kline TEST split). Tick-mode
    feeds ONLY Section 3 Part D (hardware ingestion latency/throughput
    demo, downsampled tick slice) and explicitly does NOT re-validate OU
    statistics at tick resolution (fixed-step θ/μ/σ vs. variable tick dt
    — noted as a roadmap item: variable-dt OU via exponential LUT).

TARGET: Nexys A7 board, XC7A100T (Artix-7) FPGA, SystemVerilog RTL,
synthesized/verified in Vivado.

CURRENT STATUS: Architecture revised for 1-minute kline data with
synchronized-bar ingestion (bar-mode) for all statistical validation, PLUS
a restored tick-mode ingestion front-end (using now-confirmed 2-month raw
tick data) scoped strictly to a hardware ingestion stress test (Section 3
Part D) — both feed the same downstream compute pipeline. Proper
train/validation/test discipline supersedes an earlier, rejected "three
market regime" idea. Spread definition (log-price) and working Q-format
(Q8.24) remain resolved from before, and now apply uniformly to both
ingestion modes. Open/unresolved: (a) CONFIRM the train/validation/test
split is actually chronological, not shuffled; (b) CONFIRM how the
2-month tick window relates chronologically to the 2-year kline range
(does it overlap the kline test split, or is it separate?) — doesn't
block anything since ticks aren't used for calibration, but affects how
"held out" is described in the writeup; (c) real θ/μ/σ/β/threshold/gap-
tolerance values pending the offline strategy validation run on
TRAIN/VALIDATION; (d) final Q8.24 split confirmation pending empirical
measurement on TRAIN; (e) exact `max_forward_fill_bars` value pending
sensitivity analysis on VALIDATION; (f) representative tick-slice size for
the Part D demo, given 2 months of full-resolution ticks won't fit
alongside the kline dataset in DDR2. Next step: confirm chronological
split and tick/kline date-range relationship, then run offline strategy
validation on TRAIN/VALIDATION in parallel with Stage 1 RTL (kline
bar-mode ingestion) and, independently/lower-priority, Stage 1b (tick-mode
ingestion) — using placeholder constants until the offline work completes.
```

---

## 15. Open Items Still Needing Your Input
- **Highest priority — confirm the train/validation/test split is
  chronological** (train earliest, validation middle, test latest, no
  shuffling). If it was created via random shuffling, it needs to be
  redone before Section 2 proceeds — this is not optional for a
  time-series/OU model.
- **New — confirm how the 2-month tick window relates to the 2-year
  kline range** chronologically (subset of it, e.g. the most recent 2
  months, or entirely separate data collected differently) — doesn't
  block anything since ticks aren't used for calibration, but affects how
  precisely "held out" can be described for the tick-mode demo.
- **New — decide the representative tick-slice size/window** for Section
  3 Part D's hardware ingestion demo, since 2 months of full-resolution
  ticks won't fit in DDR2 alongside the kline dataset (unlike klines,
  picking this slice is not a leakage concern — no statistical claims are
  drawn from it).
- **New — decide whether Stage 1b (tick-mode ingestion) is in scope at
  all given your timeline.** It's a bounded addition (reuses Stages 2-4
  unmodified) but is still new RTL + a new testbench; it's not required
  for the core statistically-validated deliverable (Sections 2, 3A-C),
  only for the additional throughput/latency claim (Part D).
- **New — decide whether to pursue variable-`dt` OU discretization**
  (Section 12 roadmap item) to make the tick-mode demo a genuine second
  statistical validation rather than an engineering-only demo — likely
  out of scope for now, but worth a deliberate yes/no rather than leaving
  it ambiguous.
- Confirm Close price alone is sufficient (vs. wanting Volume or
  High/Low range included now rather than as future work).
- Run the offline cointegration test + OU fit + half-life calc on TRAIN to
  get concrete θ, μ, σ, β.
- Run the baseline comparison (rolling z-score / MA) on the same
  train/validation/test discipline.
- Run the offline threshold backtest + sensitivity analysis + Monte Carlo
  robustness study on VALIDATION to finalize entry/exit thresholds, k, λ,
  and `max_forward_fill_bars` (replaces the old ms-based staleness
  threshold) — and to get confidence intervals for Section 2.9.
- Confirm the Q8.24 split against real measured spread/residual/variance/
  z-score magnitudes on TRAIN (Section 4.2).
- When implementing the C++/Julia reference-agreement comparison, disable
  compiler fast-math flags.
- Decide how much of Section 4.3's hardware design-space exploration is
  in scope given your timeline — genuinely additional RTL work (2-3
  synthesized variants), not just documentation.
- DDR2/MIG integration effort — now the recommended primary path given
  the dataset comfortably fits; confirm this is feasible on your timeline
  vs. a BRAM-only bring-up-then-DDR2 staged approach.