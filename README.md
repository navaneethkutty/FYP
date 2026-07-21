# FPGA-Accelerated Statistical Arbitrage Signal Engine — Project Specification

## 1. Project Summary

This project implements a low-latency statistical arbitrage signal engine
for BTC/USDT and BCH/USDT, evaluated across five implementations —
Python (Numba), C++, Julia, Vitis HLS, and RTL (SystemVerilog) — with the
hardware target being a Nexys A7 (Artix-7 XC7A100T) FPGA.

The signal engine computes a log-price spread between BTC/USDT and
BCH/USDT, models that spread with an Ornstein-Uhlenbeck (OU)
mean-reversion process, tracks a robust (clipped-EWMA) variance estimate,
computes a z-score, and emits a discrete trading signal (entry/hold/exit)
through a position-aware finite state machine.

The strategy is statistically validated before any hardware work begins:
pair selection (BTC/ETH vs. BTC/BCH), cointegration testing, causal
rolling-hedge-ratio validation, OU parameter estimation, half-life
calculation, baseline-strategy comparison, threshold backtesting,
sensitivity analysis, and Monte Carlo robustness testing all precede and
justify the fixed parameters loaded onto the FPGA.

The evaluation spans four parts: (A) strategy validity, (B) numerical
fidelity of the fixed-point hardware against a floating-point reference,
(C) cross-platform performance (latency, throughput, resource utilization,
power, development effort), and (D) a hardware ingestion stress test using
real asynchronous tick data to demonstrate genuine low-latency ingestion
throughput.

### Terminology
This project is referred to as an **FPGA-Accelerated Statistical
Arbitrage Signal Engine** or **Low-Latency Mean-Reversion Signal
Processor** — not a "High-Frequency Trading Engine" or "production HFT
platform," since there is no live market connectivity, no order
execution, and no co-located/transceiver-based feed handling; data is
replayed from on-chip BRAM or DDR2, not received live. The variance
mechanism is called **Clipped EWMA Variance** or **OU Mean-Reversion with
Robust Variance Estimation** — it is a Winsorized/clipped exponential
variance estimator, not a Poisson-jump model, and is named accordingly.

### Design Principles
- **Offline calibration, online inference.** All model parameters (θ, μ,
  σ, β, gap-tolerance, entry/exit z-thresholds) are estimated offline and
  loaded onto the FPGA as fixed constants; the FPGA never fits or
  re-estimates parameters on-chip. β, θ, μ, and σ are recalibrated
  periodically offline via a causal rolling window (Section 4) — "online
  inference" means the FPGA runs a fixed set of constants between
  recalibration epochs, reloaded on a cadence decided offline, never that
  the FPGA itself adapts.
- **Synchronized-bar ingestion for the core strategy.** The primary
  dataset (1-minute klines) arrives on a regular, synchronized grid for
  both symbols, so ingestion is a simple per-minute update of both symbols
  together, with a gap counter handling missing bars.
- **Train / validation / test discipline.** Cointegration/rolling-hedge
  validation and OU calibration use the train split; threshold selection,
  sensitivity analysis, and Monte Carlo tuning use the validation split;
  every reported headline number comes from the held-out test split,
  computed once. Volatility-regime discussion, where relevant, is a
  stratified breakdown within the frozen test split, not a basis for
  selecting data.
- **A separate, explicitly scoped hardware ingestion stress test.** Real
  asynchronous tick data drives a second ingestion front-end that feeds
  the same downstream compute pipeline, demonstrating ingestion
  throughput/latency under realistic irregular arrival. This does not
  re-validate the OU model's statistics at tick resolution, since θ, μ, σ
  are calibrated for a fixed one-minute step.
- **Algorithmic identity across all five implementations.** Identical
  dataset, OU parameters, hedge ratio, thresholds, gap tolerance, and
  fixed-point arithmetic where applicable — the study benchmarks
  implementations, not different algorithms.
- **Model choice is justified, not assumed.** OU mean-reversion is
  compared against a simpler baseline strategy. This principle also
  governed pair selection: BTC/ETH and BTC/BCH were both tested
  empirically on the train split (Section 4.1) rather than either being
  assumed suitable; BTC/ETH did not hold up and is reported as a
  documented negative result, not silently dropped.
- **Bounded, honest scope.** A dedicated Limitations section and Research
  Roadmap keep claims to what is actually built and validated.

---

## 2. Datasets

**Primary dataset — 1-minute klines.** Two years of 1-minute kline
(OHLCV) data for BTC/USDT and BCH/USDT, split chronologically into train,
validation, and test sets (train earliest, validation in the middle, test
latest and held out, with no shuffling — a shuffled split would leak
future bars into training through minute-to-minute autocorrelation and
would invalidate the OU fit). Only the Close price per bar per symbol is
used, matching the core spread/mean/variance/signal computations; Volume
and the High/Low range are not required for the core engine. This dataset
drives all statistical strategy validation and the cross-platform
performance benchmark (Sections 4 and 5, Parts A–C).

**Secondary dataset — raw tick data.** Two months of raw trade-tick data
for BTC/USDT and BCH/USDT (Trade ID, Price, Quantity, Quote Quantity,
Trade Time, Buyer Maker Flag, Best Match Flag), genuinely asynchronous in
arrival. Used exclusively for the hardware ingestion stress test
(Section 5, Part D) — it does not feed strategy calibration or the
statistical validation. A representative slice is downsampled from the
full two months for this purpose, since the full tick stream does not
need to coexist with the kline dataset on-chip; this downsampling carries
no leakage risk, since no statistical claims are drawn from the tick data.

---

## 3. Preprocessing

**Kline path.** Verify that BTC and BCH bars align to the same one-minute
grid. Compute `log(Close)` per symbol, per bar, in double precision.
Quantize to Q8.24 fixed-point (Section 6). Pack into a 9-byte
per-minute record covering both symbols:

| Field | Bits | Notes |
|---|---|---|
| BTC valid flag | 1 | 0 = missing/gap bar for BTC this minute |
| BCH valid flag | 1 | 0 = missing/gap bar for BCH this minute |
| (reserved) | 6 | padding to byte boundary |
| BTC log-price (Q8.24) | 32 | |
| BCH log-price (Q8.24) | 32 | |

No per-record timestamp is carried on-chip: since bars sit on a regular
grid, the replay engine's own bar-index counter is the timestamp.
Two years of one-minute bars is approximately 1,051,200 bars per symbol;
at 9 bytes per record the full dataset packs to under 10MB, comfortably
fitting the Nexys A7's DDR2 (128MB), which is the replay path for the
kline dataset. The on-chip BRAM (~613KB) can hold a short slice for
simulation and bring-up.

**Tick path.** Parse the raw tick CSV, drop irrelevant columns (Trade ID,
Quote Quantity, Buyer Maker Flag, Best Match Flag), compute `log(Price)`
per tick in double precision, quantize to Q8.24, convert Trade Time to a
relative millisecond offset from the first tick in the demo window, and
interleave the BTC and BCH streams by timestamp (required here, since
ticks arrive asynchronously, unlike synchronized bars). Pack into a
9-byte per-tick record: `[symbol_id: 1b][log_price Q8.24: 32b]
[timestamp_relative: 32b]` (padded).

---

## 4. Strategy Validation

Performed entirely offline, using only the train and validation splits;
the test split is not touched until Section 5 reports final numbers.

1. **Pair selection.** BTC/ETH and BTC/BCH were both evaluated
   empirically on the train split before either was assumed suitable, per
   the "model choice is justified, not assumed" principle. A static
   Engle-Granger test on the full ~20-month train split showed no
   cointegration for either pair, in either regression direction, at the
   5% level. Sub-period scans (non-overlapping 90/30-day windows, and a
   finer overlapping 20-day/10-day-step scan) showed only isolated
   windows passing for either pair, and none of those survived a
   Bonferroni correction for the number of windows tested — evidence of
   multiple-testing noise, not a real static relationship, at this
   timescale, for either pair. BTC/BCH's windowed scan showed a
   meaningfully stronger and more temporally clustered pattern than
   BTC/ETH's (e.g. several consecutive overlapping windows passing within
   a single multi-week span), which motivated carrying BTC/BCH forward
   into the rolling-hedge-ratio test below. **BTC/ETH is reported here as
   a tested-and-rejected candidate pair, not silently dropped** — it did
   not reach the same rolling-hedge validation BTC/BCH did, since the
   weaker windowed-scan signal made it the less promising candidate to
   pursue to a full conclusion; a symmetric BTC/ETH rolling-hedge result
   is an open item (Section 16) if a fully side-by-side comparison is
   later wanted for the final report.
2. **Cointegration / rolling-hedge-ratio validation.** Since a single
   static hedge ratio did not hold over the full train split for BTC/BCH
   either, the pair was validated instead via a **causal rolling OLS
   hedge ratio** β_t — fit on a trailing window of history strictly
   preceding each bar (no lookahead), tested at 14-, 30-, and 60-day
   window lengths. At every window length, the resulting rolling-detrended
   spread tested stationary (ADF, well past the 1% critical value in all
   three cases), with β_t remaining consistently positive (never crossing
   zero) and an implied mean-reversion half-life that scaled sensibly
   with window length (shorter windows → stronger stationarity and
   shorter half-life) rather than the half-life staying flat or
   ballooning — the specific pattern that would indicate the rolling
   window is manufacturing apparent stationarity through local detrending
   alone rather than reflecting real mean reversion. This is a genuine,
   robustness-checked result, not a single lucky window-length choice.
3. **OU parameter estimation** — θ, μ, σ fit via AR(1) regression on the
   rolling-detrended spread; β is the causal rolling hedge ratio itself
   (Section 4.2), not a single train-split constant. β, θ, μ, σ are
   recalibrated periodically offline on the cadence fixed in Section 8.3,
   never re-fit on-chip.
4. **Mean-reversion half-life** — `half_life = ln(2) / θ`, reported in
   units of one-minute bars. Because θ is now a function of the chosen
   rolling-window length rather than a single train-split-wide constant,
   the window length is a real design parameter, not just an
   implementation detail — finalizing it (Section 16) trades off
   stationarity strength (shorter windows tested stronger) against
   recalibration/reload frequency in hardware.
5. **Baseline strategy comparison** — OU mean-reversion is compared
   against at least one simpler alternative (rolling z-score
   mean-reversion, or a moving-average spread strategy), any baseline
   hyperparameters tuned on validation, final comparison reported on test:

   | Strategy | Return | Win Rate | Profit Factor | Max Drawdown |
   |---|---|---|---|---|
   | Rolling Z-score | | | | |
   | Moving-Average Spread | | | | |
   | OU Mean Reversion | | | | |

6. **Threshold selection and sensitivity analysis** — entry threshold,
   exit threshold, EWMA smoothing factor λ, clip multiplier k, and
   gap-tolerance (maximum consecutive missing bars) are swept on the
   validation split; effects on trade count, win rate, return, and
   drawdown are reported.
7. **Monte Carlo robustness analysis** — run entirely offline, never on
   the FPGA, to select parameters that generalize rather than parameters
   that maximize in-sample return: simulated volatility regimes,
   simulated mean-reversion speeds, and synthetic shock scenarios (reused
   for the stress-analysis discussion in Section 12).
8. **Statistical confidence** — profitability metrics and Monte Carlo
   outputs are reported with mean, standard deviation, and 95% confidence
   intervals (bootstrap resampling), not point estimates alone.
9. **Profitability summary** — return, win rate, profit factor, maximum
   drawdown, and number of trades, computed once, finally, on the test
   split.

Volatility-regime behavior, if discussed, is presented as a stratified
breakdown within the already-frozen test split — never as a basis for
constructing separate benchmark datasets, which would introduce
look-ahead bias.

---

## 5. Evaluation Plan

### A. Strategy Validation
Section 4 in full, with final numbers reported once, on the test split.

### B. Numerical Validation

Plain Python in double precision (NumPy `float64`) is the gold-standard
reference implementation, since it already anchors the offline strategy
validation. The validation hierarchy is:

1. **Python (double precision)** — the reference.
2. **Python/Numba, C++ (`double`), Julia (`Float64`)** — all IEEE-754
   double precision, expected to agree with the reference near-exactly;
   compiler fast-math flags are disabled for this comparison so it tests
   numerical equivalence rather than a reordered approximation. Python/
   Numba is also one of the five benchmarked implementations in Part C,
   so this comparison doubles as a correctness check on the Numba
   implementation.
3. **Vitis HLS and RTL (Q8.24 fixed-point)** — expected to show a real,
   quantifiable deviation, characterized on the test split by:
   - Mean Absolute Error between reference and fixed-point z-scores.
   - Maximum Error (worst-case single-bar deviation).
   - Signal Agreement — the fraction of bars where the discrete FSM state
     matches between the reference and fixed-point implementations.

### C. Performance Benchmark
Cross-platform comparison (Python/Numba, C++, Julia, Vitis HLS, RTL) on
the test split: latency (measured identically across all five, from bar
deserialization complete to signal register valid), throughput, FPGA
resource utilization, estimated power, normalized efficiency metrics
(throughput per LUT, per DSP, per Watt), and engineering metrics
(Section 7).

### D. Hardware Ingestion Stress Test
Uses the downsampled tick dataset, replayed through the tick-mode
ingestion front-end (Section 9), feeding the same downstream compute
pipeline used in Parts A–C. This part reports ingestion-stage latency and
end-to-end pipeline latency under real, irregular tick inter-arrival
times — a genuine throughput/latency stress test that the synchronized
one-minute bar cadence cannot exercise, since bars never arrive out of
order or at variable intervals. It is explicitly an engineering
demonstration of the compute pipeline's behavior under asynchronous load,
not a second statistical validation of the OU model at tick resolution.

---

## 6. Hardware Arithmetic Specification

**Spread definition.** The spread is `log(Close_BTC) − β · log(Close_BCH)`
(or the equivalent per-tick log-price difference in tick mode). The log
transform itself is always computed offline, in double precision, as part
of preprocessing — the FPGA never computes `log()` or `exp()`, only
ingests already-transformed, already-quantized values. β is not a single
constant fit once: it is recalibrated periodically offline via the causal
rolling regression validated in Section 4.2, and the updated Q8.24 value
is reloaded onto the FPGA between recalibration epochs (Section 8.3) —
the FPGA still never performs this fit itself, only ever multiplies by
whichever β constant is currently loaded.

**Fixed-point format: Q8.24** (8 integer bits, 24 fractional bits,
32-bit signed), applied uniformly to log-price values, spread, OU
prediction, residual, variance, and z-score. Eight integer bits
comfortably cover the ln-price range; twenty-four fractional bits
preserve the original price's relative resolution through the log
transform (roughly $0.01 on a $50,000 price corresponds to a relative
precision of about 2×10⁻⁷, which requires on the order of 24 fractional
bits once expressed in log-space). This format is confirmed empirically
on the train split by measuring the maximum observed spread, residual,
variance, and z-score magnitude, and checking that no overflow occurs and
that quantization error is small relative to the strategy's threshold
spacing.

**Variance update.** Squaring the residual for the variance update
produces a wider intermediate (computed at full width, e.g. a 64-bit
signed product), which is explicitly truncated, rounded, and saturated
back to Q8.24 before re-entering the EWMA recursion (round-to-nearest,
saturate on overflow). The clip comparison
(`residual² > k² · variance_old`) is performed entirely in
variance-space, using a single comparator with no square root or
division.

**Z-score computation.** The standard deviation is obtained from a
LUT-based square-root approximation (piecewise-linear, or a coarse LUT
refined by one step of Newton-Raphson). Division is avoided by using a
reciprocal LUT on the standard deviation followed by a multiply
(`z = residual × reciprocal(std_dev)`) rather than a hardware divider. The
result is saturated to a fixed range (for example, ±8.0) before threshold
comparison, to suppress spurious extreme values following a long gap.

**Hardware design-space exploration.** A small, explicit trade-off study
compares at least two square-root implementations (LUT-only versus
LUT-plus-one-step-Newton-Raphson) on latency, LUT usage, and DSP usage,
and at least two fixed-point precision configurations (Q8.24 and one
alternative informed by the empirical measurement above) on mean absolute
error against the floating-point reference, LUT usage, and DSP usage.

---

## 7. Metrics

**Strategy metrics** (test split): return, win rate, profit factor,
maximum drawdown, number of trades — reported with mean, standard
deviation, and 95% confidence intervals, and against the baseline
strategy comparison.

**Numerical metrics** (test split): mean absolute error, maximum error,
signal agreement.

**Performance metrics** (test split): latency, throughput.

**FPGA metrics:** LUTs, flip-flops, DSP slices, BRAM utilization, maximum
achievable frequency (post place-and-route), estimated power.

**Resource efficiency metrics:** throughput per LUT, throughput per DSP,
throughput per Watt.

**Engineering metrics:** development effort, code size, timing-closure
difficulty, debug effort, and resource-optimization flexibility,
particularly for the HLS-versus-RTL comparison.

---

## 8. System Architecture

### 8.1 Bar Ingestion and Gap Handling (Kline Path)
Each replay cycle reads one packed record containing both symbols'
log-price and valid flag for that minute, and updates both symbols'
registers together — there is no cross-symbol race, since both update in
the same cycle. Update-then-compute ordering is maintained: registers
update first, then validity is checked, then the spread and downstream
pipeline execute using the just-updated values.

Each symbol maintains a consecutive-gap counter. Up to
`max_forward_fill_bars` consecutive missing bars, the last known price is
forward-filled (zero-order hold) and processing continues normally.
Beyond that threshold, the bar is marked STALE/INVALID, the signal is
suppressed, and position state is not updated. Both the forward-fill
tolerance and the definition of "missing" are bar-counts rather than time
durations, tuned on the validation split.

### 8.2 Tick Ingestion (Tick Path, Hardware Stress Test Only)
Each symbol maintains a register holding its latest log-price, latest
timestamp, and a valid bit. Ingestion is event-driven: processing reacts
to every incoming tick from either symbol rather than waiting for
synchronized arrival. On each tick: the arriving symbol's registers
update first; both symbols' valid bits are checked; staleness is computed
from the timestamp embedded in the tick data itself (never from an FPGA
cycle counter, so behavior is identical regardless of replay speed); the
spread and downstream pipeline then execute.

The downstream pipeline (spread, OU prediction, variance, z-score, signal
FSM) is identical hardware in both ingestion paths — each path only needs
to supply a log-price-domain spread value and a valid bit per event,
regardless of whether that event was a synchronized bar or an
asynchronous tick.

### 8.3 OU Model
θ, μ, σ, and β are estimated offline via a causal rolling regression on
the train split (Section 4.2), recalibrated on a fixed cadence decided
during validation-split tuning (candidate window lengths tested: 14, 30,
60 days — shorter windows showed stronger stationarity; recalibration
frequency is an open item, Section 16), and loaded onto the FPGA as Q8.24
fixed-point constants at each recalibration epoch. Within an epoch, the
FPGA executes only the OU prediction/update equation each cycle against
whichever constants are currently loaded; it never fits or re-estimates
these parameters itself.

### 8.4 Clipped EWMA Variance
```
residual        = spread - predicted_spread
threshold_sq    = k^2 * variance_old              (k tuned on validation, ~3 as a starting point)
contribution    = min(residual^2, threshold_sq)    // variance-space, no square root
variance_new    = (1 - λ) * variance_old + λ * contribution
```
λ is tuned on the validation split, typically in the 0.94–0.99 range as a
starting point.

### 8.5 Six-State Signal Generator
A position-aware finite state machine, with `position` held as FLAT,
LONG, or SHORT:

| State | Condition | Meaning |
|---|---|---|
| ENTER_LONG | `z < -entry_threshold` and `position == FLAT` | Enter long spread |
| ENTER_SHORT | `z > +entry_threshold` and `position == FLAT` | Enter short spread |
| HOLD_LONG | `position == LONG` and `z < +exit_threshold` | Stay long |
| HOLD_SHORT | `position == SHORT` and `z > -exit_threshold` | Stay short |
| EXIT | Position open and z has crossed back through `exit_threshold` | Close position |
| STALE/INVALID | Gap tolerance exceeded (kline path) or staleness threshold exceeded (tick path) for either symbol | Overrides all other states; position is not updated |

### 8.6 Latency Benchmark Definition
Latency is measured, identically across all five implementations, from
the point a bar (or tick) finishes deserialization to the point the
signal register becomes valid.

---

## 9. Data Flow

```
Two Years of 1-Minute Klines, BTC/USDT + BCH/USDT
(TRAIN / VALIDATION / TEST, chronological)
        │
        ▼
Preprocessing — verify bar alignment, log(Close) in double precision,
Q8.24 quantization, packed into 9-byte per-minute records
        │
        ▼
Strategy Validation — pair selection, cointegration/rolling-hedge test,
and OU fit (TRAIN); baseline comparison, threshold backtest, sensitivity
analysis, and Monte Carlo robustness (VALIDATION)
        │
        ├── Fixed-point coefficients and thresholds ──┐
        │                                              ▼
        ▼                                    FPGA Coefficient ROM/Registers
TEST split dataset (held out, evaluated once)                  │
        │                                                      │
        ▼                                                      │
DDR2 (MIG) / BRAM Bar Replay Engine ─────────────────────────────┤
        │                                                       │
        ▼                                                       │
Synchronized Bar Ingestion (both symbols update together) ◄──────┘
        │
        ▼
Spread Calculator (log-price, β-weighted)
        │
        ▼
OU Prediction Engine
        │
        ▼
Clipped EWMA Variance Tracker
        │
        ▼
Z-Score Calculator (LUT square root, reciprocal LUT, multiply, saturate)
        │
        ▼
Six-State Position-Aware Signal FSM
        │
        ▼
Signal Out
        │
        ├──▶ Numerical Validation (test split): MAE, Max Error, Signal Agreement
        │
        └──▶ Performance Benchmark (test split): latency, throughput,
             FPGA resource and power, normalized efficiency, engineering
             metrics, hardware design-space exploration
```

```
Two Months of Raw Ticks, BTC/USDT + BCH/USDT (downsampled demo slice)
        │
        ▼
Preprocessing — log(Price) in double precision, Q8.24 quantization,
relative timestamping, BTC/BCH interleaving by timestamp
        │
        ▼
Tick Ingestion — per-symbol registers, event-driven, forward-fill,
timestamp-based staleness comparator
        │
        ▼
[ identical Spread → OU → Variance → Z-Score → FSM hardware as above ]
        │
        ▼
Ingestion and End-to-End Latency/Throughput — hardware demonstration
```

---

## 10. Build Plan

| Stage | Block | Estimated Cycles | Key Assertions |
|---|---|---|---|
| 1 | Bar ingestion: register update and gap counters | 1 | Gap counters increment and reset correctly; forward-fill applies only within tolerance; STALE triggers correctly beyond tolerance |
| 1b | Tick ingestion: per-symbol registers and timestamp-based staleness | 1–2 | Staleness computed from embedded tick timestamps, never a cycle counter; output interface matches Stage 1 |
| 2 | Spread calculation and OU prediction | 2–4 | Spread matches the reference model bit-exact |
| 3 | Variance update and z-score (LUT square root, reciprocal LUT, multiply) | 4–8 | No square root of negative variance; z saturates rather than overflows |
| 4 | Signal FSM | 1 | Exactly one state asserted per cycle; STALE overrides all; no ENTER while position is not FLAT |
| 5 | Top-level integration | Sum of stages plus handshake overhead | End-to-end latency counter matches the sum of per-stage counters |

1. **Stage 1 — Bar ingestion primitives**: synchronized register update
   for both symbols, per-symbol consecutive-gap counters, forward-fill
   logic, and a standalone testbench with synthetic gap patterns.
2. **Stage 1b — Tick ingestion primitives**: per-symbol asynchronous
   registers, timestamp-based staleness comparator, and a standalone
   testbench with synthetic interleaved tick streams. Produces the same
   log-price Q8.24 plus valid-bit output interface as Stage 1, so Stages
   2 through 4 are reused unmodified.
3. **Stage 2 — Spread and OU prediction engine**, shared by both
   ingestion paths.
4. **Stage 3 — Robust variance and z-score unit**, shared, built with a
   parameterizable Q-format and square-root method to support the
   hardware design-space exploration.
5. **Stage 4 — Six-state signal FSM**, shared.
6. **Stage 5 — Top-level integration**: the kline path replays the test
   split via DDR2/MIG (or a BRAM slice for bring-up); the tick path
   replays the downsampled demo slice.
7. **Stage 6 — Cross-platform benchmark harness**: Parts B and C on the
   kline test split, Part D on the tick demo slice, plus the hardware
   design-space sweep and normalized efficiency metrics.

---

## 11. Discussion: Explaining FPGA Performance

Performance results should be explained architecturally rather than left
as a bare numbers table: deep pipelining across the five compute stages
versus sequential software execution; parallel, concurrent arithmetic
units across in-flight bars; deterministic, cycle-accurate execution
versus operating-system scheduling jitter; a streaming architecture with
no batch or interpreter overhead per bar; and the absence of
cache-hierarchy and OS-scheduling effects that dominate tail latency in
software.

At the one-minute bar cadence used for strategy validation, none of the
five implementations are under meaningful throughput pressure — a
one-minute period is large relative to any of their per-bar compute
times, so that comparison demonstrates deterministic, low, consistent
per-bar latency and resource efficiency rather than an ability to "keep
up" with an otherwise-overwhelming data rate. The tick-mode ingestion
stress test (Section 5, Part D) is what demonstrates genuine
throughput/latency behavior under realistic, irregular arrival.

---

## 12. Limitations

- Offline calibration only; recalibrated periodically on a fixed cadence
  (Section 8.3), but never adaptively or online — the FPGA itself never
  re-estimates parameters.
- Single trading pair (BTC/BCH). BTC/ETH was evaluated and empirically
  rejected as a candidate pair (Section 4.1): neither pair showed static,
  full-train-split cointegration surviving multiple-testing correction,
  but BTC/BCH showed a stronger and more temporally clustered sub-period
  signal that held up under a causal rolling-hedge-ratio test across
  three window lengths, where BTC/ETH's weaker signal was not carried
  through the same full validation. This is reported as a genuine
  empirical finding, not a methodological gap.
- The underlying hedge ratio is not a fixed, time-invariant relationship:
  a single static Engle-Granger regression over the full ~20-month train
  split did not hold for either candidate pair, and BTC/BCH's validated
  relationship depends on continuous rolling recalibration (Section 4.2)
  rather than a one-time fit — a materially different and more fragile
  claim than "these two assets are cointegrated," and reported as such.
- Historical replay from DDR2/BRAM, not live market data ingestion.
- Statistical strategy validation is performed at one-minute bar
  resolution; the tick-mode hardware demonstration exercises ingestion
  latency and throughput under real asynchronous arrival, but does not
  re-validate the OU model's statistical assumptions at tick resolution,
  since θ, μ, and σ are fit for a fixed one-minute step rather than a
  variable inter-tick interval.
- No transaction cost modeling.
- No slippage modeling.
- No adaptive or dynamic thresholds at runtime.

Failure and stress conditions are discussed explicitly: flash-crash-style
shocks, gap runs exceeding `max_forward_fill_bars`, and temporary
breakdown of cointegration, reusing the Monte Carlo shock scenarios from
Section 4 rather than a separate study.

---

## 13. Research Roadmap

```
Current Work
→ Statistically validated, one-minute-bar FPGA signal engine with
  periodic offline recalibration (causal rolling hedge ratio and OU
  parameters, reloaded on a fixed cadence), and a tick-level hardware
  ingestion demonstration
        │
        ▼
Variable-time-step OU discretization (computing e^{-θ·Δt} per actual
inter-tick gap via an exponential lookup table), extending the tick-mode
demonstration into a genuine second statistical validation at tick
resolution
        │
        ▼
Fully online, on-chip adaptive OU/hedge-ratio re-estimation (distinct
from current-work's periodic offline recalibration: the FPGA itself would
fit parameters, not just reload externally-fit constants)
        │
        ▼
Live market data ingestion, replacing DDR2/BRAM replay
        │
        ▼
Order execution engine
        │
        ▼
Multi-asset statistical arbitrage
```

---

## 14. Narrative Outline

1. Why statistical arbitrage?
2. Why OU mean reversion, and why not a simpler baseline?
3. Why BTC–BCH specifically, and why not BTC–ETH (the empirical pair
   selection: static and windowed cointegration testing, and why a
   causal rolling hedge ratio was needed for BCH but not pursued to the
   same conclusion for ETH)?
4. Why FPGA acceleration, given the strategy's latency sensitivity, and
   what a one-minute bar cadence does and does not stress?
5. How was the strategy validated, with train/validation/test discipline?
6. How was it implemented in hardware?
7. How does it compare, numerically and in performance, with the software
   implementations, on the held-out test split?
8. Why does the FPGA perform the way it does, architecturally?
9. What are the current limitations, and what is the roadmap beyond them?

---

## 15. Reusable Context Prompt

```
PROJECT CONTEXT — FPGA-Accelerated Statistical Arbitrage Signal Engine
(paste as-is for context)

A hardware-software comparison study: a low-latency statistical-arbitrage
signal-processing pipeline for BTC/USDT and BCH/USDT, implemented in five
ways — Python (Numba), C++, Julia, Vitis HLS, and RTL (SystemVerilog) —
targeting a Nexys A7 (Artix-7 XC7A100T) FPGA. Referred to as an
"FPGA-Accelerated Statistical Arbitrage Signal Engine," not an "HFT
engine" — there is no live market connectivity or order execution.

DATASETS: (1) Two years of 1-minute kline (OHLCV) data for BTC/USDT and
BCH/USDT, split chronologically into train, validation, and test sets
(train earliest, validation middle, test latest and held out, no
shuffling). Only Close price per bar per symbol is used. Bars for both
symbols are synchronized on the same one-minute grid. This dataset drives
all statistical strategy validation and the cross-platform performance
benchmark. (2) Two months of raw tick data for BTC/USDT and BCH/USDT,
genuinely asynchronous, used exclusively for a hardware ingestion stress
test (Part D below) — not used for calibration, and does not re-validate
OU statistics at tick resolution (θ, μ, σ are fit for a fixed one-minute
step). A representative slice is downsampled from the full two months for
this purpose.

PREPROCESSING (kline path): verify BTC/BCH bars align to the same minute
grid; compute log(Close) per symbol in double precision; quantize to
Q8.24 fixed-point; pack into a 9-byte per-minute record: [BTC valid flag:
1 bit][BCH valid flag: 1 bit][reserved: 6 bits][BTC log-price Q8.24: 32
bits][BCH log-price Q8.24: 32 bits]. No per-record timestamp is needed
on-chip, since the replay engine's bar-index counter serves as the
timestamp on the regular grid. The full two-year dataset (about 1,051,200
bars per symbol) packs to under 10MB, fitting easily in the Nexys A7's
DDR2 (128MB), which is the replay path for this dataset; the on-chip BRAM
(about 613KB) holds a short slice for bring-up.

PREPROCESSING (tick path): same log-transform and Q8.24 quantization as
the kline path, so the downstream hardware is identical, plus
relative-millisecond timestamping and BTC/BCH interleaving by timestamp
(needed since ticks arrive asynchronously). Packed per-tick record:
[symbol_id: 1 bit][log_price Q8.24: 32 bits][timestamp_relative: 32 bits],
padded to 9 bytes.

PAIR SELECTION AND HEDGE RATIO: BTC/ETH and BTC/BCH were both tested
empirically on the train split before either was assumed suitable. A
static Engle-Granger test over the full ~20-month train split found no
cointegration for either pair, in either direction; sub-period scans
(90/30/20/14-day windows) found only scattered passes for either pair,
none surviving a Bonferroni correction. BTC/BCH's windowed scan showed a
meaningfully stronger, temporally clustered signal than BTC/ETH's, which
motivated testing BTC/BCH with a causal rolling OLS hedge ratio (14-,
30-, and 60-day windows, no lookahead): at every window length, the
resulting rolling-detrended spread tested stationary well past the 1%
critical value, with a hedge ratio that stayed consistently positive and
a half-life that scaled sensibly with window length rather than
indicating a rolling-detrending artifact. BTC/BCH was adopted as the
primary pair on this basis; BTC/ETH is reported as a tested-and-rejected
candidate, not silently dropped, though it was not carried through the
same full rolling-hedge validation once BTC/BCH's stronger signal made it
the more promising candidate to pursue to a conclusion.

TRAIN/VALIDATION/TEST DISCIPLINE: pair selection, cointegration/rolling-
hedge validation, and OU fit (θ, μ, σ, β, the latter recalibrated
periodically via the rolling hedge ratio above rather than fit once) on
the train split. Threshold backtest, sensitivity analysis, Monte Carlo
robustness, baseline-strategy comparison, and empirical fixed-point
validation on the validation split (or train, for the fixed-point check
specifically, keeping test fully unseen). All headline numbers — strategy
profitability, numerical validation (MAE, maximum error, signal
agreement), and the performance benchmark (latency, throughput, resource
utilization, power) — are computed once, on the held-out test split.
Volatility-regime discussion, if included, is a stratified breakdown
within the already-frozen test split, never a basis for constructing
separate datasets.

ARCHITECTURE DECISIONS:

1. BAR INGESTION: each replay cycle reads one packed record and updates
   both symbols' registers together (synchronized, not asynchronous).
   Order: update both registers, check valid flags and gap counters,
   compute spread, OU prediction, variance and z-score, then signal.

2. GAP HANDLING: a per-symbol consecutive-gap counter. Up to
   `max_forward_fill_bars` consecutive missing bars, forward-fill
   (zero-order hold) and continue. Beyond that, mark STALE/INVALID,
   suppress the signal, and do not update position state.
   `max_forward_fill_bars` is tuned on the validation split and is a
   bar-count, not a time duration.

3. TICK INGESTION (hardware stress test only): per-symbol registers
   (latest log-price, latest timestamp, valid bit). Event-driven,
   reacting to every incoming tick from either symbol. Staleness is
   computed from the timestamp embedded in the tick data itself, never
   from an FPGA cycle counter, so behavior is identical regardless of
   replay speed. Produces the same log-price Q8.24 plus valid-bit
   interface as the bar path, so downstream hardware is reused unmodified.

4. OU MODEL: offline calibration via a causal rolling hedge ratio
   (Section 4.2), recalibrated on a fixed cadence (not on-chip), online
   inference only between recalibration epochs. θ, μ, σ via AR(1) on the
   rolling-detrended spread, β from the rolling regression itself,
   validated via Monte Carlo, loaded as Q8.24 fixed-point constants. The
   FPGA never fits these itself.

5. CLIPPED EWMA VARIANCE:
     residual = spread - predicted_spread
     threshold_sq = k^2 * variance_old      (k tuned on validation, ~3 as a start)
     contribution = min(residual^2, threshold_sq)   // variance-space, no square root
     variance_new = (1-λ)*variance_old + λ*contribution
   λ tuned on validation, typically 0.94-0.99 as a starting range.
   Squaring the residual produces a wider intermediate that is explicitly
   truncated, rounded, and saturated back to Q8.24 before re-entering the
   EWMA accumulator (round-to-nearest, saturate on overflow).

6. Z-SCORE DATAPATH: the clip comparison stays in variance-space (no
   square root or division). The actual z-score value uses a LUT-based
   square-root approximation to get standard deviation from variance, a
   reciprocal LUT on the standard deviation (not a hardware divider), then
   z = residual times the reciprocal of the standard deviation, saturated
   to a fixed range (for example, ±8.0) before threshold comparison.
   Fixed-point format is Q8.24 (8 integer, 24 fractional bits, 32-bit
   signed) uniformly across log-price values, spread, OU, residual,
   variance, and z-score, confirmed empirically on the train split and
   explored via a small hardware design-space study (two to three
   square-root method configurations, two to three precision
   configurations near Q8.24).

7. SIGNAL GENERATOR: six states, a position-aware finite state machine
   (FLAT/LONG/SHORT). ENTER_LONG when z is below minus the entry threshold
   and position is FLAT; ENTER_SHORT when z is above the entry threshold
   and position is FLAT; HOLD_LONG while position is LONG and z remains
   below the exit threshold; HOLD_SHORT while position is SHORT and z
   remains above minus the exit threshold; EXIT when an open position's z
   has crossed back through the exit threshold; STALE/INVALID when the
   gap tolerance (bar path) or staleness threshold (tick path) is
   exceeded for either symbol, overriding all other states and leaving
   position unchanged. Thresholds are finalized via validation backtest
   and Monte Carlo.

8. ALGORITHMIC IDENTITY across all five implementations: identical test
   dataset, OU parameters, hedge ratio, thresholds, gap tolerance, and
   fixed-point arithmetic where applicable.

9. LATENCY BENCHMARK: measured identically across all five
   implementations, from bar (or tick) deserialization complete to signal
   register valid.

10. PIPELINE STAGE ORDER: bar or tick ingestion, register update, gap or
    staleness check, spread calculation, OU prediction, clipped-EWMA
    variance, z-score, six-state signal FSM, signal out. Ready/valid
    handshaking between every stage, with latency counters at each stage
    boundary.

11. VERIFICATION: a dedicated testbench per block with explicit
    assertions — no signal when STALE; exactly one position state at a
    time; signal always within the defined six-state set; z-score
    saturates rather than overflows; gap counters behave correctly under
    synthetic gap patterns.

12. RESULTS REPORTING: strategy metrics reported with mean, standard
    deviation, and 95% confidence intervals on the test split, not point
    estimates alone. Performance results include normalized efficiency
    metrics alongside raw resource counts. Discussion of FPGA performance
    is architectural, with an explicit note that the one-minute cadence
    does not stress-test throughput — that claim is addressed by the
    tick-mode demonstration instead.

13. GOLD-STANDARD REFERENCE: plain Python in double precision (NumPy
    float64) is ground truth, since it anchors the offline strategy
    validation. Validation hierarchy: Python (double, reference), then
    Python/Numba, C++ double, and Julia Float64, all expected to agree
    with the reference near-exactly (compiler fast-math flags disabled
    for this comparison), then Vitis HLS and RTL in Q8.24 fixed-point,
    expected to show real, characterized deviation via mean absolute
    error, maximum error, and signal agreement. Python/Numba is both a
    reference-adjacent sanity check and one of the five benchmarked
    implementations.

14. LIMITATIONS: periodic offline recalibration (not on-chip adaptive),
    single pair (BTC/BCH; BTC/ETH tested and empirically rejected —
    Section 4.1/12), hedge ratio depends on continuous rolling
    recalibration rather than a one-time static fit, historical replay
    rather than live data, statistical validation at one-minute
    resolution only (tick-mode is an engineering demonstration, not a
    second statistical validation), no transaction costs, no slippage,
    no adaptive thresholds.

15. ROADMAP: variable-time-step OU discretization, then fully online
    on-chip adaptive OU/hedge-ratio re-estimation (distinct from the
    periodic offline recalibration already in current-work), then live
    market data ingestion, then an order execution engine, then
    multi-asset arbitrage.

TARGET: Nexys A7 board, XC7A100T (Artix-7) FPGA, SystemVerilog RTL,
synthesized and verified in Vivado.
```

---

## 16. Open Items

**Resolved this phase:**
- ~~Confirm the train/validation/test split is chronological~~ — confirmed
  chronological (train earliest, validation middle, test latest, no
  shuffling), verified directly against the packed dataset's grid.
- ~~Run the offline cointegration test~~ — run for both BTC/ETH and
  BTC/BCH, at the full-train-split level and at four sub-period window
  granularities (90/30/20/14-day). Neither pair showed static
  cointegration surviving multiple-testing correction; see Section 4.1.
- ~~Run the OU fit and half-life calculation~~ — superseded by the
  rolling-hedge-ratio approach (Section 4.2), since a single static fit
  wasn't valid for either pair; concrete θ, μ, σ obtained for BTC/BCH at
  three candidate rolling-window lengths (14/30/60-day).
- Pair selection — BTC/BCH adopted over BTC/ETH, on the empirical basis
  in Section 4.1/12, not assumed.

**Still open:**
- Finalize the rolling-window length for deployment (14 vs. 30 vs. 60
  days) — shorter windows tested more strongly stationary (ADF -9.68 vs.
  -7.81 vs. -5.47) and imply a shorter, likely more tradeable half-life,
  but a shorter window also means more frequent offline recalibration and
  FPGA constant reloads. This is a real trade-off between statistical
  strength and hardware/operational simplicity, not a free choice.
- Decide the recalibration cadence (how often β/θ/μ/σ are re-fit offline
  and reloaded onto the FPGA) — independent of the window length above;
  e.g. a 30-day rolling window could still be recalibrated daily,
  weekly, or only at the start of each evaluation period.
- Decide how a periodically-changing β/θ/μ/σ interacts with the
  validation-split threshold backtest and the test-split headline
  numbers — most likely, freeze the constants calibrated at the end of
  the train split for use throughout validation and test (consistent
  with "the FPGA never re-estimates online"), but this should be stated
  explicitly rather than left implicit.
- Optionally, run the full rolling-hedge-ratio validation (14/30/60-day,
  ADF, guard checks) on BTC/ETH as well, for a symmetric side-by-side
  comparison in the final report — currently only the static/windowed
  cointegration tests were run symmetrically for both pairs; the
  rolling-hedge test was only carried through to a conclusion for BCH.
- Run the baseline-strategy comparison under the same train/validation/
  test discipline, using the rolling-hedge BTC/BCH spread.
- Run the threshold backtest, sensitivity analysis, and Monte Carlo
  robustness study on the validation split to finalize entry/exit
  thresholds, k, λ, and `max_forward_fill_bars`, and to obtain confidence
  intervals.
- Confirm the Q8.24 split against real measured spread, residual,
  variance, and z-score magnitudes on the train split, using the
  rolling-hedge BTC/BCH spread rather than the originally-assumed static
  spread.
- Confirm how the two-month tick window relates chronologically to the
  two-year kline range, since this affects how "held out" is described
  for the tick-mode demonstration, though it does not block any work
  since ticks are not used for calibration.
- Decide the representative tick-slice size and window for the hardware
  ingestion demonstration.
- Decide whether the tick-mode ingestion front-end (Stage 1b) is in scope
  given the project timeline — it is a bounded addition that reuses
  Stages 2 through 4 unmodified, but is still additional RTL and a
  testbench.
- Decide whether to pursue variable-time-step OU discretization to make
  the tick-mode demonstration a genuine second statistical validation,
  or leave it as an engineering-only demonstration and a roadmap item.
- Decide the scope of the hardware design-space exploration given the
  project timeline — it requires synthesizing two to three RTL variants,
  not just documentation.
- Confirm DDR2/MIG integration is feasible on the project timeline, given
  it is now the primary replay path for the kline dataset.