# FPGA-Accelerated Statistical Arbitrage Signal Engine — Project Context

*(Not "HFT" — see Section 5, Terminology.)*

## 1. Project Summary

This project presents a hardware–software implementation of a **low-latency
statistical arbitrage signal engine** for BTC/USDT and ETH/USDT crypto
markets. The core deliverable is a streaming signal-processing pipeline
implemented on a **Nexys A7 (Artix-7 XC7A100T) FPGA**, benchmarked against
equivalent implementations in **Python (Numba), C++, Julia, and Vitis HLS**.

The pipeline ingests two months of historical Binance tick data (BTC/USDT,
ETH/USDT), computes a spread between the two assets, models that spread with
an **Ornstein-Uhlenbeck (OU) mean-reversion process**, tracks a robust
(clipped-EWMA) variance estimate, computes a z-score, and emits a discrete
trading signal (entry/hold/exit) with position-state awareness.

Before any hardware work, the strategy itself is **statistically validated**
(cointegration, half-life, backtested thresholds, a baseline comparison
against simpler alternatives, and Monte Carlo robustness checks) — the
project is "I implemented a statistically validated algorithm, then
evaluated hardware acceleration of it," not "I implemented an algorithm."

The study then evaluates the implementation across three distinct axes:
**(A) Strategy validity, (B) Numerical fidelity of the fixed-point hardware
vs. the floating-point reference, and (C) Cross-platform performance**
(execution time, latency, throughput, resource utilization, power,
development complexity) — each with statistical confidence attached, not
just point estimates, and each checked across more than one market regime.

### Design Philosophy
- **Offline calibration, online inference.** All statistical model
  parameters (θ, μ, σ, β, staleness threshold, entry/exit z-thresholds) are
  estimated once, offline, from historical data — validated via backtest
  *and* Monte Carlo robustness analysis — then loaded as fixed constants.
  The FPGA never learns or re-estimates on-chip.
- **Event-driven, not synchronized.** The pipeline reacts to every incoming
  tick (BTC or ETH) rather than waiting for both symbols to update in
  lockstep.
- **Fair, isolated benchmarking.** Ingestion/I-O overhead is deliberately
  kept out of the cross-platform benchmark: all five implementations run
  the identical algorithm on the identical preprocessed dataset, and
  latency is measured from the same reference point in every
  implementation.
- **Algorithmic identity across all five implementations (hard constraint).**
  Same dataset, same OU parameters, same hedge ratio, same thresholds, same
  staleness threshold, same fixed-point arithmetic where applicable.
- **Model choice is justified, not assumed.** OU mean-reversion is compared
  against a simpler baseline strategy (Section 2.7) rather than presented
  as self-evidently correct.
- **Honesty about scope.** A dedicated Limitations section (Section 11)
  and a reframed Future Work / Research Roadmap (Section 12) keep claims
  bounded to what was actually built and validated.

---

## 2. Strategy Validation (precedes FPGA architecture discussion)

This must be resolved **before** the RTL/HLS work is framed as "the
project" — a hardware implementation of an unvalidated, unjustified
strategy is not a defensible dissertation core.

1. **Cointegration test** — Engle-Granger two-step test (or ADF directly on
   the spread series) to justify that BTC/USDT and ETH/USDT form a
   mean-reverting pair over the benchmark window. Report the test
   statistic and p-value.
2. **Offline OU parameter estimation** — θ, μ, σ via AR(1) regression or
   MLE on the cointegration-implied spread. Report estimates with
   confidence intervals where feasible.
3. **Mean-reversion half-life** — `half_life = ln(2) / θ`, computed from
   the fitted θ.
4. **Offline threshold selection via backtesting** — sweep entry/exit
   z-score thresholds on historical data to select defensible operating
   points, rather than picking 2.0/0.5 arbitrarily.
5. **Profitability summary** (offline backtest, informational): return,
   win rate, profit factor, maximum drawdown, number of trades.
6. **Sensitivity analysis** — sweep entry threshold, exit threshold, EWMA
   smoothing factor λ, and staleness threshold; report effect on number of
   trades, win rate, return, and drawdown.

### 2.7 Baseline Strategy Comparison (New — justifies the model choice)
Right now the plan proves "OU works," never "OU is better than something
simpler." Add a small, deliberately cheap comparison (roughly one page)
against at least one baseline:
- **Rolling z-score mean reversion** (fixed lookback window, no OU
  dynamics)
- **Simple moving-average spread strategy**

Report side-by-side, same dataset, same evaluation window:

| Strategy | Return | Win Rate | Profit Factor | Max Drawdown |
|---|---|---|---|---|
| Rolling Z-score | ... | ... | ... | ... |
| Moving-Average Spread | ... | ... | ... | ... |
| OU Mean Reversion | ... | ... | ... | ... |

This directly pre-empts the obvious reviewer question ("why OU and not a
simpler z-score rule?") and costs little — it's pure offline Python reusing
the same backtest harness.

### 2.8 Monte Carlo Robustness Analysis (New — offline only, zero FPGA cost)
After fitting θ, μ, σ, β, run Monte Carlo simulations **entirely offline in
Python**. The FPGA never performs Monte Carlo — this is a parameter-
selection and robustness tool, not a runtime feature.

Used to:
- Evaluate parameter robustness (not just point-estimate optimal values).
- Generate confidence intervals around strategy metrics.
- Stress-test the strategy under different simulated conditions rather
  than only the one observed historical path.
- Select FPGA-loaded parameters that generalize, rather than parameters
  that simply maximize in-sample historical return (an overfitting risk
  the current plan doesn't otherwise guard against).

Suggested sweep axes (same as the sensitivity analysis in 2.6, but now
under simulated rather than only historical conditions): entry threshold,
exit threshold, EWMA λ, clip multiplier k, different volatility regimes,
different mean-reversion speeds (θ), synthetic jump/shock scenarios (this
also directly informs Section 9's Failure/Stress discussion — reuse the
same simulated shock scenarios there rather than building two separate
studies).

**Effort note:** this is the most valuable addition per unit effort in
this whole feedback round — it's pure offline Python, touches no RTL, and
meaningfully strengthens every downstream constant used in hardware. It's
worth doing before the Monte-Carlo-adjacent items below (5, 9) which reuse
its output.

### 2.9 Statistical Confidence on Results (New)
Don't report only point estimates anywhere in Section 2 or Section 6.
Report, at minimum for the profitability summary and ideally for the
Monte Carlo sweep outputs:
- Mean return
- Standard deviation
- 95% confidence intervals (bootstrap resampling of historical trades is
  the simplest route if a closed-form CI isn't readily available)

---

## 3. Evaluation Plan (3 Parts + Multi-Regime Coverage)

### A. Strategy Validation
Section 2 in full, including the baseline comparison and Monte Carlo
robustness study.

### B. Numerical Validation

**Gold-standard reference (resolved): plain Python, double precision
(NumPy `float64`), is the ground-truth implementation.** Not because
Python is "the best language" in the abstract, but because it's the
one already anchoring the offline strategy validation (the cointegration
test via `statsmodels`, the OU fit, the Monte Carlo study, all in
Section 2) — reusing the same language and precision class for the
reference online-inference implementation keeps one continuous, auditable
chain from calibration through reference signal generation, rather than
re-deriving the same math a second time in a different language just to
call it "truth."

This gives a clear **validation hierarchy**, not five equally-weighted
parallel implementations:

1. **Python (double precision, NumPy) — the reference.** Everything else
   is validated against this, not against each other.
2. **Python/Numba, C++ (`double`), Julia (`Float64`)** — all IEEE-754
   double precision, so these are expected to match the reference
   *near-exactly*. Any nontrivial divergence here is itself worth
   reporting and explaining (e.g., compiler fast-math flags reordering
   floating-point operations, or differing transcendental-function
   implementations across math libraries) — disable fast-math flags for
   this comparison specifically, since the point is to confirm these
   implementations compute the *same* thing, not a faster approximation
   of it. Note that Python/Numba is also one of the five *benchmarked*
   implementations in Part C — since Numba JIT-compiles without reducing
   precision, its agreement with the plain-Python reference is a free
   sanity check on the Numba implementation itself, not just a
   fixed-point-vs-float comparison.
3. **Vitis HLS and RTL (Q8.24 fixed-point)** — expected to show a real,
   quantifiable deviation from the double-precision reference. This is
   exactly what the metrics below exist to characterize, not something to
   treat as a bug:

- **Mean Absolute Error (MAE)** between the double-precision reference
  z-score and the fixed-point z-score, tick-by-tick, over the benchmark
  window.
- **Maximum Error** (worst-case single-tick deviation) — matters more than
  MAE since a single wrong signal near a threshold boundary flips a trade
  decision.
- **Signal Agreement (%)** — fraction of ticks where the discrete FSM
  state matches between the reference and the fixed-point implementation.

This requires a real, reproducible fixed-point z-score value on the FPGA
side (Section 4), not a threshold-compare shortcut.

### C. Performance Benchmark
Cross-platform (Python/Numba, C++, Julia, Vitis HLS, RTL): latency,
throughput, FPGA resource utilization, power, engineering metrics
(Section 6), plus the normalized efficiency metrics in Section 6.

### Multi-Regime Coverage (New — applies across A, B, and C)
Rather than validating and benchmarking on a single fixed benchmark
window, evaluate across at least:
- A high-volatility period
- A low-volatility period
- The full/aggregate benchmark dataset

This demonstrates the strategy and the hardware behave consistently rather
than only under one convenient historical slice — and it directly stress-
tests the staleness/clip-variance logic under genuinely different tick
densities and spread behavior. **Practical cost:** this means three
dataset slices need to be prepared/replayed instead of one — factor this
into the BRAM-vs-DDR2 decision already flagged as an open item, since three
replay windows multiplies the on-chip storage question rather than
resolving it.

---

## 4. Hardware Arithmetic Specification — Z-Score Datapath

### 4.0 Spread Definition — RESOLVED: Log-Price Spread

**Locked decision: the spread is `log(P_BTC) − β·log(P_ETH)`, not a raw
price difference.** This was the single biggest open item and it's now
resolved for three compounding reasons, not just preference:

1. **It's what the cointegration methodology is actually built around.**
   Engle-Granger/ADF on a pair with very different absolute price levels
   (BTC ~$30K-100K vs. ETH ~$1K-5K) is conventionally run on log-prices,
   since it's the *price ratio* (equivalently, the log-price spread) that
   is expected to be stationary, not the raw dollar difference, which
   trivially grows over a 2-month window purely from BTC's price
   appreciating.
2. **It fixes the Q-format ambiguity properly rather than by guesswork.**
   `log(P_BTC) ≈ ln(50,000) ≈ 10.8`, `log(P_ETH) ≈ ln(3,000) ≈ 8.0` — small
   integer range regardless of how much BTC's price grows. The residual
   spread (the stationary component after the cointegrating regression)
   is small and roughly zero-centered, which is exactly the numerical
   property the OU/variance/z-score branch wants.
3. **It costs nothing in FPGA complexity.** The log transform happens
   **once, offline, in double precision**, during the same preprocessing
   pass that already converts raw price to fixed-point (Section 7.1). The
   FPGA never computes `log()` or `exp()` — it only ever ingests
   already-log-transformed, already-quantized values, exactly like it
   already does for raw price. Adopting log-spread does not add a single
   transcendental-function block to the RTL.

**Resulting fixed-point format — Q8.24, not Q24.8 or Q16.16 (superseding
both earlier candidates):**
- Preserving the original price's relative resolution (~$0.01 on a
  $50,000 price ≈ 2×10⁻⁷ relative precision) in log-space requires
  `d(log p) ≈ dp/p`, i.e., roughly 23–24 fractional bits — this is where
  the earlier Q16.16/Q24.8 debate was actually unresolvable: neither
  format's fractional width was chosen with this constraint in mind.
- **8 integer bits** comfortably covers the ln-price range (~8–11, with
  margin for volatility) and the log-price spread itself (small, bounded).
- **24 fractional bits** preserves the original price's relative
  resolution through the log transform.
- This applies uniformly to log-price ticks, spread, OU prediction,
  residual, variance, and z-score — one format for the entire on-chip
  pipeline, no format conversion needed between stages (unlike the earlier
  Q24.8-with-a-narrower-z-score-branch idea, which is now unnecessary).
- **Still not final without evidence:** Section 4.2's empirical validation
  (real max spread/residual/variance/z across all three market regimes)
  needs to confirm 8/24 is the right split rather than, e.g., 4/28 — this
  is a strong starting point derived from the precision requirement above,
  not a guess, but it's still a hypothesis to check against real data, not
  a closed decision.
- **Raw price itself stays Q24.8** for the offline preprocessing/backtest
  path only (it's the input to computing the log transform and is never
  touched by the FPGA fabric directly) — there is no longer a "shared
  global format across raw price and the compute pipeline" requirement,
  since the compute pipeline operates entirely in log-space.

### 4.1 Datapath (bit-growth handling, sqrt, divide-avoidance)
- **Squaring for variance (residual²):** produces a wider intermediate
  (bit width roughly doubles). Computed at full width (e.g., 64-bit signed
  product), then explicitly truncated/rounded and saturated back down to
  the working format before re-entering the EWMA recursion. Rounding mode:
  round-to-nearest, saturate on overflow.
- **Clip comparison (`residual² > k² · variance_old`):** stays entirely in
  variance-space — a single comparator, no sqrt or divide.
- **Std-dev (sqrt) for the actual z-score value:** required because
  Section 3B's MAE/max-error/signal-agreement comparison needs a real
  numeric z, not just a binary decision. LUT-based approximation
  (piecewise-linear or one-step Newton-Raphson refinement seeded from a
  coarse LUT).
- **Division:** avoided as a true divider — a reciprocal LUT on the
  computed std-dev, followed by a multiply with the residual
  (`z = residual * reciprocal(std_dev)`).
- **Saturation/overflow handling:** z clamped to a defined fixed range
  (e.g., ±8.0) before threshold comparison, to suppress spurious extreme
  values right after a stale-then-fresh tick.

### 4.2 Empirical Fixed-Point Validation (New — resolves the Q-format question with evidence, not assumption)
Once real historical data is available, measure directly (across all three
market regimes in Section 3's Multi-Regime Coverage, not just one window):
- Maximum observed spread magnitude
- Maximum observed residual magnitude
- Maximum observed variance magnitude
- Maximum observed z-score magnitude

Then demonstrate, with these real numbers:
- No overflow occurs in the chosen format(s) under any observed regime.
- Quantization error (from Section 3B's MAE/max-error) remains acceptable
  relative to the strategy's threshold spacing (e.g., if entry threshold
  is 2.0 and quantization error is 0.001, that's clearly fine; if
  quantization error approaches the exit-threshold gap, that's a real
  problem to report, not hide).
- The chosen Q8.24 format (Section 4.0) is evidence-based, not assumed —
  and if real data shows the 8/24 split needs adjusting (e.g., a volatility
  regime pushes the log-spread wider than expected, or 24 fractional bits
  is more precision than the strategy's threshold spacing actually needs),
  that adjustment is made here, from evidence.

This measurement confirms the Q8.24 hypothesis from Section 4.0 with real
data rather than leaving it as a priori argument, and doubles as an input
to Section 4.3's design-space exploration.

### 4.3 Hardware Design Space Exploration (New)
A small, explicit trade-off study — even 2–3 configurations is enough to
demonstrate engineering trade-off analysis rather than reporting a single
synthesis result as if it were the only option considered:

**Sqrt method comparison:**

| Design | Latency (cycles) | LUTs | DSPs |
|---|---|---|---|
| LUT-only sqrt | ... | ... | ... |
| LUT + 1-step Newton-Raphson refinement | ... | ... | ... |

**Precision comparison** (informed by Section 4.2's real-data measurement,
not guessed):

| Precision | MAE vs. float reference | LUTs | DSPs |
|---|---|---|---|
| Q24.8 (baseline, whole pipeline) | ... | ... | ... |
| Q24.8 price/spread + narrower z-score branch (e.g. Q8.24 if log-spread) | ... | ... | ... |
| One alternative width, chosen from 4.2's actual observed ranges | ... | ... | ... |

**Effort note:** this requires actually building and synthesizing 2–3 RTL
variants of the sqrt/z-score block, not just discussing it — budget real
time for this if included; it's a meaningful but bounded addition (a few
days, not a few weeks), since it reuses the Stage 3 module with parameter
swaps.

---

## 5. Terminology Note

Avoid "High-Frequency Trading Engine" / "Production HFT Platform" — not
accurate to hardware (no transceivers/hard MAC for live ingestion; data is
replayed from BRAM/DDR) or scope (no live order execution, no
co-location). Use instead:
- **FPGA-Accelerated Statistical Arbitrage Signal Engine**
- **Low-Latency Mean-Reversion Signal Processor**
- **FPGA-Based Statistical Arbitrage Accelerator**

"Jump-Infused OU model" / "jump-aware" is renamed (mechanism unchanged —
clipped EWMA) to:
- **OU Mean-Reversion with Robust Variance Estimation**, or
- **OU Mean-Reversion with Clipped EWMA Variance**

The mechanism was never a Poisson-jump model; the old name invited
unjustified quant-methodology criticism.

---

## 6. Metrics (Categorized, Comprehensive)

**Strategy Metrics:** Return, Win Rate, Profit Factor, Maximum Drawdown,
Number of Trades — reported with mean/std-dev/95% CI (Section 2.9), and
per market regime (Section 3), and against baseline strategies
(Section 2.7).

**Numerical Metrics:** Mean Absolute Error, Maximum Error, Signal
Agreement (%) — per regime.

**Performance Metrics:** Latency (same reference point across all five
implementations), Throughput.

**FPGA Metrics:** LUTs, Flip-Flops, DSP slices, BRAM utilization, Maximum
achievable frequency (post-synthesis/place-and-route), Estimated power.

**Resource Efficiency Metrics (New — normalized, enables fair cross-
implementation comparison):**
- Throughput per LUT
- Throughput per DSP
- Throughput per Watt

**Engineering Metrics (expanded):** Development effort (time), code size
(optional, LOC as a rough proxy), and — specifically for the HLS-vs-RTL
comparison, not just "complexity" in the abstract — timing closure
difficulty, debug effort, and resource-optimization flexibility (how much
control each approach gives over the final resource/latency trade-off).

---

## 7. Locked-In Architecture Decisions

### 7.1 Data Pipeline & Ingestion
- **Raw source:** Binance tick-level CSV export (`Trade ID, Price, Quantity,
  Quote Quantity, Trade Time, Buyer Maker Flag, Best Match Flag`).
- **Preprocessing (offline, not part of the benchmark):**
  1. Parse raw CSV.
  2. Drop irrelevant columns: Trade ID, Quote Quantity, Buyer Maker Flag,
     Best Match Flag.
  3. Convert Price to fixed-point (Q24.8, 32-bit signed).
  4. Convert Trade Time to a relative timestamp (ms offset from the first
     tick in the benchmark window).
  5. Interleave/merge BTC and ETH streams by timestamp.
  6. Pack each tick into a 9-byte (72-bit) record: `[symbol_id: 1b]
     [price_fixed_point: 32b][timestamp_relative: 32b]` (padded).
- **Spread definition — RESOLVED (Section 4.0): log-price spread**
  (`log(P_BTC) − β·log(P_ETH)`), computed offline in double precision as
  part of the same preprocessing pass, then quantized to Q8.24 for the
  FPGA. The FPGA never computes `log()`/`exp()` — it ingests already-
  transformed, already-quantized log-price ticks.
- **On-chip storage:** Nexys A7 has only ~613 KB of block RAM — full
  2-month history won't fit. Fallback: fixed, reproducible downsampled
  benchmark window(s) — now **three** per Section 3's multi-regime
  requirement — replayed from BRAM ROM. Stretch goal: DDR2 (128MB) via MIG.
- **Replay mechanism:** synchronous BRAM/DDR2 tick-replay engine, isolating
  compute-pipeline latency from real I/O constraints.

### 7.2 Time Alignment (Forward-Fill / Zero-Order Hold)
- Per-symbol registers: latest price, latest timestamp, valid bit.
- Update-then-compute ordering: update → validity check → staleness check
  → spread → OU prediction → variance/z-score → signal.
- Staleness from the **timestamp embedded in the tick data** (data-time),
  never an FPGA cycle counter. `staleness = t_incoming - t_other_last`.
- Threshold: 10–50 ms starting point, finalized via Sections 2.6/2.8.

### 7.3 OU Model (Offline Calibration → Online Inference)
θ, μ, σ, β estimated offline (Section 2, validated via Monte Carlo in
2.8), loaded as Q24.8 fixed-point constants via coefficient ROM/register
file. FPGA only executes the prediction/update equation per cycle.

### 7.4 Robust (Clipped EWMA) Variance
```
residual        = spread - predicted_spread
threshold_sq    = k^2 * variance_old              (k ≈ 3, tuned via 2.6/2.8)
contribution    = min(residual^2, threshold_sq)    // variance-space, no sqrt
variance_new    = (1 - λ) * variance_old + λ * contribution
```
Bit-growth from squaring handled per Section 4.1. `k` and `λ` finalized via
sensitivity analysis + Monte Carlo (2.6, 2.8), not fixed a priori.

### 7.5 Six-State Signal Generator (Position-Aware FSM)
| State | Condition | Meaning |
|---|---|---|
| **ENTER_LONG** | `z < -entry_threshold` AND `position == FLAT` | Enter long spread |
| **ENTER_SHORT** | `z > +entry_threshold` AND `position == FLAT` | Enter short spread |
| **HOLD_LONG** | `position == LONG` AND `z < +exit_threshold` | Stay long |
| **HOLD_SHORT** | `position == SHORT` AND `z > -exit_threshold` | Stay short |
| **EXIT** | Position open AND z crossed back through `exit_threshold` | Close position |
| **STALE/INVALID** | Staleness check failed or either valid-bit low | Overrides all other states; position not updated on stale tick |

### 7.6 Latency Benchmark Definition
Start: tick deserialization complete. End: signal register valid.

---

## 8. Full Architecture (Data Flow)

```
Historical Data (2mo BTC/USDT + ETH/USDT ticks, Binance CSV)
        │
        ▼
Offline Preprocessing — column pruning, Q24.8 conversion, relative
timestamping, symbol interleaving, binary packing; spread definition
(raw vs. log) decided here
        │
        ▼
Strategy Validation — cointegration test, OU fit (θ,μ,σ,β), half-life,
baseline comparison (rolling z-score / MA), threshold backtest +
sensitivity analysis, Monte Carlo robustness study, bootstrap CIs
        │
        ├── Fixed-point coefficients + thresholds ───┐
        │                                             ▼
        ▼                                    FPGA Coefficient ROM/Registers
Three Benchmark Dataset Slices                                 │
(high-vol / low-vol / full)                                    │
        │                                                      │
        ▼                                                      │
BRAM/DDR2 Tick Replay Engine ──────────────────────────────────┤
        │                                                      │
        ▼                                                      │
Tick Ingestion (event-driven) ── Per-Symbol Registers ◄─────────┘
        │
        ▼
Staleness Comparator (data-time based)
        │
        ▼
Spread Calculator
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
        ├──▶ Numerical Validation (vs. Python float): MAE, Max Error,
        │    Signal Agreement % — per regime
        │
        └──▶ Performance Benchmark (vs. Python/C++/Julia/HLS): Latency,
             Throughput, FPGA resource/power, normalized efficiency,
             engineering metrics, hardware design-space exploration
```

---

## 9. Build Plan (RTL, staged for independent verification)

| Stage | Block | Est. Cycles | Key Assertions |
|---|---|---|---|
| 1 | Register update + staleness check | 1–2 | Staleness flag correct sign/direction; valid-bit gating correct |
| 2 | Spread calc + OU prediction | 2–4 | Spread matches reference model bit-exact |
| 3 | Variance update + z-score (LUT sqrt, LUT reciprocal, mult) | 4–8 | No sqrt of negative variance; z saturates correctly |
| 4 | Signal FSM | 1 | Exactly one state asserted per cycle; STALE overrides all; no ENTER while position≠FLAT |
| 5 | Top-level integration | Sum + handshake overhead | End-to-end latency counter matches sum of per-stage counters |

1. **Stage 1 — Ingestion primitives.**
2. **Stage 2 — Spread + OU prediction engine.**
3. **Stage 3 — Robust variance + z-score unit**, built with parameterizable
   Q-format and sqrt method so Section 4.3's design-space exploration can
   reuse it directly rather than being a separate implementation effort.
4. **Stage 4 — Six-state signal FSM.**
5. **Stage 5 — Top-level integration** across all three benchmark regime
   datasets (Section 3).
6. **Stage 6 — Cross-platform benchmark harness**, running Section 3B/3C
   comparisons, Section 4.3's design-space sweep, and Section 6's
   normalized efficiency metrics.

### Immediate next step
Stage 1 RTL (register banks + staleness comparator) with assertions,
in parallel with the offline strategy validation (Section 2) needed to
produce real θ/μ/σ/β/threshold values (spread definition and Q8.24 format
are now resolved — Section 4.0 — pending only the empirical confirmation
in Section 4.2).

---

## 10. Discussion Guidance: Explaining FPGA Performance

When presenting Performance Benchmark results (Section 3C), don't stop at
"the FPGA is faster" — explain the architectural reasons, since this is
what turns a numbers table into an actual engineering discussion:
- Deep pipelining across the 5 stages vs. sequential software execution
- Parallel/concurrent arithmetic units (spread, OU, variance, z-score can
  overlap across pipeline stages for different in-flight ticks)
- Deterministic, cycle-accurate execution vs. OS scheduling jitter
- Streaming architecture (no batch/interpreter overhead per tick)
- Absence of cache-hierarchy and OS-scheduling effects that dominate
  tail latency in the software implementations

---

## 11. Limitations (New — distinct from Future Work/Roadmap below)

State explicitly, in the dissertation itself, not just implied by omission:
- Offline calibration only — no adaptive/online parameter re-estimation
- Single trading pair (BTC/ETH only)
- Historical replay via BRAM/DDR, not live market data ingestion
- No transaction cost modeling
- No slippage modeling
- No adaptive/dynamic thresholds at runtime

This is not the same list as Section 12's roadmap — a limitation is a
scope boundary of *this* work; a roadmap item is a plausible next step.
Keeping them separate demonstrates honest self-assessment rather than
using "future work" to quietly wave away a current weakness.

---

## 12. Research Roadmap (reframed from a generic "Future Work" list)

Presented as a progression rather than an unordered list, to position this
project as the first step in a broader research program rather than a
closed, one-off exercise:

```
Current Work
→ Offline-validated FPGA signal engine
        │
        ▼
Adaptive OU parameter estimation
        │
        ▼
Live market data ingestion (replacing BRAM/DDR replay)
        │
        ▼
Order execution engine
        │
        ▼
Multi-asset statistical arbitrage
```

Each step is a plausible, larger-scope continuation building directly on
what this project validates — not a random wishlist.

---

## 13. Dissertation Narrative Outline

1. Why statistical arbitrage?
2. Why OU mean reversion — and why not a simpler baseline (Section 2.7)?
3. Why BTC–ETH specifically?
4. Why FPGA acceleration, given the strategy's latency sensitivity?
5. How was the strategy validated? (Section 2, including Monte Carlo
   robustness and statistical confidence)
6. How was it implemented in hardware? (Sections 4, 7, 8, 9)
7. How does it compare, numerically and in performance, with software
   implementations — across multiple market regimes? (Section 3)
8. Why does the FPGA perform the way it does, architecturally?
   (Section 10)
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
targeting a Nexys A7 (Artix-7 XC7A100T) FPGA for the hardware version.
Preferred terminology: "FPGA-Accelerated Statistical Arbitrage Signal
Engine" / "Low-Latency Mean-Reversion Signal Processor" — NOT "HFT engine."

EVALUATION IS SPLIT INTO THREE PARTS, EACH ACROSS MULTIPLE MARKET REGIMES
(high-vol / low-vol / full dataset — not a single benchmark window):

A. Strategy Validation — offline, Python: Engle-Granger/ADF cointegration
   test on the BTC/ETH spread, OU parameter fit (θ,μ,σ,β) via AR(1)/MLE,
   mean-reversion half-life (ln(2)/θ), offline threshold backtest (return,
   win rate, profit factor, max drawdown, # trades) WITH mean/std-dev/95%
   confidence intervals (bootstrap), a BASELINE COMPARISON against a
   rolling z-score and/or moving-average spread strategy (to justify using
   OU rather than something simpler), a sensitivity analysis (entry/exit
   threshold, EWMA λ, staleness threshold vs. trade count/win rate/
   return/drawdown), and an offline MONTE CARLO ROBUSTNESS STUDY (never run
   on the FPGA — used only to select generalizing parameters, generate
   confidence intervals, and stress-test via simulated volatility
   regimes/mean-reversion speeds/synthetic jump-shock scenarios).

B. Numerical Validation — MAE, Maximum Error, Signal Agreement (%) between
   the floating-point Python reference and the fixed-point FPGA
   implementation, per market regime. Requires an actual numeric z-score
   from the FPGA (not just a threshold-compare shortcut).

C. Performance Benchmark — cross-platform: latency (same reference point:
   tick-deserialization-complete → signal-valid), throughput, FPGA
   resource utilization (LUTs/FFs/DSPs/BRAM/Fmax), estimated power,
   NORMALIZED resource-efficiency metrics (throughput/LUT, throughput/DSP,
   throughput/Watt), and engineering metrics (dev effort, code size,
   qualitative complexity — INCLUDING timing-closure difficulty, debug
   effort, and resource-optimization flexibility specifically for the
   HLS-vs-RTL comparison).

DATA: Two months of Binance tick data for BTC/USDT and ETH/USDT (raw CSV:
Trade ID, Price, Quantity, Quote Quantity, Trade Time, Buyer Maker Flag,
Best Match Flag). Preprocessed offline into Q24.8 fixed-point RAW price
(used only for preprocessing/backtesting, never touches the FPGA
directly), relative ms timestamps, symbol-interleaved, packed into 9-byte
binary records. SPREAD DEFINITION — RESOLVED: log-price spread
(`log(P_BTC) - β·log(P_ETH)`), computed offline in double precision
(same pass that already does the fixed-point conversion), then quantized
to Q8.24 (8 integer / 24 fractional bits — chosen to preserve the
original price's relative resolution through the log transform) for the
FPGA. The FPGA never computes log()/exp() — only ingests already-
transformed, already-quantized log-price ticks; this costs zero added
FPGA complexity. Nexys A7 BRAM (~613KB) can't hold 2 months, so THREE fixed,
reproducible downsampled windows (high-vol/low-vol/full) are used across
ALL FIVE implementations, replayed from BRAM (or DDR2/MIG, stretch goal) —
I/O and dataset loading are OUT of the latency comparison.

LOCKED ARCHITECTURE DECISIONS:

1. TIME ALIGNMENT: Event-driven, forward-fill (zero-order hold). Per-
   symbol registers: latest price / latest timestamp / valid bit. Order:
   update registers → validity check → staleness check → spread → OU
   prediction → variance/z-score → signal.

2. STALENESS: From the TIMESTAMP EMBEDDED IN THE TICK DATA (data time),
   never an FPGA cycle counter. `staleness = t_incoming - t_other_last`.
   Threshold ~10-50ms starting point, finalized via sensitivity analysis +
   Monte Carlo study above.

3. OU MODEL: Offline calibration, online inference ONLY. θ, μ, σ, β
   estimated offline (AR(1)/MLE on the log-price spread, validated via
   Monte Carlo), loaded as Q8.24 fixed-point constants. FPGA never re-fits
   online.

4. ROBUST VARIANCE — "Clipped EWMA Variance" / "OU Mean-Reversion with
   Robust Variance Estimation." NOT "jump-aware"/"jump-infused" (not a
   Poisson-jump model). Formula:
     residual = spread - predicted_spread
     threshold_sq = k^2 * variance_old      (k starts at 3, tuned offline)
     contribution = min(residual^2, threshold_sq)  // variance-space, no sqrt
     variance_new = (1-λ)*variance_old + λ*contribution
   λ starts 0.94-0.99; k and λ finalized via sensitivity analysis + Monte
   Carlo. Squaring residual produces a wider intermediate that must be
   EXPLICITLY truncated/rounded/saturated back down before re-entering the
   EWMA accumulator (explicit pipeline stage, round-to-nearest, saturate
   on overflow).

5. Z-SCORE DATAPATH: clip-comparison stays in variance-space (no sqrt/
   divide). The actual z-score VALUE (needed for numerical validation B
   above) requires: LUT-based square-root approximation (piecewise-linear
   or 1-step Newton-Raphson refinement) to get std_dev from variance; a
   RECIPROCAL LUT on std_dev (not a hardware divider); z = residual *
   reciprocal(std_dev); saturate to a defined range (e.g. ±8.0) before
   threshold comparison. FIXED-POINT FORMAT — RESOLVED: Q8.24 (8 integer /
   24 fractional bits, 32-bit signed) uniformly across log-price ticks,
   spread, OU prediction, residual, variance, and z-score — one format for
   the whole on-chip pipeline (no format conversion between stages).
   Chosen because the log-price spread has small magnitude (regardless of
   BTC's price level) but needs ~24 fractional bits to preserve the
   original price's relative resolution through the log transform (raw
   price stays Q24.8, but only in the offline preprocessing path, never on
   the FPGA). Still needs empirical confirmation (measure actual max
   spread/residual/variance/z-score across all three market regimes,
   confirm no overflow, confirm quantization error is small relative to
   threshold spacing) and a small hardware design-space exploration (2-3
   sqrt-method configs, 2-3 precision configs near Q8.24, reporting
   latency/LUT/DSP/MAE trade-offs) reusing the same parameterizable Stage 3
   RTL module.

6. SIGNAL GENERATOR: Six states, position-aware FSM (FLAT/LONG/SHORT).
   ENTER_LONG (z < -entry_thr AND position==FLAT), ENTER_SHORT (z >
   +entry_thr AND position==FLAT), HOLD_LONG (position==LONG AND z <
   +exit_thr), HOLD_SHORT (position==SHORT AND z > -exit_thr), EXIT
   (position open, z crossed back through exit_thr), STALE/INVALID
   (staleness failed or either valid-bit low — OVERRIDES ALL, position NOT
   updated on stale tick). Thresholds finalized via backtest + Monte Carlo
   (starting points ~2.0/~0.5 for early testbench dev only).

7. ALGORITHMIC IDENTITY ACROSS ALL 5 IMPLEMENTATIONS (hard constraint):
   identical dataset(s), OU parameters, hedge ratio, thresholds, staleness
   threshold, fixed-point arithmetic where applicable.

8. LATENCY BENCHMARK DEFINITION: START = tick deserialization complete.
   END = signal register valid. Same across all 5 implementations.

9. PIPELINE STAGE ORDER: Tick Ingestion → Update Registers → Forward-Fill
   Alignment → Staleness Check → Spread Calculation → OU Prediction →
   Clipped-EWMA Variance → Z-Score → 6-State Signal FSM → Signal Out.
   Ready/valid handshaking between every stage. Latency counters/ILA
   probes at each stage boundary (cycle-count budget table maintained per
   stage, validated against actual post-synthesis numbers).

10. VERIFICATION: dedicated testbench per block with explicit assertions —
    no signal when stale; exactly one position state at a time; signal
    always in the defined 6-state enum; z-score saturates rather than
    overflows.

11. MULTI-REGIME EVALUATION: strategy validation, numerical validation,
    and performance benchmark are ALL run across three dataset slices
    (high-volatility / low-volatility / full aggregate), not one.

12. RESULTS REPORTING: strategy metrics reported with mean/std-dev/95% CI,
    not point estimates alone. Performance results include normalized
    efficiency metrics (throughput/LUT, throughput/DSP, throughput/Watt)
    in addition to raw resource counts. Discussion of "why FPGA is faster"
    is architectural (pipelining, parallelism, determinism, no cache/OS
    jitter), not just a numbers table.

13. LIMITATIONS (state explicitly in the writeup, separate from future
    work): offline calibration only, single pair (BTC/ETH), historical
    replay not live data, no transaction costs, no slippage, no adaptive
    thresholds.

14. OUT OF SCOPE / ROADMAP (not limitations — plausible next steps,
    presented as a progression): adaptive/online OU re-estimation → live
    market data ingestion → order execution engine → multi-asset
    arbitrage.

15. GOLD-STANDARD REFERENCE — RESOLVED: plain Python, double precision
    (NumPy float64), is the ground-truth implementation, chosen because it
    already anchors the offline strategy validation (item A above) — reuse
    the same language/precision class for the reference online-inference
    implementation rather than re-deriving the math in a second language.
    Validation hierarchy: Python (double, reference) → {Python/Numba, C++
    double, Julia Float64} expected near-exact agreement (same precision
    class; disable compiler fast-math flags for this comparison; any
    nontrivial divergence is itself reportable, not just noise) → {Vitis
    HLS, RTL} (Q8.24 fixed-point) expected to show the real, quantifiable
    deviation that MAE/max-error/signal-agreement (item B above) exists to
    characterize. Python/Numba is both the reference-adjacent sanity check
    AND one of the five benchmarked implementations in item C.

TARGET: Nexys A7 board, XC7A100T (Artix-7) FPGA, SystemVerilog RTL,
synthesized/verified in Vivado.

CURRENT STATUS: Full architecture locked as above, including strategy
validation plan (with baseline comparison + Monte Carlo), numerical
validation plan with gold-standard reference hierarchy, resolved log-price
spread definition + Q8.24 format, and multi-regime evaluation structure.
Open/unresolved: (a) real θ/μ/σ/β/threshold values pending the offline
strategy validation run, (b) final confirmation that Q8.24 is the right
split pending empirical measurement (Section 4.2) — not whether to use
Q8.24 at all, that's resolved, only its exact bit split, (c) BRAM-vs-DDR2
decision given three regime datasets now needed instead of one. Next step:
run offline strategy validation (cointegration, OU fit,
half-life, baseline comparison, threshold backtest, Monte Carlo
robustness) in parallel with Stage 1 RTL (register banks + staleness
comparator, with assertions and a standalone testbench) using placeholder
constants until the offline work completes.
```

---

## 15. Open Items Still Needing Your Input
- **Resolved this round:** spread definition (log-price) and working
  Q-format (Q8.24) — no longer open items, see Section 4.0.
- Run the offline cointegration test + OU fit + half-life calc (now on the
  log-price spread) to get concrete θ, μ, σ, β.
- Run the baseline comparison (rolling z-score / MA) — cheap, do this
  alongside the OU fit since it reuses the same backtest harness.
- Run the offline threshold backtest + sensitivity analysis + Monte Carlo
  robustness study to finalize entry/exit thresholds, k, λ, staleness
  threshold — and to get the confidence intervals for Section 2.9.
- Confirm target dataset window sizes for THREE benchmark slices
  (high-vol/low-vol/full) once tick density in the full 2-month file is
  checked.
- Decide BRAM-only vs. DDR2/MIG given three regime datasets are now
  needed — this makes the DDR2 stretch goal more attractive than before,
  worth revisiting given the added storage pressure.
- Confirm the Q8.24 split (8/24) against real measured spread/residual/
  variance/z-score magnitudes (Section 4.2) — the format itself is
  resolved, only the exact integer/fractional split needs a real-data check.
- When implementing the C++/Julia reference-agreement comparison
  (Section 3B item 2), explicitly disable compiler fast-math/`-ffast-math`
  style flags so the comparison actually tests numerical equivalence
  rather than a faster, reordered approximation.
- Decide how much of Section 4.3's hardware design-space exploration is
  in scope given your timeline — it's valuable but is genuinely additional
  RTL work (2-3 synthesized variants), not just documentation, and should
  be explicitly budgeted rather than assumed free.