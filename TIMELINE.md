1. DATA / CALIBRATION (DONE)
Complete 30-day rolling-hedge ADF confirmation
Freeze β
Freeze OU parameters a and b
Define the common latency measurement:
deserialization complete → signal register valid
Prepare the double-precision Python golden reference
2. PYTHON / NUMBA
Complete floating-point reference model
Implement exact OU prediction
Implement clipped-EWMA variance
Implement RSQRT
Implement z-score
Implement position FSM
Implement Q8.24 reference
Generate golden intermediate vectors
Validation sweep:
k
λ
entry threshold
exit threshold
max_forward_fill_bars
Baseline comparison
Sensitivity analysis
Monte Carlo analysis
Bootstrap 95% CIs
Freeze final validation parameters
Final held-out test
3. RTL — CORE
ou_predict.sv
ou_predict_tb.sv
Latency-matched residual subtractor
Residual testbench
Clipped-EWMA variance
Clipped-EWMA testbench
Integrate existing RSQRT
Integrate existing z-score multiplier
Verify complete residual → variance → RSQRT → z path
Position FSM
FSM testbench
4. VITIS HLS
OU predictor
Residual
Clipped-EWMA variance
RSQRT
Z-score multiplier
FSM
Pipeline to II=1
C simulation
C synthesis
Co-simulation
Export RTL
Resource/timing analysis
5. C++
Full algorithm
Same frozen a,b,β
Same final validation parameters
Q8.24 implementation
Numerical comparison against Python
Latency measurement
Throughput measurement
MAE/max-error/signal agreement
6. JULIA
Full algorithm
Same frozen coefficients
Same final validation parameters
Q8.24 implementation
Numerical comparison against Python
Latency measurement
Throughput measurement
MAE/max-error/signal agreement
7. RTL — CONFIGURATION / INPUT
Coefficient registers/ROM
Load final a,b,β,k,λ
Load final entry/exit thresholds
Load final max_forward_fill_bars
Bar ingestion
Gap detection
Forward-fill handling
STALE handling
8. RTL — TOP LEVEL
Connect Spread
Connect OU
Connect residual
Connect clipped EWMA
Connect RSQRT
Connect z-score multiplier
Connect FSM
Valid propagation
Reset handling
Per-stage latency counters
End-to-end golden-vector verification
9. VIVADO / FPGA
Synthesis
Implementation at 200 MHz
WNS/TNS
LUT usage
FF usage
DSP usage
BRAM usage
Power estimate
Actual end-to-end latency
Throughput
Hardware bring-up on Nexys A7
10. HARDWARE DSE

RSQRT

LUT-only
LUT + NR
Compare latency
Compare LUT
Compare DSP
Compare BRAM
Compare MAE
Select winner

Precision

Q8.24
Alternative precision
Compare latency
Compare LUT
Compare DSP
Compare BRAM
Compare MAE
Select winner
11. ETHERNET / TICK PATH
Regenerate/verify the frozen 6-hour tick slice
Ethernet parser
FIFO integration
Tick replay
Burst-rate testing
FIFO occupancy/overflow testing
Tick-ingestion latency
End-to-end stress test
12. FINAL CROSS-PLATFORM VALIDATION
Python/Numba vs C++
Python/Numba vs Julia
Python/Numba vs HLS
Python/Numba vs RTL
MAE
Maximum error
Signal agreement
Latency
Throughput
LUT/FF/DSP/BRAM
Power
Bootstrap 95% CIs
Final held-out test results
Final report

13. END:
I recommend we now make a precision/error analysis script that tests candidate formats for:

basis
prediction
residual
variance
sqrt / std
reciprocal
z-score

against the full floating-point reference, and reports:

format
max absolute error
mean absolute error
max z-score error
percentage of mismatches
signal mismatches
PnL difference

That is much more useful than just looking at dynamic range.