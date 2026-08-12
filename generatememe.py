import math

LUT_BITS = 10
N = 1 << LUT_BITS
FRAC = 27
MASK = (1 << 28) - 1

with open("rsqrt_lut_11bit.mem", "w") as f:
    for parity in range(2):
        for i in range(N):
            m = 1.0 + i / N

            if parity == 0:
                y0 = 1.0 / math.sqrt(m)
                y1 = 1.0 / math.sqrt(1.0 + (i + 1) / N)
            else:
                y0 = 1.0 / math.sqrt(2.0 * m)
                y1 = 1.0 / math.sqrt(2.0 * (1.0 + (i + 1) / N))

            y0_i = round(y0 * (1 << FRAC))
            y1_i = round(y1 * (1 << FRAC))

            delta = y1_i - y0_i

            delta &= MASK
            y0_i &= MASK

            f.write(f"{y0_i:07X}{delta:07X}\n")