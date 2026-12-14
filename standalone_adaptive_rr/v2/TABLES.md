# Adaptive Structural-RR v2 | Matched benchmark

All 11 methods selected 20 starting users using eight sampling threads. Selection time includes preparing scores and candidates. The 1,000 shared independent-cascade simulations used to measure reach are excluded. Positive differences favor V2. Intervals are exploratory paired 95% t intervals across selection seeds. See README.md for details.

## YouTube (20 rounds)

| Method | Mean reach | Median seconds | V2 minus method | 95% interval |
|---|---:|---:|---:|---:|
| Adaptive Structural-RR v1 | 271,249.74 | 8.1248 | -16.28 | -67.10 to +34.55 |
| Adaptive Structural-RR v2 | 271,233.46 | 8.7624 | — | — |
| Structural-RR | 271,163.51 | 8.2363 | +69.95 | +20.82 to +119.08 |
| Structural-RR + Swap | 271,163.51 | 21.4261 | +69.95 | +20.82 to +119.08 |
| IMM | 271,128.14 | 19.5857 | +105.33 | -17.94 to +228.60 |
| Structural four-hop + Swap | 271,065.53 | 23.8805 | +167.93 | +97.89 to +237.98 |
| GLIE-GT-RR + Swap | 271,063.68 | 33.3116 | +169.79 | +100.05 to +239.53 |
| Structural four-hop | 271,063.68 | 7.9208 | +169.79 | +100.05 to +239.53 |
| GLIE-GT-RR | 271,063.68 | 11.3512 | +169.79 | +100.05 to +239.53 |
| Untrained GT | 271,056.81 | 11.2303 | +176.66 | +106.71 to +246.60 |
| Untrained GT + Swap | 271,056.81 | 32.6261 | +176.66 | +106.71 to +246.60 |

Median RR count was 18,000. The check accepted 17 of 17 proposed changes. Mean reach was 271,165.72 before refinement, 271,233.46 if every proposal had been kept and 271,233.46 after verification.

## MathOverflow (10 rounds)

| Method | Mean reach | Median seconds | V2 minus method | 95% interval |
|---|---:|---:|---:|---:|
| Adaptive Structural-RR v2 | 9,900.58 | 0.2496 | — | — |
| GLIE-GT-RR + Swap | 9,883.45 | 0.8224 | +17.13 | -2.64 to +36.90 |
| Untrained GT + Swap | 9,883.45 | 0.8220 | +17.13 | -2.64 to +36.90 |
| Structural four-hop + Swap | 9,883.45 | 0.5344 | +17.13 | -2.64 to +36.90 |
| Structural-RR + Swap | 9,882.54 | 0.4596 | +18.03 | -4.05 to +40.11 |
| IMM | 9,882.16 | 0.2282 | +18.41 | +8.49 to +28.33 |
| Adaptive Structural-RR v1 | 9,877.33 | 0.1438 | +23.24 | +3.72 to +42.76 |
| Structural-RR | 9,870.04 | 0.1444 | +30.54 | +6.81 to +54.26 |
| Untrained GT | 9,865.40 | 0.2415 | +35.17 | +11.84 to +58.51 |
| Structural four-hop | 9,864.37 | 0.1473 | +36.20 | +13.66 to +58.75 |
| GLIE-GT-RR | 9,864.37 | 0.2405 | +36.20 | +13.66 to +58.75 |

Median RR count was 16,000. The check accepted 5 of 6 proposed changes. Mean reach was 9,888.37 before refinement, 9,900.12 if every proposal had been kept and 9,900.58 after verification.

## AskUbuntu (10 rounds)

| Method | Mean reach | Median seconds | V2 minus method | 95% interval |
|---|---:|---:|---:|---:|
| IMM | 42,706.24 | 0.3516 | -63.45 | -114.52 to -12.37 |
| Adaptive Structural-RR v2 | 42,642.79 | 0.3055 | — | — |
| Untrained GT + Swap | 42,625.87 | 2.4670 | +16.92 | -56.59 to +90.43 |
| Structural four-hop + Swap | 42,625.87 | 1.4819 | +16.92 | -56.59 to +90.43 |
| GLIE-GT-RR + Swap | 42,618.06 | 2.4697 | +24.73 | -46.64 to +96.10 |
| Structural-RR + Swap | 42,606.54 | 1.1305 | +36.25 | -36.73 to +109.22 |
| Adaptive Structural-RR v1 | 42,596.06 | 0.2521 | +46.73 | -16.80 to +110.26 |
| Structural-RR | 42,590.93 | 0.2580 | +51.86 | -15.23 to +118.95 |
| Untrained GT | 42,585.30 | 0.5918 | +57.49 | -2.67 to +117.65 |
| Structural four-hop | 42,585.30 | 0.2607 | +57.49 | -2.67 to +117.65 |
| GLIE-GT-RR | 42,585.30 | 0.5934 | +57.49 | -2.67 to +117.65 |

Median RR count was 18,000. The check accepted 1 of 4 proposed changes. Mean reach was 42,642.31 before refinement, 42,643.97 if every proposal had been kept and 42,642.79 after verification.

## WikiTalk-tail1M (10 rounds)

| Method | Mean reach | Median seconds | V2 minus method | 95% interval |
|---|---:|---:|---:|---:|
| GLIE-GT-RR + Swap | 77,547.58 | 2.8279 | -197.42 | -294.35 to -100.50 |
| Untrained GT + Swap | 77,547.58 | 2.8250 | -197.42 | -294.35 to -100.50 |
| Structural four-hop + Swap | 77,536.43 | 1.5087 | -186.28 | -295.88 to -76.68 |
| IMM | 77,409.41 | 0.0078 | -59.25 | -129.46 to +10.95 |
| Structural-RR + Swap | 77,401.59 | 0.8591 | -51.43 | -90.90 to -11.97 |
| Structural-RR | 77,357.82 | 0.0836 | -7.67 | -74.34 to +59.01 |
| Adaptive Structural-RR v1 | 77,357.82 | 0.0816 | -7.67 | -74.34 to +59.01 |
| Adaptive Structural-RR v2 | 77,350.15 | 0.0820 | — | — |
| Untrained GT | 77,345.26 | 0.5221 | +4.89 | -54.84 to +64.63 |
| Structural four-hop | 77,345.26 | 0.0882 | +4.89 | -54.84 to +64.63 |
| GLIE-GT-RR | 77,345.26 | 0.5223 | +4.89 | -54.84 to +64.63 |

Median RR count was 14,000. The check accepted 0 of 0 proposed changes. Mean reach was 77,350.15 before refinement, 77,350.15 if every proposal had been kept and 77,350.15 after verification.

## Email-EuAll (10 rounds)

| Method | Mean reach | Median seconds | V2 minus method | 95% interval |
|---|---:|---:|---:|---:|
| Structural-RR + Swap | 12,039.67 | 0.3048 | -198.95 | -284.91 to -112.98 |
| Untrained GT + Swap | 12,037.30 | 1.6199 | -196.58 | -283.21 to -109.95 |
| Structural four-hop + Swap | 12,037.30 | 0.4706 | -196.58 | -283.21 to -109.95 |
| GLIE-GT-RR + Swap | 12,034.57 | 1.6402 | -193.85 | -282.80 to -104.91 |
| IMM | 12,017.38 | 0.0867 | -176.66 | -247.44 to -105.89 |
| Adaptive Structural-RR v1 | 11,985.15 | 0.1112 | -144.43 | -222.12 to -66.75 |
| Structural-RR | 11,973.99 | 0.1174 | -133.27 | -210.24 to -56.30 |
| GLIE-GT-RR | 11,969.00 | 0.5052 | -128.28 | -205.71 to -50.85 |
| Untrained GT | 11,968.69 | 0.5049 | -127.97 | -205.71 to -50.24 |
| Structural four-hop | 11,968.69 | 0.1210 | -127.97 | -205.71 to -50.24 |
| Adaptive Structural-RR v2 | 11,840.72 | 0.0996 | — | — |

Median RR count was 22,000. The check accepted 1 of 5 proposed changes. Mean reach was 11,836.19 before refinement, 11,833.37 if every proposal had been kept and 11,840.72 after verification.
