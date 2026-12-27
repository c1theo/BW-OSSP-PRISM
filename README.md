# BW-OSSP-PRISM

**Clean-Room Native C++20/OpenMP Cooperative Three-Engine Solver for the Open Shop Scheduling Problem (`O_m || C_max`) Across All 112 Official Taillard (1993) and Brucker et al. (1997) Benchmarks**

[![License: MIT](https://img.shields.io/badge/Code-MIT-blue.svg)](LICENSE)
[![Paper: CC-BY-4.0](https://img.shields.io/badge/Paper-CC--BY--4.0-green.svg)](BW_OSSP_PRISM_PREPRINT.pdf)

- **Preprint PDF:** [`BW_OSSP_PRISM_PREPRINT.pdf`](BW_OSSP_PRISM_PREPRINT.pdf) (Milestone Preprint #140, BespokeWorks AI Ltd, `https://bespokeworks.ai`)
- **Zero External CP/MIP Libraries:** Pure C++20 + OpenMP (`g++ -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra -Werror`)
- **Strictly Blind CLI:** Reads only `n m` and processing-time matrix `p[j][k]`

## Key Verified Results (All 112/112 Official Benchmarks)

| Benchmark Suite | Instances | Exact Published OPT | Hit Rate | Mean ARPD | Max Gap |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Taillard (1993)** (`4x4..20x20`) | 60 | **58 / 60** (`39` LB-proved) | **96.67%** | **0.009162%** | 0.381679% |
| **Brucker et al. (1997)** (`j3..j8`) | 52 | **39 / 52** (`13` LB-proved) | **75.00%** | **0.160508%** | 1.179941% |
| **ALL Official OSSP** | **112** | **97 / 112** (`52` LB-proved) | **86.61%** | **0.079430%** | **1.179941%** |

- **Part A Controlled Equal-Time 1T Ablation (`896` runs, `N=224` paired trials):** Unanimous `3/3` one-sided Wilcoxon sweep (`vs LPT/MWR Greedy: 220W-4T-0L, p=3.79e-38`; `vs Random-Key LS: 172W-48T-4L, p=8.15e-31`; `vs Dual-Arc Tabu No-Shift/PR: 169W-48T-7L, p=1.59e-29`).
- **Zero-Trust Verification:** All `112/112` persisted start-time matrix certificates in `results/certs/*.ossp.json` are independently verified at `0` job overlaps, `0` machine overlaps, `0` integer drift, `0` impossible OPT beats, and `7/7` hostile negative controls rejected via `verify_ossp.py`.

## Quick Verification

```bash
python fetch_ossp_112.py
g++ -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra -Werror bw_ossp_prism.cpp -o bw_ossp_prism
./bw_ossp_prism --self-test
python -m pytest -v test_ossp_op16.py
```

![BW-OSSP-PRISM 4-Panel Dashboard](results/ossp_prism_dashboard.png)
