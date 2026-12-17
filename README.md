# Conflict-Modulated Cholera Modeling and Security-Constrained Optimal Control

Code, model specifications, and reproducibility materials accompanying the manuscript:

> **Conflict amplifies cholera transmission and induces backward bifurcation: A spatially structured model with identifiability and security-constrained optimal control**  
> Abadi Abraha Asgedom, Yohannes Yirga Kefela, Hailu Tkue Welu, and Tewele Assefa Welu  
> *Submitted to PLOS Computational Biology*

This repository implements a spatially coupled **SEIR-B** cholera transmission model integrated with:
- Conflict-intensity-dependent degradation of water, sanitation, and hygiene (WASH) and health-facility infrastructure
- Displacement-driven mobility corridors and seasonal forcing
- Hierarchical Bayesian inference in **Stan** with a conflict-modulated reporting rate and formal identifiability checks
- Security-constrained, equity-bounded, and **CVaR₉₅%**-robust optimal control via a relaxed forward–backward sweep algorithm

---

## Key Features

- **Bayesian Inference (Stan / HMC–NUTS):** Jointly estimates transmission, mortality, infrastructure degradation, and conflict-modulated reporting parameters across 22 Yemeni governorates (260 epidemiological weeks, October 2016–September 2021).
- **Identifiability & Diagnostics:** Simulation-based calibration (SBC), prior sensitivity analyses, profile likelihoods, WAIC, and PSIS-LOO model comparison.
- **Bifurcation & Seasonality Analysis:** Numerical verification of the conflict-adjusted basic reproduction number $R_0(C)$, backward bifurcation threshold $C^*$, carrying-capacity roles, and Melnikov seasonal–conflict bistability.
- **Security-Constrained Optimal Control:** Forward–backward sweep solver with Pontryagin optimality conditions, smooth humanitarian access thresholds, geographic equity penalties, anchor-governorate prioritization, operational heuristic benchmarking (H1–H4), and CVaR₉₅% scenario optimization.
- **Reproducible Figures:** Scripts to regenerate all main-text figures (**Fig 1–Fig 12**) and Supporting Information figures (**S1–S6 Figs**).

---

## Repository Structure

```text
conflict-cholera-model/
├── data/                  # Processed/summary datasets and covariate inputs
├── stan/                  # Stan model files for Bayesian SEIR-B inference
├── scripts/
│   ├── inference/         # HMC/NUTS fitting, SBC, prior sensitivity, profile likelihoods
│   ├── analysis/          # R0(C), bifurcation, Melnikov, Sobol sensitivity, EVPI, OOS validation
│   ├── optimal_control/   # Forward-backward sweep, H1–H4 benchmarking, CVaR-95% optimization
│   └── plotting/          # Publication-grade figure generation (Fig 1–12, S1–S6 Figs)
├── results/               # Saved posteriors, tables, and generated figures
├── requirements.txt       # Python dependencies
├── LICENSE
└── README.md
```

---

## Requirements & Installation

### Software
- **Python** ≥ 3.9
- **Stan** via `cmdstanpy` (with a working C++ toolchain)

### Install Dependencies
```bash
git clone https://github.com/abadiabraha20/conflict-cholera-model.git
cd conflict-cholera-model
pip install -r requirements.txt
```

If using `cmdstanpy`, install CmdStan once via:
```python
import cmdstanpy
cmdstanpy.install_cmdstan()
```

Typical Python packages used:
- `numpy`, `scipy`, `pandas`
- `cmdstanpy`, `arviz`
- `matplotlib`
- `SALib` (for Sobol global sensitivity analysis)

---

## Usage

1. **Run Bayesian parameter inference:**
   ```bash
   python scripts/inference/run_stan_inference.py
   ```
   Fits the hierarchical negative-binomial SEIR-B model (4 chains, 2,000 iterations each, 1,000 warmup, `adapt_delta = 0.95`, `max_treedepth = 12`).

2. **Run identifiability & model comparison checks:**
   ```bash
   python scripts/inference/run_diagnostics.py
   ```
   Outputs $\hat{R}$, bulk/tail ESS, WAIC, PSIS-LOO ELPD, SBC histograms, prior sensitivity, and profile likelihoods.

3. **Run optimal control and robustness benchmarks:**
   ```bash
   python scripts/optimal_control/run_optimal_control.py
   ```
   Solves the 24-month ($T = 730$ days) security-constrained optimal control problem, benchmarks against heuristics H1–H4 at a $5M budget, and runs CVaR₉₅% optimization over 200 bootstrapped conflict scenarios.

4. **Generate all manuscript figures:**
   ```bash
   python scripts/plotting/generate_figures.py
   ```
   Saves **Fig 1–Fig 12** and **S1–S6 Figs** to `results/`.

---

## Data Sources

All data integrated into this study are derived from publicly available sources:
- **Cholera surveillance & HeRAMS:** World Health Organization (WHO) & Yemen Ministry of Public Health and Population Emergency Operations Center (EOC)
- **Armed conflict events:** Armed Conflict Location & Event Data Project (ACLED)
- **Internal displacement & mobility:** International Organization for Migration Displacement Tracking Matrix (IOM DTM)
- **WASH infrastructure:** UNICEF & REACH Initiative
- **Climate covariates:** CHIRPS / ERA5 reanalysis
- **Humanitarian access & funding:** UN OCHA & Financial Tracking Service (FTS)

---

## Citation

If you use this code in your research, please cite:

```bibtex
@article{Asgedom2026cholera,
  title   = {Conflict amplifies cholera transmission and induces backward bifurcation: A spatially structured model with identifiability and security-constrained optimal control},
  author  = {Asgedom, Abadi Abraha and Kefela, Yohannes Yirga and Welu, Hailu Tkue and Welu, Tewele Assefa},
  journal = {PLOS Computational Biology},
  year    = {2026},
  note    = {Submitted}
}
```

---

## License

This project is released under the MIT License. See the `LICENSE` file for details.

## Contact

**Abadi Abraha Asgedom** (Corresponding Author)  
Department of Mathematics, Mekelle University, Mekelle, Tigray, Ethiopia  
Email: `abadi.abraha@mu.edu.et`
