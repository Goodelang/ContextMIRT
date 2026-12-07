# ContextMIRT

Official implementation for the manuscript:
**"ContextMIRT: Context-Augmented Multidimensional Item Response Theory with Neural Latent Regression and Sparse Moderation"**  
Authors: Yong Zhang*, Bo Li, and Hong Qin.

## Repository Structure

```text
.
├── config.json                               # Hyperparameters, seeds, and design settings
├── model_context_mirt.py                     # Correlated MIRT models, Cholesky KL, q_mask, amortized & conditional-Laplace PV sampling
├── data_sim_context.py                       # Monte Carlo generators (correlated traits, d_bg=50/200, endogenous RT)
├── preprocess_timss.py                       # TIMSS 2023 Grade 8 cognitive + 97 scored science & 2 demographic covariates
├── preprocess_pisa_timing.py                 # PISA 2022 CM*TT item-level and summary timing preprocessing
├── preprocess_pisa_qqq.py                    # Merge PISA 2022 CY08MSP_STU_QQQ.SAV (50 covariates) by CNTSTUID
├── experiments/
│   ├── run_simulations.py                    # 20-seed simulations (Uniform & Adaptive Proximal L1, amortized & Laplace PVs, Tables 2-4, S4)
│   ├── run_external_benchmarks.py            # 20-seed external benchmarks (512-node Sobol QMC MML-PCA-LR, I-WAVE, MML+FISTA-Lasso, matched-lambda L1, confirmatory profiles)
│   ├── run_empirical_benchmarks.py           # 5-seed TIMSS & PISA benchmarks (incl. unified 60/40 C-MIRT-PriorOnly, Tables 5-7)
│   ├── run_confirmatory_and_ablation.py      # Confirmatory 4-domain TIMSS Q-matrix & 20-seed ablation (Tables 8, S3)
│   ├── run_case_study.py                     # Section 6 item (ME72045) and examinee diagnostic script
│   ├── plot_manuscript_figures.py            # All six main manuscript figures (Figs. 1-6) directly from persisted results
│   ├── run_convergence_analysis.py           # Correlated ELBO/beta-VAE convergence diagnostics (Fig. S1)
│   ├── run_q3_diagnostics.py                 # Correlated Yen's Q3 local-independence diagnostics (Fig. S2)
│   ├── run_beta_sensitivity.py               # Correlated prior KL weight sensitivity analysis (Table S1, Fig. S3)
│   └── run_alternative_dgp.py                # Correlated alternative non-linear DGP evaluation (Table S2)
└── tests/
    ├── test_models.py                        # 18 unit tests (Cholesky KL, q_mask, PCA-LR, AdapProx L1, Laplace PVs, Strict ELBO, I-WAVE, QMC-MML, FISTA)
    ├── test_dif.py                           # 1 unit test (DIF thresholding)
    └── test_procrustes.py                    # 1 unit test (Orthogonal Procrustes alignment; 20 tests total)
```

## Installation

Python 3.10+ is recommended:

```bash
pip install -r requirements.txt
```

## Public Data Access

Empirical evaluations use publicly available international assessment datasets:
- **TIMSS 2023 Grade 8**: Available from the IEA TIMSS 2023 Portal (https://timss2023.org/data/) and the IEA Data Repository (https://www.iea.nl/data-tools/repository). Required files: `bsasgpm8.sav`, `bsausam8.sav`, `bsachlm8.sav`, and `T23_ItemInformation_G8.xlsx`.
- **PISA 2022**: Available from the OECD PISA 2022 Database (https://www.oecd.org/en/data/datasets/pisa-2022-database.html). Required files: `CY08MSP_STU_COG.SAV` and `CY08MSP_STU_QQQ.SAV`.

Place downloaded raw files in `./raw_data` or set `CONTEXTMIRT_DATA_DIR` before running preprocessing.

## Reproducibility Guide

Run all commands from the repository root.

1. **Run unit tests**
```bash
PYTHONPATH=. python -m unittest discover -s tests -v
```

2. **Run 20-seed correlated-MIRT simulations and external benchmarks (Tables 2-4, Appendix Table S4)**
```bash
PYTHONPATH=. python experiments/run_simulations.py
DATASETS_DIR=/path/to/raw/datasets PYTHONPATH=. python experiments/run_external_benchmarks.py
```

3. **Preprocess empirical datasets and run empirical benchmarks (Tables 5-7)**
```bash
export CONTEXTMIRT_DATA_DIR=/path/to/raw/datasets
python preprocess_timss.py
python preprocess_pisa_timing.py
python preprocess_pisa_qqq.py
PYTHONPATH=. python experiments/run_empirical_benchmarks.py
```

4. **Run confirmatory Q-matrix verification & 20-seed ablation (Tables 8, S3)**
```bash
DATASETS_DIR=/path/to/raw/datasets PYTHONPATH=. python experiments/run_confirmatory_and_ablation.py
```

5. **Run diagnostic case study and generate all six main manuscript figures (Section 6, Figs. 1-6)**
```bash
DATASETS_DIR=/path/to/raw/datasets PYTHONPATH=. python experiments/run_case_study.py
DATASETS_DIR=/path/to/raw/datasets PYTHONPATH=. python experiments/plot_manuscript_figures.py
```

6. **Run supplementary sensitivity and local-dependence checks (Tables S1-S2, Figs. S1-S3)**
```bash
PYTHONPATH=. python experiments/run_convergence_analysis.py
PYTHONPATH=. python experiments/run_q3_diagnostics.py
PYTHONPATH=. python experiments/run_beta_sensitivity.py
PYTHONPATH=. python experiments/run_alternative_dgp.py
```

## License

This software is distributed under the MIT License. See `LICENSE` for details.
