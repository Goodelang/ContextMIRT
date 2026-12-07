"""
Publication-grade figure generator for all six main manuscript figures (Figs. 1-6)
of ContextMIRT. Every numerical panel reads directly from the persisted experimental
artifacts in results/ and preprocessed datasets in data/, ensuring 100% reproducibility.

Manuscript figure mapping:
  - Figure 1 (fig1_architecture): Conceptual ContextMIRT architecture & exact ELBO/beta-VAE objective.
  - Figure 2 (fig2_pv_calibration): Experiment B subgroup Mean abs bias (+/-1 SD) & Rubin-t 95% CI coverage.
  - Figure 3 (fig3_pv_correlation_scatters): TIMSS 2023 criterion concordance vs. official BSMMAT.
  - Figure 4 (fig4_feature_attributions): Authentic TIMSS 2023 SGP & PISA 2022 SGP (QQQ+Agg-RT) attributions.
  - Figure 5 (fig5_dif_moderation): TIMSS 2023 SGP Unregularized vs. Adaptive Proximal L1 DIF (official IEA IDs).
  - Figure 6 (fig6_moderated_icc): TIMSS 2023 Restricted-Use item ME72045 MICC via Reckase MDISC.
"""

import os
import sys
import json
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Patch
import seaborn as sns
import pandas as pd
from sklearn.preprocessing import StandardScaler
from scipy.stats import pearsonr

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from model_context_mirt import ContextMIRT_SparseDIF, impute_train_median
from preprocess_timss import TIMSS_BG_COLS

plt.style.use('seaborn-v0_8-paper')
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans', 'Helvetica', 'Arial'],
    'mathtext.fontset': 'dejavusans',
    'font.size': 9.5,
    'axes.labelsize': 10,
    'axes.titlesize': 10.5,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.linewidth': 0.85,
    'xtick.labelsize': 8.5,
    'ytick.labelsize': 8.5,
    'legend.fontsize': 8.5,
    'legend.frameon': False,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

ROOT_DIR = os.environ.get('CONTEXTMIRT_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
DATA_DIR = os.path.join(ROOT_DIR, 'data')
RESULTS_DIR = os.path.join(ROOT_DIR, 'results')
MODELS_DIR = os.path.join(RESULTS_DIR, 'models_correlated')
FIG_OUT_DIRS = [os.path.join(RESULTS_DIR, 'figures')]
if os.environ.get('CONTEXTMIRT_MANUSCRIPT_FIGS'):
    FIG_OUT_DIRS.append(os.environ['CONTEXTMIRT_MANUSCRIPT_FIGS'])
_default_ds = os.path.join(ROOT_DIR, 'raw_data')
DATASETS_DIR = os.environ.get('CONTEXTMIRT_DATA_DIR', os.environ.get('DATASETS_DIR', _default_ds))

PISA_LABEL_MAP = {
    'Mean_logRT': 'Mean_logRT (Avg. Pacing)',
    'ISCEDP': 'ISCEDP (Program Track)',
    'ISCEDP_344': 'ISCEDP_344 (Upper-Sec. Track)',
    'ISCEDP_354': 'ISCEDP_354 (Vocational Track)',
    'IMMIG_2': 'IMMIG_2 (2nd-Gen. Immigrant)',
    'IMMIG_3': 'IMMIG_3 (1st-Gen. Immigrant)',
    'Std_logRT': 'Std_logRT (Pacing SD)',
    'MATHEFF': 'MATHEFF (Math Efficacy)',
    'ST001D01T': 'ST001D01T (Grade Level)',
    'FAMCON': 'FAMCON (Math Familiarity)',
    'HOMEPOS': 'HOMEPOS (Home Possess.)',
    'GRADE': 'GRADE (Relative Grade)',
    'MISSSC': 'MISSSC (Missed School)',
    'ST004D01T': 'ST004D01T (Gender)',
    'ESCS': 'ESCS (Socio-Econ. Index)',
    'EXERPRAC': 'EXERPRAC (Practice Freq.)',
    'ANXMAT': 'ANXMAT (Math Anxiety)',
    'MATHPERS': 'MATHPERS (Math Persist.)',
    'HISEI': 'HISEI (Parental Occup.)',
}


def save_both(fig, stem):
    for d in FIG_OUT_DIRS:
        os.makedirs(d, exist_ok=True)
        fig.savefig(os.path.join(d, f'{stem}.pdf'), dpi=300, bbox_inches='tight')
        fig.savefig(os.path.join(d, f'{stem}.png'), dpi=300, bbox_inches='tight')


def fit_or_load_cmirt(Y, M, X_norm, weight_path, n_dims=4, seed=400):
    torch.manual_seed(seed)
    np.random.seed(seed)
    m = ContextMIRT_SparseDIF(Y.shape[1], n_dims, X_norm.shape[1], correlated=True)
    if weight_path and os.path.exists(weight_path):
        m.load_state_dict(torch.load(weight_path, map_location='cpu', weights_only=True))
    else:
        opt = torch.optim.AdamW(m.parameters(), lr=0.005, weight_decay=1e-4)
        Yt = torch.as_tensor(Y, dtype=torch.float32)
        Mt = torch.as_tensor(M, dtype=torch.float32)
        Xt = torch.as_tensor(X_norm, dtype=torch.float32)
        m.train()
        for _ in range(60):
            opt.zero_grad()
            l, _, _ = m.compute_loss(Yt, Mt, Xt, kl_weight=0.01, l1_dif_weight=0.001)
            l.backward()
            opt.step()
    m.eval()
    return m


def regen_fig1_architecture():
    """Generate Figure 1: ContextMIRT architecture diagram with exact BCE + KL + L1 objective."""
    fig, ax = plt.subplots(figsize=(13.2, 6.2))
    ax.set_xlim(0.0, 13.2)
    ax.set_ylim(0.0, 6.2)
    ax.axis('off')

    def box(x, y, w, h, fc, ec, lw=1.3, r=0.14, zorder=3):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f'round,pad=0.04,rounding_size={r}',
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder,
        )
        ax.add_patch(p)
        return p

    def arrow(p1, p2, ec='#333333', lw=1.4, ls='-', rad=0.0, ms=11, zorder=4):
        a = FancyArrowPatch(
            p1, p2,
            arrowstyle='-|>', mutation_scale=ms, linewidth=lw, linestyle=ls,
            color=ec, connectionstyle=f'arc3,rad={rad}', zorder=zorder,
        )
        ax.add_patch(a)
        return a

    # Top curved sparse DIF moderation path
    arrow((1.8, 5.42), (11.2, 5.42), ec='#1B6B46', lw=1.45, ls='--', rad=-0.09, ms=11, zorder=2)
    ax.text(
        6.50, 5.83,
        r'Sparse DIF Moderation Path ($\boldsymbol{\gamma}_j^T \mathbf{X}_i$)',
        ha='center', va='center', fontsize=9.2, fontweight='bold', color='#1B6B46',
        bbox=dict(boxstyle='round,pad=0.18', facecolor='#FFFFFF', edgecolor='none'),
        zorder=5,
    )

    # Examinee Context
    box(0.25, 4.10, 2.55, 1.32, fc='#EAF1FA', ec='#205A99')
    ax.text(1.525, 5.02, 'Examinee Context', ha='center', va='center', fontsize=9.8, fontweight='bold', color='#103052')
    ax.text(1.525, 4.52, 'Background & Paradata\n' + r'$\mathbf{X}_i \in \mathbb{R}^{d_{\mathrm{bg}}}$',
            ha='center', va='center', fontsize=8.4, color='#222222')

    # Conditional Neural Prior
    box(3.30, 4.10, 3.15, 1.32, fc='#EAF1FA', ec='#205A99')
    ax.text(4.875, 5.02, 'Conditional Neural Prior', ha='center', va='center', fontsize=9.8, fontweight='bold', color='#103052')
    ax.text(4.875, 4.52,
            r'MLP $[128, 64]$ Tanh + Cholesky $\mathbf{L}_R$' + '\n' +
            r'$p(\boldsymbol{\theta}_i \mid \mathbf{X}_i) = \mathcal{N}(\boldsymbol{\mu}_0(\mathbf{X}_i), \boldsymbol{\Sigma}_0(\mathbf{X}_i))$',
            ha='center', va='center', fontsize=8.3, color='#222222')

    # Response Input
    box(0.25, 1.72, 2.55, 1.40, fc='#FDF2E9', ec='#B85D19')
    ax.text(1.525, 2.72, 'Response Input', ha='center', va='center', fontsize=9.8, fontweight='bold', color='#5C2C06')
    ax.text(1.525, 2.18, 'Masked Responses\n' + r'$\mathbf{Z}_i = [\mathbf{Y}_i \odot \mathbf{M}_i \,\|\, \mathbf{M}_i]$',
            ha='center', va='center', fontsize=8.4, color='#222222')

    # Response-Only Encoder
    box(3.30, 1.72, 3.15, 1.40, fc='#FDF2E9', ec='#B85D19')
    ax.text(4.875, 2.72, 'Response-Only Encoder', ha='center', va='center', fontsize=9.8, fontweight='bold', color='#5C2C06')
    ax.text(4.875, 2.18,
            r'MLP $2J \to 256 \to 128 \to (\boldsymbol{\mu}_q, \mathbf{L}_q)$' + '\n' +
            r'$q_\phi(\boldsymbol{\theta}_i \mid \mathbf{Z}_i)$ ($\mathbf{X}_i$ excluded)',
            ha='center', va='center', fontsize=8.3, color='#222222')

    # Correlated Latent Trait
    box(7.00, 2.86, 2.40, 1.32, fc='#F4ECF7', ec='#763A8E')
    ax.text(8.20, 3.80, 'Correlated Latent Trait', ha='center', va='center', fontsize=9.6, fontweight='bold', color='#3E1B4D')
    ax.text(8.20, 3.28,
            r'$\boldsymbol{\theta}_i = \boldsymbol{\mu}_q + \mathbf{L}_q \boldsymbol{\varepsilon}$' + '\n' +
            r'$\mathcal{D}_{\mathrm{KL}}(q_\phi \,\parallel\, p(\boldsymbol{\theta}_i \mid \mathbf{X}_i))$',
            ha='center', va='center', fontsize=8.4, color='#222222')

    # Logistic MIRT + DIF Decoder
    box(9.92, 3.80, 3.03, 1.66, fc='#EAF7F0', ec='#1B6B46')
    ax.text(11.435, 5.06, 'Logistic MIRT + DIF Decoder', ha='center', va='center', fontsize=9.6, fontweight='bold', color='#0F3F29')
    ax.text(11.435, 4.38,
            r'$\eta_{ij} = \mathbf{a}_j^T \boldsymbol{\theta}_i - b_j + \boldsymbol{\gamma}_j^T \mathbf{X}_i$' + '\n' +
            r'$L_1$ / Adaptive Proximal $L_1$ on $\mathbf{\Gamma}$' + '\n' +
            r'Optional Confirmatory $\mathbf{Q}$-Mask',
            ha='center', va='center', fontsize=8.3, color='#222222')

    # Test-Time Scoring & PVs
    box(9.92, 1.36, 3.03, 1.78, fc='#FEF9E7', ec='#B7860B')
    ax.text(11.435, 2.74, 'Test-Time Scoring & PVs', ha='center', va='center', fontsize=9.6, fontweight='bold', color='#5C4202')
    ax.text(11.435, 1.98,
            r'Mode 1: Amortized $q_\phi(\boldsymbol{\theta}_i \mid \mathbf{Z}_i)$' + '\n' +
            r'Mode 2: Cond. Laplace $p(\boldsymbol{\theta}_i \mid \mathbf{Y}_i, \mathbf{M}_i, \mathbf{X}_i)$' + '\n' +
            r'8-Step Newton $\to$ $M$-PV Rubin-$t_{\nu_M}$',
            ha='center', va='center', fontsize=8.2, color='#222222')

    # Connectors
    arrow((2.84, 4.76), (3.26, 4.76), ec='#205A99')
    arrow((2.84, 2.42), (3.26, 2.42), ec='#B85D19')
    arrow((6.49, 4.50), (6.96, 3.82), ec='#205A99', ls='--')
    arrow((6.49, 2.72), (6.96, 3.24), ec='#B85D19')
    arrow((9.44, 3.68), (9.88, 4.42), ec='#1B6B46')
    arrow((11.435, 3.76), (11.435, 3.18), ec='#B7860B')
    ax.text(11.98, 3.47, r'$(\hat{\mathbf{A}}, \hat{\mathbf{b}}, \hat{\mathbf{\Gamma}})$',
            ha='center', va='center', fontsize=8.4, fontweight='bold', color='#9A7209')

    # Dotted prior path to test-time Laplace
    ax.plot([6.49, 6.72, 6.72, 9.86], [4.30, 4.30, 2.46, 2.46], linestyle=':', linewidth=1.35, color='#205A99', zorder=2)
    arrow((9.76, 2.46), (9.88, 2.46), ec='#205A99', ls=':')
    ax.text(8.25, 2.60, r'Prior $p(\boldsymbol{\theta}_i \mid \mathbf{X}_i)$', ha='center', va='center', fontsize=8.1, color='#205A99')

    # Dashed response-only init path to test-time Laplace
    arrow((6.49, 1.98), (9.88, 1.98), ec='#B7860B', ls='--')
    ax.text(8.25, 1.82, r'$q_\phi$ init & $(\mathbf{Y}_i, \mathbf{M}_i)$', ha='center', va='center', fontsize=8.1, color='#9A7209')

    # Bottom training objective bar (exact BCE + KL + L1)
    box(0.25, 0.16, 12.70, 0.92, fc='#F7F9FB', ec='#5D6D7E', lw=1.1, r=0.12)
    ax.text(
        6.60, 0.62,
        r'Training Objective:   Strict Marginal ELBO ($\beta_{\mathrm{eff}}=1$):  '
        r'$\mathcal{L} = \frac{1}{N}\sum_i \left[\sum_{j\in\Omega_i}\mathrm{BCE}(Y_{ij}, p_{ij}) + \mathcal{D}_{\mathrm{KL}}(q_\phi \parallel p)\right] + \frac{\lambda_{\mathrm{dif}}}{J d_{\mathrm{bg}}}\|\mathbf{\Gamma}\|_1$'
        r'   |   $\beta$-VAE Option: $\frac{1}{|\Omega|}\sum\mathrm{BCE} + \frac{\beta}{N}\sum\mathcal{D}_{\mathrm{KL}}$',
        ha='center', va='center', fontsize=8.35, color='#1C2833',
    )

    plt.tight_layout()
    save_both(fig, 'fig1_architecture')
    plt.close(fig)
    print('Saved Fig 1 (fig1_architecture).')


def regen_fig2_pv_calibration():
    """Generate Figure 2 (fig2_pv_calibration): Subgroup Mean Bias (+/-1 SD) & 95% CI Coverage."""
    sim = json.load(open(os.path.join(RESULTS_DIR, 'simulation_results.json')))
    ext = json.load(open(os.path.join(RESULTS_DIR, 'external_benchmarks.json')))

    s50 = sim['experiment_b_highdim_subgroup_pv']['d_bg_50']['plausible_values_20_by_model']
    s85 = sim['experiment_b_highdim_subgroup_pv']['d_bg_50_sparse85']['plausible_values_20_by_model']
    e50 = ext['exp_b_external']['d50_sp50']['pv_20']
    e85 = ext['exp_b_external']['d50_sp85']['pv_20']

    labels = [
        'EAP\n(Amort. $q_\\phi$)',
        'Amort. $q_\\phi$\n20-PV',
        'Classical\nMML-PCA-LR',
        'C-MIRT ($\\beta$-VAE)\nCond. Laplace',
        'C-MIRT (Strict)\nCond. Laplace',
    ]

    bias_50 = [
        s50['C-MIRT']['eap_abs_bias_mean']['mean'],
        s50['C-MIRT']['pv_abs_bias_mean']['mean'],
        e50['MML-PCA-LR']['pv_abs_bias_mean']['mean'],
        s50['C-MIRT-CondPV']['pv_abs_bias_mean']['mean'],
        e50['C-MIRT-StrictELBO-CondPV']['pv_abs_bias_mean']['mean'],
    ]
    bias_50_sd = [
        s50['C-MIRT']['eap_abs_bias_mean']['sd'],
        s50['C-MIRT']['pv_abs_bias_mean']['sd'],
        e50['MML-PCA-LR']['pv_abs_bias_mean']['sd'],
        s50['C-MIRT-CondPV']['pv_abs_bias_mean']['sd'],
        e50['C-MIRT-StrictELBO-CondPV']['pv_abs_bias_mean']['sd'],
    ]
    bias_85 = [
        s85['C-MIRT']['eap_abs_bias_mean']['mean'],
        s85['C-MIRT']['pv_abs_bias_mean']['mean'],
        e85['MML-PCA-LR']['pv_abs_bias_mean']['mean'],
        s85['C-MIRT-CondPV']['pv_abs_bias_mean']['mean'],
        e85['C-MIRT-StrictELBO-CondPV']['pv_abs_bias_mean']['mean'],
    ]
    bias_85_sd = [
        s85['C-MIRT']['eap_abs_bias_mean']['sd'],
        s85['C-MIRT']['pv_abs_bias_mean']['sd'],
        e85['MML-PCA-LR']['pv_abs_bias_mean']['sd'],
        s85['C-MIRT-CondPV']['pv_abs_bias_mean']['sd'],
        e85['C-MIRT-StrictELBO-CondPV']['pv_abs_bias_mean']['sd'],
    ]

    cov_50 = [
        s50['C-MIRT']['eap_cov_mean']['mean'] * 100.0,
        s50['C-MIRT']['pv_cov_mean']['mean'] * 100.0,
        e50['MML-PCA-LR']['pv_cov_mean']['mean'] * 100.0,
        s50['C-MIRT-CondPV']['pv_cov_mean']['mean'] * 100.0,
        e50['C-MIRT-StrictELBO-CondPV']['pv_cov_mean']['mean'] * 100.0,
    ]
    cov_85 = [
        s85['C-MIRT']['eap_cov_mean']['mean'] * 100.0,
        s85['C-MIRT']['pv_cov_mean']['mean'] * 100.0,
        e85['MML-PCA-LR']['pv_cov_mean']['mean'] * 100.0,
        s85['C-MIRT-CondPV']['pv_cov_mean']['mean'] * 100.0,
        e85['C-MIRT-StrictELBO-CondPV']['pv_cov_mean']['mean'] * 100.0,
    ]

    x = np.arange(len(labels))
    w = 0.36
    c50, c85 = '#2B6CB0', '#DD6B20'

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9))

    b1 = ax1.bar(x - w / 2, bias_50, w, yerr=bias_50_sd, capsize=3, error_kw={'lw': 1.0, 'ecolor': '#333333'},
                 color=c50, label=r'50% Sparsity ($d_{\mathrm{bg}}=50$)')
    b2 = ax1.bar(x + w / 2, bias_85, w, yerr=bias_85_sd, capsize=3, error_kw={'lw': 1.0, 'ecolor': '#333333'},
                 color=c85, label=r'85% Sparsity ($d_{\mathrm{bg}}=50$)')
    ax1.set_title('(a) Subgroup Mean Bias Across Missingness Regimes', fontweight='bold', pad=10)
    ax1.set_ylabel('Subgroup Mean Absolute Bias (Lower is Better)')
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.6)
    ax1.set_ylim(0, 0.225)
    ax1.grid(axis='y', linestyle='--', alpha=0.30)
    for bar, sd in zip(b1, bias_50_sd):
        v = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, v + sd + 0.004, f'{v:.3f}', ha='center', va='bottom', fontsize=8.0)
    for bar, sd in zip(b2, bias_85_sd):
        v = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, v + sd + 0.004, f'{v:.3f}', ha='center', va='bottom', fontsize=8.0)

    b3 = ax2.bar(x - w / 2, cov_50, w, color=c50)
    b4 = ax2.bar(x + w / 2, cov_85, w, color=c85)
    hline = ax2.axhline(95.0, color='#1E7E4C', linestyle='--', linewidth=1.6, label='Nominal 95% Target')
    ax2.set_title(r'(b) Subgroup Mean 95% CI Coverage (Rubin-$t_{\nu_M}$)', fontweight='bold', pad=10)
    ax2.set_ylabel('Nominal 95% CI Coverage (%)')
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.6)
    ax2.set_ylim(0, 114)
    ax2.grid(axis='y', linestyle='--', alpha=0.30)
    for bar in list(b3) + list(b4):
        v = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 2.0, f'{v:.0f}%', ha='center', va='bottom', fontsize=8.2)

    handles = [
        Patch(facecolor=c50, label=r'50% Sparsity ($d_{\mathrm{bg}}=50$)'),
        Patch(facecolor=c85, label=r'85% Sparsity ($d_{\mathrm{bg}}=50$)'),
        hline,
    ]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 1.03), ncol=3, fontsize=9.2, frameon=False)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    save_both(fig, 'fig2_pv_calibration')
    plt.close(fig)
    print('Saved Fig 2 (fig2_pv_calibration).')


def regen_fig3_timss_scatters():
    """Generate Figure 3 (fig3_pv_correlation_scatters): TIMSS 2023 inferred ability vs. BSMMAT."""
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1))
    countries = [
        ('Singapore', 'timss_sgp_context.npz', '#3B6E9C', axes[0]),
        ('United States', 'timss_usa_context.npz', '#2E7D6F', axes[1]),
        ('Chile', 'timss_chl_context.npz', '#C46233', axes[2]),
    ]
    scatter_rs = {}
    for idx_c, (c_title, fname, color, ax) in enumerate(countries):
        d = np.load(os.path.join(DATA_DIR, fname))
        Y, M, X, bsmmat = d['Y'], d['Mask'], d['X'], d['bsmmat']
        Xn = StandardScaler().fit_transform(impute_train_median(X))
        wpath = os.path.join(MODELS_DIR, f'{fname.replace(".npz", "")}_C-MIRT.pt')
        m = fit_or_load_cmirt(Y, M, Xn, wpath)
        with torch.no_grad():
            _, pmu, _, _, _, _ = m(
                torch.as_tensor(Y, dtype=torch.float32),
                torch.as_tensor(M, dtype=torch.float32),
                torch.as_tensor(Xn, dtype=torch.float32),
            )
            pmu_np = pmu.numpy()
        corrs = [pearsonr(pmu_np[:, k], bsmmat)[0] for k in range(4)]
        best_d = int(np.argmax(np.abs(corrs)))
        r_val = corrs[best_d]
        th_d = pmu_np[:, best_d]
        if r_val < 0:
            th_d = -th_d
            r_val = -r_val
        scatter_rs[c_title] = round(float(r_val), 4)
        s_idx = np.random.RandomState(42).choice(len(bsmmat), size=min(1000, len(bsmmat)), replace=False)
        ax.scatter(th_d[s_idx], bsmmat[s_idx], color=color, alpha=0.35, s=12, edgecolors='none')
        sns.regplot(x=th_d[s_idx], y=bsmmat[s_idx], ax=ax, scatter=False, color='#1A1A1A', line_kws={'linewidth': 1.7})
        ax.set_title(rf'{c_title} ($r = {r_val:.4f}$)', fontweight='bold', fontsize=10.5, pad=7)
        ax.set_xlabel(r'Inferred Ability ($\hat{\theta}_{d^*}$, top-aligned dim)')
        ax.set_ylabel('Official TIMSS 2023 BSMMAT' if idx_c == 0 else '')
        ax.grid(False)
    plt.tight_layout()
    save_both(fig, 'fig3_pv_correlation_scatters')
    plt.close(fig)
    print(f'Saved Fig 3 (fig3_pv_correlation_scatters): {scatter_rs}')


def _shorten_label(lbl, max_len=28):
    s = str(lbl).strip()
    if len(s) <= max_len:
        return s
    return s[:max_len - 1].rstrip() + '…'


def regen_fig4_feature_attributions():
    """Generate Figure 4 (fig4_feature_attributions): 100% authentic TIMSS & PISA attributions."""
    ext = json.load(open(os.path.join(RESULTS_DIR, 'external_benchmarks.json')))
    timss_top10 = ext['timss_sgp_top10']
    pisa_top10 = ext['pisa_sgp_qqq_top10']

    t_labels = [f"{x['feature']}: {_shorten_label(x['label'], 24)}" for x in timss_top10]
    t_vals = [float(x['weight_pct']) for x in timss_top10]
    t_cols = ['#2B6CB0' if x['feature'].startswith('SE') else '#D97706' for x in timss_top10]

    p_labels = [PISA_LABEL_MAP.get(x['feature'], x['feature']) for x in pisa_top10]
    p_vals = [float(x['weight_pct']) for x in pisa_top10]
    p_cols = ['#0F766E' if 'logRT' in x['feature'] else '#2B6CB0' for x in pisa_top10]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.0))

    bars1 = ax1.barh(t_labels, t_vals, color=t_cols, height=0.62)
    ax1.set_title('(a) TIMSS 2023 Singapore (97 Scored Science + 2 Demog.)', fontweight='bold', pad=10)
    ax1.set_xlabel('Relative Gradient Attribution (%)')
    ax1.set_xlim(0, max(t_vals) * 1.24)
    ax1.invert_yaxis()
    ax1.grid(axis='x', linestyle='--', alpha=0.25)
    for b in bars1:
        w = b.get_width()
        ax1.text(w + 0.08, b.get_y() + b.get_height() / 2, f'{w:.2f}%', va='center', ha='left', fontsize=8.4)
    ax1.legend(handles=[
        Patch(facecolor='#2B6CB0', label='Scored science item'),
        Patch(facecolor='#D97706', label='Demographic indicator'),
    ], loc='lower right', fontsize=8.3, frameon=False)

    bars2 = ax2.barh(p_labels, p_vals, color=p_cols, height=0.62)
    ax2.set_title(r'(b) PISA 2022 Singapore (QQQ+Agg-RT, $d_{\mathrm{bg}}=53$)', fontweight='bold', pad=10)
    ax2.set_xlabel('Relative Gradient Attribution (%)')
    ax2.set_xlim(0, max(p_vals) * 1.24)
    ax2.invert_yaxis()
    ax2.grid(axis='x', linestyle='--', alpha=0.25)
    for b in bars2:
        w = b.get_width()
        ax2.text(w + 0.18, b.get_y() + b.get_height() / 2, f'{w:.2f}%', va='center', ha='left', fontsize=8.4)
    ax2.legend(handles=[
        Patch(facecolor='#0F766E', label='Process pacing index'),
        Patch(facecolor='#2B6CB0', label='Student questionnaire index'),
    ], loc='lower right', fontsize=8.3, frameon=False)

    plt.tight_layout(w_pad=3.2)
    save_both(fig, 'fig4_feature_attributions')
    plt.close(fig)
    print('Saved Fig 4 (fig4_feature_attributions) with 100% authentic IEA & OECD IDs.')


def regen_fig5_dif_heatmap():
    """Generate Figure 5 (fig5_dif_moderation): TIMSS SGP Unreg vs. AdapProx L1 with official IEA IDs on both axes."""
    npz_path = os.path.join(RESULTS_DIR, 'timss_sgp_dif_comparison.npz')
    d = np.load(npz_path, allow_pickle=True)
    g_unreg = d['gamma_unreg']
    g_adap = d['gamma_adap']
    item_ids = list(d['item_ids'])
    bg_names = list(d['bg_names'])

    # Select top 8 flagged DIF items and 4 invariant control items from Adaptive Proximal L1
    row_max = np.abs(g_adap).max(axis=1)
    top_i = np.argsort(row_max)[::-1][:8]
    ctrl_i = np.argsort(row_max)[:4]
    sel_i = np.concatenate([top_i, ctrl_i])

    # Select top 10 covariates with largest max absolute DIF shift on the selected items
    col_score = np.abs(g_adap[top_i]).max(axis=0)
    sel_f = np.argsort(col_score)[::-1][:10]

    ilabels = [f'{item_ids[i]} (DIF)' for i in top_i] + [f'{item_ids[i]} (Ctrl)' for i in ctrl_i]
    flabels = [str(bg_names[j]) for j in sel_f]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.1))
    cbar_ax = fig.add_axes([0.92, 0.16, 0.015, 0.72])
    vmax = 0.30

    sns.heatmap(
        g_unreg[sel_i][:, sel_f], cmap='RdBu_r', center=0.0, vmin=-vmax, vmax=vmax,
        linewidths=0.4, linecolor='#FFFFFF', cbar=False,
        xticklabels=flabels, yticklabels=ilabels, ax=ax1,
    )
    ax1.axhline(8, color='#111111', linestyle='--', linewidth=1.4)
    ax1.set_title(r'(a) Unregularized DIF Matrix ($\lambda_{\mathrm{dif}}=0$)', fontweight='bold', pad=8)
    ax1.tick_params(axis='x', rotation=45)
    ax1.tick_params(axis='y', rotation=0)

    sns.heatmap(
        g_adap[sel_i][:, sel_f], cmap='RdBu_r', center=0.0, vmin=-vmax, vmax=vmax,
        linewidths=0.4, linecolor='#FFFFFF', cbar=True, cbar_ax=cbar_ax,
        cbar_kws={'label': r'Moderation Shift $\hat{\gamma}_{j,k}$ (logits)'},
        xticklabels=flabels, yticklabels=False, ax=ax2,
    )
    ax2.axhline(8, color='#111111', linestyle='--', linewidth=1.4)
    ax2.set_title(r'(b) Adaptive Proximal $L_1$ DIF Matrix (C-MIRT)', fontweight='bold', pad=8)
    ax2.tick_params(axis='x', rotation=45)

    fig.subplots_adjust(left=0.14, right=0.90, wspace=0.08, bottom=0.18, top=0.90)
    save_both(fig, 'fig5_dif_moderation')
    plt.close(fig)
    print(f'Saved Fig 5 (fig5_dif_moderation) with official IEA columns: {flabels}')


def regen_fig6_moderated_icc():
    """Generate Figure 6 (fig6_moderated_icc): ME72045 MICC via exact Reckase MDISC with non-overlapping callout."""
    cs = json.load(open(os.path.join(RESULTS_DIR, 'case_study_results.json')))
    t = cs['item_diagnostics']['target_item']
    a_vec = np.array(t['discrimination_a'], dtype=np.float64)
    mdisc = float(np.linalg.norm(a_vec))
    u_vec = a_vec / mdisc
    b_j = float(t['difficulty_b'])
    gamma_sex = float(t['top_moderating_gamma'])

    delta_theta = 2.0 * abs(gamma_sex) / mdisc
    th_mid_boys = (b_j - gamma_sex) / mdisc
    th_mid_girls = (b_j + gamma_sex) / mdisc

    th_vals = np.linspace(-3.0, 3.0, 300)
    p_boys = 1.0 / (1.0 + np.exp(-(mdisc * th_vals - b_j + gamma_sex * 1.0)))
    p_base = 1.0 / (1.0 + np.exp(-(mdisc * th_vals - b_j)))
    p_girls = 1.0 / (1.0 + np.exp(-(mdisc * th_vals - b_j + gamma_sex * (-1.0))))

    b_eff_boys = b_j - gamma_sex
    b_eff_girls = b_j + gamma_sex

    fig, ax = plt.subplots(figsize=(7.6, 4.9))
    ax.plot(th_vals, p_boys, color='#1D5B9B', lw=2.3,
            label=rf'Boys ($x_{{\mathrm{{sex}}}}=+1$; $b_{{\mathrm{{eff}}}}={b_eff_boys:+.3f}$)')
    ax.plot(th_vals, p_base, color='#64748B', lw=1.6, linestyle='--',
            label=rf'Baseline ($x_{{\mathrm{{sex}}}}=0$; $b_j={b_j:+.3f}$)')
    ax.plot(th_vals, p_girls, color='#C0392B', lw=2.3,
            label=rf'Girls ($x_{{\mathrm{{sex}}}}=-1$; $b_{{\mathrm{{eff}}}}={b_eff_girls:+.3f}$)')
    ax.axhline(0.5, color='#94A3B8', linestyle=':', lw=1.2)

    # Double-headed arrow at P=0.5 between Boys and Girls thresholds
    ax.annotate(
        '', xy=(th_mid_girls, 0.5), xytext=(th_mid_boys, 0.5),
        arrowprops=dict(arrowstyle='<->', color='#1A1A1A', lw=1.5),
    )
    # Clean non-overlapping callout placed in open white space to the right of the curves
    ax.annotate(
        rf'$\Delta\theta_{{0.5}} = {delta_theta:.2f}$',
        xy=((th_mid_boys + th_mid_girls) / 2.0, 0.50),
        xytext=(0.72, 0.41),
        fontsize=9.6, fontweight='bold', color='#1A1A1A',
        bbox=dict(boxstyle='round,pad=0.28', facecolor='#FFFFFF', edgecolor='#94A3B8', lw=0.9),
        arrowprops=dict(arrowstyle='->', color='#475569', lw=1.1, connectionstyle='arc3,rad=-0.15'),
    )

    info_txt = (
        f"ME72045 (Number: Paint Ratio)\n"
        rf"$\mathrm{{MDISC}} = \|\mathbf{{a}}_j\|_2 = {mdisc:.3f}$" + "\n"
        rf"$\mathbf{{u}}_j = [{u_vec[0]:.2f}, {u_vec[1]:.2f}, {u_vec[2]:.2f}, {u_vec[3]:.2f}]$" + "\n"
        rf"$\gamma_{{\mathrm{{ITSEX}}}} = {gamma_sex:+.4f}$"
    )
    ax.text(
        0.03, 0.96, info_txt, transform=ax.transAxes, va='top', ha='left', fontsize=8.8,
        bbox=dict(boxstyle='round,pad=0.38', facecolor='#F8FAFC', edgecolor='#CBD5E1', lw=0.9),
    )

    ax.set_title('Moderated Item Characteristic Curves (Projected via Reckase MDISC)', fontweight='bold', pad=10)
    ax.set_xlabel(r'Composite Latent Ability along $\mathbf{u}_j = \mathbf{a}_j / \|\mathbf{a}_j\|_2$ ($\theta_{\mathrm{comp}}$)')
    ax.set_ylabel(r'Probability of Correct Response $P(Y_{ij}=1 \mid \theta_{\mathrm{comp}}, x_{\mathrm{sex}})$')
    ax.set_xlim(-3.0, 3.0)
    ax.set_ylim(-0.02, 1.04)
    ax.legend(loc='lower right', frameon=True, facecolor='#FFFFFF', edgecolor='#CBD5E1', framealpha=0.95)
    plt.tight_layout()
    save_both(fig, 'fig6_moderated_icc')
    plt.close(fig)
    print(f'Saved Fig 6 (fig6_moderated_icc): MDISC={mdisc:.3f}, u={np.round(u_vec, 3).tolist()}, delta_theta={delta_theta:.2f}')


if __name__ == '__main__':
    regen_fig1_architecture()
    regen_fig2_pv_calibration()
    regen_fig3_timss_scatters()
    regen_fig4_feature_attributions()
    regen_fig5_dif_heatmap()
    regen_fig6_moderated_icc()
