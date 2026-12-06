import os
import sys
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import seaborn as sns
import pyreadstat
import pandas as pd
from sklearn.preprocessing import StandardScaler
from scipy.stats import pearsonr

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from model_context_mirt import StandardMIRT, ContextMIRT_SparseDIF, compute_feature_attributions, impute_train_median
from preprocess_timss import TIMSS_BG_COLS

plt.style.use('seaborn-v0_8-paper')
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans', 'Helvetica', 'Arial'],
    'mathtext.fontset': 'dejavusans',
    'font.size': 9.5,
    'axes.labelsize': 10,
    'axes.titlesize': 10,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.linewidth': 0.8,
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
FIG_OUT_DIRS = [
    os.path.join(RESULTS_DIR, 'figures'),
]
_default_ds = os.path.join(ROOT_DIR, 'raw_data')
DATASETS_DIR = os.environ.get('CONTEXTMIRT_DATA_DIR', os.environ.get('DATASETS_DIR', _default_ds))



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
        m.load_state_dict(torch.load(weight_path, map_location='cpu'))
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


def fit_stdmirt(Y, M, n_dims=4, seed=400):
    torch.manual_seed(seed)
    np.random.seed(seed)
    m = StandardMIRT(Y.shape[1], n_dims, correlated=True)
    opt = torch.optim.AdamW(m.parameters(), lr=0.005, weight_decay=1e-4)
    Yt = torch.as_tensor(Y, dtype=torch.float32)
    Mt = torch.as_tensor(M, dtype=torch.float32)
    m.train()
    for _ in range(60):
        opt.zero_grad()
        l, _, _ = m.compute_loss(Yt, Mt, kl_weight=0.01)
        l.backward()
        opt.step()
    m.eval()
    return m


def regen_fig1():
    """Generate ContextMIRT architecture diagram (Figure 1)."""
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    fig, ax = plt.subplots(figsize=(12.6, 5.7))
    ax.set_xlim(0.0, 12.6)
    ax.set_ylim(0.0, 5.7)
    ax.axis('off')

    def draw_box(x, y, w, h, fc, ec, lw=1.0, ls='-', pad=0.04, r=0.10, zorder=3):
        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f'round,pad={pad},rounding_size={r}',
            facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
        )
        ax.add_patch(patch)
        return patch

    def draw_arrow(p1, p2, ec='#333333', lw=1.15, ls='-', style='-|>', rad=0.0, ms=10, zorder=4):
        arr = FancyArrowPatch(
            p1, p2,
            arrowstyle=style,
            mutation_scale=ms,
            linewidth=lw,
            linestyle=ls,
            color=ec,
            connectionstyle=f'arc3,rad={rad}',
            zorder=zorder,
        )
        ax.add_patch(arr)
        return arr

    # Orthogonal dashed DIF path routed along the top branch
    ax.plot([1.22, 1.22, 11.02], [4.54, 5.36, 5.36], linestyle=(0, (4, 3)), linewidth=1.2, color='#2F7A6D', zorder=2)
    draw_arrow((11.02, 5.36), (11.02, 3.54), ec='#2F7A6D', lw=1.2, ls=(0, (4, 3)), ms=10, zorder=4)
    ax.text(
        6.10, 5.42,
        r'Sparse DIF path: $\boldsymbol{\gamma}_j^\top \mathbf{X}_i$ ($L_1$-regularized $\mathbf{\Gamma}$, majority invariance)',
        ha='center', va='center', fontsize=8.3, color='#2F7A6D', fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.18', facecolor='#FFFFFF', edgecolor='none'),
        zorder=5,
    )

    # Branch enclosures
    draw_box(2.58, 3.30, 5.74, 1.78, fc='#F3F6FA', ec='#2B4C7E', lw=0.95, ls='--', pad=0.03, r=0.12, zorder=1)
    ax.text(
        5.45, 4.94, 'Correlated conditional prior branch',
        ha='center', va='center', fontsize=8.8, fontweight='bold', color='#2B4C7E', zorder=5,
    )

    draw_box(2.58, 0.78, 5.74, 1.66, fc='#FAF3F3', ec='#8C3B3B', lw=0.95, ls='--', pad=0.03, r=0.12, zorder=1)
    ax.text(
        5.45, 0.92, r'Amortized variational posterior branch (covariates $\mathbf{X}_i$ excluded)',
        ha='center', va='center', fontsize=8.8, fontweight='bold', color='#8C3B3B', zorder=5,
    )

    # Neutral input cards
    draw_box(0.28, 3.68, 1.88, 0.84, fc='#FFFFFF', ec='#444444', lw=1.0)
    ax.text(1.22, 4.24, 'Background / paradata\ncovariates', ha='center', va='center',
            fontsize=8.4, fontweight='bold', color='#1A1A1A', zorder=5)
    ax.text(1.22, 3.84, r'$\mathbf{X}_i \in \mathbb{R}^{d_{\mathrm{bg}}}$', ha='center', va='center',
            fontsize=8.5, color='#333333', zorder=5)

    draw_box(0.28, 1.18, 1.88, 0.88, fc='#FFFFFF', ec='#444444', lw=1.0)
    ax.text(1.22, 1.78, 'Masked item responses', ha='center', va='center',
            fontsize=8.4, fontweight='bold', color='#1A1A1A', zorder=5)
    ax.text(1.22, 1.40, r'$\mathbf{Z}_i = [\mathbf{Y}_i \odot \mathbf{M}_i,\, \mathbf{M}_i] \in \mathbb{R}^{2J}$',
            ha='center', va='center', fontsize=7.9, color='#333333', zorder=5)

    # Prior MLP + Shared L_R + Prior Distribution
    draw_box(2.74, 3.74, 2.58, 0.98, fc='#FFFFFF', ec='#2B4C7E', lw=1.1)
    ax.text(4.03, 4.48, 'Conditional neural prior', ha='center', va='center',
            fontsize=8.5, fontweight='bold', color='#2B4C7E', zorder=5)
    ax.text(4.03, 4.19, r'Tanh MLP: $d_{\mathrm{bg}} \to 128 \to 64 \to 2D$', ha='center', va='center',
            fontsize=7.7, color='#222222', zorder=5)
    ax.text(4.03, 3.90, r'Outputs: $(\boldsymbol{\mu}_0(\mathbf{X}_i),\, \log \boldsymbol{\sigma}_0^2(\mathbf{X}_i))$',
            ha='center', va='center', fontsize=7.6, color='#444444', zorder=5)

    draw_box(5.68, 3.74, 2.48, 0.98, fc='#FFFFFF', ec='#2B4C7E', lw=1.1)
    ax.text(6.92, 4.48, 'Prior distribution', ha='center', va='center',
            fontsize=8.5, fontweight='bold', color='#2B4C7E', zorder=5)
    ax.text(6.92, 4.19, r'$p(\boldsymbol{\theta}_i \mid \mathbf{X}_i) = \mathcal{N}(\boldsymbol{\mu}_0,\, \boldsymbol{\Sigma}_0)$',
            ha='center', va='center', fontsize=8.0, color='#1A1A1A', zorder=5)
    ax.text(6.92, 3.90, r'$\boldsymbol{\Sigma}_0 = \mathrm{diag}(\boldsymbol{\sigma}_0)\mathbf{R}_0\mathrm{diag}(\boldsymbol{\sigma}_0)$',
            ha='center', va='center', fontsize=7.5, color='#444444', zorder=5)

    draw_box(3.04, 3.36, 2.20, 0.24, fc='#FFFFFF', ec='#C47B2B', lw=0.95, pad=0.02, r=0.06)
    ax.text(4.14, 3.48, r'Shared Cholesky $\mathbf{L}_R$ ($\mathbf{R}_0 = \mathbf{L}_R \mathbf{L}_R^\top$)',
            ha='center', va='center', fontsize=7.3, color='#8F5414', zorder=5)
    draw_arrow((5.30, 3.48), (6.36, 3.69), ec='#C47B2B', lw=1.0, ms=8, rad=0.14)

    # Posterior Encoder + Posterior Distribution
    draw_box(2.74, 1.18, 2.58, 1.00, fc='#FFFFFF', ec='#8C3B3B', lw=1.1)
    ax.text(4.03, 1.94, 'Amortized posterior encoder', ha='center', va='center',
            fontsize=8.5, fontweight='bold', color='#8C3B3B', zorder=5)
    ax.text(4.03, 1.64, r'ReLU MLP: $2J \to 256 \to 128 \to 2D + \frac{D(D-1)}{2}$',
            ha='center', va='center', fontsize=7.5, color='#222222', zorder=5)
    ax.text(4.03, 1.34, r'Shared weights $\phi$ ($O(1)$ in $N$)',
            ha='center', va='center', fontsize=7.6, color='#444444', zorder=5)

    draw_box(5.68, 1.20, 2.48, 0.96, fc='#FFFFFF', ec='#8C3B3B', lw=1.1)
    ax.text(6.92, 1.92, 'Posterior distribution', ha='center', va='center',
            fontsize=8.5, fontweight='bold', color='#8C3B3B', zorder=5)
    ax.text(6.92, 1.62, r'$q_\phi(\boldsymbol{\theta}_i \mid \mathbf{Z}_i) = \mathcal{N}(\boldsymbol{\mu}_q,\, \boldsymbol{\Sigma}_q)$',
            ha='center', va='center', fontsize=8.0, color='#1A1A1A', zorder=5)
    ax.text(6.92, 1.34, r'$\boldsymbol{\Sigma}_q = \mathbf{L}_q \mathbf{L}_q^\top$ (full Cholesky)',
            ha='center', va='center', fontsize=7.6, color='#444444', zorder=5)

    draw_arrow((2.21, 4.10), (2.68, 4.22), ec='#333333', lw=1.15)
    draw_arrow((2.21, 1.62), (2.68, 1.68), ec='#333333', lw=1.15)
    draw_arrow((5.38, 4.23), (5.62, 4.23), ec='#2B4C7E', lw=1.15)
    draw_arrow((5.38, 1.68), (5.62, 1.68), ec='#8C3B3B', lw=1.15)

    # KL divergence bridge
    draw_arrow((6.92, 3.68), (6.92, 2.22), ec='#555555', lw=1.1, ls='--', style='<->', ms=9)
    ax.text(
        6.92, 2.94,
        'Analytic correlated KL\n' + r'$\beta\,\mathcal{D}_{\mathrm{KL}}(q_\phi \parallel p)$ (triangular solve)',
        ha='center', va='center', fontsize=7.8, fontweight='bold', color='#333333',
        bbox=dict(boxstyle='round,pad=0.20', facecolor='#FFFFFF', edgecolor='#BBBBBB', linewidth=0.8),
        zorder=5,
    )

    # Latent trait & plausible values branch
    draw_box(8.66, 2.66, 1.12, 0.88, fc='#F7F8FA', ec='#444444', lw=1.05)
    ax.text(9.22, 3.24, 'Latent trait', ha='center', va='center',
            fontsize=8.3, fontweight='bold', color='#1A1A1A', zorder=5)
    ax.text(9.22, 2.90, r'$\boldsymbol{\theta}_i \in \mathbb{R}^D$', ha='center', va='center',
            fontsize=8.8, color='#222222', zorder=5)

    draw_arrow((8.22, 1.72), (9.16, 2.60), ec='#333333', lw=1.15, rad=-0.16)
    ax.text(
        8.45, 2.26,
        'Reparameterization\n' + r'$\boldsymbol{\mu}_q + \mathbf{L}_q\boldsymbol{\varepsilon}_i$',
        ha='center', va='center', fontsize=7.3, color='#222222',
        bbox=dict(boxstyle='round,pad=0.12', facecolor='#FFFFFF', edgecolor='none'),
        zorder=5,
    )

    draw_box(8.38, 0.88, 1.68, 0.84, fc='#FFFFFF', ec='#666666', lw=0.9, ls='--')
    ax.text(9.22, 1.50, r'$M$-draw plausible values', ha='center', va='center',
            fontsize=7.4, fontweight='bold', color='#333333', zorder=5)
    ax.text(9.22, 1.26, r'Amortized $q_\phi$ or test-time', ha='center', va='center',
            fontsize=6.9, color='#444444', zorder=5)
    ax.text(9.22, 1.03, r'Laplace $p(\boldsymbol{\theta}_i\mid\mathbf{Y}_i,\mathbf{X}_i)$', ha='center', va='center',
            fontsize=6.9, color='#2B4C7E', zorder=5)
    draw_arrow((9.22, 2.60), (9.22, 1.78), ec='#666666', lw=1.0, ls='--', ms=9)

    # Sparse moderation MIRT decoder
    draw_box(10.14, 2.48, 1.78, 0.98, fc='#F1F7F5', ec='#2F7A6D', lw=1.15)
    ax.text(11.03, 3.18, 'Sparse moderation\nMIRT decoder', ha='center', va='center',
            fontsize=8.3, fontweight='bold', color='#1E564C', zorder=5)
    ax.text(11.03, 2.70, r'$\sigma(\mathbf{a}_j^\top \boldsymbol{\theta}_i - b_j + \boldsymbol{\gamma}_j^\top \mathbf{X}_i)$',
            ha='center', va='center', fontsize=8.0, color='#1A1A1A', zorder=5)

    draw_arrow((9.84, 3.06), (10.08, 2.98), ec='#333333', lw=1.15)
    draw_arrow((11.98, 2.97), (12.24, 2.97), ec='#333333', lw=1.15, ms=9)
    ax.text(12.28, 2.97, r'$\hat{P}(Y_{ij}=1)$', ha='left', va='center',
            fontsize=8.4, fontweight='bold', color='#1A1A1A', zorder=5)

    # Objective summary at bottom
    ax.text(
        6.30, 0.28,
        r'$\beta$-VAE training loss:  $\frac{1}{|\Omega|}\mathcal{L}_{\mathrm{recon}} + \frac{\beta}{N}\sum_{i=1}^N \mathcal{D}_{\mathrm{KL}}(q_\phi \parallel p) + \frac{\lambda_{\mathrm{dif}}}{J\cdot d_{\mathrm{bg}}}\|\mathbf{\Gamma}\|_1$',
        ha='center', va='center', fontsize=8.3, color='#222222', zorder=5,
    )

    plt.tight_layout()
    save_both(fig, 'fig1_architecture')
    plt.close(fig)
    print('Saved Fig 1.')


def regen_fig3():
    d_t = np.load(os.path.join(DATA_DIR, 'timss_sgp_context.npz'))
    Xt = StandardScaler().fit_transform(impute_train_median(d_t['X']))
    m_t = fit_or_load_cmirt(d_t['Y'], d_t['Mask'], Xt, os.path.join(MODELS_DIR, 'timss_sgp_context_C-MIRT.pt'))
    w_t = compute_feature_attributions(m_t, torch.as_tensor(Xt, dtype=torch.float32))

    column_to_label = {}
    sav_t = os.path.join(DATASETS_DIR, 'bsasgpm8.sav')
    if os.path.exists(sav_t):
        _, meta_t = pyreadstat.read_sav(sav_t, row_limit=1)
        column_to_label = meta_t.column_names_to_labels

    top_sci = [idx for idx in np.argsort(w_t)[::-1] if TIMSS_BG_COLS[idx].startswith('SE')][:4]
    age_idx = TIMSS_BG_COLS.index('BSDAGE')
    sel_t = top_sci + [age_idx]

    t_labels, t_vals, t_cols = [], [], []
    for idx in sel_t:
        cname = TIMSS_BG_COLS[idx]
        lbl = column_to_label.get(cname, cname)
        if len(lbl) > 28:
            lbl = lbl[:25] + '...'
        t_labels.append(f'{lbl}\n({cname})')
        t_vals.append(float(w_t[idx]))
        t_cols.append('#2B4C7E' if cname.startswith('SE') else '#C47B2B')

    # PISA Singapore: Agg-RT [Std_logRT, Mean_logRT] and top Item-RTs
    d_p = np.load(os.path.join(DATA_DIR, 'pisa_sgp_itemrt_context.npz'))
    Xp_agg = StandardScaler().fit_transform(impute_train_median(d_p['X_agg']))
    m_p_agg = fit_or_load_cmirt(d_p['Y'], d_p['Mask'], Xp_agg, None)
    w_p_agg = compute_feature_attributions(m_p_agg, torch.as_tensor(Xp_agg, dtype=torch.float32))

    Xp_item = StandardScaler().fit_transform(impute_train_median(d_p['X']))
    m_p_item = fit_or_load_cmirt(d_p['Y'], d_p['Mask'], Xp_item, os.path.join(MODELS_DIR, 'pisa_sgp_itemrt_context_C-MIRT.pt'))
    w_p_item = compute_feature_attributions(m_p_item, torch.as_tensor(Xp_item, dtype=torch.float32))
    rt_names = d_p['rt_cols'].tolist()
    top_rt_idx = np.argsort(w_p_item)[::-1][:5]

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.5))
    bars1 = axes[0].barh(t_labels, t_vals, color=t_cols, edgecolor='#333333', linewidth=0.6, height=0.56)
    axes[0].set_title('a  TIMSS 2023 Singapore (99 covariates)', loc='left', fontweight='bold', fontsize=10.2, pad=8)
    axes[0].set_xlabel('Relative attribution weight (%)')
    axes[0].set_xlim(0, 3.25)
    axes[0].invert_yaxis()
    axes[0].grid(axis='x', linestyle='--', alpha=0.35)
    for b in bars1:
        w = b.get_width()
        axes[0].text(w + 0.06, b.get_y() + b.get_height()/2, f'{w:.2f}%', va='center', ha='left', fontsize=8.3)
    axes[0].legend(handles=[
        Patch(facecolor='#2B4C7E', edgecolor='#333333', linewidth=0.6, label='Co-administered science items'),
        Patch(facecolor='#C47B2B', edgecolor='#333333', linewidth=0.6, label='Demographic covariate'),
    ], loc='upper center', bbox_to_anchor=(0.45, -0.20), ncol=2, frameon=False, fontsize=8.3)

    p_labels = ['Response time SD\n(Std_logRT)', 'Mean response time\n(Mean_logRT)']
    p_vals = [float(w_p_agg[0]), float(w_p_agg[1])]
    p_order = np.argsort(p_vals)[::-1]
    p_labels = [p_labels[i] for i in p_order]
    p_vals = [p_vals[i] for i in p_order]
    bars2 = axes[1].barh(p_labels, p_vals, color=['#2F7A6D', '#85B4AA'], edgecolor='#333333', linewidth=0.6, height=0.36)
    axes[1].set_title('b  PISA 2022 Singapore (summary timing)', loc='left', fontweight='bold', fontsize=10.2, pad=8)
    axes[1].set_xlabel('Relative attribution weight (%)')
    axes[1].set_xlim(0, 82)
    axes[1].invert_yaxis()
    axes[1].grid(axis='x', linestyle='--', alpha=0.35)
    for b in bars2:
        w = b.get_width()
        axes[1].text(w + 1.2, b.get_y() + b.get_height()/2, f'{w:.2f}%', va='center', ha='left', fontsize=8.5)

    fig.subplots_adjust(wspace=0.45, bottom=0.23, top=0.88, left=0.19, right=0.97)
    save_both(fig, 'fig3_feature_attributions')
    plt.close(fig)

    print('FIG3 TIMSS top:', list(zip(t_labels, [round(x, 2) for x in t_vals])))
    print('FIG3 PISA Agg-RT:', list(zip(p_labels, [round(x, 2) for x in p_vals])))
    print('FIG3 PISA Top Item-RT:', [(rt_names[i], round(float(w_p_item[i]), 3)) for i in top_rt_idx])


def regen_fig6():
    d_p = np.load(os.path.join(DATA_DIR, 'pisa_sgp_itemrt_context.npz'))
    Xp = StandardScaler().fit_transform(impute_train_median(d_p['X_agg']))
    Yp = torch.as_tensor(d_p['Y'], dtype=torch.float32)
    Mp = torch.as_tensor(d_p['Mask'], dtype=torch.float32)
    Xp_t = torch.as_tensor(Xp, dtype=torch.float32)

    m_std = fit_stdmirt(d_p['Y'], d_p['Mask'])
    m_cmirt = fit_or_load_cmirt(d_p['Y'], d_p['Mask'], Xp, None)

    with torch.no_grad():
        _, _, std_logvar, _ = m_std(Yp, Mp)
        std_vars = torch.exp(std_logvar).mean(dim=1).numpy()
        _, _, cm_logvar, _, _, _ = m_cmirt(Yp, Mp, Xp_t)
        cm_vars = torch.exp(cm_logvar).mean(dim=1).numpy()

    std_mean = float(np.mean(std_vars))
    cm_mean = float(np.mean(cm_vars))
    red = (std_mean - cm_mean) / std_mean * 100.0

    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    sns.kdeplot(std_vars, fill=True, color='#A63A3A', label=f'STD-MIRT (mean dispersion = {std_mean:.4f})', alpha=0.24, linewidth=1.6, ax=ax)
    sns.kdeplot(cm_vars, fill=True, color='#2B4C7E', label=f'C-MIRT (mean dispersion = {cm_mean:.4f})', alpha=0.28, linewidth=1.6, ax=ax)
    ax.axvline(std_mean, color='#A63A3A', linestyle='--', linewidth=1.1, alpha=0.85)
    ax.axvline(cm_mean, color='#2B4C7E', linestyle='--', linewidth=1.1, alpha=0.85)
    ax.set_xlabel(r'Variational posterior dispersion ($\bar{\sigma}_{q}^2$)')
    ax.set_ylabel('Kernel density')
    ax.grid(True, linestyle='--', alpha=0.35)
    ax.legend(loc='upper right', frameon=False)
    plt.tight_layout()
    save_both(fig, 'fig6_posterior_shrinkage')
    plt.close(fig)
    print(f'FIG6 PISA SGP Posterior Var: STD={std_mean:.4f}, C-MIRT={cm_mean:.4f}, Reduction={red:.2f}%')


def inspect_timss_sgp_shrinkage_and_case():
    d_t = np.load(os.path.join(DATA_DIR, 'timss_sgp_context.npz'))
    Xt = StandardScaler().fit_transform(impute_train_median(d_t['X']))
    Yt = torch.as_tensor(d_t['Y'], dtype=torch.float32)
    Mt = torch.as_tensor(d_t['Mask'], dtype=torch.float32)
    Xt_t = torch.as_tensor(Xt, dtype=torch.float32)

    m_std = fit_stdmirt(d_t['Y'], d_t['Mask'])
    m_cm = fit_or_load_cmirt(d_t['Y'], d_t['Mask'], Xt, os.path.join(MODELS_DIR, 'timss_sgp_context_C-MIRT.pt'))

    with torch.no_grad():
        _, _, std_lv, _ = m_std(Yt, Mt)
        _, cm_mu, cm_lv, cm_pmu, cm_plv, _ = m_cm(Yt, Mt, Xt_t)
        std_vars = torch.exp(std_lv).mean(dim=1).numpy()
        cm_vars = torch.exp(cm_lv).mean(dim=1).numpy()
        cm_pvars = torch.exp(cm_plv).mean(dim=1).numpy()

    std_m, cm_m = float(std_vars.mean()), float(cm_vars.mean())
    print(f'TIMSS SGP Pop Var: STD={std_m:.4f}, C-MIRT={cm_m:.4f}, Reduction={(std_m - cm_m)/std_m*100:.2f}%')

    # Case study items and students (using IEA Restricted-Use item ME72045)
    info = pd.read_excel(os.path.join(DATASETS_DIR, 'T23_ItemInformation_G8.xlsx'))
    math_info = info[info['Block'].str.contains('B_M', na=False)].copy()
    unique_items = sorted(math_info['Item ID'].unique().tolist())
    item_to_id = {iid: i for i, iid in enumerate(unique_items)}

    gamma_mat = m_cm.gamma.detach().numpy()
    b_vec = m_cm.b.detach().numpy()
    a_mat = m_cm.a.detach().numpy()

    idx_t = item_to_id['ME72045']
    g_t = gamma_mat[idx_t]
    f_t = int(np.argmax(np.abs(g_t)))
    print(f'ME72045 (idx={idx_t}): b={b_vec[idx_t]:.4f}, a={[round(float(v),3) for v in a_mat[idx_t]]}, mean_a={a_mat[idx_t].mean():.4f}, top_feat={TIMSS_BG_COLS[f_t]} ({g_t[f_t]:.4f})')

    top_idx = np.argsort(np.abs(gamma_mat).max(axis=1))[::-1][:5]
    for i in top_idx:
        fi = int(np.argmax(np.abs(gamma_mat[i])))
        print(f'  Top DIF {unique_items[i]}: gamma={gamma_mat[i,fi]:.4f} on {TIMSS_BG_COLS[fi]}')

    # Recover exact anonymized public IDSTUD codes aligned with preprocessing row filter
    idstud_list = None
    sav_t = os.path.join(DATASETS_DIR, 'bsasgpm8.sav')
    if os.path.exists(sav_t):
        df_raw, _ = pyreadstat.read_sav(sav_t)
        math_cols_in_df = [c for c in unique_items if c in df_raw.columns]
        valid_counts = df_raw[math_cols_in_df].notna().sum(axis=1)
        df_f = df_raw[valid_counts >= 3].copy().reset_index(drop=True)
        idstud_list = df_f['IDSTUD'].astype(int).tolist()

    bsmmat = d_t['bsmmat']
    Y, M = d_t['Y'], d_t['Mask']
    adm_c = np.where((M[:, idx_t] == 1) & (Y[:, idx_t] == 1))[0]
    adm_w = np.where((M[:, idx_t] == 1) & (Y[:, idx_t] == 0))[0]
    sA = int(adm_c[np.argmax(bsmmat[adm_c])])
    sB = int(adm_w[np.argmin(bsmmat[adm_w])])
    for tag, idx in [('Student A', sA), ('Student B', sB)]:
        obs_acc = float(Y[idx, M[idx] == 1].mean())
        red_pct = (std_vars[idx] - cm_vars[idx]) / std_vars[idx] * 100.0
        sid = idstud_list[idx] if idstud_list is not None else idx
        print(f'{tag} (IDSTUD={sid}, PV={bsmmat[idx]:.2f}, acc={obs_acc:.1%}): prior_mu={np.round(cm_pmu[idx].numpy(), 3).tolist()}, prior_var={cm_pvars[idx]:.4f}, post_mu={np.round(cm_mu[idx].numpy(), 3).tolist()}, cm_var={cm_vars[idx]:.4f}, std_var={std_vars[idx]:.4f}, red={red_pct:.2f}%')


def regen_fig2_fig4_fig5():
    # Fig 2: TIMSS PV scatters using Correlated C-MIRT
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0))
    countries = [
        ('a', 'Singapore', 'timss_sgp_context.npz', '#2B4C7E', axes[0]),
        ('b', 'United States', 'timss_usa_context.npz', '#2F7A6D', axes[1]),
        ('c', 'Chile', 'timss_chl_context.npz', '#C47B2B', axes[2]),
    ]
    for p_lbl, c_title, fname, color, ax in countries:
        d = np.load(os.path.join(DATA_DIR, fname))
        Y, M, X, bsmmat = d['Y'], d['Mask'], d['X'], d['bsmmat']
        Xn = StandardScaler().fit_transform(impute_train_median(X))
        m = fit_or_load_cmirt(Y, M, Xn, os.path.join(MODELS_DIR, f'{fname.replace(".npz", "")}_C-MIRT.pt'))
        with torch.no_grad():
            _, pmu, _, _, _, _ = m(torch.as_tensor(Y, dtype=torch.float32), torch.as_tensor(M, dtype=torch.float32), torch.as_tensor(Xn, dtype=torch.float32))
            pmu_np = pmu.numpy()
        corrs = [pearsonr(pmu_np[:, idx], bsmmat)[0] for idx in range(4)]
        best_d = int(np.argmax(np.abs(corrs)))
        r_val = corrs[best_d]
        th_d = pmu_np[:, best_d]
        if r_val < 0:
            th_d = -th_d
            r_val = -r_val
        s_idx = np.random.RandomState(42).choice(len(bsmmat), size=min(1000, len(bsmmat)), replace=False)
        ax.scatter(th_d[s_idx], bsmmat[s_idx], color=color, alpha=0.30, s=11, edgecolors='none')
        sns.regplot(x=th_d[s_idx], y=bsmmat[s_idx], ax=ax, scatter=False, color='#1A1A1A', line_kws={'linewidth': 1.6})
        ax.set_title(f'{p_lbl}  {c_title}', loc='left', fontweight='bold', fontsize=10.5, pad=6)
        ax.text(0.05, 0.92, rf'$r_\theta = {r_val:.4f}$', transform=ax.transAxes, fontsize=9, fontweight='bold', color='#1A1A1A')
        ax.set_xlabel(r'Inferred latent ability ($\hat{\theta}$)')
        ax.set_ylabel('Official plausible value (BSMMAT)' if p_lbl == 'a' else '')
        ax.grid(True, linestyle='--', alpha=0.35)
    plt.tight_layout()
    save_both(fig, 'fig2_pv_correlation_scatters')
    plt.close(fig)
    print('Saved Fig 2.')

    # Fig 4: Dense vs Sparse DIF heatmap on TIMSS SGP
    d_t = np.load(os.path.join(DATA_DIR, 'timss_sgp_context.npz'))
    Xt = StandardScaler().fit_transform(impute_train_median(d_t['X']))
    Yt = torch.as_tensor(d_t['Y'], dtype=torch.float32)
    Mt = torch.as_tensor(d_t['Mask'], dtype=torch.float32)
    Xt_t = torch.as_tensor(Xt, dtype=torch.float32)

    torch.manual_seed(400)
    m_dense = ContextMIRT_SparseDIF(Yt.shape[1], 4, Xt.shape[1], correlated=True)
    opt_d = torch.optim.AdamW(m_dense.parameters(), lr=0.005, weight_decay=1e-4)
    m_dense.train()
    for _ in range(60):
        opt_d.zero_grad()
        l, _, _ = m_dense.compute_loss(Yt, Mt, Xt_t, kl_weight=0.01, l1_dif_weight=0.0)
        l.backward()
        opt_d.step()
    m_sparse = fit_or_load_cmirt(d_t['Y'], d_t['Mask'], Xt, os.path.join(MODELS_DIR, 'timss_sgp_context_C-MIRT.pt'))

    sg = m_sparse.gamma.detach().cpu().numpy()
    dg = m_dense.gamma.detach().cpu().numpy()
    top_i = np.argsort(np.abs(sg).max(axis=1))[::-1][:10]
    ctrl_i = np.argsort(np.abs(sg).max(axis=1))[:10]
    sel_i = np.concatenate([top_i, ctrl_i])
    sel_f = [0, 1, 2, 3, 4, 5, 6, 7]
    flabels = [TIMSS_BG_COLS[i] for i in sel_f]
    ilabels = [f'Item {i} (DIF)' for i in top_i] + [f'Item {i} (ctrl)' for i in ctrl_i]

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.7))
    for a in axes:
        a.spines['top'].set_visible(True)
        a.spines['right'].set_visible(True)
    cbar_ax = fig.add_axes([0.92, 0.19, 0.016, 0.69])
    sns.heatmap(dg[sel_i][:, sel_f], cmap='RdBu_r', center=0, vmin=-0.8, vmax=0.8, ax=axes[0],
                cbar=False, xticklabels=flabels, yticklabels=ilabels)
    axes[0].set_title('a  Unregularized MIRT (dense DIF)', loc='left', fontweight='bold', fontsize=10.2, pad=7)
    axes[0].tick_params(axis='x', rotation=45)
    sns.heatmap(sg[sel_i][:, sel_f], cmap='RdBu_r', center=0, vmin=-0.8, vmax=0.8, ax=axes[1],
                cbar_ax=cbar_ax, cbar_kws={'label': r'DIF parameter ($\gamma_{jk}$)'},
                xticklabels=flabels, yticklabels=False)
    axes[1].set_title('b  C-MIRT ($L_1$-regularized sparse DIF)', loc='left', fontweight='bold', fontsize=10.2, pad=7)
    axes[1].tick_params(axis='x', rotation=45)
    fig.subplots_adjust(left=0.14, right=0.90, wspace=0.12, bottom=0.19, top=0.88)
    save_both(fig, 'fig4_dif_moderation')
    plt.close(fig)
    print('Saved Fig 4.')

    # Fig 5: Moderated ICC for IEA Restricted-Use item ME72045
    info_path = os.path.join(DATASETS_DIR, 'T23_ItemInformation_G8.xlsx')
    item_idx = 55
    if os.path.exists(info_path):
        info_df = pd.read_excel(info_path)
        math_ids = sorted(info_df[info_df['Block'].str.contains('B_M', na=False)]['Item ID'].unique().tolist())
        if 'ME72045' in math_ids:
            item_idx = math_ids.index('ME72045')
    sex_idx = TIMSS_BG_COLS.index('ITSEX')
    b_t = m_sparse.b.detach().numpy()[item_idx]
    a_t = float(m_sparse.a.detach().numpy()[item_idx].mean())
    g_t = float(m_sparse.gamma.detach().numpy()[item_idx, sex_idx])  # ITSEX: Girl ~ -1.0, Boy ~ +1.0
    th_vals = np.linspace(-3.5, 3.5, 200)
    p_base = 1.0 / (1.0 + np.exp(-(a_t * th_vals - b_t)))
    p_girls = 1.0 / (1.0 + np.exp(-(a_t * th_vals - b_t + g_t * (-1.0))))
    p_boys = 1.0 / (1.0 + np.exp(-(a_t * th_vals - b_t + g_t * (+1.0))))

    fig, ax = plt.subplots(figsize=(6.4, 4.1))
    ax.plot(th_vals, p_girls, color='#A63A3A', lw=1.8, label=rf'Girls ($x_{{\mathrm{{sex}}}}=-1.0,\, \Delta b={-g_t * (-1.0):+.2f}$)')
    ax.plot(th_vals, p_base, color='#222222', lw=1.5, linestyle='--', label=r'Unmoderated baseline ($\gamma=0$)')
    ax.plot(th_vals, p_boys, color='#2B4C7E', lw=1.8, label=rf'Boys ($x_{{\mathrm{{sex}}}}=+1.0,\, \Delta b={-g_t * (+1.0):+.2f}$)')
    ax.set_xlabel(r'Latent mathematics ability ($\theta$)')
    ax.set_ylabel(r'Probability of correct response $P(Y=1 \mid \theta, \mathbf{X})$')
    ax.grid(True, linestyle='--', alpha=0.35)
    ax.legend(loc='lower right', frameon=False)
    plt.tight_layout()
    save_both(fig, 'fig5_moderated_icc')
    plt.close(fig)
    print('Saved Fig 5 (ME72045).')


if __name__ == '__main__':
    regen_fig1()
    regen_fig3()
    regen_fig6()
    regen_fig2_fig4_fig5()
    inspect_timss_sgp_shrinkage_and_case()
