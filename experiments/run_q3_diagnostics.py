import os
import json
import numpy as np
import torch
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from sklearn.preprocessing import StandardScaler

import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data_sim_context import generate_context_mirt_data
from model_context_mirt import StandardMIRT, LinearLatentRegressionMIRT, ContextMIRT_SparseDIF

def compute_q3_matrix(responses, obs_mask, predicted_probs):
    """Compute Yen's Q3 local dependence residual correlation matrix."""
    residuals = (responses - predicted_probs) * obs_mask
    n_items = responses.shape[1]
    q3_mat = np.zeros((n_items, n_items))
    
    for j in range(n_items):
        for k in range(j + 1, n_items):
            both_obs = (obs_mask[:, j] == 1) & (obs_mask[:, k] == 1)
            if np.sum(both_obs) >= 30:
                r_val, _ = pearsonr(residuals[both_obs, j], residuals[both_obs, k])
                if not np.isnan(r_val):
                    q3_mat[j, k] = r_val
                    q3_mat[k, j] = r_val
                    
    return q3_mat

def summarize_q3(q3_mat):
    n_items = q3_mat.shape[0]
    iu = np.triu_indices(n_items, k=1)
    upper_vals = q3_mat[iu]
    abs_vals = np.abs(upper_vals)
    
    return {
        "mean_q3": float(np.mean(upper_vals)),
        "mean_abs_q3": float(np.mean(abs_vals)),
        "max_abs_q3": float(np.max(abs_vals)),
        "prop_violating_02": float(np.mean(abs_vals > 0.20))
    }

def run_q3_evaluation(seeds=[42, 100, 200, 300, 400], epochs=60):
    models = ["STD-MIRT", "LLR-MIRT", "C-MIRT"]
    model_summaries = {m: [] for m in models}
    pooled_abs_q3 = {m: [] for m in models}
    
    for s in seeds:
        data = generate_context_mirt_data(n_users=2500, n_items=60, n_dims=3, n_bg_features=6, sparse_rate=0.5, theta_corr=0.50, seed=s)
        X = data["X"]
        responses = data["responses"].numpy()
        obs_mask = data["obs_mask"].numpy()
        
        scaler = StandardScaler()
        X_norm = torch.as_tensor(scaler.fit_transform(X.numpy()), dtype=torch.float32)
        resp_t = torch.as_tensor(responses, dtype=torch.float32)
        mask_t = torch.as_tensor(obs_mask, dtype=torch.float32)
        
        for m_name in models:
            torch.manual_seed(s)
            np.random.seed(s)
            if m_name == "STD-MIRT":
                model = StandardMIRT(60, 3, correlated=True)
            elif m_name == "LLR-MIRT":
                model = LinearLatentRegressionMIRT(60, 3, 6, correlated=True)
            else:
                model = ContextMIRT_SparseDIF(60, 3, 6, correlated=True)
                
            opt = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=1e-4)
            model.train()
            for _ in range(epochs):
                opt.zero_grad()
                if m_name == "STD-MIRT":
                    l, _, _ = model.compute_loss(resp_t, mask_t, kl_weight=0.01)
                elif m_name == "LLR-MIRT":
                    l, _, _ = model.compute_loss(resp_t, mask_t, X_norm, kl_weight=0.01)
                else:
                    l, _, _ = model.compute_loss(resp_t, mask_t, X_norm, kl_weight=0.01, l1_dif_weight=0.001)
                l.backward()
                opt.step()
                
            model.eval()
            with torch.no_grad():
                if m_name == "STD-MIRT":
                    logits, _, _, _ = model(resp_t, mask_t)
                else:
                    logits, _, _, _, _, _ = model(resp_t, mask_t, X_norm)
                probs = torch.sigmoid(logits).numpy()
                
            q3_mat = compute_q3_matrix(responses, obs_mask, probs)
            summary = summarize_q3(q3_mat)
            model_summaries[m_name].append(summary)
            iu = np.triu_indices(q3_mat.shape[0], k=1)
            pooled_abs_q3[m_name].append(np.abs(q3_mat[iu]))
                
    agg = {}
    for m_name in models:
        res = model_summaries[m_name]
        agg[m_name] = {
            "mean_abs_q3": {"mean": float(np.mean([x["mean_abs_q3"] for x in res])), "sd": float(np.std([x["mean_abs_q3"] for x in res]))},
            "max_abs_q3": {"mean": float(np.mean([x["max_abs_q3"] for x in res])), "sd": float(np.std([x["max_abs_q3"] for x in res]))},
            "prop_violating_02": {"mean": float(np.mean([x["prop_violating_02"] for x in res])), "sd": float(np.std([x["prop_violating_02"] for x in res]))}
        }
        pooled_abs_q3[m_name] = np.concatenate(pooled_abs_q3[m_name])
        print(f"[{m_name:10s}] | Mean |Q3|: {agg[m_name]['mean_abs_q3']['mean']:.4f}({agg[m_name]['mean_abs_q3']['sd']:.4f}) | Max |Q3|: {agg[m_name]['max_abs_q3']['mean']:.4f} | % > 0.20: {agg[m_name]['prop_violating_02']['mean']:.2%}")
        
    return agg, pooled_abs_q3

def plot_q3_diagnostics(agg_results, pooled_abs_q3, out_fig_path):
    plt.style.use('seaborn-v0_8-paper')
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['DejaVu Sans', 'Helvetica', 'Arial'],
        'mathtext.fontset': 'dejavusans',
        'font.size': 9.5,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.linewidth': 0.8,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2), gridspec_kw={'width_ratios': [1.65, 1.0]}, dpi=300)

    models = ["STD-MIRT", "LLR-MIRT", "C-MIRT"]
    colors = {"STD-MIRT": "#758296", "LLR-MIRT": "#D97706", "C-MIRT": "#1B5B97"}
    styles = {"STD-MIRT": "--", "LLR-MIRT": "-.", "C-MIRT": "-"}

    for m_name in models:
        vals = np.sort(pooled_abs_q3[m_name])
        ecdf = np.arange(1, len(vals) + 1) / len(vals)
        mean_val = agg_results[m_name]["mean_abs_q3"]["mean"]
        ax1.plot(vals, ecdf, label=f"{m_name} (mean $|Q_3|$ = {mean_val:.4f})",
                 color=colors[m_name], linestyle=styles[m_name], linewidth=2.0)

    ax1.axvline(0.20, color="#C53030", linestyle=":", linewidth=1.3, label=r"Yen's $|Q_3| = 0.20$ threshold")
    ax1.set_xlim(0.0, 0.28)
    ax1.set_ylim(0.0, 1.03)
    ax1.set_xlabel(r"Absolute Residual Pair Correlation $|Q_3|$ (5-Seed Pooled)", fontsize=9.8)
    ax1.set_ylabel("Empirical Cumulative Distribution (ECDF)", fontsize=9.8)
    ax1.set_title(r"(a) ECDF of Item-Pair Local Dependence $|Q_3|$", fontsize=10.5, fontweight='bold', pad=8)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.5)

    rates_pct = [agg_results[m]["prop_violating_02"]["mean"] * 100.0 for m in models]
    bars = ax2.bar(models, rates_pct, color=[colors[m] for m in models], width=0.52)
    for bar, val in zip(bars, rates_pct):
        ax2.text(bar.get_x() + bar.get_width() / 2.0, val + 0.018, f"{val:.2f}%",
                 ha="center", va="bottom", fontsize=9.2, fontweight='bold')
    ax2.set_ylim(0.0, max(rates_pct) * 1.45)
    ax2.set_ylabel(r"Severe Local Dependence ($|Q_3| > 0.20$, %)", fontsize=9.8)
    ax2.set_title("(b) Tail Exceedance Rate (5-Seed)", fontsize=10.5, fontweight='bold', pad=8)

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_fig_path), exist_ok=True)
    plt.savefig(out_fig_path, dpi=300, bbox_inches='tight')
    pdf_path = os.path.splitext(out_fig_path)[0] + '.pdf'
    plt.savefig(pdf_path, bbox_inches='tight')
    plt.close()
    print(f"Saved Q3 ECDF + exceedance figure to: {out_fig_path} and {pdf_path}")

def main():
    print("Running Yen's Q3 Local Independence Diagnostics across 5 seeds...")
    agg_results, pooled_abs_q3 = run_q3_evaluation()

    root_dir = os.environ.get("CONTEXTMIRT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    results_dir = os.path.abspath(os.path.join(root_dir, "results"))
    os.makedirs(results_dir, exist_ok=True)
    out_fig = os.path.join(results_dir, "figures", "fig_s2_q3_residuals.png")
    out_json = os.path.join(results_dir, "q3_diagnostic_results.json")
    
    plot_q3_diagnostics(agg_results, pooled_abs_q3, out_fig)
    
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(agg_results, f, indent=4)
    print(f"Saved Q3 results to: {out_json}")

if __name__ == "__main__":
    main()
