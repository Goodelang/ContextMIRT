import os
import json
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.preprocessing import StandardScaler
from scipy.stats import pearsonr

import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data_sim_context import generate_context_mirt_data
from model_context_mirt import ContextMIRT_SparseDIF
from experiments.run_simulations import similarity_procrustes, compute_item_rmsd

def run_beta_sensitivity(betas=[0.0001, 0.001, 0.01, 0.05, 0.1, 1.0], seeds=[42, 100, 200, 300, 400], sparsity=0.5, epochs=60):
    all_results = {}
    
    for beta in betas:
        print(f"\nEvaluating beta = {beta} across {len(seeds)} seeds...")
        seed_metrics = []
        
        for s in seeds:
            torch.manual_seed(s)
            np.random.seed(s)
            
            data = generate_context_mirt_data(n_users=2500, n_items=60, n_dims=3, n_bg_features=6, sparse_rate=sparsity, theta_corr=0.50, seed=s)
            X = data["X"]
            true_theta = data["true_theta"].numpy()
            responses = data["responses"]
            obs_mask = data["obs_mask"]
            
            n_users = responses.shape[0]
            perm = np.random.permutation(n_users)
            n_train = int(n_users * 0.8)
            tr_idx, te_idx = perm[:n_train], perm[n_train:]
            
            train_X = X[tr_idx]
            test_X = X[te_idx]
            train_resp = responses[tr_idx]
            test_resp = responses[te_idx].numpy()
            train_mask = obs_mask[tr_idx]
            test_mask = obs_mask[te_idx].numpy()
            test_theta = true_theta[te_idx]
            
            scaler = StandardScaler()
            train_X_norm = torch.as_tensor(scaler.fit_transform(train_X.numpy()), dtype=torch.float32)
            test_X_norm = torch.as_tensor(scaler.transform(test_X.numpy()), dtype=torch.float32)
            
            model = ContextMIRT_SparseDIF(60, 3, 6, correlated=True)
            opt = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=1e-4)
            model.train()
            for _ in range(epochs):
                opt.zero_grad()
                loss, _, _ = model.compute_loss(train_resp, train_mask, train_X_norm, kl_weight=beta, l1_dif_weight=0.001)
                loss.backward()
                opt.step()
                
            model.eval()
            with torch.no_grad():
                test_resp_t = torch.as_tensor(test_resp, dtype=torch.float32)
                test_mask_t = torch.as_tensor(test_mask, dtype=torch.float32)
                logits, post_mu, post_logvar, _, _, _ = model(test_resp_t, test_mask_t, test_X_norm)
                probs = np.clip(torch.sigmoid(logits).numpy(), 1e-7, 1.0 - 1e-7)
                post_mu_np = post_mu.numpy()
                post_var_np = torch.exp(post_logvar).numpy()
                
            # Alignment & metrics on unobserved items
            unobs_mask = (1.0 - test_mask).astype(bool)
            auc = roc_auc_score(test_resp[unobs_mask], probs[unobs_mask])
            acc = accuracy_score(test_resp[unobs_mask], (probs[unobs_mask] > 0.5).astype(int))
            
            aligned_mu, _, _, _, _ = similarity_procrustes(test_theta, post_mu_np)
            r_theta = np.mean([pearsonr(aligned_mu[:, k], test_theta[:, k])[0] for k in range(3)])
            theta_rmse = float(np.sqrt(np.mean((aligned_mu - test_theta) ** 2)))
            rmsd = compute_item_rmsd(test_resp, test_mask, probs, aligned_mu)
            mean_post_var = float(np.mean(post_var_np))
            
            seed_metrics.append({
                "auc": float(auc),
                "acc": float(acc),
                "r_theta_proc": float(r_theta),
                "theta_rmse": theta_rmse,
                "rmsd": float(rmsd),
                "mean_post_var": mean_post_var
            })
            
        agg = {
            "auc": {"mean": float(np.mean([m["auc"] for m in seed_metrics])), "sd": float(np.std([m["auc"] for m in seed_metrics]))},
            "acc": {"mean": float(np.mean([m["acc"] for m in seed_metrics])), "sd": float(np.std([m["acc"] for m in seed_metrics]))},
            "r_theta_proc": {"mean": float(np.mean([m["r_theta_proc"] for m in seed_metrics])), "sd": float(np.std([m["r_theta_proc"] for m in seed_metrics]))},
            "theta_rmse": {"mean": float(np.mean([m["theta_rmse"] for m in seed_metrics])), "sd": float(np.std([m["theta_rmse"] for m in seed_metrics]))},
            "rmsd": {"mean": float(np.mean([m["rmsd"] for m in seed_metrics])), "sd": float(np.std([m["rmsd"] for m in seed_metrics]))},
            "mean_post_var": {"mean": float(np.mean([m["mean_post_var"] for m in seed_metrics])), "sd": float(np.std([m["mean_post_var"] for m in seed_metrics]))}
        }
        all_results[str(beta)] = agg
        print(f"  beta={beta:6.4f} | AUC: {agg['auc']['mean']:.4f}({agg['auc']['sd']:.4f}) | RMSD: {agg['rmsd']['mean']:.4f} | r_theta: {agg['r_theta_proc']['mean']:.4f}({agg['r_theta_proc']['sd']:.4f}) | PostVar: {agg['mean_post_var']['mean']:.4f}")
        
    return all_results

def plot_beta_sensitivity_figure(all_results, fig_dir):
    import matplotlib.pyplot as plt

    plt.style.use('seaborn-v0_8-paper')
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['DejaVu Sans', 'Helvetica', 'Arial'],
        'mathtext.fontset': 'dejavusans',
        'font.size': 9.5,
        'axes.labelsize': 10,
        'axes.spines.top': False,
        'axes.linewidth': 0.8,
        'xtick.labelsize': 8.5,
        'ytick.labelsize': 8.5,
        'legend.fontsize': 8.5,
        'legend.frameon': False,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
    })
    betas = sorted(float(k) for k in all_results.keys())
    auc_m = [all_results[str(b)]["auc"]["mean"] for b in betas]
    auc_s = [all_results[str(b)]["auc"]["sd"] for b in betas]
    r_m = [all_results[str(b)]["r_theta_proc"]["mean"] for b in betas]
    r_s = [all_results[str(b)]["r_theta_proc"]["sd"] for b in betas]
    v_m = [all_results[str(b)]["mean_post_var"]["mean"] for b in betas]
    v_s = [all_results[str(b)]["mean_post_var"]["sd"] for b in betas]

    fig, ax1 = plt.subplots(figsize=(7.6, 4.4))
    l1 = ax1.errorbar(betas, auc_m, yerr=auc_s, fmt='-o', markersize=5, color='#2F7A6D', lw=1.7, capsize=3, label='Predict AUC (left)')
    l2 = ax1.errorbar(betas, r_m, yerr=r_s, fmt='-s', markersize=5, color='#2B4C7E', lw=1.7, capsize=3, label=r'Latent recovery $\bar{r}_\theta^{(proc)}$ (left)')
    ax1.set_xscale('log')
    ax1.set_xlabel(r'Prior regularization weight $\beta$ (log scale)')
    ax1.set_ylabel('Predictive and recovery metrics', color='#1A1A1A')
    ax1.set_ylim(0.84, 0.965)
    ax1.grid(True, linestyle='--', alpha=0.35)

    ax2 = ax1.twinx()
    ax2.spines['top'].set_visible(False)
    l3 = ax2.errorbar(betas, v_m, yerr=v_s, fmt='-^', markersize=5, color='#C47B2B', lw=1.7, capsize=3, label=r'Posterior dispersion $\bar{\sigma}_q^2$ (right)')
    ax2.set_ylabel(r'Mean posterior dispersion ($\bar{\sigma}_q^2$)', color='#C47B2B')
    ax2.tick_params(axis='y', labelcolor='#C47B2B')
    ax2.set_ylim(0, 0.80)

    ax1.axvline(0.01, color='#A63A3A', linestyle=':', lw=1.6, alpha=0.9)
    ax1.text(0.0125, 0.847, r'Operating point ($\beta = 0.01$)', color='#A63A3A', fontweight='bold', fontsize=8.8)
    ax1.axvspan(0.00008, 0.002, color='#888888', alpha=0.09)
    ax1.text(0.00012, 0.922, 'Variance collapse\nzone', fontsize=8.0, color='#555555', fontstyle='italic')

    lines = [l1, l2, l3]
    ax1.legend(
        lines, [ln.get_label() for ln in lines],
        bbox_to_anchor=(0.5, 1.02), loc='lower center', ncol=3, frameon=False, fontsize=8.2,
    )
    plt.tight_layout()
    os.makedirs(fig_dir, exist_ok=True)
    plt.savefig(os.path.join(fig_dir, 'fig_s3_beta_sensitivity.png'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(fig_dir, 'fig_s3_beta_sensitivity.pdf'), dpi=300, bbox_inches='tight')
    plt.close()


def main():
    results = run_beta_sensitivity()
    root_dir = os.environ.get("CONTEXTMIRT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    results_dir = os.path.abspath(os.path.join(root_dir, "results"))
    os.makedirs(results_dir, exist_ok=True)
    out_json = os.path.join(results_dir, "beta_sensitivity_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)
    plot_beta_sensitivity_figure(results, os.path.join(results_dir, "figures"))
    print(f"\nSaved beta sensitivity results to: {out_json}")

if __name__ == "__main__":
    main()
