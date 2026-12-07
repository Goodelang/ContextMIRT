import os
import json
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data_sim_context import generate_context_mirt_data
from model_context_mirt import StandardMIRT, LinearLatentRegressionMIRT, ContextMIRT_SparseDIF, impute_train_median

def _resolve_root():
    return os.environ.get("CONTEXTMIRT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


def run_convergence_simulation(epochs=60, lr=0.005, weight_decay=1e-4, kl_weight=0.01, l1_dif_weight=0.001, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)

    data = generate_context_mirt_data(n_users=2500, n_items=60, n_dims=3, n_bg_features=6, sparse_rate=0.5, theta_corr=0.50, seed=seed)
    X = data["X"]
    responses = data["responses"]
    obs_mask = data["obs_mask"]
    
    # 80/20 train/test split
    n_users = responses.shape[0]
    perm = np.random.permutation(n_users)
    n_train = int(n_users * 0.8)
    tr_idx = perm[:n_train]
    
    train_X = X[tr_idx]
    train_resp = responses[tr_idx]
    train_mask = obs_mask[tr_idx]
    
    scaler = StandardScaler()
    train_X_norm = torch.as_tensor(scaler.fit_transform(train_X.numpy()), dtype=torch.float32)
    
    models = {
        "STD-MIRT": StandardMIRT(60, 3, correlated=True),
        "LLR-MIRT": LinearLatentRegressionMIRT(60, 3, 6, correlated=True),
        "C-MIRT": ContextMIRT_SparseDIF(60, 3, 6, correlated=True)
    }
    
    histories = {m: {"total": [], "bce": [], "kl": []} for m in models}
    
    for m_name, model in models.items():
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        model.train()
        for ep in range(epochs):
            opt.zero_grad()
            if m_name == "STD-MIRT":
                loss, bce, kl = model.compute_loss(train_resp, train_mask, kl_weight=kl_weight)
            elif m_name == "LLR-MIRT":
                loss, bce, kl = model.compute_loss(train_resp, train_mask, train_X_norm, kl_weight=kl_weight)
            else:
                loss, bce, kl = model.compute_loss(train_resp, train_mask, train_X_norm, kl_weight=kl_weight, l1_dif_weight=l1_dif_weight)
            loss.backward()
            opt.step()
            
            histories[m_name]["total"].append(float(loss.item()))
            histories[m_name]["bce"].append(float(bce.item()))
            histories[m_name]["kl"].append(float(kl.item()))
            
    return histories

def run_convergence_empirical(epochs=60, lr=0.005, weight_decay=1e-4, kl_weight=0.01, l1_dif_weight=0.001, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    data_path = os.path.abspath(os.path.join(_resolve_root(), "data", "timss_sgp_context.npz"))
    if not os.path.exists(data_path):
        print(f"File not found: {data_path}")
        return None
        
    data = np.load(data_path)
    Y, Mask, X = data['Y'], data['Mask'], data['X']
    
    n_users, n_items = Y.shape
    n_bg = X.shape[1]
    n_dims = 4
    
    perm = np.random.permutation(n_users)
    n_train = int(n_users * 0.8)
    tr_idx = perm[:n_train]
    
    train_Y = torch.as_tensor(Y[tr_idx], dtype=torch.float32)
    train_Mask = torch.as_tensor(Mask[tr_idx], dtype=torch.float32)
    
    scaler = StandardScaler()
    train_X_norm = torch.as_tensor(scaler.fit_transform(impute_train_median(X[tr_idx])), dtype=torch.float32)
    
    models = {
        "STD-MIRT": StandardMIRT(n_items, n_dims, correlated=True),
        "LLR-MIRT": LinearLatentRegressionMIRT(n_items, n_dims, n_bg, correlated=True),
        "C-MIRT": ContextMIRT_SparseDIF(n_items, n_dims, n_bg, correlated=True)
    }
    
    histories = {m: {"total": [], "bce": [], "kl": []} for m in models}
    
    for m_name, model in models.items():
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        model.train()
        for ep in range(epochs):
            opt.zero_grad()
            if m_name == "STD-MIRT":
                loss, bce, kl = model.compute_loss(train_Y, train_Mask, kl_weight=kl_weight)
            elif m_name == "LLR-MIRT":
                loss, bce, kl = model.compute_loss(train_Y, train_Mask, train_X_norm, kl_weight=kl_weight)
            else:
                loss, bce, kl = model.compute_loss(train_Y, train_Mask, train_X_norm, kl_weight=kl_weight, l1_dif_weight=l1_dif_weight)
            loss.backward()
            opt.step()
            
            histories[m_name]["total"].append(float(loss.item()))
            histories[m_name]["bce"].append(float(bce.item()))
            histories[m_name]["kl"].append(float(kl.item()))
            
    return histories

def plot_convergence_curves(sim_hist, emp_hist, out_fig_path):
    plt.style.use('seaborn-v0_8-paper')
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['DejaVu Sans', 'Helvetica', 'Arial'],
        'mathtext.fontset': 'dejavusans',
        'font.size': 9.5,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.linewidth': 0.8,
        'legend.frameon': False,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
    })
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3), dpi=300)

    colors = {"STD-MIRT": "#666666", "LLR-MIRT": "#2B4C7E", "C-MIRT": "#A63A3A"}
    styles = {"STD-MIRT": "--", "LLR-MIRT": "-.", "C-MIRT": "-"}

    ax1 = axes[0]
    epochs = range(1, len(sim_hist["C-MIRT"]["total"]) + 1)
    for m_name in ["STD-MIRT", "LLR-MIRT", "C-MIRT"]:
        ax1.plot(epochs, sim_hist[m_name]["total"], label=f"{m_name}", color=colors[m_name], linestyle=styles[m_name], linewidth=1.7)
    ax1.axvline(x=45, color="#888888", linestyle=":", linewidth=1.1, label="Stabilization (epoch 45)")
    ax1.set_title("a  Monte Carlo simulation (50% sparsity)", loc="left", fontsize=10.2, fontweight='bold', pad=7)
    ax1.set_xlabel("Epoch", fontsize=10)
    ax1.set_ylabel(r"Training loss ($\beta$-VAE objective)", fontsize=10)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=8.8)

    ax2 = axes[1]
    if emp_hist is not None:
        for m_name in ["STD-MIRT", "LLR-MIRT", "C-MIRT"]:
            ax2.plot(epochs, emp_hist[m_name]["total"], label=f"{m_name}", color=colors[m_name], linestyle=styles[m_name], linewidth=1.7)
    ax2.axvline(x=45, color="#888888", linestyle=":", linewidth=1.1, label="Stabilization (epoch 45)")
    ax2.set_title(r"b  TIMSS 2023 Singapore ($d_{\mathrm{bg}}=99$)", loc="left", fontsize=10.2, fontweight='bold', pad=7)
    ax2.set_xlabel("Epoch", fontsize=10)
    ax2.set_ylabel("")
    ax2.grid(True, linestyle="--", alpha=0.35)
    if emp_hist is not None:
        ax2.legend(loc="upper right", fontsize=8.8)

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_fig_path), exist_ok=True)
    plt.savefig(out_fig_path, dpi=300, bbox_inches='tight')
    pdf_path = os.path.splitext(out_fig_path)[0] + '.pdf'
    plt.savefig(pdf_path, bbox_inches='tight')
    plt.close()
    print(f"Convergence plot saved to: {out_fig_path} and {pdf_path}")

def main():
    print("Running ELBO Convergence Analysis...")
    sim_hist = run_convergence_simulation(epochs=60)
    emp_hist = run_convergence_empirical(epochs=60)
    
    results_dir = os.path.abspath(os.path.join(_resolve_root(), "results"))
    os.makedirs(results_dir, exist_ok=True)
    fig_dir = os.path.join(results_dir, "figures")
    out_fig = os.path.join(fig_dir, "fig_s1_convergence.png")
    out_json = os.path.join(results_dir, "convergence_analysis_results.json")
    
    plot_convergence_curves(sim_hist, emp_hist, out_fig)
    
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"simulation_50pct": sim_hist, "empirical_timss_sgp": emp_hist}, f, indent=4)
        
    print(f"Convergence analysis data saved to: {out_json}")

if __name__ == "__main__":
    main()
