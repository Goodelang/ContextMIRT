import os
import json
import numpy as np
import torch
from scipy.special import expit
from scipy.stats import pearsonr
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.preprocessing import StandardScaler

import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from model_context_mirt import StandardMIRT, LinearLatentRegressionMIRT, ContextMIRT_SparseDIF
from experiments.run_simulations import similarity_procrustes, compute_item_rmsd

def generate_custom_dgp_data(n_users=2500, n_items=60, n_dims=3, n_bg_features=6, sparse_rate=0.5, dif_ratio=0.15, nonlinearity="tanh", theta_corr=0.50, seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    rho = 0.3
    Sigma_X = np.full((n_bg_features, n_bg_features), rho, dtype=np.float32)
    np.fill_diagonal(Sigma_X, 1.0)
    L = np.linalg.cholesky(Sigma_X)
    
    Z = np.random.randn(n_users, n_bg_features).astype(np.float32)
    X = np.matmul(Z, L.T)
    
    W_sim = np.array([
        [0.55,  0.30,  0.35],
        [0.40,  0.60,  0.20],
        [0.25,  0.40,  0.50],
        [0.20,  0.15,  0.25],
        [0.15,  0.20,  0.15],
        [0.00,  0.00,  0.00]
    ], dtype=np.float32)

    R_theta = np.full((n_dims, n_dims), theta_corr, dtype=np.float32)
    np.fill_diagonal(R_theta, 1.0)
    L_theta = np.linalg.cholesky(R_theta)
    residual = 0.5 * np.matmul(np.random.randn(n_users, n_dims).astype(np.float32), L_theta.T)
    linear_pred = np.matmul(X, W_sim)
    
    if nonlinearity == "tanh":
        true_theta = 1.5 * np.tanh(linear_pred) + residual
    elif nonlinearity == "relu":
        true_theta = 1.5 * np.maximum(0, linear_pred - 0.2) + residual
    elif nonlinearity == "sigmoid":
        true_theta = 3.0 * (expit(linear_pred) - 0.5) + residual
    elif nonlinearity == "step":
        true_theta = 1.2 * np.sign(linear_pred) + residual
    else:
        true_theta = linear_pred + residual
        
    a = np.random.uniform(0.5, 2.0, size=(n_items, n_dims)).astype(np.float32)
    b = np.random.uniform(-2.0, 2.0, size=(n_items,)).astype(np.float32)
    
    Gamma_DIF = np.zeros((n_items, n_bg_features), dtype=np.float32)
    n_dif_items = int(n_items * dif_ratio)
    if n_dif_items > 0:
        dif_item_indices = np.random.choice(n_items, size=n_dif_items, replace=False)
        for item_idx in dif_item_indices:
            feat_idx = np.random.choice(n_bg_features - 1)
            Gamma_DIF[item_idx, feat_idx] = np.random.choice([-0.8, -0.5, 0.5, 0.8])
            
    logits = np.matmul(true_theta, a.T) - b + np.matmul(X, Gamma_DIF.T)
    prob = expit(np.clip(logits, -35.0, 35.0))
    responses = (np.random.rand(n_users, n_items) < prob).astype(np.float32)
    obs_mask = (np.random.rand(n_users, n_items) > sparse_rate).astype(np.float32)
    
    return {
        "X": torch.as_tensor(X),
        "true_theta": torch.as_tensor(true_theta),
        "responses": torch.as_tensor(responses),
        "obs_mask": torch.as_tensor(obs_mask)
    }

def run_dgp_benchmark(nonlinearities=["tanh", "relu", "sigmoid", "step"], seeds=[42, 100, 200, 300, 400], epochs=60):
    all_dgp_results = {}
    
    for dgp_type in nonlinearities:
        print(f"Evaluating DGP Non-Linearity: {dgp_type.upper()}")
        models = ["STD-MIRT", "LLR-MIRT", "C-MIRT"]
        if dgp_type == "relu":
            models = models + ["C-MIRT (ELU)", "C-MIRT (GELU)"]
        dgp_res = {m: [] for m in models}
        
        for s in seeds:
            data = generate_custom_dgp_data(nonlinearity=dgp_type, seed=s)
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
            
            for m_name in models:
                if m_name == "STD-MIRT":
                    model = StandardMIRT(60, 3, correlated=True)
                elif m_name == "LLR-MIRT":
                    model = LinearLatentRegressionMIRT(60, 3, 6, correlated=True)
                elif m_name == "C-MIRT (ELU)":
                    model = ContextMIRT_SparseDIF(60, 3, 6, correlated=True, prior_activation="elu")
                elif m_name == "C-MIRT (GELU)":
                    model = ContextMIRT_SparseDIF(60, 3, 6, correlated=True, prior_activation="gelu")
                else:
                    model = ContextMIRT_SparseDIF(60, 3, 6, correlated=True, prior_activation="tanh")
                    
                opt = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=1e-4)
                model.train()
                for _ in range(epochs):
                    opt.zero_grad()
                    if m_name == "STD-MIRT":
                        l, _, _ = model.compute_loss(train_resp, train_mask, kl_weight=0.01)
                    elif m_name == "LLR-MIRT":
                        l, _, _ = model.compute_loss(train_resp, train_mask, train_X_norm, kl_weight=0.01)
                    else:
                        l, _, _ = model.compute_loss(train_resp, train_mask, train_X_norm, kl_weight=0.01, l1_dif_weight=0.001)
                    l.backward()
                    opt.step()
                    
                model.eval()
                with torch.no_grad():
                    test_resp_t = torch.as_tensor(test_resp, dtype=torch.float32)
                    test_mask_t = torch.as_tensor(test_mask, dtype=torch.float32)
                    if m_name == "STD-MIRT":
                        logits, post_mu, _, _ = model(test_resp_t, test_mask_t)
                    else:
                        logits, post_mu, _, _, _, _ = model(test_resp_t, test_mask_t, test_X_norm)
                    probs = np.clip(torch.sigmoid(logits).numpy(), 1e-7, 1.0 - 1e-7)
                    post_mu_np = post_mu.numpy()
                    
                unobs_mask = (1.0 - test_mask).astype(bool)
                auc = roc_auc_score(test_resp[unobs_mask], probs[unobs_mask])
                acc = accuracy_score(test_resp[unobs_mask], (probs[unobs_mask] > 0.5).astype(int))
                
                aligned_mu, _, _, _, _ = similarity_procrustes(test_theta, post_mu_np)
                r_theta = np.mean([pearsonr(aligned_mu[:, k], test_theta[:, k])[0] for k in range(3)])
                rmsd = compute_item_rmsd(test_resp, test_mask, probs, aligned_mu)
                
                dgp_res[m_name].append({"auc": float(auc), "acc": float(acc), "r_theta": float(r_theta), "rmsd": float(rmsd)})
                
        # Aggregate
        agg_dgp = {}
        for m_name in models:
            m_res = dgp_res[m_name]
            agg_dgp[m_name] = {
                "auc": {"mean": float(np.mean([x["auc"] for x in m_res])), "sd": float(np.std([x["auc"] for x in m_res]))},
                "acc": {"mean": float(np.mean([x["acc"] for x in m_res])), "sd": float(np.std([x["acc"] for x in m_res]))},
                "r_theta_proc": {"mean": float(np.mean([x["r_theta"] for x in m_res])), "sd": float(np.std([x["r_theta"] for x in m_res]))},
                "rmsd": {"mean": float(np.mean([x["rmsd"] for x in m_res])), "sd": float(np.std([x["rmsd"] for x in m_res]))},
            }
            p_auc = f"{agg_dgp[m_name]['auc']['mean']:.4f}({agg_dgp[m_name]['auc']['sd']:.4f})"
            p_acc = f"{agg_dgp[m_name]['acc']['mean']:.2%}"
            p_rt  = f"{agg_dgp[m_name]['r_theta_proc']['mean']:.4f}({agg_dgp[m_name]['r_theta_proc']['sd']:.4f})"
            p_rmsd = f"{agg_dgp[m_name]['rmsd']['mean']:.4f}"
            print(f"  [{m_name:10s}] AUC: {p_auc} | ACC: {p_acc} | RMSD: {p_rmsd} | r_theta(proc): {p_rt}")
            
        all_dgp_results[dgp_type] = agg_dgp
        
    return all_dgp_results

def main():
    results = run_dgp_benchmark()
    root_dir = os.environ.get("CONTEXTMIRT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    results_dir = os.path.abspath(os.path.join(root_dir, "results"))
    os.makedirs(results_dir, exist_ok=True)
    out_json = os.path.join(results_dir, "alternative_dgp_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)
    print(f"\nSaved alternative DGP benchmark results to: {out_json}")

if __name__ == "__main__":
    main()
