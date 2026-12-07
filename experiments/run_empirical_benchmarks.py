import os
import sys
import json
import time
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr
from scipy.linalg import orthogonal_procrustes
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from model_context_mirt import (
    StandardMIRT,
    LinearLatentRegressionMIRT,
    ContextMIRT_SparseDIF,
    fit_two_stage_pca_lr,
    eval_two_stage_pca_lr,
    impute_train_median,
)


def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)


def orthogonal_procrustes_alignment(A, B):
    R, _ = orthogonal_procrustes(B, A)
    return B @ R


def compute_item_rmsd(responses, obs_mask, probs, theta_est, n_bins=10):
    """Compute weighted mean item-fit RMSD across examinee composite ability deciles."""
    ability_composite = theta_est.mean(axis=1)
    edges = np.quantile(ability_composite, np.linspace(0.0, 1.0, n_bins + 1))
    edges[0] -= 1e-6
    edges[-1] += 1e-6
    bin_ids = np.digitize(ability_composite, edges[1:-1])

    n_items = responses.shape[1]
    item_rmsds = []
    for j in range(n_items):
        obs_j = obs_mask[:, j] == 1
        if obs_j.sum() < 20:
            continue
        sq_diffs = []
        weights = []
        for g in range(n_bins):
            idx = obs_j & (bin_ids == g)
            if idx.sum() >= 5:
                obs_p = responses[idx, j].mean()
                exp_p = probs[idx, j].mean()
                sq_diffs.append((obs_p - exp_p) ** 2)
                weights.append(float(idx.sum()))
        if weights:
            w = np.array(weights)
            w /= w.sum()
            item_rmsds.append(float(np.sqrt(np.sum(w * np.array(sq_diffs)))))
    return float(np.mean(item_rmsds)) if item_rmsds else 0.0


def evaluate_predictive_metrics(y_true, y_prob):
    mask = ~np.isnan(y_true)
    y_t = y_true[mask]
    y_p = np.clip(y_prob[mask], 1e-7, 1.0 - 1e-7)
    auc = float(roc_auc_score(y_t, y_p)) if len(np.unique(y_t)) > 1 else 0.5
    acc = float(accuracy_score(y_t, (y_p >= 0.5).astype(int)))
    bce = float(
        F.binary_cross_entropy(
            torch.as_tensor(y_p, dtype=torch.float32),
            torch.as_tensor(y_t, dtype=torch.float32),
        ).item()
    )
    return {"auc": round(auc, 4), "acc": round(acc, 4), "bce": round(bce, 4)}


def train_and_eval_empirical(
    model_type,
    Y_train,
    Mask_train,
    X_train,
    Y_test,
    Mask_test,
    X_test,
    n_items,
    n_dims,
    n_bg,
    epochs=60,
    lr=0.005,
    weight_decay=1e-4,
    kl_weight=0.01,
    l1_dif_weight=0.001,
    correlated=True,
    mask_prompt=None,
    mask_target=None,
):
    start_time = time.time()
    X_tr_imp, X_te_imp = impute_train_median(X_train, X_test)
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr_imp)
    X_te = scaler.transform(X_te_imp)

    Y_tr_t = torch.as_tensor(Y_train, dtype=torch.float32)
    Mask_tr_t = torch.as_tensor(Mask_train, dtype=torch.float32)
    X_tr_t = torch.as_tensor(X_tr, dtype=torch.float32)

    Y_te_t = torch.as_tensor(Y_test, dtype=torch.float32)
    Mask_te_t = torch.as_tensor(Mask_test, dtype=torch.float32)
    X_te_t = torch.as_tensor(X_te, dtype=torch.float32)

    pca_obj = None
    if model_type == "STD-MIRT":
        model = StandardMIRT(n_items, n_dims, correlated=correlated)
    elif model_type == "PCA-LR":
        model, pca_obj = fit_two_stage_pca_lr(
            Y_tr_t, Mask_tr_t, X_tr_t, n_items, n_dims,
            var_threshold=0.90, epochs_s1=epochs, epochs_s2=epochs,
            lr=lr, weight_decay=weight_decay, kl_weight=kl_weight,
            fit_dif=False, correlated=correlated,
        )
    elif model_type == "LLR-MIRT":
        model = LinearLatentRegressionMIRT(n_items, n_dims, n_bg, correlated=correlated)
    else:
        model = ContextMIRT_SparseDIF(n_items, n_dims, n_bg, correlated=correlated)
        if model_type == "C-MIRT-PriorOnly":
            model.gamma.requires_grad_(False)

    if model_type != "PCA-LR":
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=weight_decay)
        model.train()
        for _ in range(epochs):
            opt.zero_grad()
            if model_type == "STD-MIRT":
                loss, _, _ = model.compute_loss(Y_tr_t, Mask_tr_t, kl_weight=kl_weight)
            elif model_type == "LLR-MIRT":
                loss, _, _ = model.compute_loss(Y_tr_t, Mask_tr_t, X_tr_t, kl_weight=kl_weight)
            else:
                eff_l1 = 0.0 if model_type == "C-MIRT-PriorOnly" else l1_dif_weight
                loss, _, _ = model.compute_loss(
                    Y_tr_t, Mask_tr_t, X_tr_t, kl_weight=kl_weight, l1_dif_weight=eff_l1
                )
            loss.backward()
            opt.step()

    train_time = time.time() - start_time
    model.eval()
    with torch.no_grad():
        if model_type == "STD-MIRT":
            recon_logits, post_mu_te, post_logvar_te, _ = model(Y_te_t, Mask_te_t)
        elif model_type == "PCA-LR":
            recon_logits, post_mu_te, post_logvar_te, _, _, _ = eval_two_stage_pca_lr(
                model, pca_obj, Y_te_t, Mask_te_t, X_te_t
            )
        else:
            recon_logits, post_mu_te, post_logvar_te, _, _, _ = model(Y_te_t, Mask_te_t, X_te_t)
        recon_probs = torch.sigmoid(recon_logits).numpy()
        post_mu_te_np = post_mu_te.numpy()
        post_var_mean = float(torch.exp(post_logvar_te).mean().item())

    test_recon_target = np.where(Mask_test == 1, Y_test, np.nan)
    recon_metrics = evaluate_predictive_metrics(test_recon_target, recon_probs)
    rmsd = compute_item_rmsd(Y_test, Mask_test, np.clip(recon_probs, 1e-7, 1.0 - 1e-7), post_mu_te_np)

    # 60% prompt / 40% target out-of-item prediction
    if mask_prompt is not None and mask_target is not None:
        Mask_prompt = mask_prompt
        Mask_target = mask_target
    else:
        n_te = Y_test.shape[0]
        Mask_prompt = Mask_test.copy()
        Mask_target = np.zeros_like(Mask_test)
        for i in range(n_te):
            obs_idx = np.where(Mask_test[i] == 1)[0]
            if len(obs_idx) >= 4:
                n_target = max(1, int(len(obs_idx) * 0.4))
                target_sub = np.random.choice(obs_idx, size=n_target, replace=False)
                Mask_prompt[i, target_sub] = 0.0
                Mask_target[i, target_sub] = 1.0

    Mask_prompt_t = torch.as_tensor(Mask_prompt, dtype=torch.float32)
    Y_prompt_t = torch.as_tensor(Y_test * Mask_prompt, dtype=torch.float32)
    with torch.no_grad():
        if model_type == "STD-MIRT":
            pred_logits, _, _, _ = model(Y_prompt_t, Mask_prompt_t)
        elif model_type == "PCA-LR":
            pred_logits, _, _, _, _, _ = eval_two_stage_pca_lr(model, pca_obj, Y_prompt_t, Mask_prompt_t, X_te_t)
        else:
            pred_logits, _, _, _, _, _ = model(Y_prompt_t, Mask_prompt_t, X_te_t)
        pred_probs = torch.sigmoid(pred_logits).numpy()

    test_pred_target = np.where(Mask_target == 1, Y_test, np.nan)
    pred_metrics = evaluate_predictive_metrics(test_pred_target, pred_probs)

    metrics = {
        "recon_auc": recon_metrics["auc"],
        "recon_acc": recon_metrics["acc"],
        "recon_bce": recon_metrics["bce"],
        "pred_auc": pred_metrics["auc"],
        "pred_acc": pred_metrics["acc"],
        "pred_bce": pred_metrics["bce"],
        "rmsd": round(rmsd, 4),
        "post_var": round(post_var_mean, 4),
        "time": round(train_time, 4),
    }
    return metrics, model, scaler, pca_obj


def run_split_half(model_type, Y, Mask, X, n_items, n_dims, n_bg,
                   epochs=60, lr=0.005, weight_decay=1e-4, kl_weight=0.01, l1_dif_weight=0.001,
                   correlated=True):
    n_students = Y.shape[0]
    perm = np.random.permutation(n_students)
    half = n_students // 2
    idx1, idx2 = perm[:half], perm[half:]

    _, m1, _, _ = train_and_eval_empirical(
        model_type, Y[idx1], Mask[idx1], X[idx1], Y[idx1], Mask[idx1], X[idx1],
        n_items, n_dims, n_bg, epochs, lr, weight_decay, kl_weight, l1_dif_weight, correlated=correlated
    )
    _, m2, _, _ = train_and_eval_empirical(
        model_type, Y[idx2], Mask[idx2], X[idx2], Y[idx2], Mask[idx2], X[idx2],
        n_items, n_dims, n_bg, epochs, lr, weight_decay, kl_weight, l1_dif_weight, correlated=correlated
    )

    b1, b2 = m1.b.detach().numpy(), m2.b.detach().numpy()
    a1, a2 = m1.a.detach().numpy(), m2.a.detach().numpy()
    r_b = float(pearsonr(b1, b2)[0])
    a2_al = orthogonal_procrustes_alignment(a1, a2)
    r_a = float(pearsonr(a1.flatten(), a2_al.flatten())[0])
    return {"r_b": round(r_b, 4), "r_a_procrustes": round(r_a, 4)}


def compute_attributions_np(model, X_tensor):
    X_req = X_tensor.clone().detach().requires_grad_(True)
    model.eval()
    prior_mu, _ = model.context_encoder(X_req)
    grad_list = []
    for k in range(prior_mu.shape[1]):
        if X_req.grad is not None:
            X_req.grad.zero_()
        prior_mu[:, k].sum().backward(retain_graph=True)
        grad_list.append(X_req.grad.abs().mean(dim=0).detach().cpu().numpy())
    grads = np.mean(grad_list, axis=0)
    return (grads / (grads.sum() + 1e-8)) * 100.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cohorts",
        choices=["all", "timss", "pisa_timing", "pisa_qqq"],
        default="all",
        help="Cohort group to run (default: all).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional output JSON filename inside results/.",
    )
    args = parser.parse_args()

    t0 = time.time()
    data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))
    results_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
    models_dir = os.path.join(results_dir, "models_correlated")
    os.makedirs(models_dir, exist_ok=True)
    default_out = "pisa_qqq_empirical.json" if args.cohorts == "pisa_qqq" else "empirical_results.json"
    out_path = os.path.join(results_dir, args.output or default_out)

    seeds = [42, 100, 200, 300, 400]
    timss_cohorts = [
        ("TIMSS Singapore (99-dim)", "timss_sgp_context.npz", "X", 4),
        ("TIMSS USA (99-dim)", "timss_usa_context.npz", "X", 4),
        ("TIMSS Chile (99-dim)", "timss_chl_context.npz", "X", 4),
    ]
    pisa_timing_cohorts = [
        ("PISA Singapore (Item-RT)", "pisa_sgp_itemrt_context.npz", "X", 4),
        ("PISA USA (Item-RT)", "pisa_usa_itemrt_context.npz", "X", 4),
        ("PISA Chile (Item-RT)", "pisa_chl_itemrt_context.npz", "X", 4),
        ("PISA Singapore (Agg-RT)", "pisa_sgp_itemrt_context.npz", "X_agg", 4),
        ("PISA USA (Agg-RT)", "pisa_usa_itemrt_context.npz", "X_agg", 4),
        ("PISA Chile (Agg-RT)", "pisa_chl_itemrt_context.npz", "X_agg", 4),
    ]
    qqq_cohorts = [
        ("PISA Singapore (STU-QQQ)", "pisa_sgp_qqq_context.npz", "X_qqq", 4),
        ("PISA USA (STU-QQQ)", "pisa_usa_qqq_context.npz", "X_qqq", 4),
        ("PISA Chile (STU-QQQ)", "pisa_chl_qqq_context.npz", "X_qqq", 4),
        ("PISA Singapore (QQQ+Agg-RT)", "pisa_sgp_qqq_context.npz", "X_qqq_rt", 4),
        ("PISA USA (QQQ+Agg-RT)", "pisa_usa_qqq_context.npz", "X_qqq_rt", 4),
        ("PISA Chile (QQQ+Agg-RT)", "pisa_chl_qqq_context.npz", "X_qqq_rt", 4),
    ]

    all_phases = {
        "timss": [(timss_cohorts, ["STD-MIRT", "PCA-LR", "LLR-MIRT", "C-MIRT-PriorOnly", "C-MIRT"])],
        "pisa_timing": [(pisa_timing_cohorts, ["STD-MIRT", "LLR-MIRT", "C-MIRT"])],
        "pisa_qqq": [(qqq_cohorts, ["STD-MIRT", "PCA-LR", "LLR-MIRT", "C-MIRT-PriorOnly", "C-MIRT"])],
    }
    if args.cohorts == "all":
        phases = all_phases["timss"] + all_phases["pisa_timing"] + all_phases["pisa_qqq"]
    else:
        phases = all_phases[args.cohorts]

    all_results = {}

    for target_cohorts, models in phases:
        for cohort_name, fname, x_key, n_dims in target_cohorts:
            fpath = os.path.join(data_dir, fname)
            if not os.path.exists(fpath):
                print(f"Skipping missing {fpath}")
                continue
            d = np.load(fpath)
            Y, Mask, X = d["Y"], d["Mask"], d[x_key]
            pvs = d["bsmmat"] if "bsmmat" in d else (d["pv1math"] if "pv1math" in d else None)
            n_students, n_items = Y.shape
            n_bg = X.shape[1]
            print(f"\nRunning {cohort_name}: n={n_students}, J={n_items}, d_bg={n_bg} (Correlated MIRT)")

            seed_res = {m: [] for m in models}
            corr_mats = {m: [] for m in models}

            for s in seeds:
                set_seed(s)
                perm = np.random.permutation(n_students)
                split = int(n_students * 0.8)
                tr_idx, te_idx = perm[:split], perm[split:]

                Mask_prompt = Mask[te_idx].copy()
                Mask_target = np.zeros_like(Mask[te_idx])
                for i in range(len(te_idx)):
                    obs_idx = np.where(Mask[te_idx][i] == 1)[0]
                    if len(obs_idx) >= 4:
                        n_target = max(1, int(len(obs_idx) * 0.4))
                        target_sub = np.random.choice(obs_idx, size=n_target, replace=False)
                        Mask_prompt[i, target_sub] = 0.0
                        Mask_target[i, target_sub] = 1.0

                for m_name in models:
                    set_seed(s)
                    pred_m, trained_model, scaler, pca_obj = train_and_eval_empirical(
                        m_name, Y[tr_idx], Mask[tr_idx], X[tr_idx],
                        Y[te_idx], Mask[te_idx], X[te_idx],
                        n_items=n_items, n_dims=n_dims, n_bg=n_bg, correlated=True,
                        mask_prompt=Mask_prompt, mask_target=Mask_target,
                    )
                    set_seed(s + 1000)
                    invar_m = run_split_half(
                        m_name, Y, Mask, X, n_items=n_items, n_dims=n_dims, n_bg=n_bg, correlated=True
                    )
                    corr_mats[m_name].append(trained_model.get_prior_correlation_matrix())

                    r_theta = None
                    if pvs is not None and np.std(pvs) > 1e-6:
                        trained_model.eval()
                        with torch.no_grad():
                            Y_te_t = torch.as_tensor(Y[te_idx], dtype=torch.float32)
                            M_te_t = torch.as_tensor(Mask[te_idx], dtype=torch.float32)
                            if m_name == "STD-MIRT":
                                _, post_mu_te, _, _ = trained_model(Y_te_t, M_te_t)
                            else:
                                _, X_te_imp = impute_train_median(X[tr_idx], X[te_idx])
                                X_te_t = torch.as_tensor(scaler.transform(X_te_imp), dtype=torch.float32)
                                if m_name == "PCA-LR":
                                    _, post_mu_te, _, _, _, _ = eval_two_stage_pca_lr(
                                        trained_model, pca_obj, Y_te_t, M_te_t, X_te_t
                                    )
                                else:
                                    _, post_mu_te, _, _, _, _ = trained_model(Y_te_t, M_te_t, X_te_t)
                            mu_np = post_mu_te.numpy()
                        r_vals = [abs(pearsonr(mu_np[:, k], pvs[te_idx])[0]) for k in range(n_dims)]
                        r_theta = round(float(np.max(r_vals)), 4)

                    if s == seeds[-1] and m_name == "C-MIRT" and x_key == "X":
                        tag = fname.replace(".npz", "")
                        torch.save(trained_model.state_dict(), os.path.join(models_dir, f"{tag}_C-MIRT.pt"))

                    seed_res[m_name].append({**pred_m, **invar_m, "r_theta": r_theta})

            cohort_agg = all_results.get(cohort_name, {})
            for m_name in models:
                rlist = seed_res[m_name]
                agg = {}
                for k in rlist[0].keys():
                    vals = [r[k] for r in rlist if r[k] is not None]
                    agg[k] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1))} if vals else None
                agg["mean_corr_matrix"] = np.mean(corr_mats[m_name], axis=0).tolist()
                cohort_agg[m_name] = agg

                rt_str = f"{agg['r_theta']['mean']:.4f}" if agg["r_theta"] else "N/A"
                print(
                    f"  [{m_name:8s}] ReconAUC={agg['recon_auc']['mean']:.4f} | PredAUC={agg['pred_auc']['mean']:.4f} | "
                    f"RMSD={agg['rmsd']['mean']:.4f} | PostVar={agg['post_var']['mean']:.4f} | "
                    f"r(b)={agg['r_b']['mean']:.4f} | r(a')={agg['r_a_procrustes']['mean']:.4f} | r_theta={rt_str} | t={agg['time']['mean']:.2f}s"
                )
            all_results[cohort_name] = cohort_agg

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nCompleted empirical benchmark in {time.time() - t0:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
