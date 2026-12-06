import os
import sys
import json
import time
import argparse
import numpy as np
import torch
from scipy.stats import pearsonr, wilcoxon, t as t_dist
from scipy.linalg import orthogonal_procrustes
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data_sim_context import (
    generate_context_mirt_data,
    generate_highdim_subgroup_data,
    generate_endogenous_rt_data,
)
from model_context_mirt import (
    StandardMIRT,
    StandardMIRT_SparseDIF,
    LinearLatentRegressionMIRT,
    LinearLR_SparseDIF,
    ContextMIRT_SparseDIF,
    fit_two_stage_pca_lr,
    eval_two_stage_pca_lr,
)


def similarity_procrustes(target, source):
    """
    Similarity Procrustes linking: resolve translation, isotropic scale, and orthogonal
    rotation indeterminacy so target ~= scale * (source - s_mean) @ R + t_mean.
    """
    t_mean = target.mean(axis=0, keepdims=True)
    s_mean = source.mean(axis=0, keepdims=True)
    T = target - t_mean
    S = source - s_mean
    R, _ = orthogonal_procrustes(S, T)
    S_rot = S @ R
    scale = float(np.sum(T * S_rot) / (np.sum(S_rot ** 2) + 1e-12))
    scale = max(scale, 1e-6)
    aligned = scale * S_rot + t_mean
    return aligned, scale, R, s_mean, t_mean


def procrustes_align_with_transform(target, source):
    """Find orthogonal rotation R minimizing ||target - source @ R||_F (for loadings A)."""
    R, _ = orthogonal_procrustes(source, target)
    return source @ R, R


def linear_scale_match(est_b, true_b):
    """Compute correlation and affine-matched RMSE for item difficulty parameters."""
    r = float(pearsonr(est_b, true_b)[0])
    # Fit linear alignment (scale/shift indeterminacy)
    slope, intercept = np.polyfit(est_b, true_b, 1)
    aligned = slope * est_b + intercept
    rmse = float(np.sqrt(np.mean((aligned - true_b) ** 2)))
    return r, rmse


def procrustes_a_metrics(est_a, true_a):
    """Compute correlation and RMSE for discrimination matrix after Procrustes rotation."""
    aligned_a, _ = procrustes_align_with_transform(true_a, est_a)
    r = float(pearsonr(aligned_a.flatten(), true_a.flatten())[0])
    # Optimal scalar rescaling along rotation for scale indeterminacy comparison
    num = np.sum(aligned_a * true_a)
    den = np.sum(aligned_a ** 2) + 1e-8
    c = max(1e-3, float(num / den))
    rmse = float(np.sqrt(np.mean((c * aligned_a - true_a) ** 2)))
    return r, rmse


def compute_item_rmsd(responses, obs_mask, probs, theta_est, n_bins=10):
    """
    Compute mean item-fit Root Mean Squared Deviation (RMSD) across examinee ability bins,
    following standard large-scale assessment item fit practice.
    """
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


def compute_dif_metrics(est_gamma, true_gamma, th_stage1=0.05, th_stage2=0.15):
    """Compute Precision, TPR (Recall), FPR, F1, and RMSE for Stage 1 and Stage 2."""
    est = est_gamma
    true = true_gamma.numpy() if hasattr(true_gamma, 'numpy') else true_gamma
    true_pos = (np.abs(true) > 1e-6).flatten()
    true_neg = ~true_pos

    out = {"rmse": float(np.sqrt(np.mean((est - true) ** 2)))}
    for tag, th in [("s1", th_stage1), ("s2", th_stage2)]:
        pred_pos = (np.abs(est) > th).flatten()
        tp = float(np.sum(true_pos & pred_pos))
        fp = float(np.sum(true_neg & pred_pos))
        fn = float(np.sum(true_pos & ~pred_pos))
        tn = float(np.sum(true_neg & ~pred_pos))
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        f1 = (2 * precision * tpr / (precision + tpr)) if (precision + tpr) > 0 else 0.0
        out[tag] = {"precision": precision, "tpr": tpr, "fpr": fpr, "f1": f1}
    return out


def train_model(model_type, train_resp, train_mask, train_X, n_items, n_dims, n_bg,
                epochs=60, lr=0.005, weight_decay=1e-4, kl_weight=0.01, l1_dif_weight=0.001,
                correlated=True, n_hidden_layers=2, freeze_gamma=False, adaptive_prox_dif=False):
    t0 = time.time()
    if model_type == "PCA-LR":
        model, pca = fit_two_stage_pca_lr(
            train_resp, train_mask, train_X, n_items, n_dims,
            var_threshold=0.90, epochs_s1=epochs, epochs_s2=epochs,
            lr=lr, weight_decay=weight_decay, kl_weight=kl_weight,
            fit_dif=False, correlated=correlated,
        )
        return (model, pca), time.time() - t0
    elif model_type == "PCA-LR+DIF":
        model, pca = fit_two_stage_pca_lr(
            train_resp, train_mask, train_X, n_items, n_dims,
            var_threshold=0.90, epochs_s1=epochs, epochs_s2=epochs,
            lr=lr, weight_decay=weight_decay, kl_weight=kl_weight,
            fit_dif=True, l1_dif_weight=l1_dif_weight, correlated=correlated,
        )
        return (model, pca), time.time() - t0

    if model_type == "STD-MIRT":
        model = StandardMIRT(n_items, n_dims, correlated=correlated)
    elif model_type == "STD-MIRT+DIF":
        model = StandardMIRT_SparseDIF(n_items, n_dims, n_bg, correlated=correlated)
    elif model_type == "LLR-MIRT":
        model = LinearLatentRegressionMIRT(n_items, n_dims, n_bg, correlated=correlated)
    elif model_type == "LLR-MIRT+DIF":
        model = LinearLR_SparseDIF(n_items, n_dims, n_bg, correlated=correlated)
    else:
        model = ContextMIRT_SparseDIF(
            n_items, n_dims, n_bg, correlated=correlated, n_hidden_layers=n_hidden_layers
        )
        if freeze_gamma:
            model.gamma.requires_grad_(False)

    if adaptive_prox_dif and not freeze_gamma and hasattr(model, "gamma"):
        other_params = [p for n, p in model.named_parameters() if n != "gamma" and p.requires_grad]
        opt_main = torch.optim.AdamW(other_params, lr=lr, weight_decay=weight_decay)
        opt_g = torch.optim.Adam([model.gamma], lr=0.025)
        sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=epochs, eta_min=0.0005)
        model.train()
        w_ada = None
        half_ep = epochs // 2
        for ep in range(epochs):
            opt_main.zero_grad()
            opt_g.zero_grad()
            if ep == half_ep:
                with torch.no_grad():
                    g0 = model.gamma.abs()
                    w_ada = 1.0 / (g0 + 0.02) ** 2.0
                    w_ada = (w_ada / torch.median(w_ada)).clamp(min=0.01, max=30.0)
            cur_lam = 0.05 if ep < half_ep else 0.25
            loss, _, _ = model.compute_loss(
                train_resp, train_mask, train_X,
                kl_weight=kl_weight, l1_dif_weight=cur_lam, adaptive_weights=w_ada,
            )
            loss.backward()
            opt_main.step()
            opt_g.step()
            sched_g.step()
            if ep % 5 == 4:
                with torch.no_grad():
                    model.gamma.sub_(torch.median(model.gamma, dim=0, keepdim=True).values)
            if ep >= half_ep:
                with torch.no_grad():
                    thr = opt_g.param_groups[0]["lr"] * 4.0 * w_ada
                    model.gamma.copy_(torch.sign(model.gamma) * torch.relu(model.gamma.abs() - thr))
        model.eval()
        return model, time.time() - t0

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=weight_decay)
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        if model_type == "STD-MIRT":
            loss, _, _ = model.compute_loss(train_resp, train_mask, kl_weight=kl_weight)
        elif model_type == "STD-MIRT+DIF":
            loss, _, _ = model.compute_loss(train_resp, train_mask, train_X, kl_weight=kl_weight, l1_dif_weight=l1_dif_weight)
        elif model_type == "LLR-MIRT":
            loss, _, _ = model.compute_loss(train_resp, train_mask, train_X, kl_weight=kl_weight)
        elif model_type == "LLR-MIRT+DIF":
            loss, _, _ = model.compute_loss(train_resp, train_mask, train_X, kl_weight=kl_weight, l1_dif_weight=l1_dif_weight)
        else:
            loss, _, _ = model.compute_loss(
                train_resp, train_mask, train_X, kl_weight=kl_weight, l1_dif_weight=l1_dif_weight
            )
        loss.backward()
        opt.step()
    model.eval()
    return model, time.time() - t0


def forward_eval(model_type, trained, resp, mask, X):
    with torch.no_grad():
        if model_type in ("PCA-LR", "PCA-LR+DIF"):
            s2_model, pca = trained
            logits, post_mu, _, _, _, _ = eval_two_stage_pca_lr(s2_model, pca, resp, mask, X)
            return logits, post_mu, s2_model, pca
        if model_type == "STD-MIRT":
            logits, post_mu, _, _ = trained(resp, mask)
        elif model_type == "STD-MIRT+DIF":
            logits, post_mu, _, _ = trained(resp, mask, X)
        else:
            logits, post_mu, _, _, _, _ = trained(resp, mask, X)
        return logits, post_mu, trained, None


def summarize_list(vals):
    arr = np.array(vals, dtype=np.float64)
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    se = sd / np.sqrt(len(arr)) if len(arr) > 1 else 0.0
    ci95 = [float(mean - 1.96 * se), float(mean + 1.96 * se)]
    return {"mean": mean, "sd": sd, "ci95": ci95}


def run_experiment_a(seeds, sparse_rates=(0.30, 0.50, 0.70, 0.85)):
    """Experiment A: Correlated MIRT sparsity benchmark + split-half + DIF TPR/FPR."""
    print("\nRunning Experiment A: Correlated MIRT Sparsity Benchmark (20 Seeds)")
    results = {}
    exp_models = ["STD-MIRT", "LLR-MIRT", "C-MIRT", "C-MIRT-AdapProx"]
    for rate in sparse_rates:
        rate_key = f"{rate:.0%}"
        per_model = {m: [] for m in exp_models}
        dif_records = []
        dif_adap_records = []

        for s in seeds:
            data = generate_context_mirt_data(
                n_users=2500, n_items=60, n_dims=3, n_bg_features=6,
                sparse_rate=rate, dif_ratio=0.15, theta_corr=0.5, seed=s,
            )
            X = data["X"]
            true_theta = data["true_theta"]
            true_a = data["a"].numpy()
            true_b = data["b"].numpy()
            true_corr = data["true_theta_corr"].numpy()
            responses = data["responses"]
            obs_mask = data["obs_mask"]

            n_users, n_items = responses.shape
            n_dims, n_bg = 3, 6

            np.random.seed(s)
            perm = np.random.permutation(n_users)
            n_tr = int(n_users * 0.8)
            tr_idx, te_idx = perm[:n_tr], perm[n_tr:]

            scaler = StandardScaler()
            tr_X = torch.as_tensor(scaler.fit_transform(X[tr_idx].numpy()), dtype=torch.float32)
            te_X = torch.as_tensor(scaler.transform(X[te_idx].numpy()), dtype=torch.float32)
            tr_resp, te_resp = responses[tr_idx], responses[te_idx]
            tr_mask, te_mask = obs_mask[tr_idx], obs_mask[te_idx]
            te_theta_np = true_theta[te_idx].numpy()
            te_resp_np = te_resp.numpy()
            te_mask_np = te_mask.numpy()
            unobs = (1.0 - te_mask_np).astype(bool)

            # Split-half index
            sh_perm = np.random.permutation(n_users)
            half = n_users // 2
            sh_A, sh_B = sh_perm[:half], sh_perm[half:]

            for m_name in exp_models:
                is_adap = (m_name == "C-MIRT-AdapProx")
                base_type = "C-MIRT" if is_adap else m_name
                torch.manual_seed(s)
                np.random.seed(s)
                model, train_sec = train_model(
                    base_type, tr_resp, tr_mask, tr_X, n_items, n_dims, n_bg,
                    correlated=True, adaptive_prox_dif=is_adap,
                )
                with torch.no_grad():
                    if base_type == "STD-MIRT":
                        logits, post_mu, _, _ = model(te_resp, te_mask)
                    else:
                        logits, post_mu, _, _, _, _ = model(te_resp, te_mask, te_X)
                    probs = np.clip(torch.sigmoid(logits).numpy(), 1e-7, 1.0 - 1e-7)
                    post_mu_np = post_mu.numpy()

                # Align theta via Similarity Procrustes (translation, scale, orthogonal rotation)
                aligned_mu, _, _, _, _ = similarity_procrustes(te_theta_np, post_mu_np)
                r_theta = float(np.mean([pearsonr(aligned_mu[:, d], te_theta_np[:, d])[0] for d in range(n_dims)]))
                theta_rmse = float(np.sqrt(np.mean((aligned_mu - te_theta_np) ** 2)))

                est_a = model.a.detach().numpy()
                est_b = model.b.detach().numpy()
                r_b_true, b_rmse = linear_scale_match(est_b, true_b)
                r_a_true, a_rmse = procrustes_a_metrics(est_a, true_a)

                # Prior correlation matrix recovery RMSE (off-diagonal)
                est_corr = model.get_prior_correlation_matrix()
                iu = np.triu_indices(n_dims, k=1)
                corr_rmse = float(np.sqrt(np.mean((est_corr[iu] - true_corr[iu]) ** 2)))

                auc = float(roc_auc_score(te_resp_np[unobs], probs[unobs]))
                rmsd = compute_item_rmsd(te_resp_np, te_mask_np, probs, aligned_mu)

                # Split-half recovery
                torch.manual_seed(s + 1000)
                scA, scB = StandardScaler(), StandardScaler()
                XA = torch.as_tensor(scA.fit_transform(X[sh_A].numpy()), dtype=torch.float32)
                XB = torch.as_tensor(scB.fit_transform(X[sh_B].numpy()), dtype=torch.float32)
                mA, _ = train_model(base_type, responses[sh_A], obs_mask[sh_A], XA, n_items, n_dims, n_bg, correlated=True, adaptive_prox_dif=is_adap)
                mB, _ = train_model(base_type, responses[sh_B], obs_mask[sh_B], XB, n_items, n_dims, n_bg, correlated=True, adaptive_prox_dif=is_adap)
                r_b_sh = float(pearsonr(mA.b.detach().numpy(), mB.b.detach().numpy())[0])
                aB_al, _ = procrustes_align_with_transform(mA.a.detach().numpy(), mB.a.detach().numpy())
                r_a_sh = float(pearsonr(mA.a.detach().numpy().flatten(), aB_al.flatten())[0])

                per_model[m_name].append({
                    "r_theta": r_theta,
                    "theta_rmse": theta_rmse,
                    "b_rmse": b_rmse,
                    "a_rmse": a_rmse,
                    "r_a_true": r_a_true,
                    "corr_rmse": corr_rmse,
                    "rmsd": rmsd,
                    "pred_auc": auc,
                    "r_b_sh": r_b_sh,
                    "r_a_sh": r_a_sh,
                    "time": train_sec,
                })

                if m_name == "C-MIRT":
                    dif_m = compute_dif_metrics(model.gamma.detach().numpy(), data["Gamma_DIF"])
                    dif_records.append(dif_m)
                elif m_name == "C-MIRT-AdapProx":
                    dif_m = compute_dif_metrics(model.gamma.detach().numpy(), data["Gamma_DIF"])
                    dif_adap_records.append(dif_m)

        # Aggregate metrics + Wilcoxon paired tests (C-MIRT vs STD-MIRT and vs LLR-MIRT)
        rate_summary = {}
        metrics_keys = list(per_model["C-MIRT"][0].keys())
        for m_name in exp_models:
            rate_summary[m_name] = {k: summarize_list([x[k] for x in per_model[m_name]]) for k in metrics_keys}

        # Paired tests
        tests = {}
        for k in ["r_theta", "theta_rmse", "b_rmse", "a_rmse", "rmsd", "pred_auc"]:
            c_vals = [x[k] for x in per_model["C-MIRT"]]
            s_vals = [x[k] for x in per_model["STD-MIRT"]]
            l_vals = [x[k] for x in per_model["LLR-MIRT"]]
            _, p_vs_std = wilcoxon(c_vals, s_vals)
            _, p_vs_llr = wilcoxon(c_vals, l_vals)
            tests[k] = {"p_vs_std": float(p_vs_std), "p_vs_llr": float(p_vs_llr)}
        rate_summary["wilcoxon"] = tests

        # DIF aggregation
        def _agg_dif(recs):
            out_d = {"rmse": summarize_list([d["rmse"] for d in recs])}
            for tag in ["s1", "s2"]:
                out_d[tag] = {
                    mk: summarize_list([d[tag][mk] for d in recs])
                    for mk in ["precision", "tpr", "fpr", "f1"]
                }
            return out_d

        dif_summary = _agg_dif(dif_records)
        dif_adap_summary = _agg_dif(dif_adap_records)
        rate_summary["dif"] = dif_summary
        rate_summary["dif_adaptive_prox"] = dif_adap_summary
        results[rate_key] = rate_summary

        cm = rate_summary["C-MIRT"]
        lm = rate_summary["LLR-MIRT"]
        print(
            f"  [{rate_key}] C-MIRT AUC={cm['pred_auc']['mean']:.4f} (LLR {lm['pred_auc']['mean']:.4f}) | "
            f"theta_RMSE={cm['theta_rmse']['mean']:.4f} | RMSD={cm['rmsd']['mean']:.4f} | "
            f"UnifDIF S1_FPR={dif_summary['s1']['fpr']['mean']:.3f}, S2_TPR={dif_summary['s2']['tpr']['mean']:.3f} | "
            f"AdapDIF S1_FPR={dif_adap_summary['s1']['fpr']['mean']:.3f}, S2_TPR={dif_adap_summary['s2']['tpr']['mean']:.3f}, RMSE={dif_adap_summary['rmse']['mean']:.4f}"
        )
    return results


def _subgroup_stats(theta_1d, group_arr, values):
    out = {}
    for g in values:
        sub = theta_1d[group_arr == g]
        out[int(g)] = {
            "mean": float(np.mean(sub)),
            "p10": float(np.quantile(sub, 0.10)),
            "p90": float(np.quantile(sub, 0.90)),
            "var": float(np.var(sub, ddof=1)),
        }
    return out


def _rubin_combine(pv_list_of_stats):
    """Apply Rubin's rules across M plausible value draws with finite-M t critical value."""
    M = len(pv_list_of_stats)
    q_bar = float(np.mean([s["est"] for s in pv_list_of_stats]))
    u_bar = float(np.mean([s["se"] ** 2 for s in pv_list_of_stats]))
    b_var = float(np.var([s["est"] for s in pv_list_of_stats], ddof=1)) if M > 1 else 0.0
    total_var = u_bar + (1.0 + 1.0 / M) * b_var
    total_se = float(np.sqrt(max(total_var, 1e-12)))
    if M > 1 and b_var > 1e-12:
        r_m = ((1.0 + 1.0 / M) * b_var) / max(u_bar, 1e-12)
        df_m = (M - 1) * (1.0 + 1.0 / r_m) ** 2
        t_crit = float(t_dist.ppf(0.975, min(df_m, 1e6)))
    else:
        t_crit = 1.96
    return q_bar, total_se, u_bar, b_var, t_crit


def _stat_with_bootstrap_se(vals, stat_fn, n_boot=100, rng=None):
    est = float(stat_fn(vals))
    if rng is None:
        rng = np.random.default_rng(0)
    if stat_fn == np.mean:
        se = float(np.std(vals, ddof=1) / np.sqrt(len(vals)))
    else:
        boots = [stat_fn(rng.choice(vals, size=len(vals), replace=True)) for _ in range(n_boot)]
        se = float(np.std(boots, ddof=1))
    return {"est": est, "se": se}


def _eval_rubin_pv(eval_model, pca_obj, te_resp, te_mask, te_X, scale_f, R_mat, s_mean, t_mean,
                   est_dim0, te_group, te_ses, true_bin_stats, true_ses_stats, draw_counts=(5, 20), seed=0,
                   conditional=False, te_theta_np=None):
    if pca_obj is not None:
        X_in = torch.as_tensor(pca_obj.transform(te_X.detach().cpu().numpy().astype(np.float64)).astype(np.float32), dtype=torch.float32)
    else:
        X_in = te_X
    max_draws = max(draw_counts)
    if conditional:
        pvs_raw, theta_map_np, _ = eval_model.sample_conditional_plausible_values(
            te_resp, te_mask, X_in, n_draws=max_draws, seed=seed
        )
        aligned_map, c_sc, R_m, s_m, t_m = similarity_procrustes(te_theta_np, theta_map_np)
        pvs_aligned = c_sc * np.matmul(pvs_raw - s_m, R_m) + t_m
        point_dim0 = aligned_map[:, 0]
    else:
        pvs_raw = eval_model.sample_plausible_values(te_resp, te_mask, X_in, n_draws=max_draws, seed=seed)
        pvs_aligned = scale_f * np.matmul(pvs_raw - s_mean, R_mat) + t_mean
        point_dim0 = est_dim0
    rng = np.random.default_rng(seed + 500)
    stat_fns = {
        "mean": np.mean,
        "p10": lambda z: np.quantile(z, 0.10),
        "p90": lambda z: np.quantile(z, 0.90),
    }

    # Precompute draw-level stats up to max_draws once
    out_by_m = {}
    precomp = {}
    for sk, fn in stat_fns.items():
        for g_idx, (g_arr, g_vals, t_stats) in enumerate([
            (te_group, [-1, 1], true_bin_stats),
            (te_ses, [0, 1, 2], true_ses_stats),
        ]):
            for gv in g_vals:
                mask_g = (g_arr == gv)
                true_val = t_stats[int(gv)][sk]
                eap_res = _stat_with_bootstrap_se(point_dim0[mask_g], fn, n_boot=80, rng=rng)
                eap_hit = float(abs(eap_res["est"] - true_val) <= 1.96 * eap_res["se"])
                draw_stats = [
                    _stat_with_bootstrap_se(pvs_aligned[m_idx, mask_g, 0], fn, n_boot=80, rng=rng)
                    for m_idx in range(max_draws)
                ]
                precomp[(sk, g_idx, int(gv))] = (true_val, eap_res, eap_hit, draw_stats)

    for m_cnt in draw_counts:
        recs = {"eap_cov_mean": [], "pv_cov_mean": [], "eap_cov_p10": [], "pv_cov_p10": [],
                "eap_cov_p90": [], "pv_cov_p90": [], "between_var_ratio": [],
                "eap_se_mean": [], "pv_se_mean": [],
                "eap_abs_bias_mean": [], "eap_abs_bias_p10": [], "eap_abs_bias_p90": [],
                "pv_abs_bias_mean": [], "pv_abs_bias_p10": [], "pv_abs_bias_p90": []}
        for (sk, _, _), (true_val, eap_res, eap_hit, draw_stats) in precomp.items():
            q_bar, total_se, _, b_var, t_crit = _rubin_combine(draw_stats[:m_cnt])
            pv_hit = float(abs(q_bar - true_val) <= t_crit * total_se)
            recs[f"eap_cov_{sk}"].append(eap_hit)
            recs[f"pv_cov_{sk}"].append(pv_hit)
            recs[f"eap_abs_bias_{sk}"].append(float(abs(eap_res["est"] - true_val)))
            recs[f"pv_abs_bias_{sk}"].append(float(abs(q_bar - true_val)))
            if sk == "mean":
                recs["eap_se_mean"].append(eap_res["se"])
                recs["pv_se_mean"].append(total_se)
                recs["between_var_ratio"].append(
                    float(((1.0 + 1.0 / m_cnt) * b_var) / (total_se ** 2))
                )
        out_by_m[m_cnt] = recs
    return out_by_m


def _run_experiment_b_single(seeds, n_bg_features=50, sparse_rate=0.50, draw_counts=(5, 20)):
    print(f"\nRunning Experiment B (d_bg={n_bg_features}, {int(sparse_rate * 100)}% sparsity): Subgroup Recovery and Plausible Values (20 Seeds)")
    models = ["STD-MIRT", "PCA-LR", "LLR-MIRT", "C-MIRT"]
    pv_models = ["PCA-LR", "C-MIRT", "C-MIRT-CondPV"]
    sub_errors = {m: {"mean": [], "p10": [], "p90": []} for m in models}
    sub_abs_bias = {m: {"mean": [], "p10": [], "p90": []} for m in models}
    pv_cov_by_m = {
        m_cnt: {
            m: {"eap_cov_mean": [], "pv_cov_mean": [], "eap_cov_p10": [], "pv_cov_p10": [],
                "eap_cov_p90": [], "pv_cov_p90": [], "between_var_ratio": [],
                "eap_se_mean": [], "pv_se_mean": [],
                "eap_abs_bias_mean": [], "eap_abs_bias_p10": [], "eap_abs_bias_p90": [],
                "pv_abs_bias_mean": [], "pv_abs_bias_p10": [], "pv_abs_bias_p90": []}
            for m in pv_models
        }
        for m_cnt in draw_counts
    }
    overall_metrics = {m: {"r_theta": [], "theta_rmse": [], "pred_auc": [], "rmsd": [], "time": []} for m in models}

    for s in seeds:
        data = generate_highdim_subgroup_data(
            n_users=2500, n_items=60, n_dims=3, n_bg_features=n_bg_features,
            sparse_rate=sparse_rate, dif_ratio=0.15, theta_corr=0.5, seed=s,
        )
        X = data["X"]
        true_theta = data["true_theta"]
        responses = data["responses"]
        obs_mask = data["obs_mask"]
        group_bin = data["group_bin"].numpy()
        ses_tier = data["ses_tier"].numpy()

        n_users, n_items = responses.shape
        np.random.seed(s)
        perm = np.random.permutation(n_users)
        n_tr = int(n_users * 0.8)
        tr_idx, te_idx = perm[:n_tr], perm[n_tr:]

        scaler = StandardScaler()
        tr_X = torch.as_tensor(scaler.fit_transform(X[tr_idx].numpy()), dtype=torch.float32)
        te_X = torch.as_tensor(scaler.transform(X[te_idx].numpy()), dtype=torch.float32)
        tr_resp, te_resp = responses[tr_idx], responses[te_idx]
        tr_mask, te_mask = obs_mask[tr_idx], obs_mask[te_idx]
        te_theta_np = true_theta[te_idx].numpy()
        te_resp_np = te_resp.numpy()
        te_mask_np = te_mask.numpy()
        unobs = (1.0 - te_mask_np).astype(bool)

        te_group = group_bin[te_idx]
        te_ses = ses_tier[te_idx]

        true_dim0 = te_theta_np[:, 0]
        true_bin_stats = _subgroup_stats(true_dim0, te_group, [-1, 1])
        true_ses_stats = _subgroup_stats(true_dim0, te_ses, [0, 1, 2])

        for m_name in models:
            torch.manual_seed(s)
            np.random.seed(s)
            trained, train_sec = train_model(
                m_name, tr_resp, tr_mask, tr_X, n_items, 3, n_bg_features, correlated=True
            )
            logits, post_mu, eval_model, pca_obj = forward_eval(m_name, trained, te_resp, te_mask, te_X)
            probs = np.clip(torch.sigmoid(logits).numpy(), 1e-7, 1.0 - 1e-7)
            post_mu_np = post_mu.numpy()

            aligned_mu, scale_f, R_mat, s_mean, t_mean = similarity_procrustes(te_theta_np, post_mu_np)
            r_theta = float(np.mean([pearsonr(aligned_mu[:, d], te_theta_np[:, d])[0] for d in range(3)]))
            theta_rmse = float(np.sqrt(np.mean((aligned_mu - te_theta_np) ** 2)))
            auc = float(roc_auc_score(te_resp_np[unobs], probs[unobs]))
            rmsd = compute_item_rmsd(te_resp_np, te_mask_np, probs, aligned_mu)

            overall_metrics[m_name]["r_theta"].append(r_theta)
            overall_metrics[m_name]["theta_rmse"].append(theta_rmse)
            overall_metrics[m_name]["pred_auc"].append(auc)
            overall_metrics[m_name]["rmsd"].append(rmsd)
            overall_metrics[m_name]["time"].append(train_sec)

            est_dim0 = aligned_mu[:, 0]
            est_bin_stats = _subgroup_stats(est_dim0, te_group, [-1, 1])
            est_ses_stats = _subgroup_stats(est_dim0, te_ses, [0, 1, 2])

            for stat_k in ["mean", "p10", "p90"]:
                errs = []
                for g in [-1, 1]:
                    errs.append(est_bin_stats[g][stat_k] - true_bin_stats[g][stat_k])
                for g in [0, 1, 2]:
                    errs.append(est_ses_stats[g][stat_k] - true_ses_stats[g][stat_k])
                sub_errors[m_name][stat_k].append(float(np.sqrt(np.mean(np.square(errs)))))
                sub_abs_bias[m_name][stat_k].append(float(np.mean(np.abs(errs))))

            if m_name in ("PCA-LR", "C-MIRT"):
                recs_by_m = _eval_rubin_pv(
                    eval_model, pca_obj, te_resp, te_mask, te_X,
                    scale_f, R_mat, s_mean, t_mean,
                    est_dim0, te_group, te_ses, true_bin_stats, true_ses_stats, draw_counts=draw_counts, seed=s,
                )
                for m_cnt in draw_counts:
                    for k in pv_cov_by_m[m_cnt][m_name]:
                        if "abs_bias_" in k:
                            pv_cov_by_m[m_cnt][m_name][k].append(float(np.mean(recs_by_m[m_cnt][k])))
                        else:
                            pv_cov_by_m[m_cnt][m_name][k].extend(recs_by_m[m_cnt][k])

            if m_name == "C-MIRT":
                cond_recs = _eval_rubin_pv(
                    eval_model, None, te_resp, te_mask, te_X,
                    scale_f, R_mat, s_mean, t_mean,
                    est_dim0, te_group, te_ses, true_bin_stats, true_ses_stats,
                    draw_counts=draw_counts, seed=s, conditional=True, te_theta_np=te_theta_np,
                )
                for m_cnt in draw_counts:
                    for k in pv_cov_by_m[m_cnt]["C-MIRT-CondPV"]:
                        if "abs_bias_" in k:
                            pv_cov_by_m[m_cnt]["C-MIRT-CondPV"][k].append(float(np.mean(cond_recs[m_cnt][k])))
                        else:
                            pv_cov_by_m[m_cnt]["C-MIRT-CondPV"][k].extend(cond_recs[m_cnt][k])

    summary = {
        "n_bg_features": n_bg_features,
        "sparse_rate": sparse_rate,
        "overall": {
            m: {k: summarize_list(overall_metrics[m][k]) for k in overall_metrics[m]}
            for m in models
        },
        "subgroup_rmse": {
            m: {k: summarize_list(sub_errors[m][k]) for k in ["mean", "p10", "p90"]}
            for m in models
        },
        "subgroup_abs_bias": {
            m: {k: summarize_list(sub_abs_bias[m][k]) for k in ["mean", "p10", "p90"]}
            for m in models
        },
        "plausible_values": {k: summarize_list(v) for k, v in pv_cov_by_m[5]["C-MIRT"].items()},
        "plausible_values_by_model": {
            m: {k: summarize_list(v) for k, v in pv_cov_by_m[5][m].items()}
            for m in pv_models
        },
        "plausible_values_20_by_model": {
            m: {k: summarize_list(v) for k, v in pv_cov_by_m[20][m].items()}
            for m in pv_models
        },
    }
    for m in models:
        sr = summary["subgroup_rmse"][m]
        ov = summary["overall"][m]
        print(
            f"  [{m:8s}] Mean={sr['mean']['mean']:.4f}, P10={sr['p10']['mean']:.4f}, "
            f"P90={sr['p90']['mean']:.4f} | th_RMSE={ov['theta_rmse']['mean']:.4f} | "
            f"RMSD={ov['rmsd']['mean']:.4f} | AUC={ov['pred_auc']['mean']:.4f} | t={ov['time']['mean']:.2f}s"
        )
    for m_cnt, label in [(5, "plausible_values_by_model"), (20, "plausible_values_20_by_model")]:
        for m in pv_models:
            pv = summary[label][m]
            print(
                f"  [{m_cnt:2d}-PV {m:13s}] Bias(Pt->PV): M={pv['eap_abs_bias_mean']['mean']:.4f}({pv['eap_abs_bias_mean']['sd']:.4f})->{pv['pv_abs_bias_mean']['mean']:.4f}({pv['pv_abs_bias_mean']['sd']:.4f}) | "
                f"P10={pv['eap_abs_bias_p10']['mean']:.4f}({pv['eap_abs_bias_p10']['sd']:.4f})->{pv['pv_abs_bias_p10']['mean']:.4f}({pv['pv_abs_bias_p10']['sd']:.4f}) | "
                f"P90={pv['eap_abs_bias_p90']['mean']:.4f}({pv['eap_abs_bias_p90']['sd']:.4f})->{pv['pv_abs_bias_p90']['mean']:.4f}({pv['pv_abs_bias_p90']['sd']:.4f}) | "
                f"Cov: M={pv['pv_cov_mean']['mean']:.1%} P10={pv['pv_cov_p10']['mean']:.1%} P90={pv['pv_cov_p90']['mean']:.1%} | SE={pv['pv_se_mean']['mean']:.4f} | Share={pv['between_var_ratio']['mean']:.2%}"
            )
    return summary


def run_experiment_b(seeds, draw_counts=(5, 20)):
    return {
        "d_bg_50": _run_experiment_b_single(seeds, n_bg_features=50, sparse_rate=0.50, draw_counts=draw_counts),
        "d_bg_200": _run_experiment_b_single(seeds, n_bg_features=200, sparse_rate=0.50, draw_counts=draw_counts),
        "d_bg_50_sparse85": _run_experiment_b_single(seeds, n_bg_features=50, sparse_rate=0.85, draw_counts=draw_counts),
    }


def run_experiment_c(seeds):
    print("\nRunning Experiment C: Endogenous Response-Time Confounding (Mild vs Strong, 20 Seeds)")
    out = {}
    for regime in ["mild", "strong"]:
        res = {
            "Exogenous_Only": [],
            "With_Endogenous_RT_Joint": [],
            "With_Endogenous_RT_NoDIF": [],
        }
        for s in seeds:
            data = generate_endogenous_rt_data(
                n_users=2500, n_items=60, n_dims=3, n_bg_features=6,
                theta_effect_on_rt=0.6, rt_effect_on_y=0.4, sparse_rate=0.5,
                theta_corr=0.5, regime=regime, seed=s,
            )
            responses = data["responses"]
            obs_mask = data["obs_mask"]
            true_theta = data["true_theta"]
            true_a = data["a"].numpy()
            true_b = data["b"].numpy()

            n_users, n_items = responses.shape
            np.random.seed(s)
            perm = np.random.permutation(n_users)
            n_tr = int(n_users * 0.8)
            tr_idx, te_idx = perm[:n_tr], perm[n_tr:]
            tr_resp, te_resp = responses[tr_idx], responses[te_idx]
            tr_mask, te_mask = obs_mask[tr_idx], obs_mask[te_idx]
            te_theta_np = true_theta[te_idx].numpy()
            te_resp_np = te_resp.numpy()
            te_mask_np = te_mask.numpy()
            unobs = (1.0 - te_mask_np).astype(bool)

            specs = [
                ("Exogenous_Only", data["X_exo"], False),
                ("With_Endogenous_RT_Joint", data["X_with_rt"], False),
                ("With_Endogenous_RT_NoDIF", data["X_with_rt"], True),
            ]
            for key, X_full, freeze_gamma in specs:
                scaler = StandardScaler()
                tr_X = torch.as_tensor(scaler.fit_transform(X_full[tr_idx].numpy()), dtype=torch.float32)
                te_X = torch.as_tensor(scaler.transform(X_full[te_idx].numpy()), dtype=torch.float32)

                torch.manual_seed(s)
                np.random.seed(s)
                model, _ = train_model(
                    "C-MIRT", tr_resp, tr_mask, tr_X, n_items, 3, X_full.shape[1],
                    correlated=True, freeze_gamma=freeze_gamma,
                )
                with torch.no_grad():
                    logits, post_mu, _, _, _, _ = model(te_resp, te_mask, te_X)
                    probs = np.clip(torch.sigmoid(logits).numpy(), 1e-7, 1.0 - 1e-7)
                    post_mu_np = post_mu.numpy()

                aligned_mu_c, _, _, _, _ = similarity_procrustes(te_theta_np, post_mu_np)
                res[key].append({
                    "r_theta": float(np.mean([pearsonr(aligned_mu_c[:, d], te_theta_np[:, d])[0] for d in range(3)])),
                    "theta_rmse": float(np.sqrt(np.mean((aligned_mu_c - te_theta_np) ** 2))),
                    "b_rmse": linear_scale_match(model.b.detach().numpy(), true_b)[1],
                    "a_rmse": procrustes_a_metrics(model.a.detach().numpy(), true_a)[1],
                    "rmsd": compute_item_rmsd(te_resp_np, te_mask_np, probs, aligned_mu_c),
                    "pred_auc": float(roc_auc_score(te_resp_np[unobs], probs[unobs])),
                })

        summary = {
            key: {k: summarize_list([x[k] for x in res[key]]) for k in res[key][0]}
            for key in res
        }
        out[regime] = summary
        print(f"  Regime={regime}:")
        for key in ["Exogenous_Only", "With_Endogenous_RT_Joint", "With_Endogenous_RT_NoDIF"]:
            sd = summary[key]
            print(
                f"    [{key:24s}] theta_RMSE={sd['theta_rmse']['mean']:.4f} | "
                f"b_RMSE={sd['b_rmse']['mean']:.4f} | a_RMSE={sd['a_rmse']['mean']:.4f} | "
                f"RMSD={sd['rmsd']['mean']:.4f} | AUC={sd['pred_auc']['mean']:.4f}"
            )
    return out


def run_experiment_d(seeds):
    print("\nRunning Experiment D: Context Encoder Depth Sensitivity (20 Seeds)")
    summary = {}
    for depth in [1, 2, 3]:
        recs = []
        for s in seeds:
            data = generate_context_mirt_data(
                n_users=2500, n_items=60, n_dims=3, n_bg_features=6,
                sparse_rate=0.50, dif_ratio=0.15, theta_corr=0.5, seed=s,
            )
            X, true_theta, responses, obs_mask = data["X"], data["true_theta"], data["responses"], data["obs_mask"]
            true_a, true_b = data["a"].numpy(), data["b"].numpy()
            n_users = responses.shape[0]
            n_items = responses.shape[1]

            np.random.seed(s)
            perm = np.random.permutation(n_users)
            n_tr = int(n_users * 0.8)
            tr_idx, te_idx = perm[:n_tr], perm[n_tr:]

            scaler = StandardScaler()
            tr_X = torch.as_tensor(scaler.fit_transform(X[tr_idx].numpy()), dtype=torch.float32)
            te_X = torch.as_tensor(scaler.transform(X[te_idx].numpy()), dtype=torch.float32)
            tr_resp, te_resp = responses[tr_idx], responses[te_idx]
            tr_mask, te_mask = obs_mask[tr_idx], obs_mask[te_idx]
            te_theta_np = true_theta[te_idx].numpy()
            te_resp_np = te_resp.numpy()
            te_mask_np = te_mask.numpy()
            unobs = (1.0 - te_mask_np).astype(bool)

            torch.manual_seed(s)
            np.random.seed(s)
            model, _ = train_model(
                "C-MIRT", tr_resp, tr_mask, tr_X, n_items, 3, 6,
                correlated=True, n_hidden_layers=depth
            )
            with torch.no_grad():
                logits, post_mu, _, _, _, _ = model(te_resp, te_mask, te_X)
                probs = np.clip(torch.sigmoid(logits).numpy(), 1e-7, 1.0 - 1e-7)
                aligned_mu_d, _, _, _, _ = similarity_procrustes(te_theta_np, post_mu.numpy())

            recs.append({
                "theta_rmse": float(np.sqrt(np.mean((aligned_mu_d - te_theta_np) ** 2))),
                "b_rmse": linear_scale_match(model.b.detach().numpy(), true_b)[1],
                "a_rmse": procrustes_a_metrics(model.a.detach().numpy(), true_a)[1],
                "rmsd": compute_item_rmsd(te_resp_np, te_mask_np, probs, aligned_mu_d),
                "pred_auc": float(roc_auc_score(te_resp_np[unobs], probs[unobs])),
            })
        summary[f"layers_{depth}"] = {k: summarize_list([x[k] for x in recs]) for k in recs[0]}
        sd = summary[f"layers_{depth}"]
        print(
            f"  [Depth={depth}] AUC={sd['pred_auc']['mean']:.4f} | "
            f"theta_RMSE={sd['theta_rmse']['mean']:.4f} | b_RMSE={sd['b_rmse']['mean']:.4f} | RMSD={sd['rmsd']['mean']:.4f}"
        )
    return summary


def run_experiment_e(seeds):
    """Compare DIF estimation across decoupled vs. joint model complexity settings (20 seeds)."""
    print("\nRunning Experiment E: DIF Traceability and Reliability Comparison (20 Seeds)")
    models = ["STD-MIRT+DIF", "LLR-MIRT+DIF", "PCA-LR+DIF", "C-MIRT", "C-MIRT-AdapProx"]
    per_model = {m: [] for m in models}

    for s in seeds:
        data = generate_context_mirt_data(
            n_users=2500, n_items=60, n_dims=3, n_bg_features=6,
            sparse_rate=0.50, dif_ratio=0.15, theta_corr=0.5, seed=s,
        )
        X, true_theta, responses, obs_mask = data["X"], data["true_theta"], data["responses"], data["obs_mask"]
        true_a, true_b = data["a"].numpy(), data["b"].numpy()
        true_gamma_np = data["Gamma_DIF"].numpy()
        n_users, n_items = responses.shape
        n_dims, n_bg = 3, 6

        np.random.seed(s)
        perm = np.random.permutation(n_users)
        n_tr = int(n_users * 0.8)
        tr_idx, te_idx = perm[:n_tr], perm[n_tr:]

        scaler = StandardScaler()
        tr_X = torch.as_tensor(scaler.fit_transform(X[tr_idx].numpy()), dtype=torch.float32)
        te_X = torch.as_tensor(scaler.transform(X[te_idx].numpy()), dtype=torch.float32)
        tr_resp, te_resp = responses[tr_idx], responses[te_idx]
        tr_mask, te_mask = obs_mask[tr_idx], obs_mask[te_idx]
        te_theta_np = true_theta[te_idx].numpy()
        te_resp_np, te_mask_np = te_resp.numpy(), te_mask.numpy()
        unobs = (1.0 - te_mask_np).astype(bool)

        sh_perm = np.random.permutation(n_users)
        half = n_users // 2
        sh_A, sh_B = sh_perm[:half], sh_perm[half:]
        scA, scB = StandardScaler(), StandardScaler()
        XA = torch.as_tensor(scA.fit_transform(X[sh_A].numpy()), dtype=torch.float32)
        XB = torch.as_tensor(scB.fit_transform(X[sh_B].numpy()), dtype=torch.float32)

        for m_name in models:
            is_adap = (m_name == "C-MIRT-AdapProx")
            base_type = "C-MIRT" if is_adap else m_name
            torch.manual_seed(s)
            np.random.seed(s)
            trained, train_sec = train_model(
                base_type, tr_resp, tr_mask, tr_X, n_items, n_dims, n_bg,
                correlated=True, adaptive_prox_dif=is_adap,
            )
            logits, post_mu, eval_model, _ = forward_eval(base_type, trained, te_resp, te_mask, te_X)
            probs = np.clip(torch.sigmoid(logits).numpy(), 1e-7, 1.0 - 1e-7)
            aligned_mu, _, _, _, _ = similarity_procrustes(te_theta_np, post_mu.numpy())

            est_gamma = eval_model.gamma.detach().numpy()
            dif_m = compute_dif_metrics(est_gamma, data["Gamma_DIF"])
            dif_corr = float(pearsonr(est_gamma.flatten(), true_gamma_np.flatten())[0])

            # Split-half DIF coefficient stability
            torch.manual_seed(s + 1000)
            trA, _ = train_model(base_type, responses[sh_A], obs_mask[sh_A], XA, n_items, n_dims, n_bg, correlated=True, adaptive_prox_dif=is_adap)
            trB, _ = train_model(base_type, responses[sh_B], obs_mask[sh_B], XB, n_items, n_dims, n_bg, correlated=True, adaptive_prox_dif=is_adap)
            mA = trA[0] if isinstance(trA, tuple) else trA
            mB = trB[0] if isinstance(trB, tuple) else trB
            dif_sh_corr = float(pearsonr(mA.gamma.detach().numpy().flatten(), mB.gamma.detach().numpy().flatten())[0])

            per_model[m_name].append({
                "dif_rmse": dif_m["rmse"],
                "dif_corr": dif_corr,
                "dif_sh_corr": dif_sh_corr,
                "s1_fpr": dif_m["s1"]["fpr"],
                "s2_precision": dif_m["s2"]["precision"],
                "s2_tpr": dif_m["s2"]["tpr"],
                "s2_fpr": dif_m["s2"]["fpr"],
                "s2_f1": dif_m["s2"]["f1"],
                "theta_rmse": float(np.sqrt(np.mean((aligned_mu - te_theta_np) ** 2))),
                "b_rmse": linear_scale_match(eval_model.b.detach().numpy(), true_b)[1],
                "a_rmse": procrustes_a_metrics(eval_model.a.detach().numpy(), true_a)[1],
                "rmsd": compute_item_rmsd(te_resp_np, te_mask_np, probs, aligned_mu),
                "pred_auc": float(roc_auc_score(te_resp_np[unobs], probs[unobs])),
                "time": train_sec,
            })

    summary = {
        m_name: {k: summarize_list([x[k] for x in per_model[m_name]]) for k in per_model[m_name][0]}
        for m_name in models
    }
    for m_name in models:
        sm = summary[m_name]
        print(
            f"  [{m_name:16s}] DIF_RMSE={sm['dif_rmse']['mean']:.4f} | r(Gamma)={sm['dif_corr']['mean']:.4f} | "
            f"r_sh={sm['dif_sh_corr']['mean']:.4f} | Prec={sm['s2_precision']['mean']:.3f} | "
            f"TPR={sm['s2_tpr']['mean']:.3f} | FPR={sm['s2_fpr']['mean']:.4f} | "
            f"th_RMSE={sm['theta_rmse']['mean']:.4f} | t={sm['time']['mean']:.2f}s"
        )
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--experiments",
        nargs="+",
        choices=["A", "B", "C", "D", "E"],
        default=["A", "B", "C", "D", "E"],
        help="Experiments to run (default: A B C D E).",
    )
    args = parser.parse_args()

    t0 = time.time()
    seeds = list(range(20))
    out_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "simulation_results.json")

    payload = {"n_seeds": len(seeds)}
    if "A" in args.experiments:
        payload["experiment_a_sparsity"] = run_experiment_a(seeds)
    if "B" in args.experiments:
        payload["experiment_b_highdim_subgroup_pv"] = run_experiment_b(seeds)
    if "C" in args.experiments:
        payload["experiment_c_endogenous_rt"] = run_experiment_c(seeds)
    if "D" in args.experiments:
        payload["experiment_d_encoder_depth"] = run_experiment_d(seeds)
    if "E" in args.experiments:
        payload["experiment_e_dif_comparison"] = run_experiment_e(seeds)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nCompleted simulation benchmarks in {time.time() - t0:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
