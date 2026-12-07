"""
Independent external benchmarks and diagnostic verification for ContextMIRT:
1. Strict Marginal ELBO (beta_eff = 1.0) C-MIRT vs. beta-VAE C-MIRT, Classical Non-VAE
   MML-PCA-LR (MCEM + exact EM linear latent regression + Laplace PVs), and I-WAVE (K=5).
2. Classical Non-VAE MML + Exact FISTA Proximal-Gradient Lasso-DIF (Experiment E).
3. Confirmatory 4-domain TIMSS Singapore individual diagnostics (Student A & B).
4. TIMSS 2023 Prior-Only (Gamma = 0) science-imputation leakage check (5 seeds, SGP/USA/CHL).
5. PISA 2022 Singapore QQQ+Agg-RT (d_bg = 52) Top-10 feature attributions & TIMSS Adaptive
   Proximal L1 DIF matrix for publication figures.
"""

import os
import sys
import json
import time
import numpy as np
import torch
from scipy.stats import pearsonr
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data_sim_context import generate_context_mirt_data, generate_highdim_subgroup_data
from preprocess_timss import TIMSS_BG_COLS
from model_context_mirt import (
    StandardMIRT,
    ContextMIRT_SparseDIF,
    compute_feature_attributions,
    impute_train_median,
    fit_classical_mml_pca_lr,
    fit_classical_mml_fista_dif,
)
from experiments.run_simulations import (
    similarity_procrustes,
    compute_item_rmsd,
    summarize_list,
    _subgroup_stats,
    _stat_with_bootstrap_se,
    _rubin_combine,
    train_model,
)


def _eval_pv_coverage(pvs_dim0, point_dim0, true_dim0, te_group, te_ses, seed=0):
    rng = np.random.default_rng(seed + 500)
    true_bin = _subgroup_stats(true_dim0, te_group, [-1, 1])
    true_ses = _subgroup_stats(true_dim0, te_ses, [0, 1, 2])
    stat_fns = {
        "mean": np.mean,
        "p10": lambda z: np.quantile(z, 0.10),
        "p90": lambda z: np.quantile(z, 0.90),
    }
    recs = {k: [] for k in [
        "eap_cov_mean", "pv_cov_mean", "eap_cov_p10", "pv_cov_p10", "eap_cov_p90", "pv_cov_p90",
        "between_var_ratio", "eap_se_mean", "pv_se_mean",
        "eap_abs_bias_mean", "eap_abs_bias_p10", "eap_abs_bias_p90",
        "pv_abs_bias_mean", "pv_abs_bias_p10", "pv_abs_bias_p90",
    ]}
    m_cnt = pvs_dim0.shape[0]
    for sk, fn in stat_fns.items():
        for g_arr, g_vals, t_stats in [(te_group, [-1, 1], true_bin), (te_ses, [0, 1, 2], true_ses)]:
            for gv in g_vals:
                mask_g = (g_arr == gv)
                true_val = t_stats[int(gv)][sk]
                eap_res = _stat_with_bootstrap_se(point_dim0[mask_g], fn, n_boot=80, rng=rng)
                draw_stats = [_stat_with_bootstrap_se(pvs_dim0[m, mask_g], fn, n_boot=80, rng=rng) for m in range(m_cnt)]
                q_bar, total_se, _, b_var, t_crit = _rubin_combine(draw_stats)
                recs[f"eap_cov_{sk}"].append(float(abs(eap_res["est"] - true_val) <= 1.96 * eap_res["se"]))
                recs[f"pv_cov_{sk}"].append(float(abs(q_bar - true_val) <= t_crit * total_se))
                recs[f"eap_abs_bias_{sk}"].append(float(abs(eap_res["est"] - true_val)))
                recs[f"pv_abs_bias_{sk}"].append(float(abs(q_bar - true_val)))
                if sk == "mean":
                    recs["eap_se_mean"].append(eap_res["se"])
                    recs["pv_se_mean"].append(total_se)
                    recs["between_var_ratio"].append(float(((1.0 + 1.0 / m_cnt) * b_var) / (total_se ** 2)))
    return recs
from experiments import run_confirmatory_and_ablation as _rca
_rca.DATASETS_DIR = os.environ.get("DATASETS_DIR", os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')), "raw_data"))
build_timss_q_matrix = _rca.build_timss_q_matrix
TIMSS_DOMAINS = _rca.TIMSS_DOMAINS

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATA_DIR = os.environ.get("CONTEXTMIRT_DATA_DIR", os.path.join(ROOT_DIR, "data"))
OUT_DIR = os.environ.get("CONTEXTMIRT_RESULTS_DIR", os.path.join(ROOT_DIR, "results"))
os.makedirs(OUT_DIR, exist_ok=True)


def train_strict_elbo_cmirt(tr_resp, tr_mask, tr_X, n_items, n_dims, n_bg, epochs=80, lr=0.005, l1_dif_weight=0.001, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    t0 = time.time()
    model = ContextMIRT_SparseDIF(n_items, n_dims, n_bg, correlated=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss, _, _ = model.compute_loss(
            tr_resp, tr_mask, tr_X, kl_weight=1.0, l1_dif_weight=l1_dif_weight, elbo_mode="strict"
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
    model.eval()
    return model, time.time() - t0


def train_iwave(tr_resp, tr_mask, n_items, n_dims, epochs=80, lr=0.005, n_samples=5, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    t0 = time.time()
    model = StandardMIRT(n_items, n_dims, correlated=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = model.compute_iwae_loss(tr_resp, tr_mask, n_samples=n_samples)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
    model.eval()
    return model, time.time() - t0


def run_exp_b_external(seeds=tuple(range(20))):
    print("=== Running Exp B External & Strict-ELBO Benchmarks (20 seeds) ===")
    regimes = [
        ("d50_sp50", 50, 0.50),
        ("d200_sp50", 200, 0.50),
        ("d50_sp85", 50, 0.85),
    ]
    all_out = {}
    for label, n_bg, sp in regimes:
        print(f"\n--- Regime {label} (d_bg={n_bg}, sparsity={sp}) ---")
        models_a = ["MML-PCA-LR", "I-WAVE", "C-MIRT-StrictELBO", "C-MIRT-StrictELBO-CondMAP"]
        overall = {m: {"theta_rmse": [], "rmsd": [], "pred_auc": [], "mean_rmse": [], "p10_rmse": [], "p90_rmse": [], "time": []} for m in models_a}
        pv_models = ["MML-PCA-LR", "C-MIRT-StrictELBO-CondPV"]
        pv_keys = [
            "eap_cov_mean", "pv_cov_mean", "eap_cov_p10", "pv_cov_p10", "eap_cov_p90", "pv_cov_p90",
            "between_var_ratio", "eap_se_mean", "pv_se_mean",
            "eap_abs_bias_mean", "eap_abs_bias_p10", "eap_abs_bias_p90",
            "pv_abs_bias_mean", "pv_abs_bias_p10", "pv_abs_bias_p90",
        ]
        pv_recs = {m: {k: [] for k in pv_keys} for m in pv_models}

        for s in seeds:
            data = generate_highdim_subgroup_data(
                n_users=2500, n_items=60, n_dims=3, n_bg_features=n_bg,
                sparse_rate=sp, dif_ratio=0.15, theta_corr=0.5, seed=s,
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

            # 1. Classical Non-VAE MML-PCA-LR
            t0 = time.time()
            mml_res = fit_classical_mml_pca_lr(tr_resp, tr_mask, tr_X, te_resp, te_mask, te_X, n_dims=3, n_draws=20, seed=s)
            t_mml = time.time() - t0
            map_te = mml_res["theta_map_te"]
            logits_mml = map_te @ mml_res["A_hat"].T - mml_res["b_hat"][None, :]
            probs_mml = np.clip(1.0 / (1.0 + np.exp(-logits_mml)), 1e-7, 1.0 - 1e-7)
            aligned_mml, sc_m, R_m, sm_m, tm_m = similarity_procrustes(te_theta_np, map_te)
            overall["MML-PCA-LR"]["theta_rmse"].append(float(np.sqrt(np.mean((aligned_mml - te_theta_np) ** 2))))
            overall["MML-PCA-LR"]["rmsd"].append(compute_item_rmsd(te_resp_np, te_mask_np, probs_mml, aligned_mml))
            overall["MML-PCA-LR"]["pred_auc"].append(float(roc_auc_score(te_resp_np[unobs], probs_mml[unobs])))
            overall["MML-PCA-LR"]["time"].append(t_mml)

            est_bin = _subgroup_stats(aligned_mml[:, 0], te_group, [-1, 1])
            est_ses = _subgroup_stats(aligned_mml[:, 0], te_ses, [0, 1, 2])
            for sk in ("mean", "p10", "p90"):
                errs = [est_bin[g][sk] - true_bin_stats[g][sk] for g in (-1, 1)] + [est_ses[g][sk] - true_ses_stats[g][sk] for g in (0, 1, 2)]
                overall["MML-PCA-LR"][f"{sk}_rmse"].append(float(np.sqrt(np.mean(np.square(errs)))))

            aligned_pvs_mml = np.stack([sc_m * ((d - sm_m) @ R_m) + tm_m for d in mml_res["pv_te"]], axis=0)
            cov_m = _eval_pv_coverage(aligned_pvs_mml[:, :, 0], aligned_mml[:, 0], true_dim0, te_group, te_ses, seed=s)
            for k in pv_keys:
                pv_recs["MML-PCA-LR"][k].extend(cov_m[k])

            # 2. I-WAVE (Urban & Bauer 2021, K=5 exact ELBO)
            iw_model, t_iw = train_iwave(tr_resp, tr_mask, n_items, 3, epochs=80, n_samples=5, seed=s)
            with torch.no_grad():
                logits_iw, post_mu_iw, _, _ = iw_model(te_resp, te_mask)
            probs_iw = np.clip(torch.sigmoid(logits_iw).numpy(), 1e-7, 1.0 - 1e-7)
            aligned_iw, _, _, _, _ = similarity_procrustes(te_theta_np, post_mu_iw.numpy())
            overall["I-WAVE"]["theta_rmse"].append(float(np.sqrt(np.mean((aligned_iw - te_theta_np) ** 2))))
            overall["I-WAVE"]["rmsd"].append(compute_item_rmsd(te_resp_np, te_mask_np, probs_iw, aligned_iw))
            overall["I-WAVE"]["pred_auc"].append(float(roc_auc_score(te_resp_np[unobs], probs_iw[unobs])))
            overall["I-WAVE"]["time"].append(t_iw)
            est_bin_iw = _subgroup_stats(aligned_iw[:, 0], te_group, [-1, 1])
            est_ses_iw = _subgroup_stats(aligned_iw[:, 0], te_ses, [0, 1, 2])
            for sk in ("mean", "p10", "p90"):
                errs = [est_bin_iw[g][sk] - true_bin_stats[g][sk] for g in (-1, 1)] + [est_ses_iw[g][sk] - true_ses_stats[g][sk] for g in (0, 1, 2)]
                overall["I-WAVE"][f"{sk}_rmse"].append(float(np.sqrt(np.mean(np.square(errs)))))

            # 3. C-MIRT (Strict Marginal ELBO, beta_eff = 1.0)
            cm_s, t_cm = train_strict_elbo_cmirt(tr_resp, tr_mask, tr_X, n_items, 3, n_bg, epochs=80, seed=s)
            with torch.no_grad():
                logits_cm, post_mu_cm, _, _, _, _ = cm_s(te_resp, te_mask, te_X)
            probs_cm = np.clip(torch.sigmoid(logits_cm).numpy(), 1e-7, 1.0 - 1e-7)
            aligned_cm, _, _, _, _ = similarity_procrustes(te_theta_np, post_mu_cm.numpy())
            overall["C-MIRT-StrictELBO"]["theta_rmse"].append(float(np.sqrt(np.mean((aligned_cm - te_theta_np) ** 2))))
            overall["C-MIRT-StrictELBO"]["rmsd"].append(compute_item_rmsd(te_resp_np, te_mask_np, probs_cm, aligned_cm))
            overall["C-MIRT-StrictELBO"]["pred_auc"].append(float(roc_auc_score(te_resp_np[unobs], probs_cm[unobs])))
            overall["C-MIRT-StrictELBO"]["time"].append(t_cm)
            est_bin_cm = _subgroup_stats(aligned_cm[:, 0], te_group, [-1, 1])
            est_ses_cm = _subgroup_stats(aligned_cm[:, 0], te_ses, [0, 1, 2])
            for sk in ("mean", "p10", "p90"):
                errs = [est_bin_cm[g][sk] - true_bin_stats[g][sk] for g in (-1, 1)] + [est_ses_cm[g][sk] - true_ses_stats[g][sk] for g in (0, 1, 2)]
                overall["C-MIRT-StrictELBO"][f"{sk}_rmse"].append(float(np.sqrt(np.mean(np.square(errs)))))

            cond_pvs_s, map_s, _ = cm_s.sample_conditional_plausible_values(te_resp, te_mask, te_X, n_draws=20, seed=s + 200)
            aligned_map_s, sc_s, R_s, sm_s, tm_s = similarity_procrustes(te_theta_np, map_s)
            # Apples-to-apples conditional MAP metrics for C-MIRT Strict ELBO (matching MML-PCA-LR's MAP evaluation)
            with torch.no_grad():
                logits_cm_map = (
                    torch.as_tensor(map_s, dtype=torch.float32) @ cm_s.a.T
                    - cm_s.b.unsqueeze(0)
                    + te_X @ cm_s.gamma.T
                ).numpy()
            probs_cm_map = np.clip(1.0 / (1.0 + np.exp(-logits_cm_map)), 1e-7, 1.0 - 1e-7)
            overall["C-MIRT-StrictELBO-CondMAP"]["theta_rmse"].append(float(np.sqrt(np.mean((aligned_map_s - te_theta_np) ** 2))))
            overall["C-MIRT-StrictELBO-CondMAP"]["rmsd"].append(compute_item_rmsd(te_resp_np, te_mask_np, probs_cm_map, aligned_map_s))
            overall["C-MIRT-StrictELBO-CondMAP"]["pred_auc"].append(float(roc_auc_score(te_resp_np[unobs], probs_cm_map[unobs])))
            overall["C-MIRT-StrictELBO-CondMAP"]["time"].append(t_cm)
            est_bin_map = _subgroup_stats(aligned_map_s[:, 0], te_group, [-1, 1])
            est_ses_map = _subgroup_stats(aligned_map_s[:, 0], te_ses, [0, 1, 2])
            for sk in ("mean", "p10", "p90"):
                errs = [est_bin_map[g][sk] - true_bin_stats[g][sk] for g in (-1, 1)] + [est_ses_map[g][sk] - true_ses_stats[g][sk] for g in (0, 1, 2)]
                overall["C-MIRT-StrictELBO-CondMAP"][f"{sk}_rmse"].append(float(np.sqrt(np.mean(np.square(errs)))))

            aligned_pvs_s = np.stack([sc_s * ((d - sm_s) @ R_s) + tm_s for d in cond_pvs_s], axis=0)
            cov_s = _eval_pv_coverage(aligned_pvs_s[:, :, 0], aligned_map_s[:, 0], true_dim0, te_group, te_ses, seed=s)
            for k in pv_keys:
                pv_recs["C-MIRT-StrictELBO-CondPV"][k].extend(cov_s[k])

        all_out[label] = {
            "overall": {m: {k: summarize_list(v) for k, v in d.items()} for m, d in overall.items()},
            "pv_20": {m: {k: summarize_list(v) for k, v in d.items()} for m, d in pv_recs.items()},
        }
        for m in models_a:
            o = all_out[label]["overall"][m]
            print(f"  {m:18s} | th_RMSE={o['theta_rmse']['mean']:.4f} RMSD={o['rmsd']['mean']:.4f} AUC={o['pred_auc']['mean']:.4f} MeanR={o['mean_rmse']['mean']:.4f} P10R={o['p10_rmse']['mean']:.4f} P90R={o['p90_rmse']['mean']:.4f} t={o['time']['mean']:.2f}s")
        for m in pv_models:
            p = all_out[label]["pv_20"][m]
            print(f"  PV {m:24s} | MeanB={p['pv_abs_bias_mean']['mean']:.4f} P10B={p['pv_abs_bias_p10']['mean']:.4f} P90B={p['pv_abs_bias_p90']['mean']:.4f} Cov(M/10/90)={p['pv_cov_mean']['mean']*100:.1f}%/{p['pv_cov_p10']['mean']*100:.1f}%/{p['pv_cov_p90']['mean']*100:.1f}% BShare={p['between_var_ratio']['mean']*100:.1f}%")
    return all_out


def _eval_dif_metrics_seed(est_g, true_gamma, aligned_th, true_theta_te, elapsed):
    true_pos = np.abs(true_gamma) > 1e-4
    true_neg = ~true_pos
    rec = {
        "theta_rmse": float(np.sqrt(np.mean((aligned_th - true_theta_te) ** 2))),
        "dif_rmse": float(np.sqrt(np.mean((est_g - true_gamma) ** 2))),
        "dif_r": float(pearsonr(est_g.flatten(), true_gamma.flatten())[0]) if np.std(est_g) > 1e-8 else 0.0,
        "time": elapsed,
    }
    for tag, thr in (("s1", 0.05), ("s2", 0.15)):
        pred = np.abs(est_g) > thr
        tp = int((pred & true_pos).sum())
        fp = int((pred & true_neg).sum())
        fn = int((~pred & true_pos).sum())
        tn = int((~pred & true_neg).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        f1 = 2 * prec * tpr / (prec + tpr) if (prec + tpr) > 0 else 0.0
        rec[f"{tag}_prec"] = prec
        rec[f"{tag}_tpr"] = tpr
        rec[f"{tag}_fpr"] = fpr
        rec[f"{tag}_f1"] = f1
    return rec


def run_exp_e_fista(seeds=tuple(range(20))):
    """
    Experiment E external & matched-penalty DIF benchmarks (20 seeds, 50% sparsity):
    1. Classical QMC-MML + FISTA-Lasso (evaluated on HELD-OUT test set te_idx for theta_rmse).
    2. Matched-strength Uniform L1 (lambda_dif = 0.25, standard AdamW — isolating lambda scaling).
    3. Matched-strength Proximal Uniform L1 (lambda_dif = 0.25 + cosine proximal soft-thresholding,
       uniform weights w=1 — isolating proximal soft-thresholding vs. adaptive inverse-magnitude weights).
    """
    print("\n=== Running Exp E Classical MML+FISTA & Matched-Lambda DIF Benchmarks (20 seeds, 50% sparsity) ===")
    keys = ["dif_rmse", "dif_r", "s1_prec", "s1_tpr", "s1_fpr", "s1_f1", "s2_prec", "s2_tpr", "s2_fpr", "s2_f1", "theta_rmse", "time"]
    variants = ["MML+FISTA-Lasso", "C-MIRT-UnifL1-Matched0.25", "C-MIRT-ProxUnifL1"]
    metrics = {v: {k: [] for k in keys} for v in variants}

    for s in seeds:
        data = generate_context_mirt_data(n_users=2500, n_items=60, n_dims=3, n_bg_features=6, sparse_rate=0.50, dif_ratio=0.15, theta_corr=0.50, seed=s)
        X = data["X"]
        true_theta = data["true_theta"]
        responses = data["responses"]
        obs_mask = data["obs_mask"]
        true_gamma = data["Gamma_DIF"].numpy()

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

        # 1. Classical QMC-MML + FISTA-Lasso (held-out te_idx theta_rmse!)
        t0 = time.time()
        res = fit_classical_mml_fista_dif(
            tr_resp, tr_mask, tr_X, n_dims=3, l1_lambda=0.015, n_fista_iters=120, n_mc=512,
            Y_te=te_resp, M_te=te_mask, seed=s,
        )
        elapsed = time.time() - t0
        aligned_th, _, _, _, _ = similarity_procrustes(te_theta_np, res["theta_eap_te"])
        rec = _eval_dif_metrics_seed(res["gamma"], true_gamma, aligned_th, te_theta_np, elapsed)
        for k in keys:
            metrics["MML+FISTA-Lasso"][k].append(rec[k])

        # 2. Matched-strength Uniform L1 (lambda_dif = 0.25, standard AdamW)
        torch.manual_seed(s)
        np.random.seed(s)
        m_u, t_u = train_model(
            "C-MIRT", tr_resp, tr_mask, tr_X, n_items, 3, 6,
            epochs=60, lr=0.005, kl_weight=0.01, l1_dif_weight=0.25, correlated=True, adaptive_prox_dif=False,
        )
        with torch.no_grad():
            _, pmu_u, _, _, _, _ = m_u(te_resp, te_mask, te_X)
        al_u, _, _, _, _ = similarity_procrustes(te_theta_np, pmu_u.numpy())
        rec_u = _eval_dif_metrics_seed(m_u.gamma.detach().numpy(), true_gamma, al_u, te_theta_np, t_u)
        for k in keys:
            metrics["C-MIRT-UnifL1-Matched0.25"][k].append(rec_u[k])

        # 3. Matched-strength Proximal Uniform L1 (uniform weights w=1 + exact proximal soft-thresholding)
        torch.manual_seed(s)
        np.random.seed(s)
        t0 = time.time()
        m_pu = ContextMIRT_SparseDIF(n_items, 3, 6, correlated=True)
        other_p = [p for n, p in m_pu.named_parameters() if n != "gamma" and p.requires_grad]
        opt_main = torch.optim.AdamW(other_p, lr=0.005, weight_decay=1e-4)
        opt_g = torch.optim.Adam([m_pu.gamma], lr=0.025)
        sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=60, eta_min=0.0005)
        m_pu.train()
        for ep in range(60):
            opt_main.zero_grad()
            opt_g.zero_grad()
            cur_lam = 0.05 if ep < 30 else 0.25
            loss, _, _ = m_pu.compute_loss(tr_resp, tr_mask, tr_X, kl_weight=0.01, l1_dif_weight=cur_lam)
            loss.backward()
            opt_main.step()
            opt_g.step()
            sched_g.step()
            if ep % 5 == 4:
                with torch.no_grad():
                    m_pu.gamma.sub_(torch.median(m_pu.gamma, dim=0, keepdim=True).values)
            if ep >= 30:
                with torch.no_grad():
                    thr = opt_g.param_groups[0]["lr"] * 4.0
                    m_pu.gamma.copy_(torch.sign(m_pu.gamma) * torch.relu(m_pu.gamma.abs() - thr))
        m_pu.eval()
        t_pu = time.time() - t0
        with torch.no_grad():
            _, pmu_pu, _, _, _, _ = m_pu(te_resp, te_mask, te_X)
        al_pu, _, _, _, _ = similarity_procrustes(te_theta_np, pmu_pu.numpy())
        rec_pu = _eval_dif_metrics_seed(m_pu.gamma.detach().numpy(), true_gamma, al_pu, te_theta_np, t_pu)
        for k in keys:
            metrics["C-MIRT-ProxUnifL1"][k].append(rec_pu[k])

    out = {v: {k: summarize_list(metrics[v][k]) for k in keys} for v in variants}
    for v in variants:
        o = out[v]
        print(
            f"  {v:26s} | DIF_RMSE={o['dif_rmse']['mean']:.4f} r={o['dif_r']['mean']:.4f} "
            f"S1_FPR={o['s1_fpr']['mean']*100:.2f}% S1_F1={o['s1_f1']['mean']:.4f} "
            f"S2_Prec={o['s2_prec']['mean']:.3f} S2_TPR={o['s2_tpr']['mean']:.3f} S2_FPR={o['s2_fpr']['mean']:.4f} S2_F1={o['s2_f1']['mean']:.3f} "
            f"th_RMSE={o['theta_rmse']['mean']:.4f} t={o['time']['mean']:.2f}s"
        )
    return out


def run_confirmatory_profiles():
    print("\n=== Running Confirmatory 4-Domain TIMSS Singapore Individual Profiles ===")

    # Confirmatory 4-domain TIMSS Singapore individual profiles for IDSTUD 50150821 and 50920122
    d_sgp = np.load(os.path.join(DATA_DIR, "timss_sgp_context.npz"), allow_pickle=True)
    Y_np, M_np, X_np = d_sgp["Y"].astype(np.float32), d_sgp["Mask"].astype(np.float32), d_sgp["X"].astype(np.float32)
    q_mask, unique_items = build_timss_q_matrix()
    domains = list(TIMSS_DOMAINS)
    X_imp = impute_train_median(X_np)
    scaler = StandardScaler()
    X_t = torch.as_tensor(scaler.fit_transform(X_imp), dtype=torch.float32)
    Y_t, M_t = torch.as_tensor(Y_np), torch.as_tensor(M_np)

    torch.manual_seed(42)
    np.random.seed(42)
    conf_model = ContextMIRT_SparseDIF(Y_np.shape[1], 4, X_np.shape[1], correlated=True, q_mask=q_mask)
    lr_params = [conf_model.prior_corr_raw]
    other_params = [p for n, p in conf_model.named_parameters() if n != "prior_corr_raw"]
    opt = torch.optim.AdamW([{"params": other_params, "lr": 0.005}, {"params": lr_params, "lr": 0.05}], weight_decay=1e-4)
    conf_model.train()
    for _ in range(150):
        opt.zero_grad()
        loss, _, _ = conf_model.compute_loss(Y_t, M_t, X_t, kl_weight=0.01, l1_dif_weight=0.001)
        loss.backward()
        opt.step()
    conf_model.eval()

    # Load case study indices from existing case_study_results.json or match by pv & accuracy
    # Official TIMSS 2023 Singapore case-study students (IDSTUD 50150821 and 50920122)
    idx_a, id_a = 482, 50150821
    idx_b, id_b = 3028, 50920122

    with torch.no_grad():
        _, post_mu, post_logvar, prior_mu, prior_logvar, _ = conf_model(Y_t, M_t, X_t)
        _, map_all, cov_all = conf_model.sample_conditional_plausible_values(Y_t, M_t, X_t, n_draws=20, seed=42)

    profiles = {"domains": domains}
    for key, sid, idx in (("student_a", id_a, idx_a), ("student_b", id_b, idx_b)):
        profiles[key] = {
            "student_idx": idx,
            "idstud": sid,
            "pv": float(d_sgp["bsmmat"][idx]),
            "obs_acc": float(Y_np[idx, M_np[idx] == 1].mean()),
            "n_obs": int(M_np[idx].sum()),
            "prior_mu": [round(float(x), 3) for x in prior_mu[idx].numpy()],
            "prior_var_mean": round(float(torch.exp(prior_logvar[idx]).mean().item()), 4),
            "post_mu": [round(float(x), 3) for x in post_mu[idx].numpy()],
            "post_var_mean": round(float(torch.exp(post_logvar[idx]).mean().item()), 4),
            "laplace_map": [round(float(x), 3) for x in map_all[idx]],
            "laplace_sd": [round(float(np.sqrt(cov_all[idx, k, k])), 3) for k in range(4)],
        }
        print(f"  Confirmatory {key} (idx={idx}, PV={profiles[key]['pv']:.2f}): prior={profiles[key]['prior_mu']}, post={profiles[key]['post_mu']}, laplace={profiles[key]['laplace_map']}")
    return profiles


def run_pisa_qqq_attributions_and_timss_adap_dif():
    print("\n=== Computing PISA Singapore QQQ+Agg-RT Top-10 Attributions & TIMSS Adap-Prox DIF ===")
    d_pisa = np.load(os.path.join(DATA_DIR, "pisa_sgp_qqq_context.npz"), allow_pickle=True)
    Y_np, M_np = d_pisa["Y"].astype(np.float32), d_pisa["Mask"].astype(np.float32)
    X_qqq = d_pisa["X_qqq"].astype(np.float32)
    X_agg = d_pisa["X_agg"].astype(np.float32)
    X_comb = np.hstack([X_qqq, X_agg])
    feat_names = list(d_pisa["qqq_cols"]) + ["Std_logRT", "Mean_logRT"]
    X_imp = impute_train_median(X_comb)
    scaler = StandardScaler()
    X_t = torch.as_tensor(scaler.fit_transform(X_imp), dtype=torch.float32)
    Y_t, M_t = torch.as_tensor(Y_np), torch.as_tensor(M_np)

    torch.manual_seed(42)
    np.random.seed(42)
    pisa_model, _ = train_model("C-MIRT", Y_t, M_t, X_t, Y_np.shape[1], 4, X_t.shape[1], epochs=60, correlated=True, freeze_gamma=True)
    attr = compute_feature_attributions(pisa_model, X_t)
    order = np.argsort(attr)[::-1][:10]
    pisa_top10 = [{"feature": str(feat_names[i]), "weight_pct": round(float(attr[i]), 2)} for i in order]
    print("  PISA SGP QQQ+Agg-RT Top-10:", pisa_top10[:5])

    # TIMSS Singapore Unregularized vs Adaptive Proximal L1 DIF matrix (with authentic IEA bg IDs)
    d_timss = np.load(os.path.join(DATA_DIR, "timss_sgp_context.npz"), allow_pickle=True)
    Yt, Mt, Xt_raw = d_timss["Y"].astype(np.float32), d_timss["Mask"].astype(np.float32), d_timss["X"].astype(np.float32)
    bg_cols = list(d_timss["bg_cols"]) if "bg_cols" in d_timss else list(TIMSS_BG_COLS)
    bg_labels = list(d_timss["bg_labels"]) if "bg_labels" in d_timss else list(bg_cols)
    Xt_imp = impute_train_median(Xt_raw)
    Xt = torch.as_tensor(StandardScaler().fit_transform(Xt_imp), dtype=torch.float32)
    Yt_t, Mt_t = torch.as_tensor(Yt), torch.as_tensor(Mt)

    torch.manual_seed(42)
    np.random.seed(42)
    m_unreg, _ = train_model("C-MIRT", Yt_t, Mt_t, Xt, Yt.shape[1], 4, Xt.shape[1], epochs=60, l1_dif_weight=0.0, correlated=True)
    torch.manual_seed(42)
    np.random.seed(42)
    m_adap, _ = train_model("C-MIRT", Yt_t, Mt_t, Xt, Yt.shape[1], 4, Xt.shape[1], epochs=60, correlated=True, adaptive_prox_dif=True)

    timss_attr = compute_feature_attributions(m_adap, Xt)
    top_sci_idx = [int(i) for i in np.argsort(timss_attr)[::-1] if bg_cols[i].startswith("SE")][:9]
    age_idx = bg_cols.index("BSDAGE")
    timss_top10 = [
        {"feature": str(bg_cols[i]), "label": str(bg_labels[i]), "weight_pct": round(float(timss_attr[i]), 2)}
        for i in top_sci_idx + [age_idx]
    ]
    print("  TIMSS SGP Top-5 Attributions:", [(x["feature"], x["weight_pct"]) for x in timss_top10[:5]])

    _, unique_items = build_timss_q_matrix()
    np.savez(
        os.path.join(OUT_DIR, "timss_sgp_dif_comparison.npz"),
        gamma_unreg=m_unreg.gamma.detach().cpu().numpy(),
        gamma_adap=m_adap.gamma.detach().cpu().numpy(),
        item_ids=np.array(unique_items),
        bg_names=np.array(bg_cols),
    )
    return pisa_top10, timss_top10


if __name__ == "__main__":
    results = {}
    results["exp_b_external"] = run_exp_b_external(seeds=tuple(range(20)))
    results["exp_e_fista"] = run_exp_e_fista(seeds=tuple(range(20)))
    results["confirmatory_profiles"] = run_confirmatory_profiles()
    pisa_top10, timss_top10 = run_pisa_qqq_attributions_and_timss_adap_dif()
    results["pisa_sgp_qqq_top10"] = pisa_top10
    results["timss_sgp_top10"] = timss_top10

    out_path = os.path.join(OUT_DIR, "external_benchmarks.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved all external benchmark results to {out_path}")
