import os
import sys
import json
import time
import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data_sim_context import generate_context_mirt_data
from model_context_mirt import (
    StandardMIRT,
    ContextMIRT_SparseDIF,
    impute_train_median,
)
from experiments.run_simulations import (
    similarity_procrustes,
    linear_scale_match,
    procrustes_a_metrics,
    compute_item_rmsd,
    train_model,
    forward_eval,
    summarize_list,
)
from experiments.run_empirical_benchmarks import (
    set_seed,
    evaluate_predictive_metrics,
)

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATA_DIR = os.path.join(ROOT_DIR, 'data')
RESULTS_DIR = os.path.join(ROOT_DIR, 'results')
default_datasets_dir = os.path.join(ROOT_DIR, 'raw_data')
DATASETS_DIR = os.environ.get('CONTEXTMIRT_DATA_DIR', os.environ.get('DATASETS_DIR', default_datasets_dir))

TIMSS_DOMAINS = [
    'Number',
    'Algebra',
    'Geometry and Measurement',
    'Data and Probability',
]


def build_timss_q_matrix():
    """Construct the official 272 x 4 TIMSS 2023 Grade 8 Mathematics Q-matrix."""
    info_path = os.path.join(DATASETS_DIR, 'T23_ItemInformation_G8.xlsx')
    if not os.path.exists(info_path):
        raise FileNotFoundError(f'Missing TIMSS item metadata workbook: {info_path}')
    item_info = pd.read_excel(info_path)
    math_info = item_info[item_info['Block'].str.contains('B_M', na=False)].copy()
    unique_items = sorted(math_info['Item ID'].unique().tolist())
    domain_map = dict(zip(math_info['Item ID'], math_info['Content Domain']))
    domain_to_idx = {d: idx for idx, d in enumerate(TIMSS_DOMAINS)}

    Q = np.zeros((len(unique_items), len(TIMSS_DOMAINS)), dtype=np.float32)
    for row_idx, item_id in enumerate(unique_items):
        dom = domain_map[item_id]
        Q[row_idx, domain_to_idx[dom]] = 1.0
    return Q, unique_items


def make_confirmatory_optimizer(model, lr=0.005, corr_lr=0.05, weight_decay=1e-4):
    """Use faster step size on Cholesky correlation parameters so R_0 converges within 150 epochs."""
    corr_params = []
    other_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if 'prior_corr_raw' in name:
            corr_params.append(param)
        else:
            other_params.append(param)
    groups = [{'params': other_params, 'lr': lr}]
    if corr_params:
        groups.append({'params': corr_params, 'lr': corr_lr})
    return torch.optim.AdamW(groups, weight_decay=weight_decay)


def mean_offdiag(mat):
    n = mat.shape[0]
    mask = ~np.eye(n, dtype=bool)
    return float(np.mean(mat[mask]))


def summarize_matrix_list(mats):
    arr = np.stack(mats, axis=0)
    return {
        'mean': np.mean(arr, axis=0).tolist(),
        'sd': np.std(arr, axis=0, ddof=1).tolist() if len(mats) > 1 else np.zeros_like(arr[0]).tolist(),
    }


def run_confirmatory_synthetic(seeds, epochs=150):
    """Confirmatory simple-structure correlated MIRT recovery benchmark (rho_theta = 0.50)."""
    print(f'\nRunning Confirmatory Synthetic Benchmark ({len(seeds)} seeds, epochs={epochs})...')
    n_users, n_items, n_dims, n_bg = 2500, 60, 3, 6
    Q_sim = np.zeros((n_items, n_dims), dtype=np.float32)
    Q_sim[0:20, 0] = 1.0
    Q_sim[20:40, 1] = 1.0
    Q_sim[40:60, 2] = 1.0
    Q_t = torch.as_tensor(Q_sim, dtype=torch.float32)
    active_mask = Q_sim == 1.0

    per_model = {'STD-MIRT (Conf)': [], 'C-MIRT (Conf)': []}
    true_marginal_corrs = []

    for s in seeds:
        data = generate_context_mirt_data(
            n_users=n_users, n_items=n_items, n_dims=n_dims, n_bg_features=n_bg,
            sparse_rate=0.50, dif_ratio=0.15, theta_corr=0.50, seed=s,
        )
        X = data['X']
        true_theta = data['true_theta']
        true_b = data['b']
        true_gamma = data['Gamma_DIF']
        obs_mask = data['obs_mask']

        # Enforce strict simple-structure confirmatory loadings in the generating model
        true_a_conf = data['a'] * Q_t
        torch.manual_seed(s)
        logits_true = torch.matmul(true_theta, true_a_conf.T) - true_b + torch.matmul(X, true_gamma.T)
        responses = torch.bernoulli(torch.sigmoid(logits_true))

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

        true_marginal_corrs.append(mean_offdiag(np.corrcoef(te_theta_np.T)))

        sh_perm = np.random.permutation(n_users)
        half = n_users // 2
        sh_A, sh_B = sh_perm[:half], sh_perm[half:]

        for m_name in ['STD-MIRT (Conf)', 'C-MIRT (Conf)']:
            torch.manual_seed(s)
            np.random.seed(s)
            t0 = time.time()
            if m_name == 'STD-MIRT (Conf)':
                model = StandardMIRT(n_items, n_dims, correlated=True, q_mask=Q_t)
            else:
                model = ContextMIRT_SparseDIF(n_items, n_dims, n_bg, correlated=True, q_mask=Q_t)

            opt = make_confirmatory_optimizer(model, lr=0.005, corr_lr=0.05)
            model.train()
            for _ in range(epochs):
                opt.zero_grad()
                if m_name == 'STD-MIRT (Conf)':
                    loss, _, _ = model.compute_loss(tr_resp, tr_mask, kl_weight=0.01)
                else:
                    loss, _, _ = model.compute_loss(tr_resp, tr_mask, tr_X, kl_weight=0.01, l1_dif_weight=0.001)
                loss.backward()
                opt.step()
            elapsed = time.time() - t0
            model.eval()

            with torch.no_grad():
                if m_name == 'STD-MIRT (Conf)':
                    logits, post_mu, _, _ = model(te_resp, te_mask)
                else:
                    logits, post_mu, _, _, _, _ = model(te_resp, te_mask, te_X)
                probs = torch.sigmoid(logits).numpy()
                post_mu_np = post_mu.numpy()

            est_R0 = model.get_prior_correlation_matrix()
            est_post_corr = np.corrcoef(post_mu_np.T)

            aligned_theta, _, _, _, _ = similarity_procrustes(te_theta_np, post_mu_np)
            theta_rmse = float(np.sqrt(np.mean((aligned_theta - te_theta_np) ** 2)))
            r_theta_direct = float(np.mean([pearsonr(post_mu_np[:, k], te_theta_np[:, k])[0] for k in range(n_dims)]))

            est_b = model.b.detach().cpu().numpy()
            est_a = model.a.detach().cpu().numpy()
            _, b_rmse = linear_scale_match(est_b, true_b.numpy())

            # Scale-match active loadings directly without rotation (confirmatory Q fixes axes)
            true_a_act = true_a_conf.numpy()[active_mask]
            est_a_act = est_a[active_mask]
            c_a = max(1e-3, float(np.sum(est_a_act * true_a_act) / (np.sum(est_a_act ** 2) + 1e-8)))
            a_rmse = float(np.sqrt(np.mean((c_a * est_a_act - true_a_act) ** 2)))

            rmsd = compute_item_rmsd(te_resp_np, te_mask_np, probs, post_mu_np)
            pred_auc = float(roc_auc_score(te_resp_np[unobs], probs[unobs]))

            # Confirmatory split-half active-loading stability
            sc_sh = StandardScaler()
            shA_X = torch.as_tensor(sc_sh.fit_transform(X[sh_A].numpy()), dtype=torch.float32)
            shB_X = torch.as_tensor(sc_sh.fit_transform(X[sh_B].numpy()), dtype=torch.float32)
            sh_models = []
            for sh_idx, sh_X_t in [(sh_A, shA_X), (sh_B, shB_X)]:
                torch.manual_seed(s)
                if m_name == 'STD-MIRT (Conf)':
                    m_sh = StandardMIRT(n_items, n_dims, correlated=True, q_mask=Q_t)
                else:
                    m_sh = ContextMIRT_SparseDIF(n_items, n_dims, n_bg, correlated=True, q_mask=Q_t)
                opt_sh = make_confirmatory_optimizer(m_sh, lr=0.005, corr_lr=0.05)
                m_sh.train()
                for _ in range(epochs):
                    opt_sh.zero_grad()
                    if m_name == 'STD-MIRT (Conf)':
                        l_sh, _, _ = m_sh.compute_loss(responses[sh_idx], obs_mask[sh_idx], kl_weight=0.01)
                    else:
                        l_sh, _, _ = m_sh.compute_loss(
                            responses[sh_idx], obs_mask[sh_idx], sh_X_t, kl_weight=0.01, l1_dif_weight=0.001
                        )
                    l_sh.backward()
                    opt_sh.step()
                m_sh.eval()
                sh_models.append(m_sh)

            a1_act = sh_models[0].a.detach().cpu().numpy()[active_mask]
            a2_act = sh_models[1].a.detach().cpu().numpy()[active_mask]
            r_a_sh = float(pearsonr(a1_act, a2_act)[0])

            per_model[m_name].append({
                'R0_offdiag': mean_offdiag(est_R0),
                'post_mu_offdiag': mean_offdiag(est_post_corr),
                'R0_mat': est_R0,
                'r_theta_direct': r_theta_direct,
                'theta_rmse': theta_rmse,
                'b_rmse': b_rmse,
                'a_rmse': a_rmse,
                'rmsd': rmsd,
                'pred_auc': pred_auc,
                'r_a_sh': r_a_sh,
                'time': elapsed,
            })

    summary = {'true_marginal_corr': summarize_list(true_marginal_corrs), 'models': {}}
    for m_name, recs in per_model.items():
        summary['models'][m_name] = {
            k: summarize_list([r[k] for r in recs])
            for k in ['R0_offdiag', 'post_mu_offdiag', 'r_theta_direct', 'theta_rmse', 'b_rmse', 'a_rmse', 'rmsd', 'pred_auc', 'r_a_sh', 'time']
        }
        summary['models'][m_name]['R0_matrix'] = summarize_matrix_list([r['R0_mat'] for r in recs])
        r0 = summary['models'][m_name]['R0_offdiag']
        pm = summary['models'][m_name]['post_mu_offdiag']
        th = summary['models'][m_name]['theta_rmse']
        ra = summary['models'][m_name]['r_a_sh']
        rm = summary['models'][m_name]['rmsd']
        print(
            f"  {m_name:16s} | R0_offdiag={r0['mean']:.4f}({r0['sd']:.4f}) | "
            f"PostCorr={pm['mean']:.4f}({pm['sd']:.4f}) | th_RMSE={th['mean']:.4f} | "
            f"RMSD={rm['mean']:.4f} | r(A)_sh={ra['mean']:.4f}({ra['sd']:.4f})"
        )
    print(f"  True marginal theta off-diag corr = {summary['true_marginal_corr']['mean']:.4f}({summary['true_marginal_corr']['sd']:.4f})")
    return summary


def run_confirmatory_timss(Q_timss, seeds=(42, 100, 200, 300, 400), epochs=150):
    """Confirmatory 4-domain TIMSS 2023 calibration using official IEA Q-matrix."""
    print(f'\nRunning Confirmatory TIMSS 2023 Benchmark ({len(seeds)} seeds, epochs={epochs})...')
    Q_t = torch.as_tensor(Q_timss, dtype=torch.float32)
    active_mask = Q_timss == 1.0
    cohorts = [
        ('TIMSS Singapore', 'timss_sgp_context.npz'),
        ('TIMSS USA', 'timss_usa_context.npz'),
        ('TIMSS Chile', 'timss_chl_context.npz'),
    ]

    results = {}
    for label, fname in cohorts:
        fpath = os.path.join(DATA_DIR, fname)
        d = np.load(fpath, allow_pickle=True)
        Y, Mask, X, pv = d['Y'], d['Mask'], d['X'], d['bsmmat']
        n_students, n_items = Y.shape
        n_bg = X.shape[1]
        n_dims = Q_timss.shape[1]

        results[label] = {}
        for m_name in ['STD-MIRT (Conf)', 'C-MIRT (Conf)']:
            seed_recs = []
            for seed in seeds:
                set_seed(seed)
                t0 = time.time()
                perm = np.random.permutation(n_students)
                n_tr = int(n_students * 0.8)
                tr_idx, te_idx = perm[:n_tr], perm[n_tr:]

                X_tr_imp, X_te_imp = impute_train_median(X[tr_idx], X[te_idx])
                scaler = StandardScaler()
                X_tr = scaler.fit_transform(X_tr_imp)
                X_te = scaler.transform(X_te_imp)

                Y_tr_t = torch.as_tensor(Y[tr_idx], dtype=torch.float32)
                M_tr_t = torch.as_tensor(Mask[tr_idx], dtype=torch.float32)
                X_tr_t = torch.as_tensor(X_tr, dtype=torch.float32)

                Y_te_t = torch.as_tensor(Y[te_idx], dtype=torch.float32)
                M_te_t = torch.as_tensor(Mask[te_idx], dtype=torch.float32)
                X_te_t = torch.as_tensor(X_te, dtype=torch.float32)

                if m_name == 'STD-MIRT (Conf)':
                    model = StandardMIRT(n_items, n_dims, correlated=True, q_mask=Q_t)
                else:
                    model = ContextMIRT_SparseDIF(n_items, n_dims, n_bg, correlated=True, q_mask=Q_t)

                opt = make_confirmatory_optimizer(model, lr=0.005, corr_lr=0.05)
                model.train()
                for _ in range(epochs):
                    opt.zero_grad()
                    if m_name == 'STD-MIRT (Conf)':
                        loss, _, _ = model.compute_loss(Y_tr_t, M_tr_t, kl_weight=0.01)
                    else:
                        loss, _, _ = model.compute_loss(Y_tr_t, M_tr_t, X_tr_t, kl_weight=0.01, l1_dif_weight=0.001)
                    loss.backward()
                    opt.step()
                train_time = time.time() - t0
                model.eval()

                with torch.no_grad():
                    if m_name == 'STD-MIRT (Conf)':
                        recon_logits, post_mu_te, post_logvar_te, _ = model(Y_te_t, M_te_t)
                    else:
                        recon_logits, post_mu_te, post_logvar_te, _, _, _ = model(Y_te_t, M_te_t, X_te_t)
                    recon_probs = torch.sigmoid(recon_logits).numpy()
                    post_mu_np = post_mu_te.numpy()
                    post_var_mean = float(torch.exp(post_logvar_te).mean().item())

                recon_metrics = evaluate_predictive_metrics(np.where(Mask[te_idx] == 1, Y[te_idx], np.nan), recon_probs)
                rmsd = compute_item_rmsd(Y[te_idx], Mask[te_idx], np.clip(recon_probs, 1e-7, 1.0 - 1e-7), post_mu_np)

                # 60% prompt / 40% target out-of-item evaluation
                Mask_prompt = Mask[te_idx].copy()
                Mask_target = np.zeros_like(Mask[te_idx])
                for i in range(len(te_idx)):
                    obs_idx = np.where(Mask[te_idx][i] == 1)[0]
                    if len(obs_idx) >= 4:
                        n_target = max(1, int(len(obs_idx) * 0.4))
                        target_sub = np.random.choice(obs_idx, size=n_target, replace=False)
                        Mask_prompt[i, target_sub] = 0.0
                        Mask_target[i, target_sub] = 1.0

                M_pr_t = torch.as_tensor(Mask_prompt, dtype=torch.float32)
                Y_pr_t = torch.as_tensor(Y[te_idx] * Mask_prompt, dtype=torch.float32)
                with torch.no_grad():
                    if m_name == 'STD-MIRT (Conf)':
                        pred_logits, _, _, _ = model(Y_pr_t, M_pr_t)
                    else:
                        pred_logits, _, _, _, _, _ = model(Y_pr_t, M_pr_t, X_te_t)
                    pred_probs = torch.sigmoid(pred_logits).numpy()
                pred_metrics = evaluate_predictive_metrics(np.where(Mask_target == 1, Y[te_idx], np.nan), pred_probs)

                pv_te = pv[te_idx]
                r_theta_max = max(abs(float(pearsonr(post_mu_np[:, k], pv_te)[0])) for k in range(n_dims))
                R0_mat = model.get_prior_correlation_matrix()
                post_corr = np.corrcoef(post_mu_np.T)

                # Split-half stability under fixed confirmatory Q-matrix
                sh_perm = np.random.permutation(n_students)
                half = n_students // 2
                shA, shB = sh_perm[:half], sh_perm[half:]
                scA, scB = StandardScaler(), StandardScaler()
                shA_X = torch.as_tensor(scA.fit_transform(impute_train_median(X[shA])), dtype=torch.float32)
                shB_X = torch.as_tensor(scB.fit_transform(impute_train_median(X[shB])), dtype=torch.float32)
                sh_mods = []
                for sh_idx, sh_Xt in [(shA, shA_X), (shB, shB_X)]:
                    set_seed(seed)
                    if m_name == 'STD-MIRT (Conf)':
                        ms = StandardMIRT(n_items, n_dims, correlated=True, q_mask=Q_t)
                    else:
                        ms = ContextMIRT_SparseDIF(n_items, n_dims, n_bg, correlated=True, q_mask=Q_t)
                    opt_s = make_confirmatory_optimizer(ms, lr=0.005, corr_lr=0.05)
                    ms.train()
                    Y_s = torch.as_tensor(Y[sh_idx], dtype=torch.float32)
                    M_s = torch.as_tensor(Mask[sh_idx], dtype=torch.float32)
                    for _ in range(epochs):
                        opt_s.zero_grad()
                        if m_name == 'STD-MIRT (Conf)':
                            ls, _, _ = ms.compute_loss(Y_s, M_s, kl_weight=0.01)
                        else:
                            ls, _, _ = ms.compute_loss(Y_s, M_s, sh_Xt, kl_weight=0.01, l1_dif_weight=0.001)
                        ls.backward()
                        opt_s.step()
                    ms.eval()
                    sh_mods.append(ms)

                r_b_sh = float(pearsonr(sh_mods[0].b.detach().numpy(), sh_mods[1].b.detach().numpy())[0])
                a1_act = sh_mods[0].a.detach().numpy()[active_mask]
                a2_act = sh_mods[1].a.detach().numpy()[active_mask]
                r_a_sh = float(pearsonr(a1_act, a2_act)[0])

                seed_recs.append({
                    'R0_mat': R0_mat,
                    'R0_offdiag': mean_offdiag(R0_mat),
                    'post_corr_mat': post_corr,
                    'post_corr_offdiag': mean_offdiag(post_corr),
                    'recon_auc': recon_metrics['auc'],
                    'pred_auc': pred_metrics['auc'],
                    'pred_bce': pred_metrics['bce'],
                    'rmsd': rmsd,
                    'post_var': post_var_mean,
                    'r_theta_max': r_theta_max,
                    'r_b_sh': r_b_sh,
                    'r_a_sh': r_a_sh,
                    'time': train_time,
                })

            agg = {
                k: summarize_list([r[k] for r in seed_recs])
                for k in ['R0_offdiag', 'post_corr_offdiag', 'recon_auc', 'pred_auc', 'pred_bce',
                          'rmsd', 'post_var', 'r_theta_max', 'r_b_sh', 'r_a_sh', 'time']
            }
            agg['R0_matrix'] = summarize_matrix_list([r['R0_mat'] for r in seed_recs])
            agg['post_corr_matrix'] = summarize_matrix_list([r['post_corr_mat'] for r in seed_recs])
            results[label][m_name] = agg

            print(
                f"  {label:15s} | {m_name:15s} | RMSD={agg['rmsd']['mean']:.4f} | "
                f"PredAUC={agg['pred_auc']['mean']:.4f} | r_th={agg['r_theta_max']['mean']:.4f} | "
                f"r(A)_sh={agg['r_a_sh']['mean']:.4f} | R0_off={agg['R0_offdiag']['mean']:.4f} | "
                f"PostCorr_off={agg['post_corr_offdiag']['mean']:.4f}"
            )
            R0_m = np.array(agg['R0_matrix']['mean'])
            print(f"    Mean R0 ({'/'.join(['Num', 'Alg', 'Geo', 'Dat'])}):\n{np.round(R0_m, 3)}")
    return results


def run_correlated_ablation(seeds, epochs=60):
    """20-seed correlated-MIRT factorial ablation study (Table S3)."""
    print(f'\nRunning Correlated MIRT Factorial Ablation ({len(seeds)} seeds, 50% sparsity)...')
    variants = ['STD-MIRT', 'LLR-MIRT', 'C-MIRT-LinDIF', 'C-MIRT-NoDIF', 'C-MIRT (Full)']
    per_var = {v: [] for v in variants}

    for s in seeds:
        data = generate_context_mirt_data(
            n_users=2500, n_items=60, n_dims=3, n_bg_features=6,
            sparse_rate=0.50, dif_ratio=0.15, theta_corr=0.50, seed=s,
        )
        X = data['X']
        true_theta = data['true_theta']
        true_a = data['a'].numpy()
        true_b = data['b'].numpy()
        responses = data['responses']
        obs_mask = data['obs_mask']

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

        for v_name in variants:
            torch.manual_seed(s)
            np.random.seed(s)
            if v_name == 'C-MIRT-LinDIF':
                mtype, freeze = 'LLR-MIRT+DIF', False
            elif v_name == 'C-MIRT-NoDIF':
                mtype, freeze = 'C-MIRT', True
            elif v_name == 'C-MIRT (Full)':
                mtype, freeze = 'C-MIRT', False
            else:
                mtype, freeze = v_name, False

            trained, elapsed = train_model(
                mtype, tr_resp, tr_mask, tr_X, n_items, n_dims, n_bg,
                epochs=epochs, correlated=True, freeze_gamma=freeze,
            )
            logits, post_mu, mod_obj, _ = forward_eval(mtype, trained, te_resp, te_mask, te_X)
            probs = torch.sigmoid(logits).numpy()
            post_mu_np = post_mu.numpy()

            aligned_theta, _, _, _, _ = similarity_procrustes(te_theta_np, post_mu_np)
            theta_rmse = float(np.sqrt(np.mean((aligned_theta - te_theta_np) ** 2)))
            r_theta_proc = float(np.mean([pearsonr(aligned_theta[:, k], te_theta_np[:, k])[0] for k in range(n_dims)]))
            _, b_rmse = linear_scale_match(mod_obj.b.detach().cpu().numpy(), true_b)
            _, a_rmse = procrustes_a_metrics(mod_obj.a.detach().cpu().numpy(), true_a)
            rmsd = compute_item_rmsd(te_resp_np, te_mask_np, probs, post_mu_np)
            pred_auc = float(roc_auc_score(te_resp_np[unobs], probs[unobs]))
            pred_acc = float(accuracy_score(te_resp_np[unobs], (probs[unobs] >= 0.5).astype(int)))

            per_var[v_name].append({
                'theta_rmse': theta_rmse,
                'b_rmse': b_rmse,
                'a_rmse': a_rmse,
                'rmsd': rmsd,
                'pred_auc': pred_auc,
                'pred_acc': pred_acc,
                'r_theta_proc': r_theta_proc,
                'time': elapsed,
            })

    summary = {}
    for v_name, recs in per_var.items():
        summary[v_name] = {
            k: summarize_list([r[k] for r in recs])
            for k in ['theta_rmse', 'b_rmse', 'a_rmse', 'rmsd', 'pred_auc', 'pred_acc', 'r_theta_proc', 'time']
        }
        print(
            f"  {v_name:14s} | th={summary[v_name]['theta_rmse']['mean']:.4f}({summary[v_name]['theta_rmse']['sd']:.4f}) | "
            f"b={summary[v_name]['b_rmse']['mean']:.4f} | a={summary[v_name]['a_rmse']['mean']:.4f} | "
            f"RMSD={summary[v_name]['rmsd']['mean']:.4f}({summary[v_name]['rmsd']['sd']:.4f}) | "
            f"AUC={summary[v_name]['pred_auc']['mean']:.4f}({summary[v_name]['pred_auc']['sd']:.4f}) | "
            f"ACC={summary[v_name]['pred_acc']['mean']*100:.2f}% | "
            f"r_proc={summary[v_name]['r_theta_proc']['mean']:.4f}"
        )
    return summary


def main():
    Q_timss, _ = build_timss_q_matrix()
    sim_seeds = list(range(20))
    timss_seeds = [42, 100, 200, 300, 400]

    conf_sim = run_confirmatory_synthetic(sim_seeds, epochs=150)
    conf_timss = run_confirmatory_timss(Q_timss, seeds=timss_seeds, epochs=150)
    corr_ablation = run_correlated_ablation(sim_seeds, epochs=60)

    out = {
        'domains_order': TIMSS_DOMAINS,
        'confirmatory_synthetic': conf_sim,
        'confirmatory_timss': conf_timss,
        'correlated_ablation': corr_ablation,
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, 'confirmatory_and_ablation.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2)
    print(f'\nSaved results to {out_path}')


if __name__ == '__main__':
    main()
