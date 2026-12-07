import os
import sys
import json
import torch
import numpy as np
import pandas as pd
import pyreadstat
from sklearn.preprocessing import StandardScaler
from scipy.stats import pearsonr

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT_DIR)

from model_context_mirt import StandardMIRT, ContextMIRT_SparseDIF, compute_feature_attributions, impute_train_median
from preprocess_timss import TIMSS_BG_COLS

"""
Item-level and examinee-level diagnostic case study for Section 6.
Extracts fitted difficulty b, discrimination a, sparse DIF gamma (focusing on
IEA Restricted-Use item ME72045), and prior/posterior comparisons for boundary examinees.
"""

DATA_DIR = os.path.join(ROOT_DIR, "data")
RESULTS_DIR = os.path.join(ROOT_DIR, "results")
MODELS_DIR = os.path.join(RESULTS_DIR, "models_correlated")
default_datasets_dir = os.path.join(ROOT_DIR, "raw_data")
DATASETS_DIR = os.environ.get("CONTEXTMIRT_DATA_DIR", os.environ.get("DATASETS_DIR", default_datasets_dir))


def run_case_study():
    timss_data_path = os.path.join(DATA_DIR, "timss_sgp_context.npz")
    if not os.path.exists(timss_data_path):
        raise FileNotFoundError(f"Missing data file: {timss_data_path}")

    d = np.load(timss_data_path)
    Y, M, X, bsmmat = d['Y'], d['Mask'], d['X'], d['bsmmat']
    n_items, n_dims, n_bg = Y.shape[1], 4, X.shape[1]

    scaler = StandardScaler()
    X_norm = scaler.fit_transform(impute_train_median(X))

    Y_t = torch.as_tensor(Y, dtype=torch.float32)
    M_t = torch.as_tensor(M, dtype=torch.float32)
    X_norm_t = torch.as_tensor(X_norm, dtype=torch.float32)

    torch.manual_seed(400)
    np.random.seed(400)
    cmirt_model = ContextMIRT_SparseDIF(n_items, n_dims, n_bg, correlated=True)
    cmirt_weight = os.path.join(MODELS_DIR, "timss_sgp_context_C-MIRT.pt")
    if os.path.exists(cmirt_weight):
        cmirt_model.load_state_dict(torch.load(cmirt_weight, map_location='cpu'))
    else:
        opt = torch.optim.AdamW(cmirt_model.parameters(), lr=0.005, weight_decay=1e-4)
        cmirt_model.train()
        for _ in range(60):
            opt.zero_grad()
            l, _, _ = cmirt_model.compute_loss(Y_t, M_t, X_norm_t, kl_weight=0.01, l1_dif_weight=0.001)
            l.backward()
            opt.step()
    cmirt_model.eval()

    torch.manual_seed(400)
    np.random.seed(400)
    std_model = StandardMIRT(n_items, n_dims, correlated=True)
    std_weight = os.path.join(MODELS_DIR, "timss_sgp_context_STD-MIRT.pt")
    if os.path.exists(std_weight):
        std_model.load_state_dict(torch.load(std_weight, map_location='cpu'))
    else:
        opt = torch.optim.AdamW(std_model.parameters(), lr=0.005, weight_decay=1e-4)
        std_model.train()
        for _ in range(60):
            opt.zero_grad()
            l, _, _ = std_model.compute_loss(Y_t, M_t, kl_weight=0.01)
            l.backward()
            opt.step()
    std_model.eval()

    info_path = os.path.join(DATASETS_DIR, "T23_ItemInformation_G8.xlsx")
    if os.path.exists(info_path):
        item_info = pd.read_excel(info_path)
        math_info = item_info[item_info['Block'].str.contains('B_M', na=False)].copy()
        unique_items = sorted(math_info['Item ID'].unique().tolist())
        item_to_id = {iid: idx for idx, iid in enumerate(unique_items)}

        meta_records = []
        for iid in unique_items:
            sub = math_info[math_info['Item ID'] == iid]
            cd = sub['Content Domain'].iloc[0] if 'Content Domain' in sub.columns and len(sub) > 0 else 'Unknown'
            ta = sub['Topic Area'].iloc[0] if 'Topic Area' in sub.columns and len(sub) > 0 else 'Unknown'
            lbl = sub['Label'].iloc[0] if 'Label' in sub.columns and len(sub) > 0 else iid
            ss = sub['Secure Status'].iloc[0] if 'Secure Status' in sub.columns and len(sub) > 0 else 'Unknown'
            meta_records.append({"Item ID": iid, "Content Domain": cd, "Topic Area": ta, "Label": lbl, "Secure Status": ss})
        math_items = pd.DataFrame(meta_records)
    else:
        unique_items = [f"Item_{i}" for i in range(n_items)]
        item_to_id = {iid: idx for idx, iid in enumerate(unique_items)}
        math_items = pd.DataFrame({
            "Item ID": unique_items, "Content Domain": ["Unknown"] * n_items,
            "Topic Area": ["Unknown"] * n_items, "Label": unique_items, "Secure Status": ["Unknown"] * n_items,
        })

    a_mat = cmirt_model.a.detach().numpy()
    b_vec = cmirt_model.b.detach().numpy()
    gamma_mat = cmirt_model.gamma.detach().numpy()

    idx_target = item_to_id.get('ME72045', 55)
    target_gamma = gamma_mat[idx_target]
    top_f_idx = int(np.argmax(np.abs(target_gamma)))

    item_diagnostics = {
        "target_item": {
            "item_index": idx_target,
            "item_id": str(math_items.iloc[idx_target]['Item ID']),
            "secure_status": str(math_items.iloc[idx_target]['Secure Status']),
            "content_domain": str(math_items.iloc[idx_target]['Content Domain']),
            "topic_area": str(math_items.iloc[idx_target]['Topic Area']),
            "label": str(math_items.iloc[idx_target]['Label']),
            "difficulty_b": round(float(b_vec[idx_target]), 4),
            "discrimination_a": [round(float(v), 3) for v in a_mat[idx_target]],
            "top_moderating_feature": TIMSS_BG_COLS[top_f_idx] if top_f_idx < len(TIMSS_BG_COLS) else f"X_{top_f_idx}",
            "top_moderating_gamma": round(float(target_gamma[top_f_idx]), 4),
        }
    }

    top_dif_item_indices = np.argsort(np.abs(gamma_mat).max(axis=1))[::-1][:5]
    top_dif_list = []
    for idx in top_dif_item_indices:
        f_idx = int(np.argmax(np.abs(gamma_mat[idx])))
        top_dif_list.append({
            "item_index": int(idx),
            "item_id": str(math_items.iloc[idx]['Item ID']),
            "secure_status": str(math_items.iloc[idx]['Secure Status']),
            "difficulty_b": round(float(b_vec[idx]), 4),
            "discrimination_mean": round(float(a_mat[idx].mean()), 3),
            "max_gamma": round(float(gamma_mat[idx, f_idx]), 4),
            "feature_name": TIMSS_BG_COLS[f_idx] if f_idx < len(TIMSS_BG_COLS) else f"X_{f_idx}",
        })
    item_diagnostics["top_dif_items"] = top_dif_list

    with torch.no_grad():
        _, cm_post_mu, cm_post_logvar, cm_prior_mu, cm_prior_logvar, _ = cmirt_model(Y_t, M_t, X_norm_t)
        _, std_post_mu, std_post_logvar, _ = std_model(Y_t, M_t)
        cm_post_var = torch.exp(cm_post_logvar).mean(dim=1).numpy()
        cm_prior_var = torch.exp(cm_prior_logvar).mean(dim=1).numpy()
        std_post_var = torch.exp(std_post_logvar).mean(dim=1).numpy()

    idstud_list = None
    sav_t = os.path.join(DATASETS_DIR, "bsasgpm8.sav")
    if os.path.exists(sav_t):
        df_raw, _ = pyreadstat.read_sav(sav_t)
        math_cols_in_df = [c for c in unique_items if c in df_raw.columns]
        valid_counts = df_raw[math_cols_in_df].notna().sum(axis=1)
        df_f = df_raw[valid_counts >= 3].copy().reset_index(drop=True)
        idstud_list = df_f["IDSTUD"].astype(int).tolist()

    admin_correct = np.where((M[:, idx_target] == 1) & (Y[:, idx_target] == 1))[0]
    admin_incorrect = np.where((M[:, idx_target] == 1) & (Y[:, idx_target] == 0))[0]
    stu_A_idx = int(admin_correct[np.argmax(bsmmat[admin_correct])]) if len(admin_correct) > 0 else 0
    stu_B_idx = int(admin_incorrect[np.argmin(bsmmat[admin_incorrect])]) if len(admin_incorrect) > 0 else 1

    student_diagnostics = {}
    for label, s_idx in [("Student_A", stu_A_idx), ("Student_B", stu_B_idx)]:
        student_diagnostics[label] = {
            "index": s_idx,
            "student_id": idstud_list[s_idx] if idstud_list is not None else s_idx,
            "official_pv": round(float(bsmmat[s_idx]), 2),
            "observed_correct_ratio": round(float(Y[s_idx, M[s_idx] == 1].mean()), 3),
            "prior_mu": [round(float(v), 3) for v in cm_prior_mu[s_idx].numpy()],
            "prior_variance": round(float(cm_prior_var[s_idx]), 4),
            "cmirt_posterior_mu": [round(float(v), 3) for v in cm_post_mu[s_idx].numpy()],
            "cmirt_posterior_variance": round(float(cm_post_var[s_idx]), 4),
            "std_mirt_posterior_variance": round(float(std_post_var[s_idx]), 4),
            "uncertainty_reduction_percent": round(
                float((std_post_var[s_idx] - cm_post_var[s_idx]) / std_post_var[s_idx] * 100.0), 2
            ),
        }

    timss_attributions = compute_feature_attributions(cmirt_model, X_norm_t)
    top_attr_indices = np.argsort(timss_attributions)[::-1][:10]

    questionnaire_insights = []
    for rank, f_idx in enumerate(top_attr_indices):
        f_name = TIMSS_BG_COLS[f_idx] if f_idx < len(TIMSS_BG_COLS) else f"X_{f_idx}"
        valid_mask = np.isfinite(X[:, f_idx]) & np.isfinite(bsmmat)
        corr_with_pv, _ = (
            pearsonr(X[valid_mask, f_idx], bsmmat[valid_mask])
            if valid_mask.sum() > 2 and np.std(X[valid_mask, f_idx]) > 1e-8
            else (0.0, 1.0)
        )
        questionnaire_insights.append({
            "rank": rank + 1,
            "feature_code": f_name,
            "attribution_percent": round(float(timss_attributions[f_idx]), 3),
            "correlation_with_pv": round(float(corr_with_pv), 4),
        })

    full_case_results = {
        "item_diagnostics": item_diagnostics,
        "student_diagnostics": student_diagnostics,
        "questionnaire_insights": questionnaire_insights,
    }

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_file = os.path.join(RESULTS_DIR, "case_study_results.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(full_case_results, f, indent=4)

    print(f"Saved case study results to {out_file}")
    print(json.dumps(full_case_results, indent=2))


if __name__ == "__main__":
    run_case_study()
