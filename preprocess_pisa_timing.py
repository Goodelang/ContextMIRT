import os
import numpy as np
import pyreadstat

"""
Extract mathematics responses, item-level log-transformed response times (CM*TT),
and summary pacing indices [Std_logRT, Mean_logRT] from PISA 2022 CY08MSP_STU_COG.SAV
for Singapore (SGP), United States (USA), and Chile (CHL).
"""

default_datasets_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "raw_data"))
DATASETS_DIR = os.environ.get("CONTEXTMIRT_DATA_DIR", os.environ.get("DATASETS_DIR", default_datasets_dir))
OUTPUT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "data"))


def preprocess_pisa_timing():
    sav_path = os.path.join(DATASETS_DIR, "CY08MSP_STU_COG.SAV")
    if not os.path.exists(sav_path):
        raise FileNotFoundError(f"Missing PISA cognitive SAV file: {sav_path}")

    _, meta_only = pyreadstat.read_sav(sav_path, metadataonly=True)
    cm_s_all = [c for c in meta_only.column_names if c.startswith("CM") and c.endswith("S")]
    cm_t_all = [c[:-1] + "TT" for c in cm_s_all if (c[:-1] + "TT") in meta_only.column_names]

    usecols = ["CNT"] + cm_s_all + cm_t_all
    df_all, _ = pyreadstat.read_sav(sav_path, usecols=usecols)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for country_code in ["SGP", "USA", "CHL"]:
        df_c = df_all[df_all["CNT"] == country_code].copy().reset_index(drop=True)
        non_nan_s = [c for c in cm_s_all if not df_c[c].isna().all()]
        n_items = len(non_nan_s)

        valid_counts = np.zeros(len(df_c))
        for col in non_nan_s:
            val = df_c[col].values
            valid_counts += (~np.isnan(val)) & (val != 6) & (val != 8)
        df_f = df_c[valid_counts >= 2].copy().reset_index(drop=True)
        n_students = len(df_f)

        Y = np.zeros((n_students, n_items), dtype=np.float32)
        Mask = np.zeros((n_students, n_items), dtype=np.float32)
        for j, col in enumerate(non_nan_s):
            vals = df_f[col].values
            valid_mask = (~np.isnan(vals)) & (vals != 6) & (vals != 8)
            correct_mask = np.isin(vals, [1, 2, 11, 12])
            Y[valid_mask & correct_mask, j] = 1.0
            Mask[valid_mask, j] = 1.0

        # Retain timing columns observed in at least 5% of students (NaNs preserved for per-fold imputation)
        tt_cols = [c[:-1] + "TT" for c in non_nan_s if (c[:-1] + "TT") in df_f.columns]
        active_tt = []
        rt_cols_data = []
        for tc in tt_cols:
            vals = df_f[tc].values.astype(np.float32)
            valid = (~np.isnan(vals)) & (vals >= 0.0)
            if valid.mean() >= 0.05:
                log_rt = np.full(n_students, np.nan, dtype=np.float32)
                log_rt[valid] = np.log1p(vals[valid] / 1000.0)  # PISA timing is in ms
                rt_cols_data.append(log_rt)
                active_tt.append(tc)

        X_item_rt = np.stack(rt_cols_data, axis=1).astype(np.float32)

        raw_rt_mat = df_f[active_tt].values.astype(np.float32)
        with np.errstate(all="ignore"):
            raw_rt_mat = np.where(raw_rt_mat >= 0.0, np.log1p(raw_rt_mat / 1000.0), np.nan)
            mean_rt = np.nanmean(raw_rt_mat, axis=1).astype(np.float32)
            std_rt = np.nanstd(raw_rt_mat, axis=1).astype(np.float32)
        X_agg_rt = np.stack([std_rt, mean_rt], axis=1).astype(np.float32)

        pv1math = (
            df_f["PV1MATH"].values.astype(np.float32)
            if "PV1MATH" in df_f.columns
            else np.zeros(n_students, dtype=np.float32)
        )

        out_path = os.path.join(OUTPUT_DIR, f"pisa_{country_code.lower()}_itemrt_context.npz")
        np.savez(
            out_path,
            Y=Y,
            Mask=Mask,
            X=X_item_rt,
            X_agg=X_agg_rt,
            pv1math=pv1math,
            n_items=n_items,
            rt_cols=np.array(active_tt),
        )
        print(f"Saved {country_code}: n={n_students}, items={n_items}, item_rt_dims={X_item_rt.shape[1]} -> {out_path}")


if __name__ == "__main__":
    preprocess_pisa_timing()
