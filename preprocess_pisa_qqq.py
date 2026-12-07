import os
import numpy as np
import pyreadstat

"""
Merge PISA 2022 cognitive responses and response times (CY08MSP_STU_COG.SAV)
with official student background and WLE questionnaire indices (CY08MSP_STU_QQQ.SAV)
by student ID (CNTSTUID) for Singapore (SGP), United States (USA), and Chile (CHL).

Excludes sampling design indicators (BOOKID, STRATUM, WVARSTRR, survey weights)
and excludes plausible values (PV*) from the covariate matrix.
"""

default_datasets_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "raw_data"))
DATASETS_DIR = os.environ.get("CONTEXTMIRT_DATA_DIR", os.environ.get("DATASETS_DIR", default_datasets_dir))
OUTPUT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "data"))

PISA_QQQ_BG_COLS = [
    "ST001D01T", "ST004D01T", "AGE", "GRADE", "ISCEDP", "IMMIG", "REPEAT",
    "MISSSC", "SKIPPING", "TARDYSD", "EXERPRAC", "WORKPAY", "WORKHOME",
    "EXPECEDU", "DURECEC", "BSMJ", "SISCO", "EFFORT1", "EFFORT2",
    "MATHPREF", "MATHEASE", "MATHMOT", "RELATST", "BELONG", "BULLIED",
    "FEELSAFE", "SCHRISK", "GROSAGR", "FAMSUP", "DISCLIM", "TEACHSUP",
    "COGACRCO", "COGACMCO", "EXPOFA", "EXPO21ST", "MATHEFF", "MATHEF21",
    "FAMCON", "ANXMAT", "MATHPERS",
    "MISCED", "FISCED", "HISCED", "PAREDINT", "BMMJ1", "BFMJ2", "HISEI",
    "ICTRES", "HOMEPOS", "ESCS",
]


PISA_NOMINAL_COLS = ("ISCEDP", "IMMIG")


def encode_pisa_nominal_matrix(X_raw, col_names, nominal_cols=PISA_NOMINAL_COLS):
    """One-hot encode nominal PISA indicators (drop-first reference coding) while preserving NaN masks."""
    out_cols = []
    out_names = []
    for idx, col in enumerate(col_names):
        vals = X_raw[:, idx].astype(np.float32)
        if col not in nominal_cols:
            out_cols.append(vals)
            out_names.append(col)
            continue
        valid = vals[~np.isnan(vals)]
        cats = sorted(int(round(v)) for v in np.unique(valid))
        if len(cats) <= 1:
            continue
        # Drop first category as reference level to avoid collinearity
        for cat in cats[1:]:
            ind = np.where(np.isnan(vals), np.nan, (np.round(vals) == cat).astype(np.float32)).astype(np.float32)
            out_cols.append(ind)
            out_names.append(f"{col}_{cat}")
    return np.stack(out_cols, axis=1).astype(np.float32), out_names


def preprocess_pisa_qqq():
    cog_path = os.path.join(DATASETS_DIR, "CY08MSP_STU_COG.SAV")
    qqq_path = os.path.join(DATASETS_DIR, "CY08MSP_STU_QQQ.SAV")
    if not os.path.exists(cog_path):
        raise FileNotFoundError(f"Missing PISA cognitive SAV file: {cog_path}")
    if not os.path.exists(qqq_path):
        raise FileNotFoundError(f"Missing PISA questionnaire SAV file: {qqq_path}")

    _, meta_cog = pyreadstat.read_sav(cog_path, metadataonly=True)
    _, meta_qqq = pyreadstat.read_sav(qqq_path, metadataonly=True)

    cm_s_all = [c for c in meta_cog.column_names if c.startswith("CM") and c.endswith("S")]
    cm_t_all = [c[:-1] + "TT" for c in cm_s_all if (c[:-1] + "TT") in meta_cog.column_names]
    cog_cols = ["CNT", "CNTSTUID"] + cm_s_all + cm_t_all
    df_cog, _ = pyreadstat.read_sav(cog_path, usecols=cog_cols)

    active_qqq_cols = [c for c in PISA_QQQ_BG_COLS if c in meta_qqq.column_names]
    qqq_usecols = ["CNT", "CNTSTUID", "PV1MATH"] + active_qqq_cols
    df_qqq, _ = pyreadstat.read_sav(qqq_path, usecols=qqq_usecols)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for country_code in ["SGP", "USA", "CHL"]:
        dc = df_cog[df_cog["CNT"] == country_code].copy()
        dq = df_qqq[df_qqq["CNT"] == country_code].drop(columns=["CNT"]).copy()
        df_m = dc.merge(dq, on="CNTSTUID", how="inner")

        non_nan_s = [c for c in cm_s_all if not df_m[c].isna().all()]
        n_items = len(non_nan_s)

        valid_counts = np.zeros(len(df_m))
        for col in non_nan_s:
            val = df_m[col].values
            valid_counts += (~np.isnan(val)) & (val != 6) & (val != 8)
        df_f = df_m[valid_counts >= 2].copy().reset_index(drop=True)
        n_students = len(df_f)

        Y = np.zeros((n_students, n_items), dtype=np.float32)
        Mask = np.zeros((n_students, n_items), dtype=np.float32)
        for j, col in enumerate(non_nan_s):
            vals = df_f[col].values
            valid_mask = (~np.isnan(vals)) & (vals != 6) & (vals != 8)
            correct_mask = np.isin(vals, [1, 2, 11, 12])
            Y[valid_mask & correct_mask, j] = 1.0
            Mask[valid_mask, j] = 1.0

        # Background questionnaire covariates: one-hot encode nominal indicators (ISCEDP, IMMIG)
        # while preserving NaNs for fold-specific median imputation and Z-scoring.
        x_raw_cols = [df_f[col].values.astype(np.float32) for col in active_qqq_cols]
        X_qqq_raw = np.stack(x_raw_cols, axis=1).astype(np.float32)
        X_qqq, encoded_qqq_cols = encode_pisa_nominal_matrix(X_qqq_raw, active_qqq_cols)

        # Clean summary timing features [Std_logRT, Mean_logRT]
        tt_cols = [c[:-1] + "TT" for c in non_nan_s if (c[:-1] + "TT") in df_f.columns]
        active_tt = [tc for tc in tt_cols if ((~np.isnan(df_f[tc].values)) & (df_f[tc].values >= 0.0)).mean() >= 0.05]
        raw_rt_mat = df_f[active_tt].values.astype(np.float32)
        with np.errstate(all="ignore"):
            raw_rt_mat = np.where(raw_rt_mat >= 0.0, np.log1p(raw_rt_mat / 1000.0), np.nan)
            mean_rt = np.nanmean(raw_rt_mat, axis=1).astype(np.float32)
            std_rt = np.nanstd(raw_rt_mat, axis=1).astype(np.float32)
        X_agg_rt = np.stack([std_rt, mean_rt], axis=1).astype(np.float32)
        X_qqq_rt = np.concatenate([X_qqq, X_agg_rt], axis=1).astype(np.float32)

        pv1math = df_f["PV1MATH"].values.astype(np.float32)

        out_path = os.path.join(OUTPUT_DIR, f"pisa_{country_code.lower()}_qqq_context.npz")
        np.savez(
            out_path,
            Y=Y,
            Mask=Mask,
            X_qqq=X_qqq,
            X_qqq_rt=X_qqq_rt,
            X_agg=X_agg_rt,
            pv1math=pv1math,
            n_items=n_items,
            qqq_cols=np.array(encoded_qqq_cols),
        )
        print(
            f"Saved {country_code} merged QQQ: n={n_students}, items={n_items}, "
            f"d_qqq={X_qqq.shape[1]}, d_qqq_rt={X_qqq_rt.shape[1]} -> {out_path}"
        )


if __name__ == "__main__":
    preprocess_pisa_qqq()
