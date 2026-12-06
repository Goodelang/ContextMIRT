import os
import numpy as np
import pandas as pd
import pyreadstat

"""
Preprocessing script for TIMSS 2023 Grade 8 Mathematics datasets.

Reads original IEA SPSS (.sav) and Excel item-information files into compressed .npz archives:
- Y: (N, J) binary response matrix
- Mask: (N, J) administration mask
- X: (N, 99) unstandardized background and science-item covariate matrix
- bsmmat: (N,) operational plausible values (BSMMAT01)
- n_items: total number of mathematics items
"""

default_datasets_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "raw_data"))
DATASETS_DIR = os.environ.get("CONTEXTMIRT_DATA_DIR", os.environ.get("DATASETS_DIR", default_datasets_dir))
OUTPUT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "data"))

TIMSS_BG_COLS = [
    'ITSEX', 'BSDAGE', 'SE72002', 'SE72403A', 'SE72403B', 'SE72403C', 'SE72403D', 'SE72403', 'SE72021', 'SE72082',
    'SE72066', 'SE72063', 'SE72102', 'SE72141A', 'SE72141B', 'SE72921', 'SE72234', 'SE72251', 'SE72284', 'SE72345A',
    'SE72345B', 'SE72345C', 'SE72345D', 'SE72345E', 'SE72345F', 'SE72345G', 'SE72345', 'SE72349', 'SE72363', 'SE72078',
    'SE72460', 'SE72000A', 'SE72000B', 'SE72000C', 'SE72000D', 'SE72000E', 'SE72000', 'SE72901', 'SE72038', 'SE72120',
    'SE72143A', 'SE72143B', 'SE72143C', 'SE72143D', 'SE72143', 'SE72523', 'SE72168', 'SE72205', 'SE72293', 'SE72280A',
    'SE72280B', 'SE72370', 'SE72329', 'SE72033A', 'SE72033B', 'SE72033C', 'SE72033D', 'SE72033E', 'SE72033', 'SE72440',
    'SE72032', 'SE72031', 'SE72086', 'SE72005', 'SE72123', 'SE72116', 'SE72920', 'SE72294', 'SE72231', 'SE72261A',
    'SE72261B', 'SE72261C', 'SE72261D', 'SE72261E', 'SE72261', 'SE72348', 'SE72720', 'SE72011', 'SE72905A', 'SE72905B',
    'SE72905C', 'SE72905D', 'SE72905', 'SE72049', 'SE72016A', 'SE72016B', 'SE72016', 'SE72451', 'SE72074', 'SE72091',
    'SE72109', 'SE72140', 'SE72132', 'SE72209', 'SE72210', 'SE72249', 'SE72323', 'SE72368', 'SE72303'
]

TIMSS_BOOKLET_BLOCKS = {
    1: ['B_MD1', 'B_MM1'], 2: ['B_MD2', 'B_MD3'], 3: ['B_MD2', 'B_MM2'],
    4: ['B_MD1', 'B_MD5'], 5: ['B_MD3', 'B_MM3'], 6: ['B_MD4', 'B_MM4'],
    7: ['B_MD4', 'B_MD5'], 8: ['B_ME1', 'B_MM1'], 9: ['B_ME1', 'B_ME2'],
    10: ['B_ME2', 'B_MM2'], 11: ['B_ME3', 'B_ME5'], 12: ['B_ME3', 'B_MM3'],
    13: ['B_ME4', 'B_MM4'], 14: ['B_ME4', 'B_ME5']
}


def preprocess_timss_country(code="sgp"):
    """Preprocess TIMSS 2023 Grade 8 data for a given country code."""
    sav_path = os.path.join(DATASETS_DIR, f"bsa{code}m8.sav")
    info_path = os.path.join(DATASETS_DIR, "T23_ItemInformation_G8.xlsx")

    if not os.path.exists(sav_path):
        print(f"Missing TIMSS file: {sav_path}")
        return

    print(f"\nPreprocessing TIMSS 2023 ({code.upper()})...")
    df, meta = pyreadstat.read_sav(sav_path)
    item_info = pd.read_excel(info_path)
    math_info = item_info[item_info['Block'].str.contains('B_M', na=False)].copy()
    unique_items = sorted(math_info['Item ID'].unique().tolist())
    item_to_id = {iid: idx for idx, iid in enumerate(unique_items)}
    n_items = len(unique_items)

    item_correct_codes = {}
    for col in meta.column_names:
        if col.startswith('M'):
            labels = meta.variable_value_labels.get(col, {})
            correct_codes = []
            for val, lab in labels.items():
                lab_lower = lab.lower()
                if '*' in lab or ('correct' in lab_lower and 'incorrect' not in lab_lower):
                    correct_codes.append(val)
            item_correct_codes[col] = correct_codes

    math_cols_in_df = [c for c in unique_items if c in df.columns]
    valid_counts = df[math_cols_in_df].notna().sum(axis=1)
    df_filtered = df[valid_counts >= 3].copy().reset_index(drop=True)
    n_students = len(df_filtered)

    Y = np.zeros((n_students, n_items), dtype=np.float32)
    Mask = np.zeros((n_students, n_items), dtype=np.float32)

    for i, row in enumerate(df_filtered.itertuples()):
        book_id = getattr(row, 'IDBOOK', 1)
        for b in TIMSS_BOOKLET_BLOCKS.get(book_id, []):
            block_items = math_info[math_info['Block'] == b]['Item ID'].tolist()
            for item_id in block_items:
                if hasattr(row, item_id):
                    val = getattr(row, item_id)
                    if pd.isna(val):
                        continue
                    labels = meta.variable_value_labels.get(item_id, {})
                    lab = labels.get(val, "").lower()
                    if 'not reached' in lab:
                        continue

                    is_correct = 1 if (val in item_correct_codes.get(item_id, []) or 'partial' in lab) else 0
                    j = item_to_id[item_id]
                    Y[i, j] = is_correct
                    Mask[i, j] = 1.0

    # Preserve NaNs here; training-fold median imputation and Z-scoring occur in experiment scripts
    X_cols = []
    for c in TIMSS_BG_COLS:
        if c in df_filtered.columns:
            series = df_filtered[c]
        else:
            series = pd.Series(np.zeros(n_students))

        if not pd.api.types.is_numeric_dtype(series):
            series = pd.Series(pd.factorize(series)[0], dtype=np.float32)
            series[series == -1] = np.nan
        else:
            series = series.astype(np.float32)

        X_cols.append(series.values)

    X = np.stack(X_cols, axis=1).astype(np.float32)
    bsmmat = (
        df_filtered['BSMMAT01'].values.astype(np.float32)
        if 'BSMMAT01' in df_filtered.columns
        else np.zeros(n_students, dtype=np.float32)
    )

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, f"timss_{code.lower()}_context.npz")
    np.savez(out_path, Y=Y, Mask=Mask, X=X, bsmmat=bsmmat, n_items=n_items)
    print(f"Saved TIMSS {code.upper()}: {out_path} (n={n_students}, items={n_items}, d_bg={X.shape[1]})")


if __name__ == "__main__":
    for code in ['sgp', 'usa', 'chl']:
        preprocess_timss_country(code)
