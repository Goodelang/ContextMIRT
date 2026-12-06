import numpy as np
import torch
from scipy.special import expit


def _sample_correlated_gaussian(n_users, dim, rho=0.3, scale=1.0):
    cov = np.full((dim, dim), rho * (scale ** 2), dtype=np.float32)
    np.fill_diagonal(cov, scale ** 2)
    L = np.linalg.cholesky(cov)
    Z = np.random.randn(n_users, dim).astype(np.float32)
    return np.matmul(Z, L.T)


def generate_context_mirt_data(
    n_users=2500,
    n_items=60,
    n_dims=3,
    n_bg_features=6,
    sparse_rate=0.7,
    dif_ratio=0.15,
    theta_corr=0.5,
    seed=42,
):
    """
    Simulate multidimensional binary item responses with correlated latent traits,
    non-linear latent regression, and sparse item-level DIF shifts.
    """
    np.random.seed(seed)
    torch.manual_seed(seed)

    X = _sample_correlated_gaussian(n_users, n_bg_features, rho=0.3, scale=1.0)

    if n_bg_features == 6 and n_dims == 3:
        W_sim = np.array([
            [0.55, 0.30, 0.35],
            [0.40, 0.60, 0.20],
            [0.25, 0.40, 0.50],
            [0.20, 0.15, 0.25],
            [0.15, 0.20, 0.15],
            [0.00, 0.00, 0.00],
        ], dtype=np.float32)
    else:
        W_sim = np.random.uniform(0.15, 0.55, size=(n_bg_features, n_dims)).astype(np.float32)
        if n_bg_features > 1:
            W_sim[-1, :] = 0.0

    # Correlated trait residual covariance: 0.25 * R_theta
    residual = _sample_correlated_gaussian(n_users, n_dims, rho=theta_corr, scale=0.5)
    true_theta = 1.5 * np.tanh(np.matmul(X, W_sim)) + residual

    a = np.random.uniform(0.5, 2.0, size=(n_items, n_dims)).astype(np.float32)
    b = np.random.uniform(-2.0, 2.0, size=(n_items,)).astype(np.float32)

    Gamma_DIF = np.zeros((n_items, n_bg_features), dtype=np.float32)
    n_dif_items = int(n_items * dif_ratio)
    if n_dif_items > 0 and n_bg_features > 1:
        dif_item_indices = np.random.choice(n_items, size=n_dif_items, replace=False)
        active_features = max(1, n_bg_features - 1)
        for item_idx in dif_item_indices:
            feat_idx = np.random.choice(active_features)
            Gamma_DIF[item_idx, feat_idx] = np.random.choice([-0.8, -0.5, 0.5, 0.8])

    logits = np.matmul(true_theta, a.T) - b + np.matmul(X, Gamma_DIF.T)
    prob = expit(np.clip(logits, -35.0, 35.0))
    responses = (np.random.rand(n_users, n_items) < prob).astype(np.float32)
    obs_mask = (np.random.rand(n_users, n_items) > sparse_rate).astype(np.float32)

    true_theta_corr = np.corrcoef(true_theta, rowvar=False).astype(np.float32)

    return {
        "X": torch.as_tensor(X),
        "true_theta": torch.as_tensor(true_theta),
        "true_theta_corr": torch.as_tensor(true_theta_corr),
        "a": torch.as_tensor(a),
        "b": torch.as_tensor(b),
        "Gamma_DIF": torch.as_tensor(Gamma_DIF),
        "responses": torch.as_tensor(responses),
        "obs_mask": torch.as_tensor(obs_mask),
        "Gamma": torch.as_tensor(W_sim),
    }


def generate_highdim_subgroup_data(
    n_users=2500,
    n_items=60,
    n_dims=3,
    n_bg_features=50,
    sparse_rate=0.5,
    dif_ratio=0.15,
    theta_corr=0.5,
    seed=42,
):
    """
    Simulate high-dimensional background covariates (default d_bg=50) with explicit
    subgroups (binary gender indicator and three SES tiers), non-linear saturation
    plus interaction effects, correlated traits, and sparse DIF shifts.
    """
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Construct correlated background covariates
    X = _sample_correlated_gaussian(n_users, n_bg_features, rho=0.25, scale=1.0)

    # Column 0: binary subgroup indicator (-1, +1)
    group_bin = np.random.choice([-1.0, 1.0], size=n_users).astype(np.float32)
    X[:, 0] = group_bin

    # Column 1: SES continuous proxy discretized into 3 ordered tiers {0, 1, 2}
    ses_cont = X[:, 1].copy()
    q33, q66 = np.quantile(ses_cont, [1.0 / 3.0, 2.0 / 3.0])
    ses_tier = np.digitize(ses_cont, bins=[q33, q66]).astype(np.int64)

    # Active signal across first 8 (d_bg<=50) or 15 (d_bg>50) covariates; remaining are zero
    if n_bg_features <= 50:
        n_active = min(8, n_bg_features)
        W_active = np.array([
            [0.35, 0.20, 0.15],
            [0.65, 0.45, 0.40],
            [0.45, 0.60, 0.25],
            [0.30, 0.40, 0.55],
            [0.25, 0.20, 0.30],
            [0.20, 0.25, 0.20],
            [-0.30, -0.25, -0.20],
            [0.15, -0.20, 0.25],
        ], dtype=np.float32)[:n_active]
        W_full = np.zeros((n_bg_features, n_dims), dtype=np.float32)
        W_full[:n_active, :] = W_active
        linear_part = np.matmul(X, W_full)
        interaction = (0.35 * (X[:, 1] * X[:, 2])[:, None]).astype(np.float32)
    else:
        n_active = min(15, n_bg_features)
        W_active = np.array([
            [0.35, 0.20, 0.15],
            [0.60, 0.40, 0.35],
            [0.40, 0.55, 0.25],
            [0.30, 0.35, 0.50],
            [0.25, 0.20, 0.30],
            [0.20, 0.25, 0.20],
            [-0.25, -0.20, -0.15],
            [0.15, -0.20, 0.25],
            [0.22, 0.18, 0.12],
            [-0.18, 0.24, -0.15],
            [0.16, -0.14, 0.22],
            [0.14, 0.16, -0.20],
            [-0.20, -0.12, 0.18],
            [0.12, 0.20, 0.16],
            [-0.15, 0.14, -0.18],
        ], dtype=np.float32)[:n_active]
        W_full = np.zeros((n_bg_features, n_dims), dtype=np.float32)
        W_full[:n_active, :] = W_active
        linear_part = np.matmul(X, W_full)
        interaction = (
            0.35 * (X[:, 1] * X[:, 2])[:, None]
            - 0.25 * (X[:, 3] ** 2)[:, None]
        ).astype(np.float32)

    residual = _sample_correlated_gaussian(n_users, n_dims, rho=theta_corr, scale=0.5)
    true_theta = 1.5 * np.tanh(linear_part + 0.5 * interaction) + residual

    a = np.random.uniform(0.5, 2.0, size=(n_items, n_dims)).astype(np.float32)
    b = np.random.uniform(-2.0, 2.0, size=(n_items,)).astype(np.float32)

    Gamma_DIF = np.zeros((n_items, n_bg_features), dtype=np.float32)
    n_dif_items = int(n_items * dif_ratio)
    if n_dif_items > 0:
        dif_item_indices = np.random.choice(n_items, size=n_dif_items, replace=False)
        for item_idx in dif_item_indices:
            feat_idx = np.random.choice(n_active)
            Gamma_DIF[item_idx, feat_idx] = np.random.choice([-0.8, -0.5, 0.5, 0.8])

    logits = np.matmul(true_theta, a.T) - b + np.matmul(X, Gamma_DIF.T)
    prob = expit(np.clip(logits, -35.0, 35.0))
    responses = (np.random.rand(n_users, n_items) < prob).astype(np.float32)
    obs_mask = (np.random.rand(n_users, n_items) > sparse_rate).astype(np.float32)

    return {
        "X": torch.as_tensor(X),
        "true_theta": torch.as_tensor(true_theta),
        "group_bin": torch.as_tensor(group_bin),
        "ses_tier": torch.as_tensor(ses_tier),
        "a": torch.as_tensor(a),
        "b": torch.as_tensor(b),
        "Gamma_DIF": torch.as_tensor(Gamma_DIF),
        "responses": torch.as_tensor(responses),
        "obs_mask": torch.as_tensor(obs_mask),
    }


def generate_endogenous_rt_data(
    n_users=2500,
    n_items=60,
    n_dims=3,
    n_bg_features=6,
    theta_effect_on_rt=0.6,
    rt_effect_on_y=0.4,
    sparse_rate=0.5,
    theta_corr=0.5,
    regime="mild",
    seed=42,
):
    """
    Simulate data where latent ability partially drives response time (theta -> RT),
    and RT directly affects item response logits (RT -> Y). Supports 'mild' (uniform
    linear mediation) and 'strong' (speed-accuracy confounding affecting half of items).
    """
    np.random.seed(seed)
    torch.manual_seed(seed)

    X_exo = _sample_correlated_gaussian(n_users, n_bg_features, rho=0.3, scale=1.0)
    W_sim = np.array([
        [0.55, 0.30, 0.35],
        [0.40, 0.60, 0.20],
        [0.25, 0.40, 0.50],
        [0.20, 0.15, 0.25],
        [0.15, 0.20, 0.15],
        [0.00, 0.00, 0.00],
    ], dtype=np.float32)

    residual = _sample_correlated_gaussian(n_users, n_dims, rho=theta_corr, scale=0.5)
    true_theta = 1.5 * np.tanh(np.matmul(X_exo, W_sim)) + residual

    a = np.random.uniform(0.5, 2.0, size=(n_items, n_dims)).astype(np.float32)
    b = np.random.uniform(-2.0, 2.0, size=(n_items,)).astype(np.float32)

    if regime == "strong":
        # Strong speed-accuracy confounding: higher theta yields faster responses (negative slope),
        # while slower pacing strongly aids later/complex items (half of pool, violating sparsity).
        latent_speed = np.random.randn(n_users).astype(np.float32)
        rt_noise = np.random.randn(n_users).astype(np.float32) * 0.3
        rt_feat = (-0.8 * true_theta[:, 0] + 0.6 * latent_speed + rt_noise).astype(np.float32)
        item_rt_weights = np.zeros((1, n_items), dtype=np.float32)
        item_rt_weights[0, : n_items // 2] = 0.9
        rt_shift = np.matmul(rt_feat[:, None], item_rt_weights)
    else:
        rt_noise = np.random.randn(n_users).astype(np.float32) * 0.6
        rt_feat = (theta_effect_on_rt * true_theta.mean(axis=1) + rt_noise).astype(np.float32)
        rt_shift = rt_effect_on_y * rt_feat[:, None]

    X_with_rt = np.concatenate([X_exo, rt_feat[:, None]], axis=1).astype(np.float32)

    logits = np.matmul(true_theta, a.T) - b + rt_shift
    prob = expit(np.clip(logits, -35.0, 35.0))
    responses = (np.random.rand(n_users, n_items) < prob).astype(np.float32)
    obs_mask = (np.random.rand(n_users, n_items) > sparse_rate).astype(np.float32)

    return {
        "X_exo": torch.as_tensor(X_exo),
        "X_with_rt": torch.as_tensor(X_with_rt),
        "true_theta": torch.as_tensor(true_theta),
        "a": torch.as_tensor(a),
        "b": torch.as_tensor(b),
        "responses": torch.as_tensor(responses),
        "obs_mask": torch.as_tensor(obs_mask),
    }
