import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_correlation_cholesky(raw_tril, n_dims):
    """Build unit-row-norm lower-triangular Cholesky factor L_R so R = L_R @ L_R^T is a valid correlation matrix."""
    L = torch.zeros(n_dims, n_dims, device=raw_tril.device, dtype=raw_tril.dtype)
    tril_idx = torch.tril_indices(n_dims, n_dims, offset=-1, device=raw_tril.device)
    L[tril_idx[0], tril_idx[1]] = raw_tril
    diag_idx = torch.arange(n_dims, device=raw_tril.device)
    L[diag_idx, diag_idx] = 1.0
    row_norms = torch.linalg.norm(L, dim=-1, keepdim=True) + 1e-8
    return L / row_norms


def build_posterior_cholesky(post_logvar, raw_tril, n_dims):
    """Assemble batched lower-triangular Cholesky factor L_q from log-variances and strictly lower entries."""
    batch_size = post_logvar.shape[0]
    L_q = torch.zeros(batch_size, n_dims, n_dims, device=post_logvar.device, dtype=post_logvar.dtype)
    diag_idx = torch.arange(n_dims, device=post_logvar.device)
    L_q[:, diag_idx, diag_idx] = torch.exp(0.5 * post_logvar)
    if raw_tril is not None and n_dims > 1:
        tril_idx = torch.tril_indices(n_dims, n_dims, offset=-1, device=post_logvar.device)
        L_q[:, tril_idx[0], tril_idx[1]] = raw_tril
    return L_q


def multivariate_normal_kl(mu_q, L_q, mu_p, L_p):
    """
    Closed-form KL divergence D_KL(N(mu_q, L_q L_q^T) || N(mu_p, L_p L_p^T)).
    L_q and L_p have shape (B, D, D) with strictly positive diagonals.
    """
    n_dims = mu_q.shape[-1]
    diag_q = torch.diagonal(L_q, dim1=-2, dim2=-1)
    diag_p = torch.diagonal(L_p, dim1=-2, dim2=-1)

    log_det_term = 2.0 * torch.sum(torch.log(diag_p + 1e-12) - torch.log(diag_q + 1e-12), dim=-1)

    # Solve L_p @ M = L_q  =>  tr(Sigma_p^{-1} Sigma_q) = ||M||_F^2
    M = torch.linalg.solve_triangular(L_p, L_q, upper=False)
    trace_term = torch.sum(M.pow(2), dim=(-2, -1))

    # Solve L_p @ y = (mu_q - mu_p)  =>  (mu_q - mu_p)^T Sigma_p^{-1} (mu_q - mu_p) = ||y||_2^2
    diff = (mu_q - mu_p).unsqueeze(-1)
    y = torch.linalg.solve_triangular(L_p, diff, upper=False).squeeze(-1)
    quad_term = torch.sum(y.pow(2), dim=-1)

    kl = 0.5 * (log_det_term - n_dims + trace_term + quad_term)
    return torch.clamp(kl, min=0.0).mean()


class ContextEncoder(nn.Module):
    """Maps background covariates X to conditional Gaussian prior parameters."""
    def __init__(self, n_bg_features, n_dims, hidden_dim=64, n_hidden_layers=2):
        super(ContextEncoder, self).__init__()
        layers = []
        in_dim = n_bg_features
        if n_hidden_layers == 1:
            dims = [hidden_dim]
        elif n_hidden_layers == 2:
            dims = [hidden_dim * 2, hidden_dim]
        else:
            dims = [hidden_dim * 2, hidden_dim] + [max(16, hidden_dim // 2)] * (n_hidden_layers - 2)
        for d in dims:
            layers.append(nn.Linear(in_dim, d))
            layers.append(nn.Tanh())
            in_dim = d
        self.net = nn.Sequential(*layers)
        self.fc_mu = nn.Linear(in_dim, n_dims)
        self.fc_logvar = nn.Linear(in_dim, n_dims)

    def forward(self, X):
        h = self.net(X)
        mu_0 = self.fc_mu(h)
        logvar_0 = torch.clamp(self.fc_logvar(h), min=-6.0, max=4.0)
        return mu_0, logvar_0


class VariationalThetaEncoder(nn.Module):
    """Amortized posterior encoder q(theta | Y, M) with optional correlated covariance factor."""
    def __init__(self, n_items, n_dims, hidden_dim=128, correlated=False):
        super(VariationalThetaEncoder, self).__init__()
        self.n_dims = n_dims
        self.correlated = correlated
        self.net = nn.Sequential(
            nn.Linear(n_items * 2, hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU()
        )
        self.fc_mu = nn.Linear(hidden_dim, n_dims)
        self.fc_logvar = nn.Linear(hidden_dim, n_dims)
        self.n_tril = (n_dims * (n_dims - 1)) // 2
        if correlated and self.n_tril > 0:
            self.fc_tril = nn.Linear(hidden_dim, self.n_tril)
            nn.init.zeros_(self.fc_tril.weight)
            nn.init.zeros_(self.fc_tril.bias)
        else:
            self.fc_tril = None

    def forward(self, responses, obs_mask):
        x_in = torch.cat([responses * obs_mask, obs_mask], dim=-1)
        h = self.net(x_in)
        mu = self.fc_mu(h)
        logvar = torch.clamp(self.fc_logvar(h), min=-6.0, max=4.0)
        if self.correlated:
            tril = self.fc_tril(h) if self.fc_tril is not None else None
            return mu, logvar, tril
        return mu, logvar


def count_parameters(model):
    """Return total number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def compute_feature_attributions(model, X_tensor):
    """Compute normalized gradient-based attribution percentages (%) for conditional prior covariates."""
    X_req = X_tensor.clone().detach().requires_grad_(True)
    was_training = model.training
    model.eval()
    prior_mu, _ = model.context_encoder(X_req)
    grad_list = []
    for k in range(prior_mu.shape[1]):
        if X_req.grad is not None:
            X_req.grad.zero_()
        prior_mu[:, k].sum().backward(retain_graph=True)
        grad_list.append(X_req.grad.abs().mean(dim=0).detach().cpu().numpy())
    if was_training:
        model.train()
    grads = np.mean(grad_list, axis=0)
    return (grads / (grads.sum() + 1e-8)) * 100.0


class _BaseVariationalMIRT(nn.Module):
    """Shared utilities for correlated/diagonal reparameterization and plausible value sampling."""
    def __init__(self, n_items, n_dims, correlated=False, q_mask=None):
        super().__init__()
        self.n_items = n_items
        self.n_dims = n_dims
        self.correlated = correlated
        if q_mask is not None:
            self.register_buffer("q_mask", torch.as_tensor(q_mask, dtype=torch.float32))
        else:
            self.q_mask = None
        self.a_raw = nn.Parameter(torch.randn(n_items, n_dims) * 0.1 + 0.5)
        self.b = nn.Parameter(torch.zeros(n_items))
        self.n_tril = (n_dims * (n_dims - 1)) // 2
        if correlated and self.n_tril > 0:
            self.prior_corr_raw = nn.Parameter(torch.zeros(self.n_tril))
        else:
            self.prior_corr_raw = None

    @property
    def a(self):
        a_pos = F.softplus(self.a_raw) + 1e-3
        if self.q_mask is not None:
            return a_pos * self.q_mask
        return a_pos

    def get_prior_correlation_matrix(self):
        """Return estimated D x D latent trait correlation matrix."""
        if not self.correlated or self.prior_corr_raw is None:
            return np.eye(self.n_dims, dtype=np.float32)
        with torch.no_grad():
            L_R = build_correlation_cholesky(self.prior_corr_raw, self.n_dims)
            R = torch.matmul(L_R, L_R.T)
            return R.cpu().numpy()

    def _prior_cholesky(self, prior_logvar):
        batch_size = prior_logvar.shape[0]
        prior_std = torch.exp(0.5 * prior_logvar)
        if self.prior_corr_raw is not None:
            L_R = build_correlation_cholesky(self.prior_corr_raw, self.n_dims)
        else:
            L_R = torch.eye(self.n_dims, device=prior_logvar.device, dtype=prior_logvar.dtype)
        # L_p = diag(prior_std) @ L_R  =>  L_p L_p^T = diag(sigma) R diag(sigma)
        return prior_std.unsqueeze(-1) * L_R.unsqueeze(0).expand(batch_size, -1, -1)

    def reparameterize(self, mu, logvar, tril=None):
        if self.training:
            if self.correlated:
                L_q = build_posterior_cholesky(logvar, tril, self.n_dims)
                eps = torch.randn(mu.shape[0], self.n_dims, 1, device=mu.device, dtype=mu.dtype)
                return mu + torch.bmm(L_q, eps).squeeze(-1)
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu

    def _compute_kl(self, post_mu, post_logvar, prior_mu, prior_logvar, post_tril=None):
        """Compute exact Gaussian KL divergence (correlated Cholesky or diagonal)."""
        if self.correlated:
            L_q = build_posterior_cholesky(post_logvar, post_tril, self.n_dims)
            L_p = self._prior_cholesky(prior_logvar)
            return multivariate_normal_kl(post_mu, L_q, prior_mu, L_p)
        prior_var = torch.exp(prior_logvar)
        post_var = torch.exp(post_logvar)
        return 0.5 * torch.sum(
            prior_logvar - post_logvar +
            (post_var + (post_mu - prior_mu).pow(2)) / (prior_var + 1e-8) - 1.0,
            dim=-1,
        ).mean()

    def _get_prior_params(self, X, batch_size, device, dtype):
        """Return examinee prior (mu_0, logvar_0) given covariates X when supported by the subclass."""
        if hasattr(self, "context_encoder") and X is not None:
            return self.context_encoder(X)
        if hasattr(self, "W_linear") and X is not None:
            prior_mu = torch.matmul(X, self.W_linear) + self.b_0
            clamped_logvar_0 = torch.clamp(self.logvar_0, -6.0, 4.0)
            prior_logvar = clamped_logvar_0.unsqueeze(0).expand_as(prior_mu)
            return prior_mu, prior_logvar
        return (
            torch.zeros(batch_size, self.n_dims, device=device, dtype=dtype),
            torch.zeros(batch_size, self.n_dims, device=device, dtype=dtype),
        )

    def sample_plausible_values(self, responses, obs_mask, X=None, n_draws=5, seed=None):
        """Draw n_draws plausible values from the amortized variational posterior q(theta | Y, M)."""
        if seed is not None:
            torch.manual_seed(seed)
        was_training = self.training
        self.eval()
        with torch.no_grad():
            enc_out = self.theta_encoder(responses, obs_mask)
            if self.correlated:
                post_mu, post_logvar, tril = enc_out
                L_q = build_posterior_cholesky(post_logvar, tril, self.n_dims)
                eps = torch.randn(n_draws, post_mu.shape[0], self.n_dims, 1, device=post_mu.device, dtype=post_mu.dtype)
                draws = post_mu.unsqueeze(0) + torch.matmul(L_q.unsqueeze(0), eps).squeeze(-1)
            else:
                post_mu, post_logvar = enc_out
                std = torch.exp(0.5 * post_logvar)
                eps = torch.randn(n_draws, post_mu.shape[0], self.n_dims, device=post_mu.device, dtype=post_mu.dtype)
                draws = post_mu.unsqueeze(0) + eps * std.unsqueeze(0)
        if was_training:
            self.train()
        return draws.cpu().numpy()

    def sample_conditional_plausible_values(
        self, responses, obs_mask, X=None, n_draws=20, n_newton_steps=8, X_dif=None, seed=None
    ):
        """
        Draw plausible values via test-time Laplace approximation to p(theta | Y, M, X).
        Initializes at the amortized encoder mean and runs damped Newton-Raphson on the
        strictly concave conditional log-posterior combining item likelihood and p(theta | X).
        """
        if seed is not None:
            torch.manual_seed(seed)
        was_training = self.training
        self.eval()
        with torch.no_grad():
            enc_out = self.theta_encoder(responses, obs_mask)
            post_mu = enc_out[0]
            batch_size = post_mu.shape[0]
            device, dtype = post_mu.device, post_mu.dtype

            prior_mu, prior_logvar = self._get_prior_params(X, batch_size, device, dtype)
            L_p = self._prior_cholesky(prior_logvar)
            P_0 = torch.cholesky_inverse(L_p)

            A = self.a
            b = self.b
            if hasattr(self, "gamma"):
                dif_in = X if X_dif is None else X_dif
                dif_offset = torch.matmul(dif_in, self.gamma.T) if dif_in is not None else 0.0
            else:
                dif_offset = 0.0

            eye_d = torch.eye(self.n_dims, device=device, dtype=dtype).unsqueeze(0).expand(batch_size, -1, -1)
            theta = post_mu.clone()

            for _ in range(n_newton_steps):
                logits = torch.matmul(theta, A.T) - b + dif_offset
                probs = torch.sigmoid(logits)
                grad = torch.matmul((responses - probs) * obs_mask, A) - torch.einsum(
                    "nij,nj->ni", P_0, theta - prior_mu
                )
                w = probs * (1.0 - probs) * obs_mask
                H = torch.einsum("nj,jd,je->nde", w, A, A) + P_0 + 1e-5 * eye_d
                step = torch.linalg.solve(H, grad.unsqueeze(-1)).squeeze(-1)
                step_norm = torch.linalg.norm(step, dim=-1, keepdim=True)
                damping = torch.clamp(2.0 / (step_norm + 1e-8), max=1.0)
                theta = theta + step * damping

            logits = torch.matmul(theta, A.T) - b + dif_offset
            probs = torch.sigmoid(logits)
            w = probs * (1.0 - probs) * obs_mask
            H = torch.einsum("nj,jd,je->nde", w, A, A) + P_0 + 1e-5 * eye_d
            cov = torch.linalg.inv(H)
            cov = 0.5 * (cov + cov.transpose(-1, -2)) + 1e-5 * eye_d
            L_cond = torch.linalg.cholesky(cov)

            eps = torch.randn(n_draws, batch_size, self.n_dims, device=device, dtype=dtype)
            draws = theta.unsqueeze(0) + torch.einsum("nij,mnj->mni", L_cond, eps)

        if was_training:
            self.train()
        return draws.cpu().numpy(), theta.cpu().numpy(), cov.cpu().numpy()


class StandardMIRT(_BaseVariationalMIRT):
    """Standard MIRT baseline with unconditional Gaussian prior (N(0, R_0) when correlated=True)."""
    def __init__(self, n_items, n_dims, hidden_dim=64, correlated=False, q_mask=None):
        super().__init__(n_items, n_dims, correlated=correlated, q_mask=q_mask)
        self.theta_encoder = VariationalThetaEncoder(n_items, n_dims, hidden_dim=hidden_dim * 2, correlated=correlated)

    def forward(self, responses, obs_mask):
        enc_out = self.theta_encoder(responses, obs_mask)
        if self.correlated:
            post_mu, post_logvar, post_tril = enc_out
            theta = self.reparameterize(post_mu, post_logvar, post_tril)
        else:
            post_mu, post_logvar = enc_out
            theta = self.reparameterize(post_mu, post_logvar)
        logits = torch.matmul(theta, self.a.T) - self.b
        return logits, post_mu, post_logvar, theta

    def compute_loss(self, responses, obs_mask, kl_weight=0.01, return_details=False):
        enc_out = self.theta_encoder(responses, obs_mask)
        if self.correlated:
            post_mu, post_logvar, post_tril = enc_out
            theta = self.reparameterize(post_mu, post_logvar, post_tril)
        else:
            post_mu, post_logvar = enc_out
            theta = self.reparameterize(post_mu, post_logvar)

        logits = torch.matmul(theta, self.a.T) - self.b
        bce_loss = F.binary_cross_entropy_with_logits(logits, responses, reduction='none')
        bce_loss = (bce_loss * obs_mask).sum() / (obs_mask.sum() + 1e-8)

        if self.correlated:
            L_q = build_posterior_cholesky(post_logvar, post_tril, self.n_dims)
            prior_mu = torch.zeros_like(post_mu)
            prior_logvar = torch.zeros_like(post_logvar)
            L_p = self._prior_cholesky(prior_logvar)
            kl_div = multivariate_normal_kl(post_mu, L_q, prior_mu, L_p)
        else:
            kl_div = -0.5 * torch.sum(1 + post_logvar - post_mu.pow(2) - post_logvar.exp(), dim=-1).mean()

        total_loss = bce_loss + kl_weight * kl_div
        if return_details:
            return {"total_loss": total_loss, "bce_loss": bce_loss, "kl_div": kl_div, "l1_dif_penalty": torch.tensor(0.0)}
        return total_loss, bce_loss, kl_div


class StandardMIRT_SparseDIF(_BaseVariationalMIRT):
    """Standard correlated MIRT paired with L1-regularized DIF moderation (no latent regression)."""
    def __init__(self, n_items, n_dims, n_bg_features, hidden_dim=64, correlated=False, q_mask=None):
        super().__init__(n_items, n_dims, correlated=correlated, q_mask=q_mask)
        self.n_bg_features = n_bg_features
        self.gamma = nn.Parameter(torch.zeros(n_items, n_bg_features))
        self.theta_encoder = VariationalThetaEncoder(n_items, n_dims, hidden_dim=hidden_dim * 2, correlated=correlated)

    def _forward_internal(self, responses, obs_mask, X):
        enc_out = self.theta_encoder(responses, obs_mask)
        if self.correlated:
            post_mu, post_logvar, post_tril = enc_out
            theta = self.reparameterize(post_mu, post_logvar, post_tril)
        else:
            post_mu, post_logvar = enc_out
            post_tril = None
            theta = self.reparameterize(post_mu, post_logvar)
        logits = torch.matmul(theta, self.a.T) - self.b + torch.matmul(X, self.gamma.T)
        return logits, post_mu, post_logvar, theta, post_tril

    def forward(self, responses, obs_mask, X):
        logits, post_mu, post_logvar, theta, _ = self._forward_internal(responses, obs_mask, X)
        return logits, post_mu, post_logvar, theta

    def compute_loss(self, responses, obs_mask, X, kl_weight=0.01, l1_dif_weight=0.001, return_details=False):
        logits, post_mu, post_logvar, _, post_tril = self._forward_internal(responses, obs_mask, X)
        bce_loss = F.binary_cross_entropy_with_logits(logits, responses, reduction='none')
        bce_loss = (bce_loss * obs_mask).sum() / (obs_mask.sum() + 1e-8)

        prior_mu = torch.zeros_like(post_mu)
        prior_logvar = torch.zeros_like(post_logvar)
        kl_div = self._compute_kl(post_mu, post_logvar, prior_mu, prior_logvar, post_tril)
        l1_dif_penalty = torch.abs(self.gamma).sum() / (self.n_items * self.n_bg_features)
        total_loss = bce_loss + kl_weight * kl_div + l1_dif_weight * l1_dif_penalty
        if return_details:
            return {"total_loss": total_loss, "bce_loss": bce_loss, "kl_div": kl_div, "l1_dif_penalty": l1_dif_penalty}
        return total_loss, bce_loss, kl_div


class LinearLatentRegressionMIRT(_BaseVariationalMIRT):
    """Linear latent regression MIRT baseline: mu_0 = X @ W_linear + b_0."""
    def __init__(self, n_items, n_dims, n_bg_features, hidden_dim=64, correlated=False, q_mask=None):
        super().__init__(n_items, n_dims, correlated=correlated, q_mask=q_mask)
        self.n_bg_features = n_bg_features
        self.W_linear = nn.Parameter(torch.randn(n_bg_features, n_dims) * 0.05)
        self.b_0 = nn.Parameter(torch.zeros(n_dims))
        self.logvar_0 = nn.Parameter(torch.zeros(n_dims))
        self.theta_encoder = VariationalThetaEncoder(n_items, n_dims, hidden_dim=hidden_dim * 2, correlated=correlated)

    def _forward_internal(self, responses, obs_mask, X):
        prior_mu = torch.matmul(X, self.W_linear) + self.b_0
        clamped_logvar_0 = torch.clamp(self.logvar_0, -6.0, 4.0)
        prior_logvar = clamped_logvar_0.unsqueeze(0).expand_as(prior_mu)

        enc_out = self.theta_encoder(responses, obs_mask)
        if self.correlated:
            post_mu, post_logvar, post_tril = enc_out
            theta = self.reparameterize(post_mu, post_logvar, post_tril)
        else:
            post_mu, post_logvar = enc_out
            post_tril = None
            theta = self.reparameterize(post_mu, post_logvar)
        logits = torch.matmul(theta, self.a.T) - self.b
        return logits, post_mu, post_logvar, prior_mu, prior_logvar, theta, post_tril

    def forward(self, responses, obs_mask, X):
        logits, post_mu, post_logvar, prior_mu, prior_logvar, theta, _ = self._forward_internal(responses, obs_mask, X)
        return logits, post_mu, post_logvar, prior_mu, prior_logvar, theta

    def compute_loss(self, responses, obs_mask, X, kl_weight=0.01, return_details=False):
        logits, post_mu, post_logvar, prior_mu, prior_logvar, _, post_tril = self._forward_internal(responses, obs_mask, X)
        bce_loss = F.binary_cross_entropy_with_logits(logits, responses, reduction='none')
        bce_loss = (bce_loss * obs_mask).sum() / (obs_mask.sum() + 1e-8)

        if self.correlated:
            L_q = build_posterior_cholesky(post_logvar, post_tril, self.n_dims)
            L_p = self._prior_cholesky(prior_logvar)
            kl_div = multivariate_normal_kl(post_mu, L_q, prior_mu, L_p)
        else:
            prior_var = torch.exp(prior_logvar)
            post_var = torch.exp(post_logvar)
            kl_div = 0.5 * torch.sum(
                prior_logvar - post_logvar +
                (post_var + (post_mu - prior_mu).pow(2)) / (prior_var + 1e-8) - 1.0,
                dim=-1
            ).mean()

        total_loss = bce_loss + kl_weight * kl_div
        if return_details:
            return {"total_loss": total_loss, "bce_loss": bce_loss, "kl_div": kl_div, "l1_dif_penalty": torch.tensor(0.0)}
        return total_loss, bce_loss, kl_div


class LinearLR_SparseDIF(LinearLatentRegressionMIRT):
    """Linear latent regression MIRT paired with L1-regularized sparse DIF moderation."""
    def __init__(self, n_items, n_dims, n_bg_features, n_dif_features=None, hidden_dim=64, correlated=False, q_mask=None):
        super().__init__(n_items, n_dims, n_bg_features, hidden_dim=hidden_dim, correlated=correlated, q_mask=q_mask)
        self.n_dif_features = n_bg_features if n_dif_features is None else n_dif_features
        self.gamma = nn.Parameter(torch.zeros(n_items, self.n_dif_features))

    def _forward_internal(self, responses, obs_mask, X, X_dif=None):
        prior_mu = torch.matmul(X, self.W_linear) + self.b_0
        clamped_logvar_0 = torch.clamp(self.logvar_0, -6.0, 4.0)
        prior_logvar = clamped_logvar_0.unsqueeze(0).expand_as(prior_mu)
        enc_out = self.theta_encoder(responses, obs_mask)
        if self.correlated:
            post_mu, post_logvar, post_tril = enc_out
            theta = self.reparameterize(post_mu, post_logvar, post_tril)
        else:
            post_mu, post_logvar = enc_out
            post_tril = None
            theta = self.reparameterize(post_mu, post_logvar)
        dif_covs = X if X_dif is None else X_dif
        logits = torch.matmul(theta, self.a.T) - self.b + torch.matmul(dif_covs, self.gamma.T)
        return logits, post_mu, post_logvar, prior_mu, prior_logvar, theta, post_tril

    def forward(self, responses, obs_mask, X, X_dif=None):
        logits, post_mu, post_logvar, prior_mu, prior_logvar, theta, _ = self._forward_internal(responses, obs_mask, X, X_dif)
        return logits, post_mu, post_logvar, prior_mu, prior_logvar, theta

    def compute_loss(self, responses, obs_mask, X, X_dif=None, kl_weight=0.01, l1_dif_weight=0.001, return_details=False):
        logits, post_mu, post_logvar, prior_mu, prior_logvar, _, post_tril = self._forward_internal(responses, obs_mask, X, X_dif)
        bce_loss = F.binary_cross_entropy_with_logits(logits, responses, reduction='none')
        bce_loss = (bce_loss * obs_mask).sum() / (obs_mask.sum() + 1e-8)
        kl_div = self._compute_kl(post_mu, post_logvar, prior_mu, prior_logvar, post_tril)
        l1_dif_penalty = torch.abs(self.gamma).sum() / (self.n_items * self.n_dif_features)
        total_loss = bce_loss + kl_weight * kl_div + l1_dif_weight * l1_dif_penalty
        if return_details:
            return {"total_loss": total_loss, "bce_loss": bce_loss, "kl_div": kl_div, "l1_dif_penalty": l1_dif_penalty}
        return total_loss, bce_loss, kl_div


class ContextMIRT_SparseDIF(_BaseVariationalMIRT):
    """ContextMIRT with examinee-specific neural conditional prior and L1-regularized DIF moderation."""
    def __init__(self, n_items, n_dims, n_bg_features, hidden_dim=64, correlated=False, n_hidden_layers=2, q_mask=None):
        super().__init__(n_items, n_dims, correlated=correlated, q_mask=q_mask)
        self.n_bg_features = n_bg_features
        self.gamma = nn.Parameter(torch.zeros(n_items, n_bg_features))
        self.context_encoder = ContextEncoder(
            n_bg_features, n_dims, hidden_dim=hidden_dim, n_hidden_layers=n_hidden_layers
        )
        self.theta_encoder = VariationalThetaEncoder(
            n_items, n_dims, hidden_dim=hidden_dim * 2, correlated=correlated
        )

    def _forward_internal(self, responses, obs_mask, X):
        prior_mu, prior_logvar = self.context_encoder(X)
        enc_out = self.theta_encoder(responses, obs_mask)
        if self.correlated:
            post_mu, post_logvar, post_tril = enc_out
            theta = self.reparameterize(post_mu, post_logvar, post_tril)
        else:
            post_mu, post_logvar = enc_out
            post_tril = None
            theta = self.reparameterize(post_mu, post_logvar)
        logits = torch.matmul(theta, self.a.T) - self.b + torch.matmul(X, self.gamma.T)
        return logits, post_mu, post_logvar, prior_mu, prior_logvar, theta, post_tril

    def forward(self, responses, obs_mask, X):
        logits, post_mu, post_logvar, prior_mu, prior_logvar, theta, _ = self._forward_internal(responses, obs_mask, X)
        return logits, post_mu, post_logvar, prior_mu, prior_logvar, theta

    def compute_loss(self, responses, obs_mask, X, kl_weight=0.01, l1_dif_weight=0.001, adaptive_weights=None, return_details=False):
        logits, post_mu, post_logvar, prior_mu, prior_logvar, _, post_tril = self._forward_internal(responses, obs_mask, X)

        bce_loss = F.binary_cross_entropy_with_logits(logits, responses, reduction='none')
        bce_loss = (bce_loss * obs_mask).sum() / (obs_mask.sum() + 1e-8)

        if self.correlated:
            L_q = build_posterior_cholesky(post_logvar, post_tril, self.n_dims)
            L_p = self._prior_cholesky(prior_logvar)
            kl_div = multivariate_normal_kl(post_mu, L_q, prior_mu, L_p)
        else:
            prior_var = torch.exp(prior_logvar)
            post_var = torch.exp(post_logvar)
            kl_div = 0.5 * torch.sum(
                prior_logvar - post_logvar +
                (post_var + (post_mu - prior_mu).pow(2)) / (prior_var + 1e-8) - 1.0,
                dim=-1
            ).mean()

        if adaptive_weights is not None:
            l1_dif_penalty = (torch.abs(self.gamma) * adaptive_weights).mean()
        else:
            l1_dif_penalty = torch.abs(self.gamma).sum() / (self.n_items * self.n_bg_features)

        total_loss = bce_loss + kl_weight * kl_div + l1_dif_weight * l1_dif_penalty
        if return_details:
            return {"total_loss": total_loss, "bce_loss": bce_loss, "kl_div": kl_div, "l1_dif_penalty": l1_dif_penalty}
        return total_loss, bce_loss, kl_div

    def detect_dif(self, threshold=0.05):
        """Return item-covariate pairs with |gamma| > threshold."""
        gamma_np = self.gamma.detach().cpu().numpy()
        significant_mask = np.abs(gamma_np) > threshold
        detected = []
        for j in range(self.n_items):
            feats = np.where(significant_mask[j])[0]
            for f in feats:
                detected.append({
                    "item_index": int(j),
                    "feature_index": int(f),
                    "gamma": float(gamma_np[j, f])
                })
        return detected


class MIRTDataset(torch.utils.data.Dataset):
    """Dataset wrapper for response matrices, masks, and optional covariates."""
    def __init__(self, Y, Mask, X=None):
        self.Y = torch.as_tensor(Y, dtype=torch.float32)
        self.Mask = torch.as_tensor(Mask, dtype=torch.float32)
        self.X = torch.as_tensor(X, dtype=torch.float32) if X is not None else None

    def __len__(self):
        return self.Y.shape[0]

    def __getitem__(self, idx):
        if self.X is not None:
            return self.Y[idx], self.Mask[idx], self.X[idx]
        return self.Y[idx], self.Mask[idx]


def impute_train_median(X_train, X_test=None):
    """Impute missing covariate values using training-fold column medians only."""
    import warnings

    X_tr = np.asarray(X_train, dtype=np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(X_tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0).astype(np.float32)
    tr_nan = np.isnan(X_tr)
    if tr_nan.any():
        X_tr = np.where(tr_nan, med, X_tr)
    if X_test is None:
        return X_tr
    X_te = np.asarray(X_test, dtype=np.float32)
    te_nan = np.isnan(X_te)
    if te_nan.any():
        X_te = np.where(te_nan, med, X_te)
    return X_tr, X_te


def fit_two_stage_pca_lr(
    train_resp,
    train_mask,
    train_X,
    n_items,
    n_dims,
    var_threshold=0.90,
    epochs_s1=60,
    epochs_s2=60,
    lr=0.005,
    weight_decay=1e-4,
    kl_weight=0.01,
    fit_dif=False,
    l1_dif_weight=0.001,
    correlated=True,
    q_mask=None,
):
    """
    Two-stage operational PISA-style latent regression baseline:
    Stage 1 calibrates item parameters (a, b) via marginal MIRT without covariates.
    Stage 2 extracts principal components from standardized covariates, freezes Stage 1
    item parameters, and fits linear latent regression (optionally with sparse DIF).
    """
    from sklearn.decomposition import PCA

    # Stage 1: unconditional marginal calibration
    s1_model = StandardMIRT(n_items, n_dims, correlated=correlated, q_mask=q_mask)
    opt_s1 = torch.optim.AdamW(s1_model.parameters(), lr=lr, weight_decay=weight_decay)
    s1_model.train()
    for _ in range(epochs_s1):
        opt_s1.zero_grad()
        loss_s1, _, _ = s1_model.compute_loss(train_resp, train_mask, kl_weight=kl_weight)
        loss_s1.backward()
        opt_s1.step()
    s1_model.eval()

    # PCA projection of standardized training covariates
    X_np = train_X.detach().cpu().numpy().astype(np.float64)
    n_bg_raw = X_np.shape[1]
    if n_bg_raw <= 3:
        pca = PCA(n_components=n_bg_raw)
    else:
        pca = PCA(n_components=var_threshold, svd_solver='full')
    X_pca_np = pca.fit_transform(X_np).astype(np.float32)
    X_pca_t = torch.as_tensor(X_pca_np, dtype=torch.float32)
    n_pc = X_pca_t.shape[1]

    # Stage 2: freeze Stage 1 item parameters and condition on principal components
    if fit_dif:
        s2_model = LinearLR_SparseDIF(
            n_items, n_dims, n_pc, n_dif_features=n_bg_raw, correlated=correlated, q_mask=q_mask
        )
    else:
        s2_model = LinearLatentRegressionMIRT(n_items, n_dims, n_pc, correlated=correlated, q_mask=q_mask)

    with torch.no_grad():
        s2_model.a_raw.copy_(s1_model.a_raw)
        s2_model.b.copy_(s1_model.b)
    s2_model.a_raw.requires_grad_(False)
    s2_model.b.requires_grad_(False)

    opt_s2 = torch.optim.AdamW(
        [p for p in s2_model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=weight_decay,
    )
    s2_model.train()
    for _ in range(epochs_s2):
        opt_s2.zero_grad()
        if fit_dif:
            loss_s2, _, _ = s2_model.compute_loss(
                train_resp, train_mask, X_pca_t, X_dif=train_X,
                kl_weight=kl_weight, l1_dif_weight=l1_dif_weight,
            )
        else:
            loss_s2, _, _ = s2_model.compute_loss(
                train_resp, train_mask, X_pca_t, kl_weight=kl_weight
            )
        loss_s2.backward()
        opt_s2.step()
    s2_model.eval()
    return s2_model, pca


def eval_two_stage_pca_lr(s2_model, pca, resp, mask, X):
    """Evaluate a fitted two-stage PCA-LR model on raw standardized covariates X."""
    X_pca_np = pca.transform(X.detach().cpu().numpy().astype(np.float64)).astype(np.float32)
    X_pca_t = torch.as_tensor(X_pca_np, dtype=torch.float32)
    if isinstance(s2_model, LinearLR_SparseDIF):
        return s2_model(resp, mask, X_pca_t, X_dif=X)
    return s2_model(resp, mask, X_pca_t)


ContextMIRT = ContextMIRT_SparseDIF
