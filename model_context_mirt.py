import math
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
    def __init__(self, n_bg_features, n_dims, hidden_dim=64, n_hidden_layers=2, activation="tanh"):
        super(ContextEncoder, self).__init__()
        act_map = {"tanh": nn.Tanh, "elu": nn.ELU, "gelu": nn.GELU}
        if activation not in act_map:
            raise ValueError(f"Unsupported prior activation '{activation}'. Expected one of {list(act_map)}.")
        act_cls = act_map[activation]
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
            layers.append(act_cls())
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

    def compute_loss(self, responses, obs_mask, kl_weight=0.01, elbo_mode="mean", return_details=False):
        enc_out = self.theta_encoder(responses, obs_mask)
        if self.correlated:
            post_mu, post_logvar, post_tril = enc_out
            theta = self.reparameterize(post_mu, post_logvar, post_tril)
        else:
            post_mu, post_logvar = enc_out
            theta = self.reparameterize(post_mu, post_logvar)

        logits = torch.matmul(theta, self.a.T) - self.b
        bce_raw = F.binary_cross_entropy_with_logits(logits, responses, reduction='none')
        if elbo_mode == "strict":
            bce_loss = (bce_raw * obs_mask).sum() / max(responses.shape[0], 1)
        else:
            bce_loss = (bce_raw * obs_mask).sum() / (obs_mask.sum() + 1e-8)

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

    def compute_iwae_loss(self, responses, obs_mask, n_samples=5):
        """Importance-weighted marginal ELBO (I-WAVE style, Urban & Bauer 2021) with exact per-examinee scaling."""
        enc_out = self.theta_encoder(responses, obs_mask)
        batch_size = responses.shape[0]
        if self.correlated:
            post_mu, post_logvar, post_tril = enc_out
            L_q = build_posterior_cholesky(post_logvar, post_tril, self.n_dims)
            eps = torch.randn(n_samples, batch_size, self.n_dims, 1, device=post_mu.device, dtype=post_mu.dtype)
            theta = post_mu.unsqueeze(0) + torch.matmul(L_q.unsqueeze(0), eps).squeeze(-1)
            log_q = -0.5 * (
                self.n_dims * math.log(2.0 * math.pi)
                + 2.0 * torch.sum(torch.log(torch.diagonal(L_q, dim1=-2, dim2=-1) + 1e-8), dim=-1).unsqueeze(0)
                + torch.sum(eps.squeeze(-1).pow(2), dim=-1)
            )
            prior_logvar = torch.zeros_like(post_logvar)
            L_p = self._prior_cholesky(prior_logvar)
            z_p = torch.linalg.solve_triangular(L_p.unsqueeze(0).expand(n_samples, -1, -1, -1), theta.unsqueeze(-1), upper=False).squeeze(-1)
            log_p = -0.5 * (
                self.n_dims * math.log(2.0 * math.pi)
                + 2.0 * torch.sum(torch.log(torch.diagonal(L_p, dim1=-2, dim2=-1) + 1e-8), dim=-1).unsqueeze(0)
                + torch.sum(z_p.pow(2), dim=-1)
            )
        else:
            post_mu, post_logvar = enc_out
            std = torch.exp(0.5 * post_logvar)
            eps = torch.randn(n_samples, batch_size, self.n_dims, device=post_mu.device, dtype=post_mu.dtype)
            theta = post_mu.unsqueeze(0) + eps * std.unsqueeze(0)
            log_q = -0.5 * torch.sum(math.log(2.0 * math.pi) + post_logvar.unsqueeze(0) + eps.pow(2), dim=-1)
            log_p = -0.5 * torch.sum(math.log(2.0 * math.pi) + theta.pow(2), dim=-1)

        logits = torch.matmul(theta, self.a.T) - self.b.unsqueeze(0).unsqueeze(0)
        y_exp = responses.unsqueeze(0).expand_as(logits)
        m_exp = obs_mask.unsqueeze(0).expand_as(logits)
        log_lik = -(F.binary_cross_entropy_with_logits(logits, y_exp, reduction='none') * m_exp).sum(dim=-1)
        log_w = log_lik + log_p - log_q
        iwae_elbo = torch.logsumexp(log_w, dim=0) - math.log(n_samples)
        return -iwae_elbo.mean()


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
    def __init__(
        self,
        n_items,
        n_dims,
        n_bg_features,
        hidden_dim=64,
        correlated=False,
        n_hidden_layers=2,
        q_mask=None,
        prior_activation="tanh",
    ):
        super().__init__(n_items, n_dims, correlated=correlated, q_mask=q_mask)
        self.n_bg_features = n_bg_features
        self.gamma = nn.Parameter(torch.zeros(n_items, n_bg_features))
        self.context_encoder = ContextEncoder(
            n_bg_features,
            n_dims,
            hidden_dim=hidden_dim,
            n_hidden_layers=n_hidden_layers,
            activation=prior_activation,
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

    def compute_loss(
        self,
        responses,
        obs_mask,
        X,
        kl_weight=0.01,
        l1_dif_weight=0.001,
        adaptive_weights=None,
        elbo_mode="mean",
        return_details=False,
    ):
        logits, post_mu, post_logvar, prior_mu, prior_logvar, _, post_tril = self._forward_internal(responses, obs_mask, X)

        bce_raw = F.binary_cross_entropy_with_logits(logits, responses, reduction='none')
        if elbo_mode == "strict":
            bce_loss = (bce_raw * obs_mask).sum() / max(responses.shape[0], 1)
        else:
            bce_loss = (bce_raw * obs_mask).sum() / (obs_mask.sum() + 1e-8)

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


def _conditional_laplace_draws(Y, M, A, b, prior_mu, prior_cov, gamma=None, X=None, n_draws=20, n_newton=8, seed=0):
    """Exact damped Newton-Raphson conditional Laplace draws from p(theta | Y, M, X) given fixed item & prior parameters."""
    torch.manual_seed(seed)
    N, J = Y.shape
    D = A.shape[1]
    device, dtype = Y.device, Y.dtype
    eye_d = torch.eye(D, device=device, dtype=dtype).unsqueeze(0).expand(N, -1, -1)
    if prior_cov.ndim == 2:
        P_0 = torch.linalg.inv(prior_cov + 1e-5 * torch.eye(D, device=device, dtype=dtype)).unsqueeze(0).expand(N, -1, -1)
    else:
        P_0 = torch.linalg.inv(prior_cov + 1e-5 * eye_d)
    dif_offset = torch.matmul(X, gamma.T) if (gamma is not None and X is not None) else 0.0
    theta = prior_mu.clone()
    for _ in range(n_newton):
        logits = torch.matmul(theta, A.T) - b + dif_offset
        probs = torch.sigmoid(logits)
        grad = torch.matmul((Y - probs) * M, A) - torch.einsum("nij,nj->ni", P_0, theta - prior_mu)
        w = probs * (1.0 - probs) * M
        H = torch.einsum("nj,jd,je->nde", w, A, A) + P_0 + 1e-5 * eye_d
        step = torch.linalg.solve(H, grad.unsqueeze(-1)).squeeze(-1)
        step_norm = torch.linalg.norm(step, dim=-1, keepdim=True)
        theta = theta + step * torch.clamp(2.0 / (step_norm + 1e-8), max=1.0)
    logits = torch.matmul(theta, A.T) - b + dif_offset
    probs = torch.sigmoid(logits)
    w = probs * (1.0 - probs) * M
    H = torch.einsum("nj,jd,je->nde", w, A, A) + P_0 + 1e-5 * eye_d
    cov = torch.linalg.inv(H)
    cov = 0.5 * (cov + cov.transpose(-1, -2)) + 1e-5 * eye_d
    L_cond = torch.linalg.cholesky(cov)
    eps = torch.randn(n_draws, N, D, device=device, dtype=dtype)
    draws = theta.unsqueeze(0) + torch.einsum("nij,mnj->mni", L_cond, eps)
    return draws.cpu().numpy(), theta.cpu().numpy(), cov.cpu().numpy()


def _sobol_gaussian_grid(n_mc, n_dims, device, dtype, seed=0):
    """Generate low-discrepancy Sobol Quasi-Monte Carlo standard normal quadrature nodes."""
    engine = torch.quasirandom.SobolEngine(dimension=n_dims, scramble=True, seed=seed)
    u = engine.draw(n_mc).to(device=device, dtype=dtype)
    u = torch.clamp(u, min=1e-5, max=1.0 - 1e-5)
    return math.sqrt(2.0) * torch.erfinv(2.0 * u - 1.0)


def eval_classical_mml_eap(Y, M, A_hat, b_hat, R_0, n_mc=512, seed=0):
    """Compute marginal EAP latent trait estimates on arbitrary response matrices via QMC quadrature."""
    with torch.no_grad():
        device, dtype = Y.device, Y.dtype
        n_dims = A_hat.shape[1]
        Z_base = _sobol_gaussian_grid(n_mc, n_dims, device, dtype, seed=seed)
        L_R = torch.linalg.cholesky(R_0 + 1e-5 * torch.eye(n_dims, device=device, dtype=dtype))
        theta_grid = Z_base @ L_R.T
        logits_grid = theta_grid @ A_hat.T - b_hat.unsqueeze(0)
        log_lik = (Y * M) @ F.logsigmoid(logits_grid).T + ((1.0 - Y) * M) @ F.logsigmoid(-logits_grid).T
        weights = torch.softmax(log_lik, dim=-1)
        return (weights @ theta_grid).detach()


def fit_classical_mml_em(Y, M, n_dims, n_mc=512, n_em_iters=30, lr_m=0.05, m_steps=20, seed=0):
    """
    Classical non-VAE Marginal Maximum Likelihood via Quasi-Monte Carlo EM (QMCEM).
    Uses scrambled Sobol Gaussian quadrature nodes (default S=512) in the E-step and
    expected complete-data log-likelihood maximization for (A, b) and R_0 in the M-step.
    """
    torch.manual_seed(seed)
    N, J = Y.shape
    device, dtype = Y.device, Y.dtype
    Z_base = _sobol_gaussian_grid(n_mc, n_dims, device, dtype, seed=seed)

    a_raw = nn.Parameter(torch.randn(J, n_dims, device=device, dtype=dtype) * 0.25 + 0.5)
    b = nn.Parameter(torch.zeros(J, device=device, dtype=dtype))
    R_0 = torch.eye(n_dims, device=device, dtype=dtype)
    opt = torch.optim.Adam([a_raw, b], lr=lr_m)

    YM = Y * M
    O_YM = (1.0 - Y) * M
    m_sum = M.sum() + 1e-8

    for _ in range(n_em_iters):
        L_R = torch.linalg.cholesky(R_0 + 1e-5 * torch.eye(n_dims, device=device, dtype=dtype))
        theta_grid = Z_base @ L_R.T  # (S, D)
        with torch.no_grad():
            A_cur = F.softplus(a_raw) + 1e-4
            logits_grid = theta_grid @ A_cur.T - b.unsqueeze(0)  # (S, J)
            log_p = F.logsigmoid(logits_grid)      # (S, J)
            log_1mp = F.logsigmoid(-logits_grid)   # (S, J)
            log_lik = YM @ log_p.T + O_YM @ log_1mp.T  # (N, S)
            weights = torch.softmax(log_lik, dim=-1)    # (N, S)
            r_sj = weights.T @ YM                       # (S, J)
            n_sj = weights.T @ M                        # (S, J)
            post_cov = (weights.sum(dim=0).unsqueeze(1) * theta_grid).T @ theta_grid / max(N, 1)
            diag_std = torch.sqrt(torch.clamp(torch.diag(post_cov), min=1e-4))
            R_new = post_cov / (diag_std.unsqueeze(1) * diag_std.unsqueeze(0))
            R_0 = 0.5 * (R_new + R_new.T)
            R_0.fill_diagonal_(1.0)

        for _ in range(m_steps):
            opt.zero_grad()
            A_cur = F.softplus(a_raw) + 1e-4
            logits_grid = theta_grid @ A_cur.T - b.unsqueeze(0)
            loss = -(r_sj * F.logsigmoid(logits_grid) + (n_sj - r_sj) * F.logsigmoid(-logits_grid)).sum() / m_sum
            loss.backward()
            opt.step()

    A_hat = (F.softplus(a_raw) + 1e-4).detach()
    b_hat = b.detach()
    theta_eap = eval_classical_mml_eap(Y, M, A_hat, b_hat, R_0, n_mc=n_mc, seed=seed)
    return A_hat, b_hat, R_0.detach(), theta_eap


def fit_classical_mml_pca_lr(
    Y_tr, M_tr, X_tr, Y_te, M_te, X_te, n_dims, var_threshold=0.90, n_draws=20, n_mc=512, seed=0
):
    """
    Independent non-VAE Classical 2-Stage MML-PCA-LR baseline (PISA operational paradigm):
    Stage 1: Classical QMCEM marginal item calibration (A_hat, b_hat, R_0).
    Stage 2: PCA (>= var_threshold) + exact EM linear latent regression + conditional Laplace PVs.
    """
    from sklearn.decomposition import PCA

    A_hat, b_hat, R_0, _ = fit_classical_mml_em(Y_tr, M_tr, n_dims, n_mc=n_mc, seed=seed)
    X_tr_np = X_tr.detach().cpu().numpy().astype(np.float64)
    X_te_np = X_te.detach().cpu().numpy().astype(np.float64)
    n_bg = X_tr_np.shape[1]
    pca = PCA(n_components=n_bg if n_bg <= 3 else var_threshold, svd_solver='full')
    Z_tr_np = pca.fit_transform(X_tr_np)
    Z_te_np = pca.transform(X_te_np)
    # Add intercept column
    Z_tr_aug = np.hstack([np.ones((Z_tr_np.shape[0], 1)), Z_tr_np]).astype(np.float32)
    Z_te_aug = np.hstack([np.ones((Z_te_np.shape[0], 1)), Z_te_np]).astype(np.float32)
    Z_tr_t = torch.as_tensor(Z_tr_aug, dtype=torch.float32)
    Z_te_t = torch.as_tensor(Z_te_aug, dtype=torch.float32)

    p_aug = Z_tr_t.shape[1]
    W = torch.zeros(p_aug, n_dims, dtype=torch.float32)
    Sigma_res = R_0.clone()
    eye_p = torch.eye(p_aug, dtype=torch.float32)
    eye_p[0, 0] = 0.0

    # Stage 2: Exact EM for linear latent regression using conditional Laplace E-step
    for em_it in range(10):
        prior_mu_tr = Z_tr_t @ W
        _, theta_map_tr, cov_tr = _conditional_laplace_draws(
            Y_tr, M_tr, A_hat, b_hat, prior_mu_tr, Sigma_res, n_draws=1, n_newton=6, seed=seed + em_it
        )
        theta_t = torch.as_tensor(theta_map_tr, dtype=torch.float32)
        cov_t = torch.as_tensor(cov_tr, dtype=torch.float32)
        W = torch.linalg.solve(Z_tr_t.T @ Z_tr_t + 1e-3 * eye_p, Z_tr_t.T @ theta_t)
        resid = theta_t - Z_tr_t @ W
        Sigma_res = (resid.T @ resid + cov_t.sum(dim=0)) / max(Y_tr.shape[0], 1)
        Sigma_res = 0.5 * (Sigma_res + Sigma_res.T) + 1e-3 * torch.eye(n_dims)

    prior_mu_te = Z_te_t @ W
    pv_te, map_te, cov_te = _conditional_laplace_draws(
        Y_te, M_te, A_hat, b_hat, prior_mu_te, Sigma_res, n_draws=n_draws, n_newton=8, seed=seed + 100
    )
    return {
        "A_hat": A_hat.cpu().numpy(),
        "b_hat": b_hat.cpu().numpy(),
        "R_0": R_0.cpu().numpy(),
        "W": W.cpu().numpy(),
        "Sigma_res": Sigma_res.cpu().numpy(),
        "theta_map_te": map_te,
        "pv_te": pv_te,
        "cov_te": cov_te,
        "pca": pca,
    }


def fit_classical_mml_fista_dif(
    Y_tr, M_tr, X_tr, n_dims, l1_lambda=0.015, n_fista_iters=120, n_mc=512, Y_te=None, M_te=None, seed=0
):
    """
    Classical non-VAE Stage-1 QMC-MML + exact FISTA proximal-gradient Lasso-DIF (reg-MNLFA style).
    Eliminates AdamW sub-threshold jitter by applying exact soft-thresholding at every iteration.
    When (Y_te, M_te) are supplied, also returns held-out test EAP estimates under the Stage-1 MML scale.
    """
    A_hat, b_hat, R_0, theta_eap = fit_classical_mml_em(Y_tr, M_tr, n_dims, n_mc=n_mc, seed=seed)
    N, J = Y_tr.shape
    K = X_tr.shape[1]
    base_logits = theta_eap @ A_hat.T - b_hat.unsqueeze(0)  # (N, J)

    # Lipschitz upper bound for logistic loss per item: 0.25 * ||X||_2^2 / N_obs_j
    s_max = float(torch.linalg.svdvals(X_tr)[0].item())
    n_obs_j = torch.clamp(M_tr.sum(dim=0), min=1.0)  # (J,)
    L_j = 0.25 * (s_max ** 2) / n_obs_j + 1e-4       # (J,)
    step_j = (1.0 / L_j).unsqueeze(1)                # (J, 1)

    gamma = torch.zeros(J, K, dtype=torch.float32)
    z = gamma.clone()
    t = 1.0
    for _ in range(n_fista_iters):
        logits = base_logits + X_tr @ z.T            # (N, J)
        err = (torch.sigmoid(logits) - Y_tr) * M_tr  # (N, J)
        grad = (err.T @ X_tr) / n_obs_j.unsqueeze(1) # (J, K)
        u = z - step_j * grad
        thresh = step_j * l1_lambda
        gamma_next = torch.sign(u) * torch.clamp(torch.abs(u) - thresh, min=0.0)
        t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
        z = gamma_next + ((t - 1.0) / t_next) * (gamma_next - gamma)
        gamma = gamma_next
        t = t_next

    theta_eap_te = (
        eval_classical_mml_eap(Y_te, M_te, A_hat, b_hat, R_0, n_mc=n_mc, seed=seed).cpu().numpy()
        if (Y_te is not None and M_te is not None)
        else None
    )

    return {
        "A_hat": A_hat.cpu().numpy(),
        "b_hat": b_hat.cpu().numpy(),
        "R_0": R_0.cpu().numpy(),
        "theta_eap": theta_eap.cpu().numpy(),
        "theta_eap_te": theta_eap_te,
        "gamma": gamma.cpu().numpy(),
    }


ContextMIRT = ContextMIRT_SparseDIF
