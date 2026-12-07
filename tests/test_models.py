import unittest
import torch
import numpy as np
from model_context_mirt import (
    StandardMIRT,
    StandardMIRT_SparseDIF,
    LinearLatentRegressionMIRT,
    LinearLR_SparseDIF,
    ContextMIRT_SparseDIF,
    MIRTDataset,
    count_parameters,
    multivariate_normal_kl,
    build_posterior_cholesky,
    fit_two_stage_pca_lr,
    eval_two_stage_pca_lr,
    compute_feature_attributions,
    impute_train_median,
    fit_classical_mml_pca_lr,
    fit_classical_mml_fista_dif,
)
from data_sim_context import (
    generate_context_mirt_data,
    generate_highdim_subgroup_data,
    generate_endogenous_rt_data,
)

class TestModels(unittest.TestCase):
    def test_standard_mirt_forward(self):
        n_items = 30
        n_dims = 3
        batch_size = 16
        model = StandardMIRT(n_items, n_dims)
        Y = torch.randint(0, 2, (batch_size, n_items)).float()
        Mask = torch.ones((batch_size, n_items)).float()
        logits, post_mu, post_logvar, theta = model(Y, Mask)
        self.assertEqual(logits.shape, (batch_size, n_items))
        self.assertEqual(post_mu.shape, (batch_size, n_dims))
        self.assertTrue((model.a > 0).all())

    def test_eval_mode_determinism(self):
        """Verify deterministic output in eval mode (reparameterization disabled)."""
        n_items, n_dims, n_bg = 20, 3, 4
        model = ContextMIRT_SparseDIF(n_items, n_dims, n_bg)
        Y = torch.randint(0, 2, (10, n_items)).float()
        M = torch.ones((10, n_items)).float()
        X = torch.randn((10, n_bg)).float()
        
        model.eval()
        with torch.no_grad():
            logits1, mu1, _, _, _, theta1 = model(Y, M, X)
            logits2, mu2, _, _, _, theta2 = model(Y, M, X)
            
        self.assertTrue(torch.allclose(theta1, mu1))
        self.assertTrue(torch.allclose(logits1, logits2))

    def test_linear_latent_regression(self):
        n_items = 30
        n_dims = 3
        n_bg = 5
        batch_size = 16
        model = LinearLatentRegressionMIRT(n_items, n_dims, n_bg)
        Y = torch.randint(0, 2, (batch_size, n_items)).float()
        Mask = torch.ones((batch_size, n_items)).float()
        X = torch.randn((batch_size, n_bg)).float()
        logits, post_mu, post_logvar, prior_mu, prior_logvar, theta = model(Y, Mask, X)
        self.assertEqual(logits.shape, (batch_size, n_items))
        self.assertEqual(model.b_0.shape, (n_dims,))
        loss, bce, kl = model.compute_loss(Y, Mask, X)
        self.assertTrue(torch.isfinite(loss))

    def test_context_mirt_sparse_dif(self):
        n_items = 30
        n_dims = 3
        n_bg = 5
        batch_size = 16
        model = ContextMIRT_SparseDIF(n_items, n_dims, n_bg)
        Y = torch.randint(0, 2, (batch_size, n_items)).float()
        Mask = torch.ones((batch_size, n_items)).float()
        X = torch.randn((batch_size, n_bg)).float()
        
        details = model.compute_loss(Y, Mask, X, l1_dif_weight=0.001, return_details=True)
        self.assertIn("total_loss", details)
        self.assertIn("l1_dif_penalty", details)
        self.assertTrue(torch.isfinite(details["total_loss"]))
        
        details["total_loss"].backward()
        self.assertIsNotNone(model.gamma.grad)
        self.assertIsNotNone(model.a_raw.grad)

    def test_parameter_count(self):
        model = ContextMIRT_SparseDIF(60, 4, 10)
        n_params = count_parameters(model)
        self.assertGreater(n_params, 1000)

    def test_dynamic_data_simulation(self):
        """Verify synthetic data generator across custom dimensions."""
        data = generate_context_mirt_data(n_users=100, n_items=40, n_dims=5, n_bg_features=8, seed=99)
        self.assertEqual(data["X"].shape, (100, 8))
        self.assertEqual(data["true_theta"].shape, (100, 5))
        self.assertEqual(data["responses"].shape, (100, 40))
        self.assertEqual(data["Gamma_DIF"].shape, (40, 8))

    def test_feature_attributions(self):
        """Verify gradient-based feature attribution percentages."""
        model = ContextMIRT_SparseDIF(20, 3, 6)
        X = torch.randn((30, 6))
        attrs = compute_feature_attributions(model, X)
        self.assertEqual(len(attrs), 6)
        self.assertAlmostEqual(attrs.sum().item(), 100.0, places=2)

    def test_mirt_dataset(self):
        Y = np.random.randint(0, 2, size=(100, 20))
        Mask = np.ones((100, 20))
        X = np.random.randn(100, 4)
        dataset = MIRTDataset(Y, Mask, X)
        self.assertEqual(len(dataset), 100)
        y, m, x = dataset[0]
        self.assertEqual(y.shape[0], 20)
        self.assertEqual(x.shape[0], 4)

    def test_correlated_mirt_and_kl(self):
        n_items, n_dims, n_bg, batch_size = 25, 4, 6, 12
        Y = torch.randint(0, 2, (batch_size, n_items)).float()
        Mask = torch.ones((batch_size, n_items)).float()
        X = torch.randn((batch_size, n_bg)).float()

        for cls, args in [
            (StandardMIRT, (n_items, n_dims)),
            (LinearLatentRegressionMIRT, (n_items, n_dims, n_bg)),
            (ContextMIRT_SparseDIF, (n_items, n_dims, n_bg)),
        ]:
            model = cls(*args, correlated=True)
            loss_args = (Y, Mask) if cls is StandardMIRT else (Y, Mask, X)
            details = model.compute_loss(*loss_args, return_details=True)
            self.assertTrue(torch.isfinite(details["total_loss"]))
            self.assertGreaterEqual(details["kl_div"].item(), 0.0)
            details["total_loss"].backward()

            corr_mat = model.get_prior_correlation_matrix()
            self.assertEqual(corr_mat.shape, (n_dims, n_dims))
            self.assertTrue(np.allclose(np.diag(corr_mat), np.ones(n_dims), atol=1e-5))
            self.assertTrue(np.allclose(corr_mat, corr_mat.T, atol=1e-5))
            eigvals = np.linalg.eigvalsh(corr_mat)
            self.assertTrue((eigvals > 0).all())

    def test_multivariate_kl_zero_when_identical(self):
        mu = torch.randn(8, 3)
        logvar = torch.randn(8, 3) * 0.2
        tril = torch.randn(8, 3) * 0.1
        L = build_posterior_cholesky(logvar, tril, 3)
        kl = multivariate_normal_kl(mu, L, mu, L)
        self.assertAlmostEqual(kl.item(), 0.0, places=5)

    def test_plausible_value_sampling_and_depth(self):
        n_items, n_dims, n_bg = 20, 3, 8
        for depth in [1, 2, 3]:
            model = ContextMIRT_SparseDIF(n_items, n_dims, n_bg, correlated=True, n_hidden_layers=depth)
            Y = torch.randint(0, 2, (15, n_items)).float()
            M = torch.ones((15, n_items)).float()
            X = torch.randn((15, n_bg)).float()
            loss, _, _ = model.compute_loss(Y, M, X)
            loss.backward()
            pvs = model.sample_plausible_values(Y, M, X, n_draws=5, seed=7)
            self.assertEqual(pvs.shape, (5, 15, n_dims))
            self.assertGreater(pvs.std(axis=0).mean(), 0.01)

    def test_dif_baselines_and_two_stage_pca_lr(self):
        n_users, n_items, n_dims, n_bg = 60, 20, 3, 12
        Y = torch.randint(0, 2, (n_users, n_items)).float()
        M = torch.ones((n_users, n_items)).float()
        X = torch.randn((n_users, n_bg)).float()

        for cls in [StandardMIRT_SparseDIF, LinearLR_SparseDIF]:
            m = cls(n_items, n_dims, n_bg, correlated=True)
            loss, _, _ = m.compute_loss(Y, M, X)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertIsNotNone(m.gamma.grad)

        s2_model, pca = fit_two_stage_pca_lr(
            Y, M, X, n_items, n_dims, epochs_s1=3, epochs_s2=3, fit_dif=True, correlated=True
        )
        self.assertFalse(s2_model.a_raw.requires_grad)
        self.assertFalse(s2_model.b.requires_grad)
        logits, post_mu, _, _, _, _ = eval_two_stage_pca_lr(s2_model, pca, Y, M, X)
        self.assertEqual(logits.shape, (n_users, n_items))
        self.assertEqual(post_mu.shape, (n_users, n_dims))

    def test_highdim_200_and_strong_endogenous_rt(self):
        d200 = generate_highdim_subgroup_data(n_users=120, n_items=20, n_dims=3, n_bg_features=200, seed=5)
        self.assertEqual(d200["X"].shape, (120, 200))
        self.assertEqual(d200["Gamma_DIF"].shape, (20, 200))
        self.assertTrue((d200["Gamma_DIF"][:, 15:] == 0).all())

        drt = generate_endogenous_rt_data(n_users=120, n_items=20, n_dims=3, regime="strong", seed=5)
        self.assertEqual(drt["X_exo"].shape, (120, 6))
        self.assertEqual(drt["X_with_rt"].shape, (120, 7))

    def test_confirmatory_q_mask(self):
        n_users, n_items, n_dims, n_bg = 24, 18, 3, 6
        Q = torch.zeros(n_items, n_dims)
        Q[:6, 0] = 1.0
        Q[6:12, 1] = 1.0
        Q[12:, 2] = 1.0
        Y = torch.randint(0, 2, (n_users, n_items)).float()
        M = torch.ones((n_users, n_items)).float()
        X = torch.randn((n_users, n_bg)).float()

        for cls, args in [
            (StandardMIRT, (n_items, n_dims)),
            (ContextMIRT_SparseDIF, (n_items, n_dims, n_bg)),
        ]:
            model = cls(*args, correlated=True, q_mask=Q)
            a_mat = model.a
            self.assertTrue(torch.allclose(a_mat[Q == 0], torch.zeros_like(a_mat[Q == 0]), atol=1e-8))
            self.assertTrue((a_mat[Q == 1] > 0).all())
            loss_args = (Y, M) if cls is StandardMIRT else (Y, M, X)
            loss, _, _ = model.compute_loss(*loss_args)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            corr_mat = model.get_prior_correlation_matrix()
            self.assertEqual(corr_mat.shape, (n_dims, n_dims))
            self.assertTrue(np.allclose(np.diag(corr_mat), np.ones(n_dims), atol=1e-5))
            self.assertTrue(np.allclose(corr_mat, corr_mat.T, atol=1e-5))

    def test_adaptive_prox_dif_and_rubin_t(self):
        from experiments.run_simulations import train_model, _rubin_combine

        n_users, n_items, n_dims, n_bg = 60, 18, 3, 6
        Y = torch.randint(0, 2, (n_users, n_items)).float()
        M = torch.ones((n_users, n_items)).float()
        X = torch.randn((n_users, n_bg)).float()
        model, _ = train_model(
            "C-MIRT", Y, M, X, n_items, n_dims, n_bg,
            epochs=6, correlated=True, adaptive_prox_dif=True,
        )
        self.assertTrue(torch.isfinite(model.gamma).all())

        draw_stats = [{"est": 0.1 * i, "se": 0.05} for i in range(5)]
        q_bar, total_se, u_bar, b_var, t_crit = _rubin_combine(draw_stats)
        self.assertGreater(total_se, u_bar ** 0.5)
        self.assertGreater(b_var, 0.0)
        self.assertGreater(t_crit, 1.96)
        self.assertAlmostEqual(q_bar, 0.2, places=6)

    def test_impute_train_median_no_leakage(self):
        X_tr = np.array([[1.0, np.nan, np.nan], [3.0, 10.0, np.nan], [5.0, 20.0, np.nan]], dtype=np.float32)
        X_te = np.array([[np.nan, 1000.0, np.nan], [100.0, np.nan, 7.0]], dtype=np.float32)
        tr_imp, te_imp = impute_train_median(X_tr, X_te)
        self.assertFalse(np.isnan(tr_imp).any())
        self.assertFalse(np.isnan(te_imp).any())
        self.assertAlmostEqual(float(tr_imp[0, 1]), 15.0, places=5)
        self.assertAlmostEqual(float(te_imp[0, 0]), 3.0, places=5)
        self.assertAlmostEqual(float(te_imp[1, 1]), 15.0, places=5)
        self.assertAlmostEqual(float(tr_imp[0, 2]), 0.0, places=5)
        self.assertAlmostEqual(float(te_imp[0, 2]), 0.0, places=5)

    def test_conditional_laplace_plausible_values(self):
        from model_context_mirt import ContextMIRT
        torch.manual_seed(123)
        n_items, n_dims, n_bg = 20, 3, 6
        model = ContextMIRT(n_items, n_dims, n_bg, correlated=True)
        model.eval()

        # Identical responses and masks for two examinees, strongly distinct background covariates
        Y_row = torch.randint(0, 2, (1, n_items)).float()
        M_row = torch.zeros((1, n_items)).float()
        M_row[:, :6] = 1.0  # sparse booklet (30% observed)
        Y = Y_row.repeat(2, 1)
        M = M_row.repeat(2, 1)
        X = torch.cat([torch.full((1, n_bg), -2.0), torch.full((1, n_bg), 2.0)], dim=0)

        with torch.no_grad():
            post_mu, post_logvar, _ = model.theta_encoder(Y, M)
        self.assertTrue(torch.allclose(post_mu[0], post_mu[1], atol=1e-6))
        self.assertTrue(torch.allclose(post_logvar[0], post_logvar[1], atol=1e-6))
        amort_draws = model.sample_plausible_values(Y, M, X, n_draws=10, seed=7)
        self.assertEqual(amort_draws.shape, (10, 2, n_dims))

        cond_draws, theta_map, cov = model.sample_conditional_plausible_values(
            Y, M, X, n_draws=12, n_newton_steps=8, seed=7
        )
        self.assertEqual(cond_draws.shape, (12, 2, n_dims))
        self.assertEqual(theta_map.shape, (2, n_dims))
        self.assertEqual(cov.shape, (2, n_dims, n_dims))
        self.assertTrue(np.isfinite(cond_draws).all())
        self.assertGreater(np.linalg.norm(theta_map[0] - theta_map[1]), 1e-3)
        for i in range(2):
            eigvals = np.linalg.eigvalsh(cov[i])
            self.assertTrue((eigvals > 0).all())

        # Check gradient norm at Laplace MAP mode < 1e-3
        with torch.no_grad():
            prior_mu, prior_logvar = model.context_encoder(X)
            L_p = model._prior_cholesky(prior_logvar)
            P_0 = torch.cholesky_inverse(L_p)
            theta_t = torch.as_tensor(theta_map, dtype=torch.float32)
            probs = torch.sigmoid(torch.matmul(theta_t, model.a.T) - model.b + torch.matmul(X, model.gamma.T))
            grad = torch.matmul((Y - probs) * M, model.a) - torch.einsum("nij,nj->ni", P_0, theta_t - prior_mu)
            self.assertLess(float(torch.linalg.norm(grad, dim=-1).max().item()), 1e-3)

    def test_strict_elbo_iwae_and_classical_baselines(self):
        torch.manual_seed(11)
        np.random.seed(11)
        data = generate_context_mirt_data(n_users=120, n_items=18, n_dims=2, n_bg_features=4, sparse_rate=0.4, seed=11)
        Y = torch.as_tensor(data["responses"], dtype=torch.float32)
        M = torch.as_tensor(data["obs_mask"], dtype=torch.float32)
        X = torch.as_tensor(data["X"], dtype=torch.float32)

        cmirt = ContextMIRT_SparseDIF(18, 2, 4, correlated=True)
        loss_strict, bce_s, kl_s = cmirt.compute_loss(Y, M, X, kl_weight=1.0, elbo_mode="strict")
        loss_mean, bce_m, _ = cmirt.compute_loss(Y, M, X, kl_weight=0.01, elbo_mode="mean")
        self.assertTrue(torch.isfinite(loss_strict))
        self.assertGreater(bce_s.item(), bce_m.item() * 2.0)

        std = StandardMIRT(18, 2, correlated=True)
        iwae_loss = std.compute_iwae_loss(Y, M, n_samples=5)
        self.assertTrue(torch.isfinite(iwae_loss))
        self.assertGreater(iwae_loss.item(), 0.0)

        mml_res = fit_classical_mml_pca_lr(Y[:90], M[:90], X[:90], Y[90:], M[90:], X[90:], n_dims=2, n_draws=5, n_mc=128, seed=11)
        self.assertEqual(mml_res["pv_te"].shape, (5, 30, 2))
        self.assertTrue(np.isfinite(mml_res["pv_te"]).all())

        fista_res = fit_classical_mml_fista_dif(
            Y[:90], M[:90], X[:90], n_dims=2, l1_lambda=0.05, n_fista_iters=20, n_mc=128,
            Y_te=Y[90:], M_te=M[90:], seed=11,
        )
        self.assertEqual(fista_res["gamma"].shape, (18, 4))
        self.assertEqual(fista_res["theta_eap_te"].shape, (30, 2))
        self.assertTrue(np.isfinite(fista_res["gamma"]).all())
        self.assertTrue(np.isfinite(fista_res["theta_eap_te"]).all())

if __name__ == '__main__':
    unittest.main()

