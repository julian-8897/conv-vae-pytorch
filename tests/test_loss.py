import pytest
import torch
from model.loss import elbo_loss, elbo_loss_flow


@pytest.fixture
def tensors():
    batch_size = 4
    recon = torch.randn(batch_size, 3, 64, 64)
    x = torch.randn(batch_size, 3, 64, 64)
    mu = torch.randn(batch_size, 32)
    logvar = torch.randn(batch_size, 32)
    return recon, x, mu, logvar


def test_elbo_loss_returns_scalar(tensors):
    recon, x, mu, logvar = tensors
    loss = elbo_loss(recon, x, mu, logvar)
    assert loss.ndim == 0


def test_elbo_loss_beta_scales_kld(tensors):
    recon, x, mu, logvar = tensors
    loss_b1 = elbo_loss(recon, x, mu, logvar, beta=1)
    loss_b2 = elbo_loss(recon, x, mu, logvar, beta=2)
    # Higher beta means larger KL weight; losses should differ
    assert loss_b1 != loss_b2


def test_elbo_loss_perfect_recon_lower(tensors):
    _, x, mu, logvar = tensors
    # Perfect reconstruction should give lower loss than random
    loss_perfect = elbo_loss(x.clone(), x, mu, logvar)
    loss_random = elbo_loss(torch.randn_like(x) * 10, x, mu, logvar)
    assert loss_perfect < loss_random


def test_elbo_loss_flow_returns_scalar(tensors):
    recon, x, mu, logvar = tensors
    log_det = torch.randn(4, 1)
    loss = elbo_loss_flow(recon, x, mu, logvar, log_det)
    assert loss.ndim == 0


def test_elbo_loss_flow_finite(tensors):
    recon, x, mu, logvar = tensors
    log_det = torch.randn(4, 1)
    loss = elbo_loss_flow(recon, x, mu, logvar, log_det)
    assert torch.isfinite(loss)
