import pytest
import torch
from model.model import VanillaVAE


@pytest.fixture
def model():
    return VanillaVAE(in_channels=3, latent_dims=32)


@pytest.fixture
def batch():
    return torch.randn(4, 3, 64, 64)


def test_forward_output_shape(model, batch):
    recon, mu, logvar = model(batch)
    assert recon.shape == batch.shape
    assert mu.shape == (4, 32)
    assert logvar.shape == (4, 32)


def test_encode_returns_three_tensors(model, batch):
    result = model.encode(batch)
    assert len(result) == 3
    mu, log_var, z = result
    assert mu.shape == (4, 32)
    assert log_var.shape == (4, 32)
    assert z.shape == (4, 32)


def test_decode_output_shape(model):
    z = torch.randn(4, 32)
    out = model.decode(z)
    assert out.shape == (4, 3, 64, 64)


def test_sample_output_shape(model):
    samples = model.sample(8, torch.device("cpu"))
    assert samples.shape == (8, 3, 64, 64)


def test_generate_output_shape(model, batch):
    recon = model.generate(batch)
    assert recon.shape == batch.shape


def test_flow_model():
    model = VanillaVAE(in_channels=3, latent_dims=32, flow_check=True)
    batch = torch.randn(4, 3, 64, 64)
    output = model(batch)
    assert len(output) == 4  # recon, mu, logvar, log_det
    recon, mu, logvar, log_det = output
    assert recon.shape == batch.shape
    assert mu.shape == (4, 32)
