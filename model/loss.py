import torch.nn.functional as F
from torch import nn
import torch


def elbo_loss(recon_x, x, mu, logvar, beta=1):
    """
    ELBO Optimization objective for gaussian posterior
    (reconstruction term + regularization term)
    """
    MSE = nn.MSELoss(reduction='mean')(recon_x, x)

    # https://arxiv.org/abs/1312.6114 (Appendix B)
    # 0.5 * mean(1 + log(sigma^2) - mu^2 - sigma^2)
    KLD = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

    return MSE + beta * KLD


def elbo_loss_flow(recon_x, x, mu, logvar, log_det):
    """
    ELBO Optimization objective for gaussian posterior with normalizing flow
    (reconstruction term + regularization term - log determinant)
    """
    MSE = nn.MSELoss(reduction='mean')(recon_x, x)

    # https://arxiv.org/abs/1312.6114 (Appendix B)
    # 0.5 * mean(1 + log(sigma^2) - mu^2 - sigma^2)
    KLD = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

    return MSE + KLD - log_det.mean()
