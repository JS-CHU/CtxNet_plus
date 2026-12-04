from torch import nn

from .diffusion import DiffusionPoint, PointwiseNet, VarianceSchedule
from .encoders.pointnet import PointNetEncoder


DCG_CONFIG = {
    "latent_dim": 512,
    "num_steps": 500,
    "beta_1": 0.0001,
    "beta_T": 0.05,
    "sched_mode": "linear",
    "residual": True,
    "npoints": 2048,
    "flexibility": 0.0,
    "seed": 2024,
}


class AutoEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        latent_dim = config["latent_dim"]
        self.encoder = PointNetEncoder(zdim=latent_dim)
        self.diffusion = DiffusionPoint(
            PointwiseNet(3, latent_dim, config["residual"]),
            VarianceSchedule(config["num_steps"], config["beta_1"], config["beta_T"], config["sched_mode"]),
        )

    def encode(self, partial):
        latent, _ = self.encoder(partial)
        return latent

    def forward(self, partial, target):
        return self.diffusion.get_loss(target, self.encode(partial))
