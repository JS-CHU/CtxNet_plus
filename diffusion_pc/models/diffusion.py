import torch
from torch import nn
from torch.nn import functional as F

from .common import ConcatSquashLinear


class VarianceSchedule(nn.Module):
    def __init__(self, num_steps, beta_1, beta_T, mode):
        super().__init__()
        if mode != "linear":
            raise ValueError("DCG requires a linear variance schedule")
        self.num_steps = num_steps
        betas = torch.cat([torch.zeros(1), torch.linspace(beta_1, beta_T, steps=num_steps)])
        alphas = 1 - betas
        log_alphas = torch.log(alphas)
        for i in range(1, num_steps + 1):
            log_alphas[i] += log_alphas[i - 1]
        alpha_bars = log_alphas.exp()

        sigmas_flex = torch.sqrt(betas)
        sigmas_inflex = torch.zeros_like(sigmas_flex)
        for i in range(1, num_steps + 1):
            sigmas_inflex[i] = ((1 - alpha_bars[i - 1]) / (1 - alpha_bars[i])) * betas[i]
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bars", alpha_bars)
        self.register_buffer("sigmas_flex", sigmas_flex)
        self.register_buffer("sigmas_inflex", torch.sqrt(sigmas_inflex))

    def get_sigmas(self, step, flexibility):
        return self.sigmas_flex[step] * flexibility + self.sigmas_inflex[step] * (1 - flexibility)


class PointwiseNet(nn.Module):
    def __init__(self, point_dim, context_dim, residual):
        super().__init__()
        self.residual = residual
        dimensions = (point_dim, 128, 256, 512, 256, 128, point_dim)
        self.layers = nn.ModuleList(
            ConcatSquashLinear(inputs, outputs, context_dim + 3)
            for inputs, outputs in zip(dimensions, dimensions[1:])
        )

    def forward(self, x, beta, context):
        batch_size = x.shape[0]
        beta = beta.view(batch_size, 1, 1)
        context = context.view(batch_size, 1, -1)
        time_embedding = torch.cat([beta, torch.sin(beta), torch.cos(beta)], dim=-1)
        condition = torch.cat([time_embedding, context], dim=-1)
        output = x
        for index, layer in enumerate(self.layers):
            output = layer(condition, output)
            if index < len(self.layers) - 1:
                output = F.leaky_relu(output)
        return x + output if self.residual else output


class DiffusionPoint(nn.Module):
    def __init__(self, net, var_sched):
        super().__init__()
        self.net = net
        self.var_sched = var_sched

    def get_loss(self, target, context):
        steps = torch.randint(1, self.var_sched.num_steps + 1, (len(target),), device=target.device)
        alpha_bar = self.var_sched.alpha_bars[steps].view(-1, 1, 1)
        beta = self.var_sched.betas[steps]
        noise = torch.randn_like(target)
        noisy = alpha_bar.sqrt() * target + (1 - alpha_bar).sqrt() * noise
        predicted_noise = self.net(noisy, beta=beta, context=context)
        return F.mse_loss(predicted_noise, noise)
