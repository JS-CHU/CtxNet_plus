import torch

from diffusion_pc.models.autoencoder import AutoEncoder


class FrozenViPCDiffusion:
    def __init__(self, checkpoint, device):
        self.device = torch.device(device)
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        config = saved["model_config"]
        self.num_points = config["npoints"]
        self.latent_dim = config["latent_dim"]
        self.flexibility = config["flexibility"]
        self.seed = config["seed"]
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.seed)
            self.model = AutoEncoder(config)
            self.initial_noise_state = torch.get_rng_state()
        self.model.load_state_dict(saved["model"], strict=True)
        self.model.to(self.device).eval().requires_grad_(False)

    @torch.no_grad()
    def __call__(self, partial):
        cpu_rng = torch.Generator(device="cpu")
        cpu_rng.set_state(self.initial_noise_state)
        cuda_rng = torch.Generator(device=self.device).manual_seed(self.seed)
        diffusion = self.model.diffusion
        schedule = diffusion.var_sched
        with torch.autocast("cuda", enabled=False):
            latent = self.model.encode(partial)
            batch = len(partial)
            points = torch.randn(batch, self.num_points, 3, generator=cpu_rng).to(self.device)
            for step in range(schedule.num_steps, 0, -1):
                if step > 1:
                    noise = torch.randn(points.shape, device=self.device, dtype=points.dtype, generator=cuda_rng)
                else:
                    noise = torch.zeros_like(points)
                alpha = schedule.alphas[step]
                alpha_bar = schedule.alpha_bars[step]
                sigma = schedule.get_sigmas(step, self.flexibility)
                c0 = 1.0 / torch.sqrt(alpha)
                c1 = (1 - alpha) / torch.sqrt(1 - alpha_bar)
                beta = schedule.betas[step].expand(batch)
                prediction = diffusion.net(points, beta=beta, context=latent)
                points = c0 * (points - c1 * prediction) + sigma * noise
        return points, latent
