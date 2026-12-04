import argparse
from pathlib import Path

import torch

from dataset.vipc_ctxnet import DEFAULT_ROOT, ViPCViews
from models.ctxnet_plus import CtxNetPlus, VIPC_REFINER_CONFIG
from utils.metrics import chamfer_loss
from utils.vipc_diffusion import FrozenViPCDiffusion
from utils.vipc_runtime import DEFAULT_DCG, ViPCRun, save_model


def train(args, run):
    seed = 2024
    torch.manual_seed(seed + run.rank)
    data = ViPCViews(args.dataset, "train")
    loader, sampler = run.train_loader(data, args.batch_size, args.workers, seed)
    diffusion = FrozenViPCDiffusion(args.dcg, run.device)
    model = CtxNetPlus(**VIPC_REFINER_CONFIG).to(run.device)
    network = run.wrap(model).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    if run.rank == 0:
        print(f"Training CtxNet++ on {len(data):,} ViPC Seen views, {len(data.missing):,} missing pairs", flush=True)
    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)
        totals = torch.zeros(3, device=run.device)
        for partial, target in loader:
            partial = partial.to(run.device, non_blocking=True)
            target = target.to(run.device, non_blocking=True)
            coarse, latent = diffusion(partial)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16):
                refined, adapted, surface = network(partial, coarse, latent)
            completion = chamfer_loss(refined, target)
            adapter = chamfer_loss(adapted, target)
            loss = completion + adapter + surface
            loss.backward()
            optimizer.step()
            totals += torch.stack((completion, adapter, surface)).detach()
        run.sum(totals)
        if run.rank == 0:
            completion, adapter, surface = (totals / (len(loader) * run.world_size)).tolist()
            print(f"Epoch {epoch + 1}/{args.epochs}  completion {completion:.6f}  adapter {adapter:.6f}  "
                  f"surface {surface:.6f}", flush=True)
            save_model(model, VIPC_REFINER_CONFIG, args.output)
    if run.rank == 0:
        print(f"Saved {args.output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Train the CtxNet++ refiner on ShapeNet-ViPC")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--dcg", type=Path, default=DEFAULT_DCG)
    parser.add_argument("--output", type=Path, default=Path("runs/ctxnetpp.pth"))
    parser.add_argument("--batch-size", type=int, default=6, help="batch size per GPU")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--bf16", action="store_true")
    args = parser.parse_args()
    if min(args.batch_size, args.epochs) < 1 or args.workers < 0:
        parser.error("batch size and epochs must be positive and workers must be nonnegative")
    if not 0 < args.learning_rate < float("inf"):
        parser.error("learning rate must be positive and finite")
    with ViPCRun() as run:
        train(args, run)


if __name__ == "__main__":
    main()
