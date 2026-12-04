import argparse
from pathlib import Path

import torch

from dataset.vipc_ctxnet import DEFAULT_ROOT, ViPCViews
from diffusion_pc.models.autoencoder import AutoEncoder, DCG_CONFIG
from utils.vipc_runtime import ViPCRun, save_model


def train(args, run):
    torch.manual_seed(DCG_CONFIG["seed"] + run.rank)
    data = ViPCViews(args.dataset, "train")
    loader, sampler = run.train_loader(data, args.batch_size, args.workers, DCG_CONFIG["seed"])
    model = AutoEncoder(DCG_CONFIG).to(run.device)
    network = run.wrap(model).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    def learning_rate_scale(step):
        progress = min(1.0, max(0.0, (step - 150_000) / 350_000))
        return 1.0 - 0.9 * progress

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, learning_rate_scale)
    if run.rank == 0:
        print(f"Training DCG on {len(data):,} ViPC Seen views, {len(data.missing):,} missing pairs", flush=True)
    step = 0
    epoch = 0
    step_loss = torch.zeros((), device=run.device)
    while step < args.steps:
        sampler.set_epoch(epoch)
        for partial, target in loader:
            partial = partial.to(run.device, non_blocking=True)
            target = target.to(run.device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = network(partial, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10)
            optimizer.step()
            scheduler.step()
            step += 1
            step_loss += loss.detach()
            if step % args.report_every == 0 or step == args.steps:
                total = run.sum(step_loss)
                count = (step % args.report_every or args.report_every) * run.world_size
                if run.rank == 0:
                    print(f"Step {step}/{args.steps}  noise loss {total.item() / count:.6f}", flush=True)
                    save_model(model, DCG_CONFIG, args.output)
                step_loss.zero_()
            if step == args.steps:
                break
        epoch += 1
    if run.rank == 0:
        print(f"Saved {args.output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Train the ViPC diffusion-based coarse generator")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, default=Path("runs/dcg.pt"))
    parser.add_argument("--batch-size", type=int, default=128, help="batch size per GPU")
    parser.add_argument("--steps", type=int, default=600_000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--report-every", type=int, default=1000)
    args = parser.parse_args()
    if args.batch_size < 2 or min(args.steps, args.report_every) < 1 or args.workers < 0:
        parser.error("batch size must be at least two and the step settings must be positive")
    if not 0 < args.learning_rate < float("inf"):
        parser.error("learning rate must be positive and finite")
    with ViPCRun() as run:
        train(args, run)


if __name__ == "__main__":
    main()
