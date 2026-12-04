import argparse
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataset.vipc_ctxnet import CATEGORIES, DCG_BATCH_SIZE, DEFAULT_ROOT, NUM_POINTS, SEEN, UNSEEN, ViPCViews
from models.ctxnet_plus import CtxNetPlus
from utils.metrics import cd_fscore_per_cloud
from utils.vipc_diffusion import FrozenViPCDiffusion
from utils.vipc_runtime import DEFAULT_DCG, DEFAULT_REFINER, ViPCRun


def evaluation_batches(data, diffusion, run, batch_size, workers, reported_view_count):
    global_batch = batch_size * run.world_size
    windows = []
    source_batches = []
    for segment_start, segment_end in ((0, reported_view_count), (reported_view_count, len(data))):
        for begin in range(segment_start, segment_end, global_batch):
            end = min(begin + global_batch, segment_end)
            offset = (begin - segment_start) % DCG_BATCH_SIZE
            starts = range(begin - offset, end, DCG_BATCH_SIZE)[run.rank::run.world_size]
            windows.append((begin, end, starts))
            source_batches.extend(range(start, min(start + DCG_BATCH_SIZE, segment_end)) for start in starts)

    loader = iter(DataLoader(data, batch_sampler=source_batches, pin_memory=True, num_workers=workers))
    for begin, end, starts in windows:
        count = end - begin
        clouds = torch.zeros(count, 3, NUM_POINTS, 3, device=run.device)
        codes = torch.zeros(count, diffusion.latent_dim, device=run.device)
        for start in starts:
            partial, target = (value.to(run.device, non_blocking=True) for value in next(loader))
            coarse, latent = diffusion(partial)
            left, right = max(begin, start), min(end, start + len(partial))
            source = slice(left - start, right - start)
            destination = slice(left - begin, right - begin)
            clouds[destination] = torch.stack((partial[source], target[source], coarse[source]), dim=1)
            codes[destination] = latent[source]
        run.sum(clouds)
        run.sum(codes)
        if run.rank < count:
            selected = slice(run.rank, count, run.world_size)
            partial, target, coarse = (value.contiguous() for value in clouds[selected].unbind(dim=1))
            rows = slice(begin + run.rank, end, run.world_size)
            yield rows, partial, target, coarse, codes[selected].contiguous()


@torch.no_grad()
def evaluate(args, run):
    data = ViPCViews(args.dataset, "test")
    saved = torch.load(args.model, map_location="cpu", weights_only=True)
    model = CtxNetPlus(**saved["model_config"]).to(run.device).eval().requires_grad_(False)
    model.load_state_dict(saved["model"], strict=True)
    diffusion = FrozenViPCDiffusion(args.dcg, run.device)
    category_indices = {code: index for index, code in enumerate(CATEGORIES)}
    category_codes = [row.split("/", 1)[0] for row in data.records]
    expected = Counter(category_codes)
    reported_view_count = sum(expected[code] for code in (*SEEN, *UNSEEN))
    labels = torch.tensor([category_indices[code] for code in category_codes], device=run.device)
    totals = torch.zeros(len(CATEGORIES), 3, dtype=torch.float64, device=run.device)
    if run.rank == 0:
        print(
            f"Evaluating all {len(data):,} paired ViPC test views, "
            f"including {reported_view_count:,} views in Seen and Unseen categories",
            flush=True,
        )
        for record in data.missing:
            print(f"Missing test pair {record}", flush=True)
    batches = evaluation_batches(data, diffusion, run, args.batch_size, args.workers, reported_view_count)
    for step, (rows, partial, target, coarse, latent) in enumerate(batches, 1):
        refined, _, _ = model(partial, coarse, latent)
        cd, fscore = cd_fscore_per_cloud(refined, target)
        scores = torch.stack((torch.ones_like(cd), cd * 1000, fscore), dim=-1)
        totals.index_add_(0, labels[rows], scores.double())
        if run.rank == 0 and step % 50 == 0:
            print(f"Evaluated {rows.stop:,}/{len(data):,} views", flush=True)
    totals = run.sum(totals).cpu()
    if totals[:, 0].tolist() != [expected[code] for code in CATEGORIES]:
        raise RuntimeError("the evaluation did not cover the complete test split")
    if run.rank == 0:
        print(f"{'Category':<12} {'Views':>9} {'CD x1000':>11} {'F2':>11}")
        means = totals[:, 1:] / totals[:, :1]
        for name, count, (cd, fscore) in zip(CATEGORIES.values(), totals[:, 0], means):
            print(f"{name:<12} {int(count):>9} {cd:>11.5f} {fscore:>11.5f}")
        seen = totals[:len(SEEN)].sum(dim=0)
        unseen_rows = slice(len(SEEN), len(SEEN) + len(UNSEEN))
        unseen = means[unseen_rows].mean(dim=0)
        unseen_count = int(totals[unseen_rows, 0].sum())
        print(f"{'Seen':<12} {int(seen[0]):>9} {seen[1] / seen[0]:>11.5f} {seen[2] / seen[0]:>11.5f}")
        print(f"{'Unseen':<12} {unseen_count:>9} {unseen[0]:>11.5f} {unseen[1]:>11.5f}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate CtxNet++ on the complete ShapeNet-ViPC test split")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--model", type=Path, default=DEFAULT_REFINER)
    parser.add_argument("--dcg", type=Path, default=DEFAULT_DCG)
    parser.add_argument("--batch-size", type=int, default=16, help="refiner batch size per GPU")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0:
        parser.error("batch size must be positive and workers must be nonnegative")
    with ViPCRun() as run:
        evaluate(args, run)


if __name__ == "__main__":
    main()
