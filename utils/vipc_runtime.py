import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler


DEFAULT_DCG = Path("checkpoints/vipc_DCG.pt")
DEFAULT_REFINER = Path("checkpoints/vipc_CtxNetPlus.pth")


class ViPCRun:
    def __init__(self):
        self.rank = int(os.environ.get("RANK", 0))
        self.world_size = int(os.environ.get("WORLD_SIZE", 1))
        self.device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))

    def __enter__(self):
        torch.cuda.set_device(self.device)
        if self.world_size > 1:
            dist.init_process_group("nccl")
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if dist.is_initialized():
            dist.destroy_process_group()

    def sum(self, tensor):
        if self.world_size > 1:
            dist.all_reduce(tensor)
        return tensor

    def train_loader(self, data, batch_size, workers, seed):
        sampler = DistributedSampler(data, self.world_size, self.rank, seed=seed, drop_last=True)
        loader = DataLoader(
            data, batch_size=batch_size, sampler=sampler, num_workers=workers, pin_memory=True,
            drop_last=True, persistent_workers=workers > 0,
        )
        if not len(loader):
            raise ValueError("the training split is smaller than the global batch size")
        return loader, sampler

    def wrap(self, model):
        if self.world_size > 1:
            return DistributedDataParallel(model, device_ids=[self.device.index], static_graph=True)
        return model


def save_model(model, config, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, prefix=f".{output.name}.", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save({"model": model.state_dict(), "model_config": config}, temporary)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
