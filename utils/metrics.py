import torch

from Chamfer3D.dist_chamfer_3D import chamfer_dist


def chamfer_loss(prediction, target):
    forward, backward = chamfer_dist(prediction, target)
    return forward.mean() + backward.mean()


@torch.no_grad()
def cd_fscore_per_cloud(prediction, target, threshold=0.001):
    forward, backward = chamfer_dist(prediction, target)
    cd = forward.mean(dim=-1) + backward.mean(dim=-1)
    precision = (forward < threshold).float().mean(dim=-1)
    recall = (backward < threshold).float().mean(dim=-1)
    total = precision + recall
    fscore = 2 * precision * recall / total.clamp_min(torch.finfo(total.dtype).tiny)
    return cd, fscore
