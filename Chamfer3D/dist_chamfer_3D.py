import torch
from torch.autograd import Function

try:
    from Chamfer3D import chamfer_3D
except ImportError:
    import chamfer_3D


class ChamferDistance(Function):
    @staticmethod
    def forward(ctx, prediction, target):
        forward = prediction.new_zeros(prediction.shape[:2])
        backward = target.new_zeros(target.shape[:2])
        forward_idx = torch.zeros_like(forward, dtype=torch.int32)
        backward_idx = torch.zeros_like(backward, dtype=torch.int32)
        with torch.cuda.device(prediction.device):
            chamfer_3D.forward(prediction, target, forward, backward, forward_idx, backward_idx)
        ctx.save_for_backward(prediction, target, forward_idx, backward_idx)
        return forward, backward

    @staticmethod
    def backward(ctx, forward_grad, backward_grad):
        prediction, target, forward_idx, backward_idx = ctx.saved_tensors
        prediction_grad = torch.zeros_like(prediction)
        target_grad = torch.zeros_like(target)
        with torch.cuda.device(prediction.device):
            chamfer_3D.backward(
                prediction, target, prediction_grad, target_grad, forward_grad.contiguous(),
                backward_grad.contiguous(), forward_idx, backward_idx,
            )
        return prediction_grad, target_grad


def chamfer_dist(prediction, target):
    return ChamferDistance.apply(prediction.float().contiguous(), target.float().contiguous())
