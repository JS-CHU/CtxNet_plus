import torch

from .ctxnet_plus import CtxNetPlus, DisplacementMLP, VIPC_REFINER_CONFIG


PISN_REFINER_CONFIG = {
    **VIPC_REFINER_CONFIG,
    "pisn_decoder_widths": (1780, 1104, 308),
}


class CtxNetPlusPISN(CtxNetPlus):
    """CtxNet++ with 8,490,000 PISN parameters, including feature augmentation."""

    def __init__(self):
        super().__init__(**VIPC_REFINER_CONFIG)
        input_layer = self.pisn.shape_decoder.layers[0]
        cuda_devices = [input_layer.weight.device] if input_layer.weight.is_cuda else []

        # Preserve the original initialization of all layers outside the decoder.
        with torch.random.fork_rng(devices=cuda_devices):
            self.pisn.shape_decoder = DisplacementMLP(
                input_layer.in_channels,
                hidden_widths=PISN_REFINER_CONFIG["pisn_decoder_widths"],
            )
