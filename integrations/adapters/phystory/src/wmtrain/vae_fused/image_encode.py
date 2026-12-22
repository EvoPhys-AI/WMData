"""Independent memory-image encoding with optional fixed-shape CUDA replay.

This API is inference-only and accepts [B,C,1,H,W]. It never groups images
along the temporal axis or changes the joint video encoder/decoder methods.
"""
import torch


class ImageEncodeGraph:
    def __init__(self, encode, example):
        if torch.is_grad_enabled() or example.ndim != 5 or example.shape[2] != 1:
            raise ValueError('Image graph capture requires no-grad [B,C,1,H,W] input')
        self.shape = example.shape
        self.device = example.device
        self.dtype = example.dtype
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                encode(example)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        self.static = example.clone()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = encode(self.static)

    def __call__(self, images):
        if images.shape != self.shape or images.device != self.device or images.dtype != self.dtype:
            raise ValueError('Images must match the captured batch, resolution, device and dtype')
        self.static.copy_(images)
        self.graph.replay()
        # Outputs remain owned by the caller after the next graph replay.
        return self.output.clone()


class MemoryImageEncoder:
    def __init__(self, vae, batch_size, *, fast=False):
        self.vae = vae
        self.batch_size = batch_size
        weight = vae.model.encoder.conv1.weight
        self.device, self.dtype = weight.device, weight.dtype
        self.scale = [value.to(device=self.device, dtype=self.dtype) for value in vae.scale]
        self.graphs = {}
        self.norm = None
        self.conv = None
        if fast:
            from .image_conv import ImageEncodeConv2dPatch
            from .norm import NormPatch
            self.norm = NormPatch(vae, encoder=True)
            self.conv = ImageEncodeConv2dPatch(vae, channels_last=False,
                                               implicit_padding=False, min_batch=8)

    def eager_batch(self, images):
        if self.conv is None:
            return self.vae.model.encode(images, self.scale)
        self.conv.enable()
        self.norm.enable()
        try:
            return self.vae.model.encode(images, self.scale)
        finally:
            # The temporal-video path and other callers keep their original methods.
            self.norm.disable()
            self.conv.disable()

    def capture(self, example):
        self.graphs[example.shape[0]] = ImageEncodeGraph(self.eager_batch, example)

    def encode(self, images, *, graph=False):
        if torch.is_grad_enabled() or images.ndim != 5 or images.shape[2] != 1:
            raise ValueError('Memory encoding requires no-grad independent [B,C,1,H,W] images')
        if images.device != self.device or images.dtype != self.dtype:
            raise ValueError('Move images to the VAE device/dtype before memory encoding')
        outputs = []
        for batch in images.split(self.batch_size):
            encode = self.graphs[batch.shape[0]] if graph else self.eager_batch
            outputs.append(encode(batch))
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)
