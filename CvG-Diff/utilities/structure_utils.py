import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def parse_structure_scales(scales):
    if isinstance(scales, str):
        return tuple(float(item.strip()) for item in scales.split(",") if item.strip())
    if isinstance(scales, (list, tuple)):
        return tuple(float(item) for item in scales)
    return (float(scales),)


def _second_order_gaussian_kernels(scale, truncate=3.0):
    radius = max(1, int(math.ceil(truncate * scale)))
    coords = torch.arange(-radius, radius + 1, dtype=torch.float32)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    sigma2 = scale * scale
    gaussian = torch.exp(-(xx * xx + yy * yy) / (2.0 * sigma2))
    gaussian = gaussian / gaussian.sum().clamp_min(1e-12)

    dxx = ((xx * xx / (sigma2 * sigma2)) - (1.0 / sigma2)) * gaussian
    dyy = ((yy * yy / (sigma2 * sigma2)) - (1.0 / sigma2)) * gaussian
    dxy = (xx * yy / (sigma2 * sigma2)) * gaussian

    # Zero-mean derivative kernels reduce response to locally constant regions.
    dxx = dxx - dxx.mean()
    dyy = dyy - dyy.mean()
    dxy = dxy - dxy.mean()
    return dxx, dyy, dxy


class HessianStructureEnhancement(nn.Module):
    """Differentiable vessel/blob structure prior from fixed Hessian filters."""

    def __init__(self, scales=(1.0, 2.0, 4.0), eps=1e-6):
        super().__init__()
        self.scales = parse_structure_scales(scales)
        self.eps = eps

        for idx, scale in enumerate(self.scales):
            dxx, dyy, dxy = _second_order_gaussian_kernels(scale)
            self.register_buffer(f"dxx_{idx}", dxx.view(1, 1, *dxx.shape), persistent=False)
            self.register_buffer(f"dyy_{idx}", dyy.view(1, 1, *dyy.shape), persistent=False)
            self.register_buffer(f"dxy_{idx}", dxy.view(1, 1, *dxy.shape), persistent=False)

    def _depthwise_filter(self, x, kernel):
        channels = x.shape[1]
        weight = kernel.to(device=x.device, dtype=x.dtype).repeat(channels, 1, 1, 1)
        padding = kernel.shape[-1] // 2
        return F.conv2d(x, weight, padding=padding, groups=channels)

    def _scale_response(self, x, idx, scale):
        dxx = self._depthwise_filter(x, getattr(self, f"dxx_{idx}")) * (scale ** 2)
        dyy = self._depthwise_filter(x, getattr(self, f"dyy_{idx}")) * (scale ** 2)
        dxy = self._depthwise_filter(x, getattr(self, f"dxy_{idx}")) * (scale ** 2)

        trace = dxx + dyy
        delta = torch.sqrt((dxx - dyy) ** 2 + 4.0 * dxy ** 2 + self.eps)
        eig_a = 0.5 * (trace - delta)
        eig_b = 0.5 * (trace + delta)

        abs_a = eig_a.abs()
        abs_b = eig_b.abs()
        abs_small = torch.minimum(abs_a, abs_b)
        abs_large = torch.maximum(abs_a, abs_b)

        vessel = abs_large * torch.exp(-((abs_small / (abs_large + self.eps)) ** 2))
        blob = torch.sqrt((abs_small * abs_large).clamp_min(self.eps))
        return torch.maximum(vessel, blob)

    def forward(self, x):
        responses = [self._scale_response(x, idx, scale) for idx, scale in enumerate(self.scales)]
        response = torch.stack(responses, dim=0).amax(dim=0)
        denom = response.amax(dim=(-2, -1), keepdim=True).clamp_min(self.eps)
        return response / denom
