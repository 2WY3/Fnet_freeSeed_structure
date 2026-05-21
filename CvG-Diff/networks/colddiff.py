import sys

sys.path.append("..")

import torch
import torch.nn as nn
import torch.nn.functional as F

from datasets.aapmmyo import CTTools
from networks.diffunet import UnetResNetBlock
from utilities.frequency_utils import low_pass_filter
from utilities.metrics import compute_SSIM
from utilities.structure_utils import HessianStructureEnhancement, parse_structure_scales
from wrappers.basic_wrapper import DiffusionSparseWrapper


class FNet(nn.Module):
    """Optical flow estimation network."""

    def __init__(self, in_nc):
        super(FNet, self).__init__()
        self.encoder1 = nn.Sequential(
            nn.Conv2d(2 * in_nc, 32, 3, 1, 1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 32, 3, 1, 1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.MaxPool2d(2, 2),
        )
        self.encoder2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, 1, 1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 64, 3, 1, 1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.MaxPool2d(2, 2),
        )
        self.encoder3 = nn.Sequential(
            nn.Conv2d(64, 128, 3, 1, 1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 128, 3, 1, 1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.MaxPool2d(2, 2),
        )
        self.decoder1 = nn.Sequential(
            nn.Conv2d(128, 256, 3, 1, 1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(256, 256, 3, 1, 1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.decoder2 = nn.Sequential(
            nn.Conv2d(256, 128, 3, 1, 1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 128, 3, 1, 1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.decoder3 = nn.Sequential(
            nn.Conv2d(128, 64, 3, 1, 1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 64, 3, 1, 1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.flow = nn.Sequential(
            nn.Conv2d(64, 32, 3, 1, 1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 2, 3, 1, 1, bias=True),
        )

    def forward(self, x1, x2):
        out = self.encoder1(torch.cat([x1, x2], dim=1))
        out = self.encoder2(out)
        out = self.encoder3(out)
        out = F.interpolate(self.decoder1(out), scale_factor=2, mode="bilinear", align_corners=False)
        out = F.interpolate(self.decoder2(out), scale_factor=2, mode="bilinear", align_corners=False)
        out = F.interpolate(self.decoder3(out), scale_factor=2, mode="bilinear", align_corners=False)
        return torch.tanh(self.flow(out)) * 24


def backward_warp(x, flow, mode="bilinear", padding_mode="border"):
    n, c, h, w = x.size()
    iu = torch.linspace(-1.0, 1.0, w).view(1, 1, 1, w).expand(n, -1, h, -1)
    iv = torch.linspace(-1.0, 1.0, h).view(1, 1, h, 1).expand(n, -1, -1, w)
    grid = torch.cat([iu, iv], 1).to(flow.device)
    flow = torch.cat(
        [
            flow[:, 0:1, ...] / ((w - 1.0) / 2.0),
            flow[:, 1:2, ...] / ((h - 1.0) / 2.0),
        ],
        dim=1,
    )
    grid = (grid + flow).permute(0, 2, 3, 1)
    if int("".join(torch.__version__.split(".")[:2])) >= 14:
        return F.grid_sample(x, grid, mode=mode, padding_mode=padding_mode, align_corners=True)
    return F.grid_sample(x, grid, mode=mode, padding_mode=padding_mode)


def insert_interpolated_elements(view_list, k):
    if len(view_list) < 2 or k <= 0:
        return view_list.copy()

    new_list = []
    for i in range(len(view_list) - 1):
        current = view_list[i]
        next_val = view_list[i + 1]
        new_list.append(current)
        step = (next_val - current) / (k + 1)
        for j in range(1, k + 1):
            new_list.append(round(current + step * j))

    new_list.append(view_list[-1])
    return new_list


class StructureFusionHead(nn.Module):
    def __init__(self, in_channels=4, hidden_channels=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 3, 1, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels // 2, 3, 1, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(hidden_channels // 2, 1, 3, 1, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, image_pred, struct_pred, structure_prior, degraded_input):
        fusion_input = torch.cat([image_pred, struct_pred, structure_prior, degraded_input], dim=1)
        return self.net(fusion_input)


class ColdDiffusion(DiffusionSparseWrapper):
    def __init__(self, opt, **wrapper_kwargs):
        super().__init__(**wrapper_kwargs)
        self.opt = opt
        resolution = getattr(opt, "dataset_shape", 256)
        self.denoise_fn = UnetResNetBlock(in_channels=2, ch=opt.unet_dim, resolution=resolution)

        self.fnet = FNet(in_nc=1)
        self.use_lowpass_fnet = getattr(opt, "use_lowpass_fnet", False)
        self.lowpass_cutoff = getattr(opt, "lowpass_cutoff", 0.25)

        self.use_structure_branch = getattr(opt, "use_structure_branch", False)
        self.structure_scales = parse_structure_scales(getattr(opt, "structure_scales", "1,2,4"))
        self.structure_operator = HessianStructureEnhancement(scales=self.structure_scales)
        if self.use_structure_branch:
            self.structure_fn = UnetResNetBlock(
                in_channels=2,
                ch=getattr(opt, "structure_unet_dim", 64),
                resolution=resolution,
            )
            self.structure_fusion = StructureFusionHead(in_channels=4)

        self.view_list = [288, 234, 180, 126, 72, 54, 36, 18]
        self.num_timesteps = len(self.view_list)
        self.cttool = CTTools()

    def estimate_flow(self, x_curr, x_prev):
        if self.use_lowpass_fnet:
            x_curr_for_flow = low_pass_filter(x_curr, cutoff=self.lowpass_cutoff)
            x_prev_for_flow = low_pass_filter(x_prev, cutoff=self.lowpass_cutoff)
        else:
            x_curr_for_flow = x_curr
            x_prev_for_flow = x_prev
        return self.fnet(x_curr_for_flow, x_prev_for_flow)

    def generate_sparse_and_gt_data(self, mu_ct, num_views):
        return self.generate_sparse_and_full_ct(mu_ct, num_views=num_views)

    def _set_sampling_eval(self):
        self.denoise_fn.eval()
        self.fnet.eval()
        if self.use_structure_branch:
            self.structure_fn.eval()
            self.structure_fusion.eval()

    def _predict_single(self, degraded_input, image_prior, structure_prior, t):
        image_pred = self.denoise_fn(torch.cat([degraded_input, image_prior], dim=1), t)
        aux = {"image_pred": image_pred}

        if not self.use_structure_branch:
            return image_pred, None, aux

        input_structure = self.structure_operator(degraded_input)
        struct_pred = torch.sigmoid(self.structure_fn(torch.cat([input_structure, structure_prior], dim=1), t))
        residual = self.structure_fusion(image_pred, struct_pred, input_structure, degraded_input)
        fused_pred = image_pred + residual

        aux.update(
            {
                "input_structure": input_structure,
                "struct_pred": struct_pred,
                "structure_prior": structure_prior,
                "fusion_residual": residual,
            }
        )
        return fused_pred, struct_pred, aux

    def _predict_pair(self, x_seq, t):
        x_prev = x_seq[:, 0]
        x_curr = x_seq[:, 1]
        flow = self.estimate_flow(x_curr, x_prev)

        zero_image_prior = torch.zeros_like(x_prev)
        zero_structure_prior = torch.zeros_like(x_prev)
        pred_prev, struct_prev, aux_prev = self._predict_single(
            x_prev,
            zero_image_prior,
            zero_structure_prior,
            t,
        )

        warped_pred_prev = backward_warp(pred_prev, flow)
        warped_struct_prev = backward_warp(struct_prev, flow) if self.use_structure_branch else zero_structure_prior
        pred_curr, struct_curr, aux_curr = self._predict_single(
            x_curr,
            warped_pred_prev,
            warped_struct_prev,
            t,
        )

        aux = {"warped_image_prev": warped_pred_prev}
        if self.use_structure_branch:
            aux.update(
                {
                    "image_pred_seq": torch.stack([aux_prev["image_pred"], aux_curr["image_pred"]], dim=1),
                    "struct_pred_seq": torch.stack([struct_prev, struct_curr], dim=1),
                    "input_structure_seq": torch.stack(
                        [aux_prev["input_structure"], aux_curr["input_structure"]],
                        dim=1,
                    ),
                    "structure_prior_seq": torch.stack(
                        [aux_prev["structure_prior"], aux_curr["structure_prior"]],
                        dim=1,
                    ),
                    "fusion_residual_seq": torch.stack(
                        [aux_prev["fusion_residual"], aux_curr["fusion_residual"]],
                        dim=1,
                    ),
                    "warped_structure_curr": warped_struct_prev,
                }
            )

        return torch.stack([pred_prev, pred_curr], dim=1), flow, aux

    def forward(self, x_seq, t, return_aux=False):
        recon_seq, flow, aux = self._predict_pair(x_seq, t)
        if return_aux:
            return recon_seq, flow, aux
        return recon_seq, flow

    @torch.no_grad()
    def sample(self, x_seq, t=None):
        self._set_sampling_eval()
        if t is None:
            t = self.num_timesteps - 1

        b = x_seq.shape[0]
        x_deg_seq = x_seq.clone()
        t_start = t
        t_id_list = [t_start, 0]

        sequential_budget = t_start + 1
        t_id_list = insert_interpolated_elements(t_id_list, sequential_budget - 2)

        direct_recon_seq = None
        for id_id, t_id in enumerate(t_id_list):
            step = torch.full((b,), t_id, dtype=torch.long, device=x_seq.device)
            x0_hat_seq, _, _ = self._predict_pair(x_deg_seq, step)

            if id_id == 0:
                direct_recon_seq = x0_hat_seq

            h, w = x0_hat_seq.shape[-2:]
            x0_hat_flat = x0_hat_seq.view(b * 2, 1, h, w)
            x_curr_deg_flat, _ = self.generate_sparse_and_full_ct(x0_hat_flat, num_views=self.view_list[t_id])
            x_curr_deg_seq = x_curr_deg_flat.view(b, 2, 1, h, w)

            if id_id < len(t_id_list) - 1:
                x_nxt_deg_flat, _ = self.generate_sparse_and_full_ct(
                    x0_hat_flat,
                    num_views=self.view_list[t_id_list[id_id + 1]],
                )
                x_nxt_deg_seq = x_nxt_deg_flat.view(b, 2, 1, h, w)
                x_deg_seq = x_deg_seq - x_curr_deg_seq + x_nxt_deg_seq
            else:
                x_deg_seq = x0_hat_seq

        return x_deg_seq, direct_recon_seq

    @torch.no_grad()
    def iterative_sample(self, x_deg_seq, t_start, iterative_budget, refine_budget=2):
        self._set_sampling_eval()
        x_deg_seq_in = x_deg_seq.clone()

        current_t = t_start
        b = x_deg_seq.shape[0]

        previous_direct_recon_seq = None
        direct_recon_seq = None
        total_budget = 0

        while iterative_budget > 0:
            total_budget += 1
            step = torch.full((b,), current_t, dtype=torch.long, device=x_deg_seq.device)
            x0_hat_seq, _, _ = self._predict_pair(x_deg_seq, step)

            if direct_recon_seq is None:
                direct_recon_seq = x0_hat_seq

            if previous_direct_recon_seq is None:
                sequential_flag = True
            elif compute_SSIM(
                self.cttool.window_transform(self.cttool.mu2HU(x0_hat_seq[:, 1])),
                self.cttool.window_transform(self.cttool.mu2HU(previous_direct_recon_seq[:, 1])),
                data_range=1,
                spatial_dims=2,
            ) < self.opt.time_back_ssim_threshold:
                sequential_flag = True
            else:
                sequential_flag = False
                iterative_budget = iterative_budget - 1

            h, w = x0_hat_seq.shape[-2:]
            x0_hat_flat = x0_hat_seq.view(b * 2, 1, h, w)

            if iterative_budget == 0:
                x_curr_deg_flat, _ = self.generate_sparse_and_full_ct(
                    x0_hat_flat,
                    num_views=self.view_list[current_t],
                )
                x_nxt_deg_flat, _ = self.generate_sparse_and_full_ct(
                    x0_hat_flat,
                    num_views=self.view_list[refine_budget - 1],
                )
                current_t = refine_budget - 1
                x_curr_deg_seq = x_curr_deg_flat.view(b, 2, 1, h, w)
                x_nxt_deg_seq = x_nxt_deg_flat.view(b, 2, 1, h, w)
                x_deg_seq = x_deg_seq - x_curr_deg_seq + x_nxt_deg_seq
            else:
                if sequential_flag:
                    x_curr_deg_flat, _ = self.generate_sparse_and_full_ct(
                        x0_hat_flat,
                        num_views=self.view_list[current_t],
                    )
                    if current_t > 0:
                        x_nxt_deg_flat, _ = self.generate_sparse_and_full_ct(
                            x0_hat_flat,
                            num_views=self.view_list[current_t - 1],
                        )
                    else:
                        x_nxt_deg_flat = x0_hat_flat
                    x_curr_deg_seq = x_curr_deg_flat.view(b, 2, 1, h, w)
                    x_nxt_deg_seq = x_nxt_deg_flat.view(b, 2, 1, h, w)
                    current_t = current_t - 1
                    x_deg_seq = x_deg_seq - x_curr_deg_seq + x_nxt_deg_seq
                    previous_direct_recon_seq = x0_hat_seq
                else:
                    x_curr_deg_flat, _ = self.generate_sparse_and_full_ct(
                        x0_hat_flat,
                        num_views=self.view_list[t_start],
                    )
                    x_nxt_deg_flat, _ = self.generate_sparse_and_full_ct(
                        x0_hat_flat,
                        num_views=self.view_list[t_start - 1],
                    )
                    x_curr_deg_seq = x_curr_deg_flat.view(b, 2, 1, h, w)
                    x_nxt_deg_seq = x_nxt_deg_flat.view(b, 2, 1, h, w)
                    current_t = t_start - 1
                    x_deg_seq = x_deg_seq_in - x_curr_deg_seq + x_nxt_deg_seq
                    previous_direct_recon_seq = None

        for _ in range(refine_budget):
            total_budget += 1
            step = torch.full((b,), current_t, dtype=torch.long, device=x_deg_seq.device)
            x0_hat_seq, _, _ = self._predict_pair(x_deg_seq, step)
            h, w = x0_hat_seq.shape[-2:]
            x0_hat_flat = x0_hat_seq.view(b * 2, 1, h, w)

            x_curr_deg_flat, _ = self.generate_sparse_and_full_ct(
                x0_hat_flat,
                num_views=self.view_list[current_t],
            )
            x_curr_deg_seq = x_curr_deg_flat.view(b, 2, 1, h, w)

            if current_t > 0:
                x_nxt_deg_flat, _ = self.generate_sparse_and_full_ct(
                    x0_hat_flat,
                    num_views=self.view_list[current_t - 1],
                )
                x_nxt_deg_seq = x_nxt_deg_flat.view(b, 2, 1, h, w)
                x_deg_seq = x_deg_seq - x_curr_deg_seq + x_nxt_deg_seq
            else:
                x_deg_seq = x0_hat_seq

            current_t = current_t - 1

        return x_deg_seq, direct_recon_seq
