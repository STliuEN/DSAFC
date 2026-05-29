import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class DualViewAttention(nn.Module):
    """Reliability-aware two-view attention used by the final DSAFC model."""

    def __init__(
        self,
        in_dim,
        hidden_dim=64,
        temperature=1.0,
        min_weight=0.05,
        adaptive_bias_mode="cap",
    ):
        super().__init__()
        if adaptive_bias_mode != "cap":
            raise ValueError("The public main-code release keeps only adaptive_bias_mode='cap'.")
        self.temperature = max(1e-6, float(temperature))
        self.min_weight = min(0.49, max(0.0, float(min_weight)))
        self.adaptive_bias_target = None
        self.adaptive_bias_cap = 0.0
        self.last_adaptive_prior_state = None

        feature_dim = in_dim * 6 + 10
        self.attn_mlp = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, 2),
        )

    def set_adaptive_branch_bias(self, target=None, cap=0.0):
        if target not in (None, "raw", "ae"):
            raise ValueError("adaptive branch bias target must be None, 'raw', or 'ae'.")
        self.adaptive_bias_target = target
        self.adaptive_bias_cap = min(0.49, max(0.0, float(cap)))

    def adaptive_prior_state(self):
        return self.last_adaptive_prior_state

    def _adaptive_prior_max_margin(self):
        cap = min(0.49, max(1e-4, float(self.adaptive_bias_cap)))
        return float(math.log((1.0 - cap) / cap))

    def _apply_branch_bias(self, weights):
        if self.adaptive_bias_target not in ("raw", "ae") or self.adaptive_bias_cap <= 0.0:
            self.last_adaptive_prior_state = None
            return weights

        cap = min(0.49, max(0.0, float(self.adaptive_bias_cap)))
        aux_floor = min(self.min_weight, cap)
        if self.adaptive_bias_target == "raw":
            beta = aux_floor + (cap - aux_floor) * weights[:, 1:2]
            corrected = torch.cat([1.0 - beta, beta], dim=1)
        else:
            beta = aux_floor + (cap - aux_floor) * weights[:, 0:1]
            corrected = torch.cat([beta, 1.0 - beta], dim=1)

        with torch.no_grad():
            self.last_adaptive_prior_state = {
                "target": self.adaptive_bias_target,
                "gate_mean": 1.0,
                "gate_std": 0.0,
                "max_margin": self._adaptive_prior_max_margin(),
            }
        return corrected

    def forward(self, hidden_raw, hidden_ae):
        raw_hidden = hidden_raw
        ae_hidden = hidden_ae
        hidden_raw = F.normalize(raw_hidden, dim=1, p=2)
        hidden_ae = F.normalize(ae_hidden, dim=1, p=2)

        signed_diff = hidden_raw - hidden_ae
        abs_diff = torch.abs(signed_diff)
        shared_mean = 0.5 * (hidden_raw + hidden_ae)
        agreement = torch.sum(hidden_raw * hidden_ae, dim=1, keepdim=True)

        energy_raw = torch.norm(raw_hidden, p=2, dim=1, keepdim=True)
        energy_ae = torch.norm(ae_hidden, p=2, dim=1, keepdim=True)
        energy_sum = torch.clamp(energy_raw + energy_ae, min=1e-6)
        energy_gap = (energy_raw - energy_ae) / energy_sum
        energy_ratio_raw = energy_raw / energy_sum
        energy_ratio_ae = energy_ae / energy_sum

        residual_norm = torch.norm(raw_hidden - ae_hidden, p=2, dim=1, keepdim=True)
        norm_residual = residual_norm / energy_sum

        with torch.no_grad():
            center_raw = F.normalize(torch.mean(hidden_raw, dim=0, keepdim=True), dim=1, p=2)
            center_ae = F.normalize(torch.mean(hidden_ae, dim=0, keepdim=True), dim=1, p=2)

        center_consistency_raw = torch.sum(hidden_raw * center_raw, dim=1, keepdim=True)
        center_consistency_ae = torch.sum(hidden_ae * center_ae, dim=1, keepdim=True)
        cross_center_raw = torch.sum(hidden_raw * center_ae, dim=1, keepdim=True)
        cross_center_ae = torch.sum(hidden_ae * center_raw, dim=1, keepdim=True)
        center_margin_raw = center_consistency_raw - cross_center_raw
        center_margin_ae = center_consistency_ae - cross_center_ae
        center_margin_gap = center_margin_raw - center_margin_ae

        reliability_feat = torch.cat(
            [
                agreement,
                energy_gap,
                norm_residual,
                torch.abs(energy_gap),
                energy_ratio_raw,
                energy_ratio_ae,
                center_margin_raw,
                center_margin_ae,
                center_margin_gap,
                center_consistency_raw - center_consistency_ae,
            ],
            dim=1,
        )

        logits = self.attn_mlp(
            torch.cat(
                [
                    hidden_raw,
                    hidden_ae,
                    signed_diff,
                    abs_diff,
                    hidden_raw * hidden_ae,
                    shared_mean,
                    reliability_feat,
                ],
                dim=1,
            )
        )
        weights = F.softmax(logits / self.temperature, dim=1)
        weights = self._apply_branch_bias(weights)
        if self.adaptive_bias_target not in ("raw", "ae") and self.min_weight > 0:
            weights = self.min_weight + (1.0 - 2.0 * self.min_weight) * weights
        return weights


def fuse_dual_views(hidden_raw, hidden_ae, fusion_module):
    weights = fusion_module(hidden_raw, hidden_ae)
    fused = weights[:, 0:1] * hidden_raw + weights[:, 1:2] * hidden_ae
    return fused, weights
