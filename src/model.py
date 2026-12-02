"""Encoder + hierarchical head (country/region/city + local offset), and a GeoCLIP-style
location-encoder branch for region-level contrastive training.

Findings this follows (OSV-5M paper, DIG paper):
* larger / CLIP-pretrained encoders win over small task-specific ones;
* hybrid heads (classification + local regression) beat plain coordinate regression;
* contrastive learning against a location encoder with **region-level** positives was the
  most consistent objective, but full fine-tuning can *hurt* nearest-neighbour retrieval --
  so the retrieval index must say which encoder it was built with.
"""

from __future__ import annotations

import math
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class GeoEncoder(nn.Module):
    """Small conv trunk standing in for CLIP/StreetCLIP/DINOv3. GAP -> 128-d embedding."""

    def __init__(self, width: int = 32, emb: int = 128):
        super().__init__()
        w = width
        self.body = nn.Sequential(
            nn.Conv2d(3, w, 3, stride=2, padding=1), nn.BatchNorm2d(w), nn.GELU(),
            nn.Conv2d(w, w * 2, 3, stride=2, padding=1), nn.BatchNorm2d(w * 2), nn.GELU(),
            nn.Conv2d(w * 2, w * 4, 3, stride=2, padding=1), nn.BatchNorm2d(w * 4), nn.GELU(),
            nn.Conv2d(w * 4, w * 4, 3, stride=2, padding=1), nn.BatchNorm2d(w * 4), nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.proj = nn.Linear(w * 4, emb)

    def forward(self, x):
        return self.proj(self.body(x).flatten(1))


class LocationEncoder(nn.Module):
    """Fourier features of (lat, lon) -> MLP embedding. The GeoCLIP-style retrieval space."""

    def __init__(self, emb: int = 128, n_freqs: int = 8):
        super().__init__()
        self.register_buffer("freqs", torch.arange(1, n_freqs + 1, dtype=torch.float32) * math.pi)
        self.net = nn.Sequential(
            nn.Linear(2 * 2 * n_freqs, emb), nn.GELU(),
            nn.Linear(emb, emb), nn.GELU(),
            nn.Linear(emb, emb),
        )

    def forward(self, latlon: torch.Tensor):
        ang = torch.deg2rad(latlon)[..., None] * self.freqs          # (B, 2, F)
        feat = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1).flatten(1)
        return F.normalize(self.net(feat), dim=-1)


class GeoModel(nn.Module):
    def __init__(self, n_country: int, n_region: int, n_city: int, city_latlon: torch.Tensor,
                 cfg: dict):
        super().__init__()
        m = cfg.get("model", {})
        self.encoder = GeoEncoder(width=int(m.get("width", 32)), emb=int(m.get("emb", 128)))
        emb = int(m.get("emb", 128))
        self.offset_deg = float(m.get("offset_deg", 0.05))
        self.trunk = nn.Sequential(nn.Linear(emb, emb), nn.GELU())
        self.head_country = nn.Linear(emb, n_country)
        self.head_region = nn.Linear(emb, n_region)
        self.head_city = nn.Linear(emb, n_city)
        self.head_offset = nn.Linear(emb, 2)
        self.register_buffer("city_latlon", city_latlon.float())
        self.use_contrastive = bool(m.get("contrastive", {}).get("enabled", False))
        if self.use_contrastive:
            self.location_encoder = LocationEncoder(emb=emb)
        if bool(m.get("frozen_encoder", False)):
            for p in self.encoder.parameters():
                p.requires_grad_(False)

    def forward(self, image: torch.Tensor) -> Dict[str, torch.Tensor]:
        emb = self.encoder(image)
        h = self.trunk(emb)
        offset = torch.tanh(self.head_offset(h)) * self.offset_deg     # +-offset_deg
        out = {
            "embedding": emb,
            "country_logits": self.head_country(h),
            "region_logits": self.head_region(h),
            "city_logits": self.head_city(h),
            "offset": offset,
        }
        if self.use_contrastive:
            out["loc_embedding_fn"] = self.location_encoder  # kept for loss construction
        return out

    def expected_latlon(self, out: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Mixture point estimate over cities; a single pin cannot express ambiguity."""
        probs = F.softmax(out["city_logits"], dim=-1)
        centres = self.city_latlon.unsqueeze(0)                        # (1, C, 2)
        return (probs.unsqueeze(-1) * (centres + out["offset"].unsqueeze(1))).sum(dim=1)


def region_contrastive_loss(img_emb: torch.Tensor, loc_emb: torch.Tensor, region_ids: torch.Tensor,
                            temperature: float = 0.07) -> torch.Tensor:
    """Multi-positive InfoNCE: every same-region pair in the batch is a positive.

    Region (not city, not exact point) positives are what the OSV-5M ablations found most
    consistent -- nearby street scenes should be close, exact-coordinate matching is noise.
    """
    img = F.normalize(img_emb, dim=-1)
    loc = F.normalize(loc_emb, dim=-1)
    logits = img @ loc.T / temperature
    pos = (region_ids[:, None] == region_ids[None, :]).float()
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    pos = pos / pos.sum(dim=1, keepdim=True).clamp(min=1.0)
    return -(pos * log_prob).sum(dim=1).mean()


def build_model(cfg: dict, world: dict) -> GeoModel:
    city_latlon = torch.tensor([[c["lat"], c["lon"]] for c in world["cities"]], dtype=torch.float32)
    return GeoModel(
        n_country=len(world["countries"]),
        n_region=len(world["regions"]),
        n_city=len(world["cities"]),
        city_latlon=city_latlon,
        cfg=cfg,
    )
