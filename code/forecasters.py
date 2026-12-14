"""Forecasting architectures and nominal-reference characteristic-function score."""

import importlib
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent / "gdn"))
gdn = importlib.import_module("models.GDN")
set_device = importlib.import_module("util.env").set_device
get_err_scores = importlib.import_module("evaluate").get_err_scores


def tensor(values):
    return torch.as_tensor(values, device="cuda", dtype=torch.float32)


class DeepAnT(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(3, 32, 3),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 32, 3),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Flatten(),
            nn.Linear(64, 40),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(40, 3),
        )

    def forward(self, x):
        return self.net(x)


class SampledMLP(nn.Module):
    """Mix time within each strided subsequence and channels across all sampling offsets."""

    def __init__(self, stride):
        super().__init__()
        self.stride = stride
        self.time = nn.Sequential(
            nn.Linear(16 // stride, 32), nn.GELU(), nn.Linear(32, 16)
        )
        self.groups = nn.Sequential(
            nn.Linear(3 * stride, 32), nn.GELU(), nn.Linear(32, 16)
        )
        self.readout = nn.Linear(16 * 16, 32)

    def forward(self, x):
        batch = len(x)
        streams = x.reshape(batch, 3, 16 // self.stride, self.stride).transpose(2, 3)
        features = self.time(streams.reshape(batch, 3 * self.stride, -1))
        features = self.groups(features.transpose(1, 2))
        return self.readout(features.flatten(1))


class FlightADForecast(nn.Module):
    """Independent forecast adaptation of the published multiscale MLP design."""

    def __init__(self):
        super().__init__()
        self.branches = nn.ModuleList(SampledMLP(s) for s in (1, 2, 4))
        self.fusion = nn.Sequential(nn.Linear(3 * 32, 32), nn.GELU(), nn.Linear(32, 3))

    def forward(self, x):
        return self.fusion(torch.cat([branch(x) for branch in self.branches], dim=1))


def batch_edges(edge, batches, nodes):
    offsets = torch.arange(batches, device=edge.device) * nodes
    return (edge[:, None, :] + offsets[None, :, None]).reshape(2, -1).long()


def reference(data, vi):
    mu, sd = data.mean(0), np.maximum(data.std(0), 0.01)
    gen = np.random.default_rng(np.random.SeedSequence([9015, vi]))
    freq = tensor(
        gen.normal(size=(data.shape[1], 512)) / np.tile([0.25, 0.5, 1, 2], 128)
    )
    phase = tensor((data - mu) / sd) @ freq
    cs, sn = phase.cos(), phase.sin()
    return (
        mu,
        sd,
        freq,
        cs.mean(0),
        sn.mean(0),
        cs.var(0).clamp_min(1e-4),
        sn.var(0).clamp_min(1e-4),
    )


def ecf(x, bank):
    mu, sd, f, cm, sm, vc, vs = bank
    phase = tensor((x - mu) / sd) @ f
    return (
        len(x)
        * torch.maximum(
            (phase.cos().mean(0) - cm).square() / vc,
            (phase.sin().mean(0) - sm).square() / vs,
        ).max()
    ).item()
