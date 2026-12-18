"""PyTorch SplitActionValueNet matching pure-Python PurePythonQNet inference exactly."""

from __future__ import annotations

import json
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from guandan_ai.features import ACTION_DIM, CROSS_PAIRS, STATE_DIM


class LinearResidualScorer(nn.Module):
    """Low-dimensional (~111 params) L2-regularized linear + interaction residual scorer."""

    def __init__(
        self,
        action_dim: int = ACTION_DIM,
        cross_pairs: list[tuple[int, int]] | None = None,
    ) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.cross_pairs = list(cross_pairs or CROSS_PAIRS)
        self.w_a = nn.Parameter(torch.zeros(action_dim))
        self.w_cross = nn.Parameter(torch.zeros(len(self.cross_pairs)))
        self.pass_bias = nn.Parameter(torch.zeros(()))
        self.bias = nn.Parameter(torch.zeros(()))

    def score_candidates(
        self, state_t: torch.Tensor, actions_t: torch.Tensor
    ) -> torch.Tensor:
        """Score `[C, action_dim]` candidate actions for a single `[state_dim]` state."""
        s = self.bias + (actions_t @ self.w_a)
        s = s + self.pass_bias * (actions_t[:, 0] > 0.5).to(actions_t.dtype)
        if self.cross_pairs:
            cross_vals = torch.stack(
                [state_t[si] * actions_t[:, ai] for si, ai in self.cross_pairs],
                dim=-1,
            )
            s = s + (cross_vals @ self.w_cross)
        return s

    def export_to_json(self, path: str, name: str = "linear_residual", round_digits: int = 6) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        payload = {
            "model_type": "linear_residual",
            "name": name,
            "action_dim": self.action_dim,
            "cross_pairs": [[int(si), int(ai)] for si, ai in self.cross_pairs],
            "w_a": [round(float(x), round_digits) for x in self.w_a.detach().cpu().tolist()],
            "w_cross": [round(float(x), round_digits) for x in self.w_cross.detach().cpu().tolist()],
            "pass_bias": round(float(self.pass_bias.item()), round_digits),
            "bias": round(float(self.bias.item()), round_digits),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, separators=(",", ":"))

    @classmethod
    def from_json(cls, path: str) -> LinearResidualScorer:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        net = cls(
            action_dim=int(data["action_dim"]),
            cross_pairs=[(int(si), int(ai)) for si, ai in data.get("cross_pairs", CROSS_PAIRS)],
        )
        with torch.no_grad():
            net.w_a.copy_(torch.tensor(data["w_a"], dtype=torch.float32))
            net.w_cross.copy_(torch.tensor(data["w_cross"], dtype=torch.float32))
            net.pass_bias.copy_(torch.tensor(float(data.get("pass_bias", 0.0)), dtype=torch.float32))
            net.bias.copy_(torch.tensor(float(data.get("bias", 0.0)), dtype=torch.float32))
        return net


class SplitActionValueNet(nn.Module):
    """Split-first-layer Action-Value network Q(s, a)."""

    def __init__(
        self,
        state_dim: int = STATE_DIM,
        action_dim: int = ACTION_DIM,
        hidden1: int = 96,
        hidden2: int = 48,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden1 = hidden1
        self.hidden2 = hidden2

        self.fc_s = nn.Linear(state_dim, hidden1, bias=True)
        self.fc_a = nn.Linear(action_dim, hidden1, bias=False)
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden1, hidden2, bias=True)
        self.drop2 = nn.Dropout(dropout)
        self.fc3 = nn.Linear(hidden2, 1, bias=True)

    def score_candidates(
        self, state_t: torch.Tensor, actions_t: torch.Tensor
    ) -> torch.Tensor:
        """Score `[C, action_dim]` candidate actions for a single `[state_dim]` state."""
        h_s = self.fc_s(state_t)  # [hidden1]
        h_a = self.fc_a(actions_t)  # [C, hidden1]
        h1 = F.relu(h_a + h_s.unsqueeze(0))
        h1 = self.drop1(h1)
        h2 = F.relu(self.fc2(h1))
        h2 = self.drop2(h2)
        return self.fc3(h2).squeeze(-1)  # [C]

    def forward(self, state_b: torch.Tensor, actions_b: torch.Tensor) -> torch.Tensor:
        """Batched forward for `[B, state_dim]` states and `[B, action_dim]` chosen actions."""
        h1 = F.relu(self.fc_s(state_b) + self.fc_a(actions_b))
        h1 = self.drop1(h1)
        h2 = F.relu(self.fc2(h1))
        h2 = self.drop2(h2)
        return self.fc3(h2).squeeze(-1)  # [B]

    def export_to_json(self, path: str, name: str = "q_net", round_digits: int = 5) -> None:
        """Export model weights to a zero-dependency JSON file for PurePythonQNet."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        sd = self.state_dict()

        def r2(t: torch.Tensor) -> list:
            return [[round(float(x), round_digits) for x in row] for row in t.detach().cpu().tolist()]

        def r1(t: torch.Tensor) -> list:
            return [round(float(x), round_digits) for x in t.detach().cpu().tolist()]

        payload = {
            "name": name,
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "hidden1": self.hidden1,
            "hidden2": self.hidden2,
            "w_s": r2(sd["fc_s.weight"]),
            "w_a": r2(sd["fc_a.weight"]),
            "b1": r1(sd["fc_s.bias"]),
            "w2": r2(sd["fc2.weight"]),
            "b2": r1(sd["fc2.bias"]),
            "w3": r1(sd["fc3.weight"].squeeze(0)),
            "b3": round(float(sd["fc3.bias"].item()), round_digits),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, separators=(",", ":"))

    @classmethod
    def from_json(cls, path: str, dropout: float = 0.15) -> SplitActionValueNet:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        net = cls(
            state_dim=int(data["state_dim"]),
            action_dim=int(data["action_dim"]),
            hidden1=int(data["hidden1"]),
            hidden2=int(data["hidden2"]),
            dropout=dropout,
        )
        with torch.no_grad():
            net.fc_s.weight.copy_(torch.tensor(data["w_s"], dtype=torch.float32))
            net.fc_s.bias.copy_(torch.tensor(data["b1"], dtype=torch.float32))
            net.fc_a.weight.copy_(torch.tensor(data["w_a"], dtype=torch.float32))
            net.fc2.weight.copy_(torch.tensor(data["w2"], dtype=torch.float32))
            net.fc2.bias.copy_(torch.tensor(data["b2"], dtype=torch.float32))
            net.fc3.weight.copy_(torch.tensor([data["w3"]], dtype=torch.float32))
            net.fc3.bias.copy_(torch.tensor([data["b3"]], dtype=torch.float32))
        return net
