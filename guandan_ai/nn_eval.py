"""Zero-dependency pure-Python inference engine supporting LinearResidual and SplitMLP JSON models."""

from __future__ import annotations

import json
import os
from operator import mul

from .features import CROSS_PAIRS

DEFAULT_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "models", "q_net_best.json"
)


class PurePythonLinearScorer:
    """Ultra-fast (<0.1ms) low-dimensional linear + interaction residual scorer.

    Score:
      q(s, a) = bias + pass_bias * a[0] + w_a @ a + sum_k(w_cross[k] * s[si] * a[ai])
    """

    def __init__(self, weights: dict) -> None:
        self.model_type: str = "linear_residual"
        self.model_name: str = str(weights.get("name", "linear_residual"))
        self.action_dim: int = int(weights["action_dim"])
        self.cross_pairs: list[tuple[int, int]] = [
            (int(si), int(ai)) for si, ai in weights.get("cross_pairs", CROSS_PAIRS)
        ]
        self.w_a: list[float] = [float(x) for x in weights["w_a"]]
        self.w_cross: list[float] = [float(x) for x in weights["w_cross"]]
        self.pass_bias: float = float(weights.get("pass_bias", 0.0))
        self.bias: float = float(weights.get("bias", 0.0))

    @classmethod
    def from_json(cls, path: str) -> PurePythonLinearScorer:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(data)

    def to_dict(self, round_digits: int = 6) -> dict:
        return {
            "model_type": "linear_residual",
            "name": self.model_name,
            "action_dim": self.action_dim,
            "cross_pairs": [[si, ai] for si, ai in self.cross_pairs],
            "w_a": [round(float(x), round_digits) for x in self.w_a],
            "w_cross": [round(float(x), round_digits) for x in self.w_cross],
            "pass_bias": round(float(self.pass_bias), round_digits),
            "bias": round(float(self.bias), round_digits),
        }

    def score_batch(
        self, state_vec: list[float], action_vecs: list[list[float]]
    ) -> list[float]:
        """Compute scalar Q(s, a) scores for all candidate action_vecs."""
        if not action_vecs:
            return []
        w_a = self.w_a
        w_cross = self.w_cross
        cross_pairs = self.cross_pairs
        pass_bias = self.pass_bias
        bias = self.bias

        # Pre-index state values for cross pairs
        cross_sw = [(state_vec[si] * wc, ai) for (si, ai), wc in zip(cross_pairs, w_cross)]

        scores: list[float] = []
        for act_vec in action_vecs:
            s = bias + sum(map(mul, w_a, act_vec))
            if act_vec[0] > 0.5:
                s += pass_bias
            for sw, ai in cross_sw:
                s += sw * act_vec[ai]
            scores.append(s)
        return scores


class PurePythonQNet:
    """Fast pure-Python inference for Split-First-Layer Action-Value MLP."""

    def __init__(self, weights: dict) -> None:
        self.model_type: str = "mlp"
        self.state_dim: int = int(weights["state_dim"])
        self.action_dim: int = int(weights["action_dim"])
        self.hidden1: int = int(weights["hidden1"])
        self.hidden2: int = int(weights["hidden2"])
        self.model_name: str = str(weights.get("name", "q_net"))
        self.pass_bias: float = float(weights.get("pass_bias", 0.0))

        self.w_s: list[list[float]] = weights["w_s"]
        self.w_a: list[list[float]] = weights["w_a"]
        self.b1: list[float] = weights["b1"]
        self.w2: list[list[float]] = weights["w2"]
        self.b2: list[float] = weights["b2"]
        self.w3: list[float] = weights["w3"]
        self.b3: float = float(weights["b3"])

    @classmethod
    def from_json(cls, path: str) -> PurePythonQNet | PurePythonLinearScorer | PurePythonEnsembleQNet:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if data.get("model_type") == "mlp_ensemble":
            return PurePythonEnsembleQNet(data)
        if data.get("model_type") == "linear_residual":
            return PurePythonLinearScorer(data)
        return cls(data)

    def score_batch(
        self, state_vec: list[float], action_vecs: list[list[float]]
    ) -> list[float]:
        """Compute scalar Q(s, a) scores for all candidate action_vecs."""
        if not action_vecs:
            return []

        w_s = self.w_s
        w_a = self.w_a
        b1 = self.b1
        w2 = self.w2
        b2 = self.b2
        w3 = self.w3
        b3 = self.b3
        pass_bias = self.pass_bias

        base_h1 = [b + sum(map(mul, row_s, state_vec)) for row_s, b in zip(w_s, b1)]

        scores: list[float] = []
        for act_vec in action_vecs:
            h1 = [
                v if (v := bs + sum(map(mul, row_a, act_vec))) > 0.0 else 0.0
                for bs, row_a in zip(base_h1, w_a)
            ]
            h2 = [
                v if (v := b + sum(map(mul, row2, h1))) > 0.0 else 0.0
                for row2, b in zip(w2, b2)
            ]
            val = b3 + sum(map(mul, w3, h2))
            if act_vec[0] > 0.5:
                val += pass_bias
            scores.append(val)
        return scores


class PurePythonEnsembleQNet:
    """Average-logit ensemble over multiple PurePythonQNet models plus global pass_bias."""

    def __init__(self, weights: dict) -> None:
        self.model_type: str = "mlp_ensemble"
        self.model_name: str = str(weights.get("name", "mlp_ensemble"))
        self.pass_bias: float = float(weights.get("pass_bias", 0.0))
        self.models: list[PurePythonQNet] = [
            PurePythonQNet({**m, "pass_bias": 0.0}) for m in weights["models"]
        ]

    @classmethod
    def from_json(cls, path: str) -> PurePythonEnsembleQNet:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(data)

    def score_batch(
        self, state_vec: list[float], action_vecs: list[list[float]]
    ) -> list[float]:
        if not action_vecs or not self.models:
            return [0.0] * len(action_vecs)
        inv_m = 1.0 / len(self.models)
        totals = [0.0] * len(action_vecs)
        for sub in self.models:
            sub_scores = sub.score_batch(state_vec, action_vecs)
            for i, val in enumerate(sub_scores):
                totals[i] += val
        pass_bias = self.pass_bias
        return [
            t * inv_m + (pass_bias if act_vec[0] > 0.5 else 0.0)
            for t, act_vec in zip(totals, action_vecs)
        ]


def load_qnet(
    path: str | None = None,
) -> PurePythonQNet | PurePythonLinearScorer | PurePythonEnsembleQNet | None:
    """Load exported JSON model weights (mlp_ensemble, linear_residual, or mlp) if present."""
    target = path or DEFAULT_MODEL_PATH
    if not target or not os.path.isfile(target):
        return None
    with open(target, "r", encoding="utf-8") as f:
        data = json.load(f)
    if data.get("model_type") == "mlp_ensemble":
        return PurePythonEnsembleQNet(data)
    if data.get("model_type") == "linear_residual":
        return PurePythonLinearScorer(data)
    return PurePythonQNet(data)
