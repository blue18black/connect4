"""AlphaZero 用の小さな ResNet と、バッチ推論を行う Evaluator（オセロ版から流用・改造）。"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .encode import BOARD_SHAPE, N_ACTIONS, N_PLANES, encode, flip_policy

N_CELLS = BOARD_SHAPE[0] * BOARD_SHAPE[1]


class ResBlock(nn.Module):
    """conv-bn-relu-conv-bn + スキップ接続。"""

    def __init__(self, ch: int):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(ch)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(ch)

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return F.relu(x + y)


class AZNet(nn.Module):
    """入力 [B, 2, 6, 7] → (方策ロジット [B, 7], 価値 [B] ∈ [-1, 1]（手番視点）)。"""

    def __init__(self, blocks: int = 5, channels: int = 64):
        super().__init__()
        self.arch = {"blocks": blocks, "channels": channels}
        self.stem = nn.Sequential(nn.Conv2d(N_PLANES, channels, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(channels), nn.ReLU())
        self.body = nn.Sequential(*[ResBlock(channels) for _ in range(blocks)])
        # 方策ヘッド
        self.p_conv = nn.Sequential(nn.Conv2d(channels, 2, 1, bias=False), nn.BatchNorm2d(2), nn.ReLU())
        self.p_fc = nn.Linear(2 * N_CELLS, N_ACTIONS)
        # 価値ヘッド
        self.v_conv = nn.Sequential(nn.Conv2d(channels, 1, 1, bias=False), nn.BatchNorm2d(1), nn.ReLU())
        self.v_fc = nn.Sequential(nn.Linear(N_CELLS, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):
        h = self.body(self.stem(x))
        p = self.p_fc(self.p_conv(h).flatten(1))
        v = torch.tanh(self.v_fc(self.v_conv(h).flatten(1))).squeeze(1)
        return p, v


def resolve_device(name: str = "auto") -> torch.device:
    """'auto' なら CUDA があれば GPU、無ければ CPU。"""
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def save_model(model: AZNet, path: str, **extra) -> None:
    torch.save({"arch": model.arch, "model": model.state_dict(), **extra}, path)


def load_model(path: str, device="cpu") -> AZNet:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = AZNet(**ck["arch"])
    model.load_state_dict(ck["model"])
    return model.to(device).eval()


class Evaluator:
    """(current, mask) の配列をまとめて推論し、合法手に限った事前確率と価値を返す。

    - random_flip=True なら局面ごとにランダムに左右反転して推論する（評価のばらつきを減らす）
    - GPU では CUDA Graph を使う（Windows はカーネル起動のオーバーヘッドが大きいため）。
      バッチサイズは BUCKETS のいずれかに切り上げ、サイズごとにグラフを 1 回だけ記録する。
    """

    BUCKETS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)

    def __init__(self, model: AZNet, device=None, random_flip: bool = True, cuda_graph: bool = True,
                 amp: bool = True, seed=None):
        self.device = torch.device(device) if device is not None else next(model.parameters()).device
        self.model = model.to(self.device).eval()
        self.random_flip = random_flip
        self.use_graph = cuda_graph and self.device.type == "cuda"
        self.amp = amp and self.device.type == "cuda"  # bf16 自動混合精度
        self.rng = np.random.default_rng(seed)
        self._graphs: dict[int, tuple] = {}
        self.n_evals = 0

    # ---- 順伝播（CUDA Graph あり/なし）
    def _autocast(self):
        return torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp)

    def _capture(self, bucket: int):
        """バッチサイズ bucket 用の CUDA Graph を記録する。"""
        static_x = torch.zeros((bucket, N_PLANES, *BOARD_SHAPE), device=self.device)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.inference_mode(), self._autocast():
            for _ in range(3):  # ウォームアップ（cuDNN のアルゴリズム選択など）
                self.model(static_x)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(graph), self._autocast():
            out_p, out_v = self.model(static_x)
            out_p, out_v = out_p.float(), out_v.float()
        self._graphs[bucket] = (graph, static_x, out_p, out_v)
        return self._graphs[bucket]

    @torch.inference_mode()
    def _forward(self, planes: np.ndarray):
        n = len(planes)
        if not self.use_graph:
            with self._autocast():
                p, v = self.model(torch.from_numpy(planes).to(self.device))
            return p.float().cpu().numpy(), v.float().cpu().numpy()
        if n > self.BUCKETS[-1]:  # 大きすぎるバッチは分割
            k = self.BUCKETS[-1]
            parts = [self._forward(planes[i:i + k]) for i in range(0, n, k)]
            return np.concatenate([a for a, _ in parts]), np.concatenate([b for _, b in parts])
        bucket = next(b for b in self.BUCKETS if b >= n)
        graph, static_x, out_p, out_v = self._graphs.get(bucket) or self._capture(bucket)
        static_x[:n].copy_(torch.from_numpy(planes))
        graph.replay()
        return out_p[:n].cpu().numpy(), out_v[:n].cpu().numpy()

    def evaluate(self, curs, masks):
        """戻り値: priors[B, 7]（打てない列は 0、合計 1）, values[B]（手番視点）。"""
        n = len(curs)
        flips = self.rng.random(n) < 0.5 if self.random_flip else np.zeros(n, dtype=np.bool_)
        planes, legal = encode(curs, masks, flips)
        logits_f, v = self._forward(planes)
        logits = flip_policy(logits_f, flips)  # 反転して推論した分を元の列の並びに戻す
        logits = np.where(legal, logits, -np.inf)
        logits -= logits.max(axis=1, keepdims=True)
        pri = np.exp(logits)
        pri /= pri.sum(axis=1, keepdims=True)
        self.n_evals += n
        return pri.astype(np.float32), v.astype(np.float32)


class UniformEvaluator:
    """NN なし: 合法手に一様な事前確率、価値 0（テストやデバッグ用）。"""

    def __init__(self):
        self.n_evals = 0

    def evaluate(self, curs, masks):
        _, legal = encode(curs, masks)
        pri = legal.astype(np.float32)
        pri /= pri.sum(axis=1, keepdims=True)
        self.n_evals += len(curs)
        return pri, np.zeros(len(curs), dtype=np.float32)
