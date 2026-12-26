"""学習済みモデル + MCTS の Player（arena.py などから 'az:<モデルのパス>@<シミュレーション数>' で使う）。

シミュレーション数 0 は「ネット単体」（方策の最大の手をそのまま打つ）。
パスが .onnx なら ONNX Runtime（CPU）で推論する（Web 版と同じモデルファイルの確認用）。
"""
from __future__ import annotations

import os

import numpy as np

from ..players import Player
from .mcts import search
from .network import Evaluator, load_model, resolve_device


class AZPlayer(Player):
    def __init__(self, path: str, simulations: int = 200, device: str = "auto", c_puct: float = 1.5,
                 fpu_reduction: float = 0.25):
        if path.endswith(".onnx"):
            from .onnx_eval import OnnxEvaluator

            self.evaluator = OnnxEvaluator(path)
        else:
            self.evaluator = Evaluator(load_model(path, resolve_device(device)), random_flip=False)
        self.simulations = simulations
        self.kw = {"c_puct": c_puct, "fpu_reduction": fpu_reduction}
        self.name = f"az({os.path.basename(path)}@{simulations})"
        self.last_value = 0.0  # 直前の探索での評価（手番視点 -1..1）

    def select_move(self, board):
        legal = board.legal_moves()
        if len(legal) == 1:
            return legal[0]
        if self.simulations <= 0:  # ネット単体
            pri, v = self.evaluator.evaluate(np.array([board.current], dtype=np.uint64),
                                             np.array([board.mask], dtype=np.uint64))
            self.last_value = float(v[0])
            return int(np.argmax(pri[0]))
        tree = search(self.evaluator, board.current, board.mask, self.simulations, **self.kw)
        self.last_value = tree.root_value()
        return tree.choose_move()


def from_spec(arg: str) -> AZPlayer:
    """'path' / 'path@400' から作る。"""
    path, sep, sims = arg.rpartition("@")
    return AZPlayer(path, int(sims)) if sep else AZPlayer(arg)
