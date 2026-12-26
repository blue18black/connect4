"""AI プレイヤーの共通インターフェースと、文字列指定からの生成。

プレイヤー指定の例（arena.py などで使う）:
  random          ランダム
  ab:6            αβ探索 深さ 6（alphabeta:6 も可）
  solver          完全解析ソルバー（最善手が複数あればランダムに選ぶ。キャッシュを使う）
  solver:nocache  同上、キャッシュを使わない
  az:<モデルのパス>@400   学習済みモデル + MCTS（400 シミュレーション。@0 ならネット単体）
"""
from __future__ import annotations

import random

import numpy as np

from .board import Board


class Player:
    """すべての AI の基底クラス。"""

    name = "player"

    def reset(self, seed: int | None = None) -> None:
        """対局開始時に呼ばれる（乱数の種の設定など）。"""

    def select_move(self, board: Board) -> int:
        """打つ列（0..6）を返す。終局した盤面では呼ばれない。"""
        raise NotImplementedError


class RandomPlayer(Player):
    """打てる列から一様ランダムに選ぶ。"""

    def __init__(self, seed: int | None = None):
        self.name = "random"
        self.rng = random.Random(seed)

    def reset(self, seed=None):
        if seed is not None:
            self.rng.seed(seed)

    def select_move(self, board):
        return self.rng.choice(board.legal_moves())


class AlphaBetaPlayer(Player):
    """αβ探索（深さ depth）。評価値が最大の手が複数あればランダムに選ぶ。"""

    def __init__(self, depth: int = 6, seed: int | None = None):
        self.name = f"ab:{depth}"
        self.depth = depth
        self.rng = random.Random(seed)
        self._out = np.zeros(7, dtype=np.int64)

    def reset(self, seed=None):
        if seed is not None:
            self.rng.seed(seed)

    def scores(self, board) -> list[int]:
        from .search import root_scores

        root_scores(board.current, board.mask, self.depth, self._out)
        return [int(v) for v in self._out]

    def select_move(self, board):
        s = self.scores(board)
        m = max(s)
        return self.rng.choice([c for c in range(7) if s[c] == m])


class SolverPlayer(Player):
    """完全解析ソルバー。スコア最大（最短で勝つ・最も長く粘る）の手からランダムに選ぶ。"""

    def __init__(self, use_cache: bool = True, seed: int | None = None):
        self.name = "solver" if use_cache else "solver:nocache"
        self.rng = random.Random(seed)
        self.cache = None
        if use_cache:
            from .solver.cache import SolverCache

            self.cache = SolverCache()

    def reset(self, seed=None):
        if seed is not None:
            self.rng.seed(seed)

    def scores(self, board) -> list[int | None]:
        from . import solver

        return self.cache.analyze(board) if self.cache is not None else solver.analyze_scores(board)

    def select_move(self, board):
        from .solver import best_moves

        return self.rng.choice(best_moves(self.scores(board)))


def make_player(spec: str, seed: int | None = None) -> Player:
    """'random' / 'ab:6' / 'solver' / 'solver:nocache' からプレイヤーを作る。"""
    name, _, arg = spec.partition(":")
    if name == "random":
        return RandomPlayer(seed)
    if name in ("ab", "alphabeta"):
        return AlphaBetaPlayer(int(arg or 6), seed)
    if name == "solver":
        return SolverPlayer(use_cache=arg != "nocache", seed=seed)
    if name == "az":
        from .az.player import from_spec

        return from_spec(arg)
    raise ValueError(f"不明なプレイヤー指定: {spec}")
