"""PUCT による MCTS（AlphaZero 方式、オセロ版から流用・改造）。

外部からバッチ推論を差し込めるように、1 回のシミュレーションを
  leaf = tree.select_leaf()          # 葉を選ぶ（終局なら内部で即バックアップして None）
  tree.expand_backup(leaf, pri, v)   # 推論結果で展開・逆伝播
の 2 段階に分けている。複数局の木から葉を集めて 1 回で推論するのは games.py の役目。

値はすべて「そのノードの手番側から見た値」（+1 勝ち / -1 負け）。
終局ノード: 直前の手で 4 つ並んだ（= 手番側の負け、-1）か、盤が埋まった（引き分け、0）。
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

from .. import bitboard as bb
from ..bitboard import WIDTH
from .encode import N_ACTIONS


@njit(cache=True)
def _puct_select(N, W, prior, visits, c_puct, fpu_reduction):
    """PUCT スコア最大の子の番号（numpy の小配列演算より 1 桁速い）。"""
    if visits > 0:
        fpu = W.sum() / visits - fpu_reduction
    else:
        fpu = 0.0
    sq = c_puct * math.sqrt(visits + 1)
    best = 0
    best_s = -1e30
    for i in range(N.shape[0]):
        q = W[i] / N[i] if N[i] > 0 else fpu
        s = q + sq * prior[i] / (1.0 + N[i])
        if s > best_s:
            best_s = s
            best = i
    return best


@njit(cache=True)
def _prepare(current, mask):
    """(合法手の配列, 終局なら手番視点の結果 / 未終局なら 2.0)。"""
    if bb.last_mover_won(current, mask):
        return np.empty(0, dtype=np.int64), -1.0
    if bb.is_full(mask):
        return np.empty(0, dtype=np.int64), 0.0
    out = np.empty(WIDTH, dtype=np.int64)
    k = 0
    for c in range(WIDTH):
        if bb.can_play(mask, c):
            out[k] = c
            k += 1
    return out[:k], 2.0


class Node:
    """探索木のノード。子の統計は配列でまとめて持つ。"""

    __slots__ = ("cur", "mask", "moves", "prior", "N", "W", "children", "visits", "terminal")

    def __init__(self, cur: int, mask: int):
        self.cur = cur
        self.mask = mask
        self.moves = None  # 合法手（列）の配列
        self.prior = None  # 展開済みなら事前確率の配列
        self.N = None  # 子ごとの訪問回数
        self.W = None  # 子ごとの価値の合計（このノードの手番視点）
        self.children = None
        self.visits = 0  # 子の訪問回数の合計
        self.terminal = None  # 終局なら手番視点の結果（-1 / 0）

    def prepare(self) -> None:
        """合法手を求め、終局かどうかを判定する（展開前に 1 回だけ）。"""
        if self.moves is not None or self.terminal is not None:
            return
        moves, t = _prepare(self.cur, self.mask)
        if t != 2.0:
            self.terminal = float(t)
        else:
            self.moves = moves


class MCTS:
    """1 局面を根とする探索木。advance() で根を子に移して木を再利用する。"""

    def __init__(self, cur: int, mask: int, c_puct=1.5, fpu_reduction=0.25,
                 add_noise=False, dirichlet_alpha=1.0, dirichlet_eps=0.25, rng=None):
        self.c_puct = c_puct
        self.fpu_reduction = fpu_reduction
        self.add_noise = add_noise
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_eps = dirichlet_eps
        self.rng = rng if rng is not None else np.random.default_rng()
        self.root = Node(cur, mask)
        self.root.prepare()
        self._path = None

    # ---- 根の操作
    def advance(self, col: int) -> None:
        """列 col に打った局面に根を移す（探索済みの部分木はそのまま再利用）。"""
        r = self.root
        child = None
        if r.prior is not None:
            idx = np.flatnonzero(r.moves == col)
            if len(idx):
                child = r.children[idx[0]]
        if child is None:
            c, m = bb.play(r.cur, r.mask, col)
            child = Node(c, m)
        child.prepare()
        self.root = child
        if self.add_noise and child.prior is not None:
            self._apply_noise(child)

    def _apply_noise(self, node: Node) -> None:
        """根の事前確率にディリクレノイズを混ぜる（自己対局の探索の多様性のため）。"""
        if len(node.prior) > 1:
            noise = self.rng.dirichlet([self.dirichlet_alpha] * len(node.prior))
            node.prior = ((1 - self.dirichlet_eps) * node.prior + self.dirichlet_eps * noise).astype(np.float32)

    # ---- シミュレーション
    def select_leaf(self) -> Node | None:
        """根から PUCT で降りて未展開の葉を返す。終局に着いたら即バックアップして None。"""
        node = self.root
        path = []
        while node.prior is not None:
            idx = _puct_select(node.N, node.W, node.prior, node.visits, self.c_puct, self.fpu_reduction)
            child = node.children[idx]
            if child is None:
                c, m = bb.play(node.cur, node.mask, int(node.moves[idx]))
                child = Node(c, m)
                node.children[idx] = child
            path.append((node, idx))
            node = child
        node.prepare()
        if node.terminal is not None:
            self._backup(path, node.terminal)
            return None
        self._path = path
        return node

    def expand_backup(self, leaf: Node, priors: np.ndarray, value: float) -> None:
        """葉を推論結果（7 次元の事前確率と手番視点の価値）で展開し、値を根まで伝える。"""
        if leaf.prior is None:  # 同じ葉が二重に来た場合は統計だけ更新
            p = priors[leaf.moves].astype(np.float32)
            s = p.sum()
            leaf.prior = p / s if s > 0 else np.full(len(p), 1 / len(p), dtype=np.float32)
            n = len(p)
            leaf.N = np.zeros(n, dtype=np.float32)
            leaf.W = np.zeros(n, dtype=np.float32)
            leaf.children = [None] * n
            if leaf is self.root and self.add_noise:
                self._apply_noise(leaf)
        self._backup(self._path, float(value))
        self._path = None

    @staticmethod
    def _backup(path, value: float) -> None:
        """value は葉の手番視点。1 段上がるごとに手番が替わるので符号を反転する。"""
        v = value
        for node, idx in reversed(path):
            v = -v
            node.N[idx] += 1
            node.W[idx] += v
            node.visits += 1

    # ---- 結果の取り出し
    def policy(self) -> np.ndarray:
        """根の訪問回数分布（7 次元）。学習の方策ターゲットになる。"""
        pi = np.zeros(N_ACTIONS, dtype=np.float32)
        r = self.root
        if r.N is not None and r.visits > 0:
            pi[r.moves] = r.N / r.N.sum()
        return pi

    def choose_move(self, temperature: float = 0.0) -> int:
        """temperature>0 なら訪問回数^(1/T) に比例して確率的に、0 なら最多訪問手。"""
        r = self.root
        if temperature > 0:
            w = r.N.astype(np.float64) ** (1.0 / temperature)
            return int(r.moves[self.rng.choice(len(w), p=w / w.sum())])
        best = np.flatnonzero(r.N == r.N.max())
        if len(best) > 1:  # 同数なら事前確率の高い方
            best = best[np.argmax(r.prior[best])]
        else:
            best = best[0]
        return int(r.moves[best])

    def root_value(self) -> float:
        """根の平均価値（手番視点）。"""
        r = self.root
        return float(r.W.sum() / r.visits) if r.visits else 0.0

    def child_stats(self):
        """列ごとの (訪問回数, 平均価値[打った側視点]) の配列。打てない列は (0, nan)。"""
        n = np.zeros(N_ACTIONS, dtype=np.float32)
        q = np.full(N_ACTIONS, np.nan, dtype=np.float32)
        r = self.root
        if r.N is not None:
            n[r.moves] = r.N
            with np.errstate(invalid="ignore", divide="ignore"):
                q[r.moves] = np.where(r.N > 0, r.W / np.maximum(r.N, 1), np.nan)
        return n, q


def search(evaluator, cur: int, mask: int, simulations: int, **kw) -> MCTS:
    """1 局面だけを探索する簡易関数（バッチ 1 で推論）。"""
    tree = MCTS(cur, mask, **kw)
    if tree.root.terminal is not None:
        return tree
    while tree.root.visits < simulations:
        leaf = tree.select_leaf()
        if leaf is None:
            continue
        pri, v = evaluator.evaluate(np.array([leaf.cur], dtype=np.uint64), np.array([leaf.mask], dtype=np.uint64))
        tree.expand_backup(leaf, pri[0], v[0])
    return tree


def search_batch(evaluator, positions, simulations: int, **kw) -> list[MCTS]:
    """多数の局面 [(cur, mask), ...] を同時に探索する（各木から葉を 1 つずつ集めてまとめて推論）。

    結果は局面ごとに search() と同じになる（推論のバッチの組み方が違うだけ）。評価用。
    """
    trees = [MCTS(int(c), int(m), **kw) for c, m in positions]
    active = [t for t in trees if t.root.terminal is None]
    while active:
        leaves, owners = [], []
        for t in active:
            leaf = t.select_leaf()
            if leaf is not None:
                leaves.append(leaf)
                owners.append(t)
        if leaves:
            pri, v = evaluator.evaluate(np.array([lf.cur for lf in leaves], dtype=np.uint64),
                                        np.array([lf.mask for lf in leaves], dtype=np.uint64))
            for t, lf, p, val in zip(owners, leaves, pri, v):
                t.expand_backup(lf, p, val)
        active = [t for t in active if t.root.visits < simulations]
    return trees
