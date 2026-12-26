"""自己対局データのリプレイバッファ（リングバッファ）と学習バッチの作成（オセロ版から流用・改造）。

1 局面 = (current, mask, 方策7, 勝敗z)。左右反転は取り出し時にランダムに掛けるので、
2 倍に増やして保存する必要はない。
"""
from __future__ import annotations

import numpy as np

from .encode import BOARD_SHAPE, N_ACTIONS, N_PLANES, encode_batch, flip_policy


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.cur = np.zeros(capacity, dtype=np.uint64)
        self.mask = np.zeros(capacity, dtype=np.uint64)
        self.pi = np.zeros((capacity, N_ACTIONS), dtype=np.float32)
        self.z = np.zeros(capacity, dtype=np.float32)
        self.size = 0
        self.pos = 0  # 次に書き込む位置
        self.total_added = 0

    def __len__(self):
        return self.size

    def add(self, cur, mask, pi, z) -> None:
        n = len(cur)
        if n == 0:
            return
        if n > self.capacity:  # 入り切らない分は古い方を捨てる
            cur, mask, pi, z = cur[-self.capacity:], mask[-self.capacity:], pi[-self.capacity:], z[-self.capacity:]
            n = self.capacity
        idx = (self.pos + np.arange(n)) % self.capacity
        self.cur[idx], self.mask[idx], self.pi[idx], self.z[idx] = cur, mask, pi, z
        self.pos = (self.pos + n) % self.capacity
        self.size = min(self.capacity, self.size + n)
        self.total_added += n

    def sample(self, batch_size: int, rng: np.random.Generator, augment: bool = True):
        """ランダムに取り出し、半分の確率で左右反転して (入力, 方策, 価値) を返す。"""
        idx = rng.integers(0, self.size, batch_size)
        flips = rng.random(batch_size) < 0.5 if augment else np.zeros(batch_size, dtype=np.bool_)
        planes = np.empty((batch_size, N_PLANES, *BOARD_SHAPE), dtype=np.float32)
        encode_batch(self.cur[idx], self.mask[idx], flips, planes)
        pi = flip_policy(self.pi[idx], flips)
        return planes, pi, self.z[idx]

    # ---- 保存・読み込み（学習の再開用）
    def save(self, path: str) -> None:
        # 書き込み順に並べ直して保存（読み込み時に容量が変わっても新しい方から残る）
        order = (self.pos - self.size + np.arange(self.size)) % self.capacity
        np.savez(path, cur=self.cur[order], mask=self.mask[order], pi=self.pi[order].astype(np.float16),
                 z=self.z[order], total_added=self.total_added)

    def load(self, path: str) -> None:
        d = np.load(path)
        self.size = self.pos = 0
        self.add(d["cur"], d["mask"], d["pi"].astype(np.float32), d["z"])
        self.total_added = int(d["total_added"])
