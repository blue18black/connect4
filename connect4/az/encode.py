"""NN 入力プレーンの作成と、左右反転によるデータ拡張（numba）。

入力プレーン（手番視点, [2, 6, 7] = [プレーン, 段, 列]）:
  0: 手番側（これから打つ側）の石   1: 相手の石
  段 0 が最下段、列 0 が左端。
方策は 7 次元（列 0..6）。
データ拡張は左右反転だけ（重力があるので上下反転・回転は使えない）。
"""
import numpy as np
from numba import njit

from .. import bitboard as bb
from ..bitboard import H1, HEIGHT, U64, WIDTH

N_PLANES = 2
N_ACTIONS = WIDTH
BOARD_SHAPE = (HEIGHT, WIDTH)


@njit(cache=True)
def encode_batch(curs, masks, flips, out):
    """(current, mask) の配列を out[B, 2, 6, 7] に書く。flips[i] が真なら左右反転する。"""
    for i in range(curs.shape[0]):
        cur = curs[i]
        opp = cur ^ masks[i]
        for c in range(WIDTH):
            cc = WIDTH - 1 - c if flips[i] else c
            for r in range(HEIGHT):
                s = U64(c * H1 + r)
                out[i, 0, r, cc] = np.float32((cur >> s) & U64(1))
                out[i, 1, r, cc] = np.float32((opp >> s) & U64(1))


@njit(cache=True)
def legal_mask_batch(masks, out):
    """合法手マスク out[B, 7]（その列の最上段が空いていれば打てる）。"""
    for i in range(masks.shape[0]):
        for c in range(WIDTH):
            out[i, c] = bb.can_play(masks[i], c)


def encode(curs, masks, flips=None):
    """便利関数: numpy 配列を受け取り (planes[B,2,6,7], legal_mask[B,7]) を返す。"""
    curs = np.asarray(curs, dtype=np.uint64)
    masks = np.asarray(masks, dtype=np.uint64)
    if flips is None:
        flips = np.zeros(len(curs), dtype=np.bool_)
    planes = np.empty((len(curs), N_PLANES, HEIGHT, WIDTH), dtype=np.float32)
    encode_batch(curs, masks, np.asarray(flips, dtype=np.bool_), planes)
    legal = np.empty((len(curs), N_ACTIONS), dtype=np.bool_)
    legal_mask_batch(masks, legal)
    return planes, legal


def flip_policy(pi, flips):
    """flips[i] が真の行だけ方策を左右反転する（列 c ↔ 列 6-c）。自分自身が逆変換。"""
    out = pi.copy()
    out[flips] = pi[flips][:, ::-1]
    return out
