"""αβ探索 AI（深さ指定、numba）。

- negamax + αβ。手は中央の列から順に読む
- 末端の評価関数（手番視点）:
    盤上の 4 マスのライン 69 本それぞれについて、片方の石しか無いラインに
    石の数に応じた点（1 個 1 点 / 2 個 4 点 / 3 個 32 点）を与え、自分 − 相手。中央列の石は 1 個 3 点
- 勝ちは WIN - 石の数（早い勝ちほど高い）、負けはその符号反転
"""
import numpy as np
from numba import int64, njit, uint64

from . import bitboard as bb
from .bitboard import H1, HEIGHT, N_CELLS, WIDTH

WIN = 10_000
ORDER = np.array([3, 2, 4, 1, 5, 0, 6], dtype=np.int64)
LINE_WEIGHT = np.array([0, 1, 4, 32, 0], dtype=np.int64)
CENTER_WEIGHT = 3


def _lines() -> np.ndarray:
    out = []
    for c in range(WIDTH):
        for r in range(HEIGHT):
            for dc, dr in ((1, 0), (0, 1), (1, 1), (1, -1)):
                cells = [(c + i * dc, r + i * dr) for i in range(4)]
                if all(0 <= x < WIDTH and 0 <= y < HEIGHT for x, y in cells):
                    out.append(sum(1 << (x * H1 + y) for x, y in cells))
    return np.array(out, dtype=np.uint64)


LINES = _lines()
CENTER = bb.column_mask(3)


@njit(int64(uint64, uint64), cache=True)
def evaluate(current, mask):
    """手番側から見た静的評価値。"""
    opp = current ^ mask
    s = 0
    for i in range(LINES.shape[0]):
        ln = LINES[i]
        a = bb.popcount(current & ln)
        b = bb.popcount(opp & ln)
        if b == 0:
            s += LINE_WEIGHT[a]
        elif a == 0:
            s -= LINE_WEIGHT[b]
    s += CENTER_WEIGHT * (bb.popcount(current & CENTER) - bb.popcount(opp & CENTER))
    return s


@njit(int64(uint64, uint64, int64, int64, int64), cache=True)
def negamax(current, mask, depth, alpha, beta):
    n = bb.popcount(mask)
    for c in range(WIDTH):  # 次の 1 手で勝てるなら即勝ち
        if bb.can_play(mask, c) and bb.is_winning_move(current, mask, c):
            return WIN - (n + 1)
    if n >= N_CELLS - 1:  # 最後の 1 手で勝てないなら引き分け
        return 0
    if depth == 0:
        return evaluate(current, mask)
    best = -WIN
    for i in range(WIDTH):
        c = ORDER[i]
        if not bb.can_play(mask, c):
            continue
        nc, nm = bb.play(current, mask, c)
        v = -negamax(nc, nm, depth - 1, -beta, -alpha)
        if v > best:
            best = v
            if v > alpha:
                alpha = v
                if alpha >= beta:
                    break
    return best


@njit(cache=True)
def root_scores(current, mask, depth, out):
    """各列の評価値（打った側から見た値）を out[7] に書く。打てない列は -WIN*10。

    同点の手をランダムに選べるよう、根では各手を窓を狭めずに（完全な窓で）評価する。
    """
    n = bb.popcount(mask)
    for c in range(WIDTH):
        if not bb.can_play(mask, c):
            out[c] = -WIN * 10
        elif bb.is_winning_move(current, mask, c):
            out[c] = WIN - (n + 1)
        else:
            nc, nm = bb.play(current, mask, c)
            if bb.is_full(nm):
                out[c] = 0
            else:
                out[c] = -negamax(nc, nm, depth - 1, -WIN - 1, WIN + 1)
