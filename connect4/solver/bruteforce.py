"""枝刈りなしの全探索（ソルバーの答え合わせ用、numba）。

スコアの定義をそのまま再帰で計算するだけ。αβ も置換表も並べ替えも使わないので遅いが、
自明に正しい。残りマスが少ない局面（〜14 マス程度）でソルバーと結果を比べるのに使う。
"""
from numba import int64, njit, uint64

from .. import bitboard as bb
from ..bitboard import N_CELLS, WIDTH


@njit(int64(uint64, uint64), cache=True)
def brute_score(current, mask):
    """手番側から見たスコア（ソルバーと同じ定義）。終局していない局面であること。"""
    n = bb.popcount(mask)
    best = -1000
    for c in range(WIDTH):
        if not bb.can_play(mask, c):
            continue
        if bb.is_winning_move(current, mask, c):
            s = (N_CELLS + 1 - n) // 2
        else:
            nc, nm = bb.play(current, mask, c)
            s = 0 if bb.is_full(nm) else -brute_score(nc, nm)
        if s > best:
            best = s
    return best


@njit(cache=True)
def brute_analyze(current, mask, out):
    """各列のスコア（打った側から見た値）を out[7] に書く。打てない列は -1000。"""
    n = bb.popcount(mask)
    for c in range(WIDTH):
        if not bb.can_play(mask, c):
            out[c] = -1000
        elif bb.is_winning_move(current, mask, c):
            out[c] = (N_CELLS + 1 - n) // 2
        else:
            nc, nm = bb.play(current, mask, c)
            out[c] = 0 if bb.is_full(nm) else -brute_score(nc, nm)
