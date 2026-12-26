"""盤面エンジンの速度計測。

使い方: python scripts/bench_engine.py
  - perft: 合法手生成＋着手＋勝利判定の速度（numba 内で完結）と、同じ処理の pure Python 版
  - ランダム対局: numba 内で完結する場合と、Board クラス経由（Python 側から 1 手ずつ呼ぶ場合）
  - 1 回の呼び出しコスト: MCTS など Python 側から numba 関数を呼ぶときの目安
  - 異なる局面数: n 手後の局面数（重複を除く）
"""
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from connect4 import Board  # noqa: E402
from connect4 import bitboard as bb  # noqa: E402

# ---------------------------------------------------------------- pure Python 版（比較用）
_BOTTOM = int(bb.BOTTOM)


def py_alignment(pos):
    for s in (7, 6, 8, 1):
        m = pos & (pos >> s)
        if m & (m >> (2 * s)):
            return True
    return False


def py_perft(cur, mask, depth):
    if depth == 0:
        return 1
    n = 0
    for c in range(7):
        if mask & (1 << (c * 7 + 5)):
            continue
        mb = (mask + (1 << (c * 7))) & (0x3F << (c * 7))
        if depth > 1 and py_alignment(cur | mb):
            continue
        if depth == 1:
            n += 1
        else:
            n += py_perft(cur ^ mask, mask | mb, depth - 1)
    return n


def timeit(fn, *args):
    t = time.perf_counter()
    r = fn(*args)
    return r, time.perf_counter() - t


def main():
    # JIT ウォームアップ（初回コンパイル時間を計測から除外）
    bb.perft(0, 0, 3)
    bb.random_playouts(10, 0)
    bb.count_distinct_positions(3)

    print("== perft（手順の数え上げ）")
    d = 9
    n, dt = timeit(bb.perft, 0, 0, d)
    # 「葉/s」は末端の手を数えるだけの処理を含むので、実際に盤面を展開した速さよりは大きく出る
    print(f"numba  perft({d}) = {n:,}  {dt:.3f}s  ({n / dt / 1e6:.0f} M 葉/s)")
    d = 7
    n, dt = timeit(py_perft, 0, 0, d)
    print(f"Python perft({d}) = {n:,}  {dt:.3f}s  ({n / dt / 1e6:.2f} M 葉/s)")

    print("== ランダム対局")
    games = 1_000_000
    (f, s, dr, plies), dt = timeit(bb.random_playouts, games, 1)
    print(f"numba : {games:,} 局 {dt:.2f}s  ({games / dt:,.0f} 局/s, {plies / dt / 1e6:.1f} M 手/s)  "
          f"先手勝 {f / games:.1%} / 後手勝 {s / games:.1%} / 引分 {dr / games:.2%}  平均 {plies / games:.1f} 手")
    games = 20_000
    rng = random.Random(0)
    plies = 0
    t = time.perf_counter()
    for _ in range(games):
        b = Board()
        while not b.is_game_over():
            b = b.play(rng.choice(b.legal_moves()))
            plies += 1
    dt = time.perf_counter() - t
    print(f"Board : {games:,} 局 {dt:.2f}s  ({games / dt:,.0f} 局/s, {plies / dt:,.0f} 手/s)")

    print("== Python から numba 関数を 1 回呼ぶコスト")
    b = Board.from_moves("4453")
    k = 200_000
    for name, fn, args in [("play", bb.play, (b.current, b.mask, 2)),
                           ("is_winning_move", bb.is_winning_move, (b.current, b.mask, 2)),
                           ("legal_columns", bb.legal_columns, (b.mask,))]:
        t = time.perf_counter()
        for _ in range(k):
            fn(*args)
        dt = time.perf_counter() - t
        print(f"{name:16s} {dt / k * 1e6:.2f} µs/回")

    print("== 異なる局面数（n 手後）")
    t = time.perf_counter()
    counts = bb.count_distinct_positions(10)
    dt = time.perf_counter() - t
    print("  " + ", ".join(f"{i}:{c:,}" for i, c in enumerate(counts)) + f"  ({dt:.2f}s)")


if __name__ == "__main__":
    main()
