"""完全解析ソルバーの速度計測。

使い方:
  python scripts/bench_solver.py                    # 手数ごとの解析時間（ランダム局面）
  python scripts/bench_solver.py --plies 8 10 12 --n 20
  python scripts/bench_solver.py --empty            # 初期局面の解析（時間がかかる）

各局面で「全 7 列の解析（analyze）」にかかる時間を測る。毎局面の前に置換表を空にするので、
キャッシュなしで 1 局面を解析する時間の目安になる。
"""
import argparse
import os
import random
import statistics
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from connect4 import Board  # noqa: E402
from connect4 import solver as S  # noqa: E402


def random_position(rng: random.Random, ply: int) -> Board:
    """ランダムに ply 手打った、まだ決着していない局面（即勝ちが残る局面は除く）。"""
    while True:
        b = Board()
        while b.ply < ply and not b.is_game_over():
            b = b.play(rng.choice(b.legal_moves()))
        if not b.is_game_over() and not any(b.is_winning_move(c) for c in b.legal_moves()):
            return b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plies", type=int, nargs="+", default=[30, 24, 20, 16, 14, 12, 10, 8])
    ap.add_argument("--n", type=int, default=10, help="手数ごとの局面数")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--empty", action="store_true", help="初期局面のスコアを求める")
    ap.add_argument("--log-size", type=int, default=24, help="置換表の大きさ 2^n")
    args = ap.parse_args()
    S.init(args.log_size)

    if args.empty:
        b = Board()
        t = time.perf_counter()
        n0 = S.node_count()
        s = S.solve(b)
        dt = time.perf_counter() - t
        print(f"初期局面: スコア {s}（{S.plies_to_end(s, 0)} 手で決着）  {dt:.1f}s  {S.node_count() - n0:,} ノード", flush=True)
        return

    rng = random.Random(args.seed)
    print(f"{'手数':>4} {'局面':>4} {'平均':>9} {'中央値':>9} {'最大':>9} {'平均ノード':>14}")
    for ply in args.plies:
        times, nodes = [], []
        for _ in range(args.n):
            b = random_position(rng, ply)
            S.reset()
            n0 = S.node_count()
            t = time.perf_counter()
            S.analyze_scores(b)
            times.append(time.perf_counter() - t)
            nodes.append(S.node_count() - n0)
        print(f"{ply:>4} {args.n:>4} {statistics.mean(times):>8.3f}s {statistics.median(times):>8.3f}s "
              f"{max(times):>8.3f}s {statistics.mean(nodes):>14,.0f}", flush=True)


if __name__ == "__main__":
    main()
