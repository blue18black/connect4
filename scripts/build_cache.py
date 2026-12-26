"""序盤の解析結果をまとめてキャッシュに入れる（並列）。

使い方:
  python scripts/build_cache.py --depth 4 --workers 16

手順:
  1. 初期局面から depth 手後までの異なる局面を列挙する（左右反転は同一視）
  2. depth 手目の局面だけをソルバーで並列に解析する（序盤ほど重いので、最も深い段だけ直接解く）
  3. それより浅い局面は、子の局面の解析結果から計算で求める
       ある手のスコア = 即勝ちなら (43 - 石数) / 2、そうでなければ −(子の局面の最大スコア)
  途中で止めても、解析済みの局面はキャッシュに残る（再実行するとその続きから）。
"""
import argparse
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from connect4 import Board  # noqa: E402
from connect4.bitboard import N_CELLS  # noqa: E402
from connect4.solver.cache import DEFAULT_PATH, SolverCache, canonical  # noqa: E402


def positions_by_ply(depth: int) -> list[list[Board]]:
    """ply ごとの、決着していない異なる局面（左右反転は同一視）。"""
    levels = [[Board()]]
    for _ in range(depth):
        seen, nxt = set(), []
        for b in levels[-1]:
            for c in b.legal_moves():
                nb = b.play(c)
                k = canonical(nb.current, nb.mask)[0]
                if nb.is_game_over() or k in seen:
                    continue
                seen.add(k)
                nxt.append(nb)
        levels.append(nxt)
    return levels


def _init_worker(log_size: int) -> None:
    """ワーカー起動時に 1 回だけ置換表を作る（以後の解析で使い回す）。"""
    from connect4 import solver as S

    S.init(log_size)


def _solve_task(args):
    """ワーカーで実行: 1 局面を解析して各列のスコアを返す。"""
    from connect4 import solver as S

    cur, mask = args
    t = time.perf_counter()
    scores = S.analyze_scores(Board.from_bits(cur, mask))
    return cur, mask, scores, time.perf_counter() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", type=int, default=4, help="この手数の局面をソルバーで直接解析する")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    ap.add_argument("--log-size", type=int, default=24, help="ワーカーごとの置換表の大きさ 2^n")
    ap.add_argument("--cache", default=DEFAULT_PATH)
    args = ap.parse_args()

    cache = SolverCache(args.cache, max_ply=N_CELLS)
    levels = positions_by_ply(args.depth)
    print("局面数（反転同一視）: " + ", ".join(f"{i}手:{len(v)}" for i, v in enumerate(levels)), flush=True)

    todo = [b for b in levels[args.depth] if cache.get(b) is None]
    print(f"{args.depth} 手目: 解析済み {len(levels[args.depth]) - len(todo)} / 残り {len(todo)}", flush=True)
    t0 = time.perf_counter()
    if todo:
        with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn"),
                                 initializer=_init_worker, initargs=(args.log_size,)) as pool:
            futs = [pool.submit(_solve_task, (b.current, b.mask)) for b in todo]
            for i, f in enumerate(as_completed(futs), 1):
                cur, mask, scores, dt = f.result()
                cache.put(Board.from_bits(cur, mask), scores)
                if i % max(1, len(todo) // 20) == 0 or i == len(todo):
                    el = time.perf_counter() - t0
                    print(f"  {i}/{len(todo)}  経過 {el:.0f}s  残り目安 {el / i * (len(todo) - i):.0f}s", flush=True)

    for ply in range(args.depth - 1, -1, -1):
        for b in levels[ply]:
            s = cache.derive(b)
            assert s is not None, b.moves_str()
            cache.put(b, s)
        print(f"{ply} 手目: {len(levels[ply])} 局面を子の結果から計算", flush=True)

    root = cache.get(Board())
    print(f"初期局面の各列のスコア: {root}  （合計 {time.perf_counter() - t0:.0f}s、キャッシュ {len(cache):,} 局面）")


if __name__ == "__main__":
    main()
