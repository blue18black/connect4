"""学習済みモデルを完全解析ソルバーと対戦させ、AI の手を 1 手ずつソルバーで採点する。

使い方:
  python scripts/vs_solver.py checkpoints/az5x64/best.pt --sims 200 --games 100 --workers 6
  python scripts/vs_solver.py checkpoints/az5x64/best.pt --sims 0      # ネット単体
  python scripts/vs_solver.py ... --side second                         # AI が後手（理論上は負け）

- ソルバーは同じスコア（同じ勝敗・同じ決着手数）の手が複数あればランダムに選ぶ
- 初期局面から打つ（--opening で途中局面から始めることもできる）
- AI の各手について、打つ前の局面の結果と打った手の結果を比べ、悪化させた手を「間違い」として記録
結果: 標準出力に集計、--out に 1 局 1 行の JSONL。
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from connect4 import Board  # noqa: E402
from connect4.evalset import sign  # noqa: E402

_ai = None
_cache = None


def _init(model, sims, device, log_size):
    global _ai, _cache
    import torch

    torch.set_num_threads(1)
    from connect4 import solver as S
    from connect4.az.player import AZPlayer
    from connect4.solver.cache import SolverCache

    S.init(log_size)
    _cache = SolverCache()
    _ai = AZPlayer(model, sims, device=device)


def play_one(args):
    """1 局。戻り値: 手順・勝者・AI の各手の採点。"""
    seed, index, ai_first, opening = args
    rng = np.random.default_rng([seed, index])
    b = Board.from_moves(opening)
    ai_turn = 0 if ai_first else 1  # AI が打つ ply の偶奇
    log = []
    t_ai = t_solver = 0.0
    while not b.is_game_over():
        t = time.perf_counter()
        scores = _cache.analyze(b)
        t_solver += time.perf_counter() - t
        best = max(s for s in scores if s is not None)
        if b.ply % 2 == ai_turn:
            t = time.perf_counter()
            col = _ai.select_move(b)
            t_ai += time.perf_counter() - t
            s = scores[col]
            log.append({"ply": b.ply, "moves": b.moves_str(), "move": col, "scores": scores,
                        "keep": sign(s) == sign(best), "exact": s == best,
                        "ai_value": round(float(_ai.last_value), 3)})
        else:
            col = int(rng.choice([c for c, s in enumerate(scores) if s == best]))
        b = b.play(col)
    if b.winner is None:
        result = 0
    else:
        result = 1 if (b.winner == 0) == ai_first else -1  # winner: 0=先手, 1=後手
    return {"index": index, "moves": b.moves_str(), "result": result, "plies": b.ply,
            "ai_moves": log, "time_ai": round(t_ai, 2), "time_solver": round(t_solver, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--sims", type=int, default=200, help="MCTS の探索回数（0 = ネット単体）")
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--side", choices=["first", "second"], default="first", help="AI の手番")
    ap.add_argument("--opening", default="", help="この手順の局面から始める（例: 44）")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--log-size", type=int, default=24)
    ap.add_argument("--out", default=None, help="1 局 1 行の JSONL（既定: results/vs_solver_<モデル>@<探索回数>_<手番>.jsonl）")
    args = ap.parse_args()

    name = f"{os.path.splitext(os.path.basename(args.model))[0]}@{args.sims}_{args.side}"
    out = args.out or os.path.join("results", f"vs_solver_{name}.jsonl")
    tasks = [(args.seed, i, args.side == "first", args.opening) for i in range(args.games)]
    t0 = time.perf_counter()
    games = []
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn"), initializer=_init,
                             initargs=(args.model, args.sims, args.device, args.log_size)) as pool:
        for i, g in enumerate(pool.map(play_one, tasks), 1):
            games.append(g)
            if i % max(1, args.games // 10) == 0:
                print(f"  {i}/{args.games}  経過 {time.perf_counter() - t0:.0f}s", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for g in games:
            f.write(json.dumps(g) + "\n")

    w = sum(g["result"] > 0 for g in games)
    d = sum(g["result"] == 0 for g in games)
    l_ = sum(g["result"] < 0 for g in games)
    moves = [m for g in games for m in g["ai_moves"]]
    bad = [m for m in moves if not m["keep"]]
    first_bad = {}
    for g in games:
        for m in g["ai_moves"]:
            if not m["keep"]:
                first_bad[(m["moves"], m["move"])] = first_bad.get((m["moves"], m["move"]), 0) + 1
                break
    side = "先手" if args.side == "first" else "後手"
    print(f"{name}: AI {side}で {w}勝 {d}分 {l_}敗（{len(games)}局、異なる棋譜 {len({g['moves'] for g in games})}）"
          f" 平均{np.mean([g['plies'] for g in games]):.1f}手  計 {time.perf_counter() - t0:.0f}s")
    print(f"  AI の手 {len(moves)}: 勝敗を悪化させない {np.mean([m['keep'] for m in moves]):.1%} / "
          f"最善一致 {np.mean([m['exact'] for m in moves]):.1%} / 悪化させた手 {len(bad)}")
    for (mv, col), n in sorted(first_bad.items(), key=lambda x: -x[1])[:10]:
        print(f"  最初の悪手: 局面 '{mv}' で {col + 1} 列目（{n} 局）")
    print(f"  保存: {out}")


if __name__ == "__main__":
    main()
