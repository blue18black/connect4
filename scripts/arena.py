"""AI 同士を N 局対戦させる（先手・後手は同数）。

使い方:
  python scripts/arena.py ab:6 random --games 100
  python scripts/arena.py ab:8 ab:4 --games 200 --opening-plies 2 --workers 8 --out results/arena.jsonl
  python scripts/arena.py ab:6 solver --games 20 --opening-plies 8   # 序盤を飛ばしてソルバーと対戦

プレイヤー指定は connect4/players.py を参照（random / ab:N / solver / solver:nocache）。
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from connect4.match import run_match  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--opening-plies", type=int, default=2, help="ランダムに打つ序盤の手数")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", help="結果を JSON Lines で追記するファイル")
    ap.add_argument("--save-games", action="store_true", help="--out に棋譜も含める")
    args = ap.parse_args()

    t = time.perf_counter()
    r = run_match(args.a, args.b, args.games, args.opening_plies, args.seed, args.workers)
    print(r.summary())
    print(f"  所要 {time.perf_counter() - t:.1f}s")
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        rec = {**r.to_dict(), "opening_plies": args.opening_plies, "seed": args.seed,
               "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        if args.save_games:
            rec["games_log"] = r.games_log
        with open(args.out, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
