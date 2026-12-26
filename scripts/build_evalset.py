"""ソルバーで採点済みの評価局面（学習には使わない）を作って data/eval/positions.jsonl に保存する。

使い方:
  python scripts/build_evalset.py --n 300 --workers 16

作り方は connect4/evalset.py の説明を参照。シードが同じなら同じ局面集になる。
"""
import argparse
import os
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from connect4 import evalset  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300, help="局面区分（序盤・中盤・終盤）ごとの局面数")
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    ap.add_argument("--out", default=evalset.DEFAULT_PATH)
    args = ap.parse_args()

    t0 = time.perf_counter()

    def progress(i, n):
        if i % max(1, n // 20) == 0 or i == n:
            print(f"  {i}/{n}  経過 {time.perf_counter() - t0:.0f}s", flush=True)

    pos = evalset.generate(args.n, args.seed, args.workers, progress=progress)
    evalset.save(pos, args.out)
    print(f"{len(pos)} 局面を保存: {os.path.abspath(args.out)}（{time.perf_counter() - t0:.0f}s）")
    for ph in evalset.PHASES:
        ps = [p for p in pos if p.phase == ph]
        res = Counter(evalset.sign(p.best) for p in ps)
        print(f"  {evalset.PHASE_JA[ph]}: {len(ps)} 局面  手数 {min(p.ply for p in ps)}〜{max(p.ply for p in ps)}"
              f"  勝敗の違う手を含む {sum(p.critical for p in ps)}"
              f"  （手番側から見て 勝ち {res[1]} / 引き分け {res[0]} / 負け {res[-1]}）")


if __name__ == "__main__":
    main()
