"""世代ごとに、固定の評価局面でソルバーの最善手とどれだけ一致するかを測る。

使い方:
  python scripts/eval_solver.py --run checkpoints/az5x64 --every 5 --sims 200
  python scripts/eval_solver.py --models checkpoints/az5x64/best.pt --sims 200,800 --detail

測るもの（局面区分 = 序盤・中盤・終盤・全体 ごと）:
  keep  : 勝敗を悪化させない手の割合（勝敗の違う手が混ざった局面だけで集計）
  exact : 最短で勝つ／最も長く粘る手との一致率（全局面）
を「ネット単体（方策の最大の手）」と「ネット＋MCTS（探索回数ごと）」で。
結果は 1 行 1 集計の JSONL に書く（plot_solver_eval.py でグラフにする）。
--detail を付けると局面ごとの選択手・方策・探索結果も保存する（mistakes.py で使う）。
"""
import argparse
import glob
import json
import os
import re
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from connect4 import evalset  # noqa: E402
from connect4.az.mcts import search_batch  # noqa: E402
from connect4.az.network import Evaluator, load_model, resolve_device  # noqa: E402


def iteration_of(path: str) -> int | None:
    m = re.search(r"iter_(\d+)\.pt$", path)
    return int(m.group(1)) if m else None


def pick_checkpoints(run_dir: str, every: int) -> list[str]:
    paths = sorted(glob.glob(os.path.join(run_dir, "iter_*.pt")), key=iteration_of)
    last = iteration_of(paths[-1])
    return [p for p in paths if iteration_of(p) % every == 0 or iteration_of(p) == last]


def summarize(positions, moves) -> dict:
    """局面区分ごとの keep / exact。"""
    out = {}
    for phase in list(evalset.PHASES) + ["all"]:
        idx = [i for i, p in enumerate(positions) if phase in ("all", p.phase)]
        judged = [positions[i].judge(int(moves[i])) for i in idx]
        crit = [j for i, j in zip(idx, judged) if positions[i].critical]
        out[phase] = {
            "n": len(idx),
            "n_critical": len(crit),
            "keep": float(np.mean([k for k, _ in crit])) if crit else None,
            "exact": float(np.mean([e for _, e in judged])) if judged else None,
        }
    return out


def evaluate_model(path, positions, sims_list, device, c_puct, fpu, detail):
    ev = Evaluator(load_model(path, device), device, random_flip=False)
    curs = np.array([p.board.current for p in positions], dtype=np.uint64)
    masks = np.array([p.board.mask for p in positions], dtype=np.uint64)
    results = {}
    t = time.perf_counter()
    pri, val = ev.evaluate(curs, masks)
    net_moves = pri.argmax(axis=1)
    results["net"] = (summarize(positions, net_moves), time.perf_counter() - t)
    details = [{"moves": p.moves, "ply": p.ply, "phase": p.phase, "scores": p.scores,
                "net_move": int(net_moves[i]), "net_prior": [round(float(x), 4) for x in pri[i]],
                "net_value": round(float(val[i]), 4)} for i, p in enumerate(positions)] if detail else None
    for sims in sims_list:
        t = time.perf_counter()
        trees = search_batch(ev, zip(curs, masks), sims, c_puct=c_puct, fpu_reduction=fpu)
        mv = np.array([tr.choose_move() for tr in trees])
        results[f"mcts{sims}"] = (summarize(positions, mv), time.perf_counter() - t)
        if detail:
            for d, tr, m in zip(details, trees, mv):
                n, q = tr.child_stats()
                d[f"mcts{sims}"] = {"move": int(m), "visits": [int(x) for x in n],
                                    "q": [None if np.isnan(x) else round(float(x), 3) for x in q],
                                    "value": round(tr.root_value(), 4)}
    return results, details


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="checkpoints/az5x64", help="iter_*.pt のあるフォルダ")
    ap.add_argument("--every", type=int, default=5, help="何イテレーションごとに測るか（最後は必ず測る）")
    ap.add_argument("--models", default=None, help="カンマ区切りでモデルを直接指定（--run より優先）")
    ap.add_argument("--sims", default="200", help="MCTS の探索回数（カンマ区切りで複数可）")
    ap.add_argument("--evalset", default=evalset.DEFAULT_PATH)
    ap.add_argument("--out", default="results/solver_eval.jsonl")
    ap.add_argument("--detail", action="store_true", help="局面ごとの結果も保存する")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--c-puct", type=float, default=1.5)
    ap.add_argument("--fpu", type=float, default=0.25)
    args = ap.parse_args()

    positions = evalset.load(args.evalset)
    sims_list = [int(s) for s in args.sims.split(",") if s]
    paths = args.models.split(",") if args.models else pick_checkpoints(args.run, args.every)
    device = resolve_device(args.device)
    counts = {ph: sum(p.phase == ph for p in positions) for ph in evalset.PHASES}
    print(f"評価局面 {len(positions)}（{counts}） / モデル {len(paths)} 個 / device={device}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "a", encoding="utf-8") as f:
        for path in paths:
            res, details = evaluate_model(path, positions, sims_list, device, args.c_puct, args.fpu, args.detail)
            it = iteration_of(path)
            line = []
            for mode, (summ, sec) in res.items():
                for phase, s in summ.items():
                    f.write(json.dumps({"model": os.path.basename(path), "iteration": it, "mode": mode,
                                        "phase": phase, **s, "seconds": round(sec, 2)}, ensure_ascii=False) + "\n")
                a = summ["all"]
                line.append(f"{mode}: 悪化させない {a['keep']:.1%} / 最善一致 {a['exact']:.1%} ({sec:.0f}s)")
            f.flush()
            print(f"{os.path.basename(path)}  " + "  |  ".join(line), flush=True)
            if details is not None:
                dpath = os.path.splitext(args.out)[0] + f"_detail_{os.path.splitext(os.path.basename(path))[0]}.jsonl"
                with open(dpath, "w", encoding="utf-8") as g:
                    for d in details:
                        g.write(json.dumps(d) + "\n")
                print(f"  局面ごとの結果: {dpath}", flush=True)


if __name__ == "__main__":
    main()
