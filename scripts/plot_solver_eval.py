"""eval_solver.py の結果（JSONL）を世代ごとの折れ線グラフ（PNG）にする。

使い方:
  python scripts/plot_solver_eval.py --in results/solver_eval.jsonl --out results/solver_eval.png

上段 = 勝敗を悪化させない手の割合、下段 = 最善手（最短勝ち・最長粘り）との一致率。
列 = 序盤・中盤・終盤・全体。線 = ネット単体 / ネット＋MCTS（探索回数ごと）。
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from connect4.evalset import PHASE_JA, PHASES  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894"]  # 系列の色（固定順）
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def mode_name(mode: str) -> str:
    return "ネット単体" if mode == "net" else f"ネット＋MCTS {mode[4:]}回"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="results/solver_eval.jsonl")
    ap.add_argument("--out", default="results/solver_eval.png")
    args = ap.parse_args()

    rows = [json.loads(x) for x in open(args.inp, encoding="utf-8") if x.strip()]
    rows = [r for r in rows if r["iteration"] is not None]
    data = defaultdict(dict)  # (mode, phase) -> {iteration: row}（同じ世代は後の行を使う）
    for r in rows:
        data[(r["mode"], r["phase"])][r["iteration"]] = r
    modes = sorted({r["mode"] for r in rows}, key=lambda m: (m != "net", int(m[4:]) if m != "net" else 0))[:3]

    max_it = max(r["iteration"] for r in rows) or 1
    plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic", "sans-serif"]
    phases = list(PHASES) + ["all"]
    fig, axes = plt.subplots(2, len(phases), figsize=(15, 7), sharex=True, sharey="row")
    for ri, (metric, title) in enumerate([("keep", "勝敗を悪化させない手の割合"),
                                          ("exact", "最善手（最短勝ち・最長粘り）との一致率")]):
        for ci, ph in enumerate(phases):
            ax = axes[ri, ci]
            ends = []
            for mi, mode in enumerate(modes):
                pts = sorted(data[(mode, ph)].items())
                xs = [it for it, r in pts if r[metric] is not None]
                ys = [r[metric] for it, r in pts if r[metric] is not None]
                ax.plot(xs, ys, color=SERIES[mi], lw=2, label=mode_name(mode))
                if xs:
                    ends.append((ys[-1], xs[-1]))
            # 最後の値だけ数字で示す（近い値は上下にずらして重ならないようにする）
            prev = None
            for y, x in sorted(ends, reverse=True):
                ty = y if prev is None else min(y, prev - 0.06)
                ax.annotate(f"{y:.0%}", (x, y), xytext=(x + max_it * 0.02, ty), va="center", fontsize=9,
                            color=TEXT, annotation_clip=False)
                prev = ty
            ax.set_ylim(0, 1)
            ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
            ax.grid(True, color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                ax.spines[s].set_color(GRID)
            ax.tick_params(colors=TEXT2, labelsize=9)
            if ri == 0:
                n = next(iter(data[(modes[0], ph)].values()))
                ax.set_title(f"{PHASE_JA.get(ph, '全体')}（{n['n']}局面、うち勝敗の分かれる {n['n_critical']}）",
                             fontsize=11, color=TEXT)
            if ci == 0:
                ax.set_ylabel(title, fontsize=10, color=TEXT)
            if ri == 1:
                ax.set_xlabel("イテレーション", fontsize=10, color=TEXT2)
    axes[0, 0].legend(loc="lower right", fontsize=9, frameon=False)
    fig.suptitle("ソルバーを基準にした評価（固定の評価局面、学習には未使用）", fontsize=13, color=TEXT)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=110, facecolor="white")
    print(f"保存: {args.out}")


if __name__ == "__main__":
    main()
