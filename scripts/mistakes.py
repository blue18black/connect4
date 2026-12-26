"""評価局面とソルバー戦で AI が勝敗を悪化させた手を分類し、一覧（Markdown）にする。

使い方:
  python scripts/mistakes.py --detail results/solver_eval_detail_best.jsonl \
      --games results/vs_solver_best@200_first.jsonl --out results/mistakes.md

分類:
  - 勝敗の変化: 勝ち→引き分け / 勝ち→負け / 引き分け→負け
  - 浅さ: 即勝ちを逃した / 相手の即勝ちを許した / 選んだ手の決着までの手数（双方最善）
    （決着が近い間違いほど、読めば避けられたはずの戦術的な見落とし）
  - そのときネットの価値予測が正しい勝敗を向いていたか
"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from connect4 import Board  # noqa: E402
from connect4.evalset import PHASE_JA, PHASES, sign  # noqa: E402
from connect4.solver import results_from_scores  # noqa: E402

OUT_JA = {1: "勝ち", 0: "引き分け", -1: "負け"}


def classify(moves: str, scores, col: int) -> dict:
    """1 手の間違いの性質。"""
    b = Board.from_moves(moves)
    res = results_from_scores(scores, b.ply)
    best = max(s for s in scores if s is not None)
    nb = b.play(col)
    opp_wins = (not nb.is_game_over()) and any(nb.is_winning_move(c) for c in nb.legal_moves())
    return {
        "ply": b.ply,
        "before": sign(best),
        "after": sign(scores[col]),
        "missed_win": any(b.is_winning_move(c) for c in b.legal_moves()) and not b.is_winning_move(col),
        "allows_win": opp_wins,
        "plies": res[col].plies,  # この手を含めて決着までの手数（双方最善）
        "best_cols": [c for c, s in enumerate(scores) if s == best],
    }


def depth_bucket(c) -> str:
    if c["missed_win"]:
        return "即勝ちを逃した"
    if c["allows_win"]:
        return "相手の即勝ちを許した"
    if c["after"] == 0:
        return "勝ちを引き分けにした"
    if c["plies"] <= 6:
        return "6手以内に負ける手（浅い読みで防げる）"
    if c["plies"] <= 12:
        return "7〜12手で負ける手"
    return "13手以上先で負ける手（長期的な読み・偶奇の問題）"


def section_detail(detail_path: str, lines: list, mode_list: list) -> dict:
    recs = [json.loads(x) for x in open(detail_path, encoding="utf-8") if x.strip()]
    stats = {}
    for mode in mode_list:
        mistakes = []
        for r in recs:
            col = r["net_move"] if mode == "net" else r[mode]["move"]
            best = max(s for s in r["scores"] if s is not None)
            if sign(r["scores"][col]) != sign(best):
                c = classify(r["moves"], r["scores"], col)
                c.update(r=r, col=col)
                mistakes.append(c)
        stats[mode] = mistakes
        name = "ネット単体" if mode == "net" else f"ネット＋MCTS（{mode[4:]} 回）"
        n_crit = sum(len({sign(s) for s in r["scores"] if s is not None}) > 1 for r in recs)
        lines += [f"### {name}: 勝敗を悪化させた手 {len(mistakes)} / 勝敗の違う手を含む局面 {n_crit}", ""]
        lines += ["| 区分 | 間違い | 局面数 | 勝→分 | 勝→負 | 分→負 |", "|---|---|---|---|---|---|"]
        for ph in PHASES:
            ms = [m for m in mistakes if m["r"]["phase"] == ph]
            nc = sum(r["phase"] == ph and len({sign(s) for s in r["scores"] if s is not None}) > 1 for r in recs)
            tr = Counter((m["before"], m["after"]) for m in ms)
            lines.append(f"| {PHASE_JA[ph]} | {len(ms)} | {nc} | {tr[(1, 0)]} | {tr[(1, -1)]} | {tr[(0, -1)]} |")
        lines.append("")
        kinds = Counter(depth_bucket(m) for m in mistakes)
        lines += ["| 間違いの種類 | 数 |", "|---|---|"]
        lines += [f"| {k} | {v} |" for k, v in kinds.most_common()]
        lines.append("")
        # 価値の予測はその局面の勝敗を正しく向いていたか（|v|<0.33 を引き分け寄りとみなす）
        if mistakes:
            def vsign(v):
                return 0 if abs(v) < 0.33 else (1 if v > 0 else -1)

            key = "net_value" if mode == "net" else None
            vals = [m["r"]["net_value"] if key else m["r"][mode]["value"] for m in mistakes]
            ok = sum(vsign(v) == m["before"] for v, m in zip(vals, mistakes))
            lines += [f"間違えた局面で、{'ネットの価値' if key else '探索後の評価値'}が正しい勝敗を向いていた: "
                      f"{ok} / {len(mistakes)}", ""]
    return stats


def mistake_table(mistakes, mode, limit, lines):
    lines += ["| 区分 | 手数 | 手順 | AI の手 | 最善手 | 変化 | 決着まで | 種類 | 方策(AI手/最善) | 価値 |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for m in sorted(mistakes, key=lambda m: (list(PHASES).index(m["r"]["phase"]), m["ply"]))[:limit]:
        r = m["r"]
        pri = r["net_prior"]
        pb = max(pri[c] for c in m["best_cols"])
        val = r["net_value"] if mode == "net" else r[mode]["value"]
        lines.append(
            f"| {PHASE_JA[r['phase']]} | {m['ply']} | `{r['moves']}` | {m['col'] + 1} | "
            f"{','.join(str(c + 1) for c in m['best_cols'])} | {OUT_JA[m['before']]}→{OUT_JA[m['after']]} | "
            f"{m['plies']} | {depth_bucket(m)} | {pri[m['col']]:.2f} / {pb:.2f} | {val:+.2f} |")
    lines.append("")


def section_games(paths, lines):
    for path in paths:
        games = [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()]
        name = os.path.splitext(os.path.basename(path))[0].replace("vs_solver_", "")
        res = Counter(g["result"] for g in games)
        lines += [f"### {name}: {res[1]}勝 {res[0]}分 {res[-1]}敗（{len(games)}局、"
                  f"異なる棋譜 {len({g['moves'] for g in games})}）", ""]
        firsts = defaultdict(list)
        for g in games:
            for m in g["ai_moves"]:
                if not m["keep"]:
                    firsts[(m["moves"], m["move"])].append(g["result"])
                    break
        if not firsts:
            lines += ["勝敗を悪化させた手はありませんでした。", ""]
            continue
        lines += ["各局で最初に勝敗を悪化させた手:", "",
                  "| 局数 | 手数 | 手順 | AI の手 | 最善手 | 変化 | 決着まで | 種類 | AI の評価値 |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for (mv, col), results in sorted(firsts.items(), key=lambda x: -len(x[1])):
            g_move = next(m for g in games for m in g["ai_moves"] if m["moves"] == mv and m["move"] == col)
            c = classify(mv, g_move["scores"], col)
            lines.append(f"| {len(results)} | {c['ply']} | `{mv or '(初期局面)'}` | {col + 1} | "
                         f"{','.join(str(x + 1) for x in c['best_cols'])} | {OUT_JA[c['before']]}→{OUT_JA[c['after']]} | "
                         f"{c['plies']} | {depth_bucket(c)} | {g_move['ai_value']:+.2f} |")
        lines.append("")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detail", required=True, help="eval_solver.py --detail の出力")
    ap.add_argument("--modes", default=None, help="集計するモード（既定: ファイルにあるもの全部）")
    ap.add_argument("--games", default="", help="vs_solver.py の出力（カンマ区切り）")
    ap.add_argument("--limit", type=int, default=60, help="一覧に載せる間違いの数（モードごと）")
    ap.add_argument("--out", default="results/mistakes.md")
    args = ap.parse_args()

    first = json.loads(open(args.detail, encoding="utf-8").readline())
    modes = args.modes.split(",") if args.modes else ["net"] + [k for k in first if k.startswith("mcts")]
    lines = [f"# 間違えた局面の一覧（{os.path.basename(args.detail)}）", "",
             "スコアはソルバーによる。手順は初期局面からの列番号（1〜7）。列番号も 1 始まり。",
             "「決着まで」= AI の手を含めて、双方最善で決着するまでの手数。", "",
             "## 評価局面での間違い", ""]
    stats = section_detail(args.detail, lines, modes)
    if args.games:
        lines += ["## ソルバーとの対戦での間違い", ""]
        section_games([p for p in args.games.split(",") if p], lines)
    lines += ["## 間違いの一覧（評価局面）", ""]
    for mode in modes:
        name = "ネット単体" if mode == "net" else f"ネット＋MCTS（{mode[4:]} 回）"
        lines += [f"### {name}", ""]
        mistake_table(stats[mode], mode, args.limit, lines)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"保存: {args.out}")
    for mode in modes:
        kinds = Counter(depth_bucket(m) for m in stats[mode])
        print(f"  {mode}: 間違い {len(stats[mode])}  " + "  ".join(f"{k} {v}" for k, v in kinds.most_common()))


if __name__ == "__main__":
    main()
