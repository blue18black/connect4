"""学習済みモデルを ONNX に書き出し、PyTorch と出力が一致するかを確かめる。

使い方:
  python scripts/export_onnx.py checkpoints/az5x64/best.pt --out exports/connect4_az.onnx

出力（--out と同じフォルダ）:
  connect4_az.onnx      モデル（float32、バッチサイズ可変）
  model_meta.json       元のチェックポイント・構造・入出力名・推奨探索設定・SHA-256
  test_vectors.json     Web 側の実装確認用: 局面（手順）と、その局面での期待出力

確認すること:
  1. onnx.checker で形式が正しい
  2. 多数の局面（評価局面 900 ＋ランダム対局の局面）で、PyTorch（CPU・float32）と
     ONNX Runtime の方策ロジット・価値の差の最大値、最善手（合法手内の argmax）の一致
  3. 同じ局面を MCTS で探索したとき、選ぶ手が一致するか
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from connect4 import Board, evalset  # noqa: E402
from connect4.az.encode import encode  # noqa: E402
from connect4.az.mcts import search_batch  # noqa: E402
from connect4.az.network import Evaluator, load_model  # noqa: E402
from connect4.az.onnx_eval import OnnxEvaluator  # noqa: E402

OPSET = 18
VECTOR_SIMS = 200  # テストベクトルに載せる探索の回数


class _Wrap(torch.nn.Module):
    """出力名を固定するための薄い包み（中身は AZNet そのまま）。"""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, board):
        return self.net(board)


def export(model, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    dummy = torch.zeros(2, 2, 6, 7)
    batch = torch.export.Dim("batch", min=1, max=4096)
    # torch.export ベースの書き出し。重みも 1 ファイルに入れる（Web で 1 回の取得で読めるように）
    torch.onnx.export(_Wrap(model).eval(), (dummy,), path, input_names=["board"],
                      output_names=["policy_logits", "value"], opset_version=OPSET,
                      dynamic_shapes={"board": {0: batch}}, dynamo=True, external_data=False,
                      verbose=False)
    strip_debug_info(path)


def strip_debug_info(path: str) -> None:
    """書き出し時に付くデバッグ情報（ソースのパスやスタックトレース）を消す。

    PC のフォルダ名（ユーザー名を含む）がモデルファイルに残り、公開時に漏れるのを防ぐ。計算には影響しない。
    """
    import onnx

    m = onnx.load(path)
    for g in [m.graph] + [a.g for n in m.graph.node for a in n.attribute if a.HasField("g")]:
        del g.metadata_props[:]
        for n in g.node:
            del n.metadata_props[:]
            n.doc_string = ""
        for v in list(g.value_info) + list(g.input) + list(g.output) + list(g.initializer):
            del v.metadata_props[:]
    del m.metadata_props[:]
    m.doc_string = ""
    m.producer_version = ""
    onnx.save(m, path)


def random_boards(n: int, seed: int) -> list[Board]:
    """ランダム対局の途中局面（決着していないもの）を n 個。手数はばらばら。"""
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        b = Board()
        stop = int(rng.integers(0, 42))
        while b.ply < stop and not b.is_game_over():
            nb = b.play(int(rng.choice(b.legal_moves())))
            if nb.is_game_over():
                break
            b = nb
        out.append(b)
    return out


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--out", default="exports/connect4_az.onnx")
    ap.add_argument("--n-random", type=int, default=5000, help="照合に使うランダム局面の数")
    ap.add_argument("--search-sims", type=int, default=200, help="探索での照合の探索回数（0 なら省略）")
    ap.add_argument("--vectors", type=int, default=24, help="test_vectors.json に入れる局面数")
    args = ap.parse_args()

    ck = torch.load(args.model, map_location="cpu", weights_only=True)
    model = load_model(args.model, "cpu").float()
    t = time.perf_counter()
    export(model, args.out)
    import onnx

    onnx.checker.check_model(onnx.load(args.out))
    print(f"書き出し: {args.out}  {os.path.getsize(args.out) / 1e6:.2f} MB  opset {OPSET}  "
          f"({time.perf_counter() - t:.1f}s)  onnx.checker OK")

    # ---- 出力の照合（PyTorch CPU float32 と ONNX Runtime）
    boards = [Board()] + [p.board for p in evalset.load()] + random_boards(args.n_random, 7)
    planes, legal = encode([b.current for b in boards], [b.mask for b in boards])
    with torch.inference_mode():
        tl, tv = model(torch.from_numpy(planes))
    tl, tv = tl.numpy(), tv.numpy()
    ox = OnnxEvaluator(args.out)
    ol_b, ov_b = ox.forward(planes)  # バッチでまとめて
    ol_1 = np.concatenate([ox.forward(planes[i:i + 1])[0] for i in range(len(planes))])  # 1 局面ずつ
    am = lambda lg: np.where(legal, lg, -np.inf).argmax(axis=1)  # noqa: E731
    d_logit = max(np.abs(tl - ol_b).max(), np.abs(tl - ol_1).max())
    d_value = np.abs(tv - ov_b).max()
    agree = (am(tl) == am(ol_b)).mean()
    agree1 = (am(tl) == am(ol_1)).mean()
    print(f"照合 {len(boards)} 局面: 方策ロジットの差 最大 {d_logit:.2e} / 価値の差 最大 {d_value:.2e} / "
          f"最善手の一致 {agree:.2%}（バッチ） {agree1:.2%}（1 局面ずつ）")
    ok = d_logit < 1e-3 and d_value < 1e-3 and agree == 1.0 and agree1 == 1.0

    # ---- 探索の照合（評価局面 900 を同じ探索回数で）
    if args.search_sims > 0:
        pos = [(p.board.current, p.board.mask) for p in evalset.load()]
        tev = Evaluator(model, "cpu", random_flip=False, cuda_graph=False, amp=False)
        t = time.perf_counter()
        mt = [tr.choose_move() for tr in search_batch(tev, pos, args.search_sims)]
        tt = time.perf_counter() - t
        t = time.perf_counter()
        mo = [tr.choose_move() for tr in search_batch(ox, pos, args.search_sims)]
        to = time.perf_counter() - t
        sa = np.mean(np.array(mt) == np.array(mo))
        print(f"探索 {args.search_sims} 回で選ぶ手の一致: {sa:.2%}（{len(pos)} 局面、PyTorch {tt:.0f}s / ONNX {to:.0f}s）")

    # ---- 1 局面の推論時間（CPU、1 スレッド。Web の目安）
    x1 = planes[:1]
    for _ in range(20):
        ox.forward(x1)
    t = time.perf_counter()
    for _ in range(500):
        ox.forward(x1)
    ms = (time.perf_counter() - t) / 500 * 1000
    print(f"ONNX Runtime CPU 1 スレッド: 1 局面 {ms:.3f} ms")

    # ---- テストベクトル（Web 側の符号化・推論の確認用）
    rng = np.random.default_rng(3)
    pick = [0] + sorted(rng.choice(np.arange(1, len(boards)), args.vectors - 1, replace=False).tolist())
    trees = search_batch(ox, [(boards[i].current, boards[i].mask) for i in pick], VECTOR_SIMS)
    vectors = []
    for i, tr in zip(pick, trees):
        b = boards[i]
        n, _ = tr.child_stats()
        vectors.append({"moves": b.moves_str(), "ply": b.ply, "legal": [bool(x) for x in legal[i]],
                        "planes_nonzero": [int(k) for k in np.flatnonzero(planes[i].ravel())],
                        "policy_logits": [round(float(x), 6) for x in tl[i]], "value": round(float(tv[i]), 6),
                        f"mcts{VECTOR_SIMS}": {"visits": [int(x) for x in n], "move": int(tr.choose_move()),
                                               "root_value": round(tr.root_value(), 6)}})
    out_dir = os.path.dirname(os.path.abspath(args.out))
    with open(os.path.join(out_dir, "test_vectors.json"), "w", encoding="utf-8") as f:
        json.dump({"tolerance": 1e-3,
                   "note": ("moves は初期局面からの列番号（1〜7）。move は 0 始まりの列。"
                            "planes_nonzero は入力 [2,6,7] を平たくした添字（plane*42 + row*7 + col）のうち 1 の位置。"
                            f"policy_logits / value は PyTorch float32 の出力。mcts{VECTOR_SIMS} は "
                            f"c_puct=1.5, fpu_reduction=0.25 で {VECTOR_SIMS} 回探索した結果（ノイズなし）"),
                   "vectors": vectors}, f, indent=1, ensure_ascii=False)
    meta = {
        "file": os.path.basename(args.out),
        "sha256": sha256(args.out),
        "source_checkpoint": os.path.basename(args.model),
        "iteration": ck.get("iteration"),
        "train_step": ck.get("step"),
        "arch": ck["arch"],
        "opset": OPSET,
        "inputs": {"board": {"shape": ["batch", 2, 6, 7], "dtype": "float32"}},
        "outputs": {"policy_logits": {"shape": ["batch", 7], "dtype": "float32"},
                    "value": {"shape": ["batch"], "dtype": "float32"}},
        "mcts": {"c_puct": 1.5, "fpu_reduction": 0.25},
        "check": {"positions": len(boards), "max_abs_diff_logits": float(d_logit),
                  "max_abs_diff_value": float(d_value), "best_move_agreement": float(agree)},
    }
    with open(os.path.join(out_dir, "model_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1, ensure_ascii=False)
    print(f"保存: model_meta.json / test_vectors.json（{len(vectors)} 局面） → {out_dir}")
    print("結果: " + ("一致（許容差 1e-3 以内）" if ok else "不一致あり"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
