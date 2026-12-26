"""フェーズ5（ONNX 書き出し）のテスト。

- 書き出した ONNX の出力が PyTorch と一致する（小さいモデルで）
- exports/MODEL_SPEC.md の手順だけで作った別実装（ビットボードを使わない素朴な盤面と MCTS）が、
  exports/test_vectors.json の入力・推論・探索結果と一致する（＝仕様書が正しい）
"""
import importlib.util
import json
import math
import os

import numpy as np
import pytest
import torch

pytest.importorskip("onnxruntime")
import onnxruntime as ort  # noqa: E402

from connect4.az.encode import encode  # noqa: E402
from connect4.az.network import AZNet  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
EXPORTS = os.path.join(ROOT, "exports")


def _script(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "scripts", f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_export_matches_torch(tmp_path):
    torch.manual_seed(0)
    model = AZNet(blocks=1, channels=8).eval()
    for m in model.modules():  # BN の統計を既定値以外にして、書き出しで正しく畳み込まれるか確かめる
        if isinstance(m, torch.nn.BatchNorm2d):
            m.running_mean.uniform_(-0.5, 0.5)
            m.running_var.uniform_(0.5, 2.0)
    path = str(tmp_path / "m.onnx")
    _script("export_onnx").export(model, path)
    rng = np.random.default_rng(0)
    x = rng.integers(0, 2, (9, 2, 6, 7)).astype(np.float32)
    s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    for batch in (x, x[:1]):  # バッチサイズ可変
        lo, vo = s.run(["policy_logits", "value"], {"board": batch})
        with torch.no_grad():
            lt, vt = model(torch.from_numpy(batch))
        assert np.abs(lo - lt.numpy()).max() < 1e-4
        assert np.abs(vo - vt.numpy()).max() < 1e-4
        assert vo.shape == (len(batch),)


# ---- MODEL_SPEC.md の手順だけで書いた別実装
class Grid:
    def __init__(self, moves: str = ""):
        self.cells = [[0] * 6 for _ in range(7)]  # cells[col][row] = 0 / 1（先手）/ 2（後手）
        self.ply = 0
        self.last = None
        for ch in moves:
            self.play(int(ch) - 1)

    def copy(self):
        g = Grid()
        g.cells = [c[:] for c in self.cells]
        g.ply, g.last = self.ply, self.last
        return g

    def legal(self):
        return [self.cells[c][5] == 0 for c in range(7)]

    def play(self, col):
        row = self.cells[col].index(0)
        self.cells[col][row] = 1 if self.ply % 2 == 0 else 2
        self.ply += 1
        self.last = (col, row)

    def last_won(self):
        if self.last is None:
            return False
        c0, r0 = self.last
        me = self.cells[c0][r0]
        for dc, dr in ((1, 0), (0, 1), (1, 1), (1, -1)):
            n = 1
            for sgn in (1, -1):
                c, r = c0 + sgn * dc, r0 + sgn * dr
                while 0 <= c < 7 and 0 <= r < 6 and self.cells[c][r] == me:
                    n += 1
                    c, r = c + sgn * dc, r + sgn * dr
            if n >= 4:
                return True
        return False

    def encode(self):
        me = 1 if self.ply % 2 == 0 else 2
        x = np.zeros(84, dtype=np.float32)
        for col in range(7):
            for row in range(6):
                s = self.cells[col][row]
                if s:
                    x[(0 if s == me else 1) * 42 + row * 7 + col] = 1
        return x


def spec_priors(logits, legal):
    m = max(logits[c] for c in range(7) if legal[c])
    p = [math.exp(logits[c] - m) if legal[c] else 0.0 for c in range(7)]
    s = sum(p)
    return [x / s for x in p]


class SpecNode:
    def __init__(self, g):
        self.g = g
        self.moves = None  # 合法手（列）
        self.P = self.N = self.W = self.children = None


def spec_mcts(g, net, sims, c_puct=1.5, fpu=0.25):
    def expand(node):
        logits, v = net(node.g)
        legal = node.g.legal()
        pr = spec_priors(logits, legal)
        node.moves = [c for c in range(7) if legal[c]]
        node.P = [pr[c] for c in node.moves]
        node.N = [0] * len(node.moves)
        node.W = [0.0] * len(node.moves)
        node.children = [None] * len(node.moves)
        return v

    root = SpecNode(g)
    expand(root)
    while sum(root.N) < sims:
        node, path = root, []
        while node.moves is not None:
            nsum = sum(node.N)
            f = sum(node.W) / nsum - fpu if nsum > 0 else 0.0
            sq = c_puct * math.sqrt(nsum + 1)
            best, bs = 0, -1e30
            for i in range(len(node.moves)):
                q = node.W[i] / node.N[i] if node.N[i] > 0 else f
                s = q + sq * node.P[i] / (1 + node.N[i])
                if s > bs:
                    best, bs = i, s
            if node.children[best] is None:
                cg = node.g.copy()
                cg.play(node.moves[best])
                node.children[best] = SpecNode(cg)
            path.append((node, best))
            node = node.children[best]
        if node.g.last_won():
            v = -1.0
        elif node.g.ply == 42:
            v = 0.0
        else:
            v = expand(node)
        for nd, i in reversed(path):
            v = -v
            nd.N[i] += 1
            nd.W[i] += v
    visits = [0] * 7
    for c, n in zip(root.moves, root.N):
        visits[c] = n
    mx = max(root.N)
    cand = [i for i, n in enumerate(root.N) if n == mx]
    move = root.moves[max(cand, key=lambda i: root.P[i])]
    return visits, move


@pytest.mark.skipif(not os.path.exists(os.path.join(EXPORTS, "test_vectors.json")), reason="exports が未作成")
def test_spec_reimplementation_matches_vectors():
    data = json.load(open(os.path.join(EXPORTS, "test_vectors.json"), encoding="utf-8"))
    sess = ort.InferenceSession(os.path.join(EXPORTS, "connect4_az.onnx"), providers=["CPUExecutionProvider"])

    def net(g):
        lo, vo = sess.run(["policy_logits", "value"], {"board": g.encode().reshape(1, 2, 6, 7)})
        return [float(x) for x in lo[0]], float(vo[0])

    tol = data["tolerance"]
    for vec in data["vectors"]:
        g = Grid(vec["moves"])
        x = g.encode()
        assert np.flatnonzero(x).tolist() == vec["planes_nonzero"]
        # numba 版の符号化とも一致
        from connect4 import Board

        b = Board.from_moves(vec["moves"])
        planes, legal = encode([b.current], [b.mask])
        assert np.array_equal(planes[0].ravel(), x)
        assert g.legal() == vec["legal"] == legal[0].tolist()
        logits, v = net(g)
        assert np.abs(np.array(logits) - vec["policy_logits"]).max() < tol
        assert abs(v - vec["value"]) < tol
        visits, move = spec_mcts(g, net, 200)
        assert move == vec["mcts200"]["move"], vec["moves"]
        assert np.abs(np.array(visits) - vec["mcts200"]["visits"]).max() <= 2, vec["moves"]
