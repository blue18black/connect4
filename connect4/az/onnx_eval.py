"""ONNX Runtime で推論する Evaluator（network.Evaluator と同じ使い方）。

Web 版（onnxruntime-web）と同じ ONNX ファイルを Python から動かして、
書き出したモデルで探索・対局しても PyTorch と同じ強さになるかを確かめるために使う。
"""
from __future__ import annotations

import numpy as np

from .encode import encode


class OnnxEvaluator:
    def __init__(self, path: str, threads: int = 1):
        import onnxruntime as ort

        opt = ort.SessionOptions()
        opt.intra_op_num_threads = threads
        opt.inter_op_num_threads = 1
        self.session = ort.InferenceSession(path, opt, providers=["CPUExecutionProvider"])
        self.n_evals = 0

    def forward(self, planes: np.ndarray):
        """planes[B,2,6,7] → (方策ロジット[B,7], 価値[B])。"""
        logits, value = self.session.run(["policy_logits", "value"], {"board": planes.astype(np.float32)})
        return logits, value

    def evaluate(self, curs, masks):
        """戻り値: priors[B, 7]（打てない列は 0、合計 1）, values[B]（手番視点）。"""
        planes, legal = encode(curs, masks)
        logits, v = self.forward(planes)
        logits = np.where(legal, logits, -np.inf)
        logits -= logits.max(axis=1, keepdims=True)
        pri = np.exp(logits)
        pri /= pri.sum(axis=1, keepdims=True)
        self.n_evals += len(curs)
        return pri.astype(np.float32), v.astype(np.float32)
