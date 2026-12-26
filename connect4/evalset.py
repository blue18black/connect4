"""ソルバーを基準にした評価局面（学習には使わない固定セット）と、手の採点。

局面の作り方: 初期局面から、手ごとに確率 eps でランダムな手、それ以外はソルバーの最善手
（同点はランダム）を打ち、目標の手数で止める。eps は 1 局ごとに 0.05〜0.4 から選ぶ。
最善手ばかりでもランダムばかりでもない「ありそうな局面」を、序盤・中盤・終盤に分けて集める。
どの手を選んでもスコアが同じ局面（判定に意味がない局面）は捨てる。

採点（ソルバーのスコアは打った側から見た値。大きいほど良い）:
  keep  = 選んだ手の勝敗（勝ち/引き分け/負け）が最善手と同じ = 結果を悪化させていない
  exact = 選んだ手のスコアが最大 = 最短で勝つ／最も長く粘る手（引き分け局面では引き分けを保つ手）
keep は「勝敗の異なる手が混ざっている局面」（critical）だけで集計する（他は必ず 100% になるため）。
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass

import numpy as np

from .board import Board

PHASES = {"opening": (4, 12), "middle": (13, 24), "endgame": (25, 36)}
PHASE_JA = {"opening": "序盤", "middle": "中盤", "endgame": "終盤"}
DEFAULT_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "eval", "positions.jsonl")


def sign(x: int) -> int:
    return (x > 0) - (x < 0)


@dataclass
class EvalPosition:
    moves: str  # 初期局面からの手順（1 始まりの列番号）
    ply: int
    phase: str
    scores: list  # 7 列のソルバーのスコア（打てない列は None）

    @property
    def board(self) -> Board:
        return Board.from_moves(self.moves)

    @property
    def best(self) -> int:
        return max(s for s in self.scores if s is not None)

    @property
    def critical(self) -> bool:
        """勝敗の違う手が混ざっているか（= 勝敗を悪化させる間違いがありうるか）。"""
        return len({sign(s) for s in self.scores if s is not None}) > 1

    def judge(self, col: int) -> tuple[bool, bool]:
        """(keep, exact)。"""
        s = self.scores[col]
        if s is None:
            raise ValueError(f"打てない列です: {col}")
        return sign(s) == sign(self.best), s == self.best


def is_informative(scores) -> bool:
    return len({s for s in scores if s is not None}) > 1


# ---- 生成（ワーカーでソルバーとキャッシュを使う）
_cache = None


def _init_worker(log_size: int = 24, cache_path: str | None = None) -> None:
    global _cache
    from .solver import init
    from .solver.cache import DEFAULT_PATH as CACHE_PATH, SolverCache

    init(log_size)
    _cache = SolverCache(cache_path or CACHE_PATH)


def _analyze(board: Board):
    from .solver import analyze_scores

    return _cache.analyze(board) if _cache is not None else analyze_scores(board)


def make_position(seed: int, index: int, phase: str, lo: int, hi: int, start: str = "") -> EvalPosition:
    """1 局面を作る（条件を満たすまで作り直す）。seed と index が同じなら同じ局面になる。

    start: この手順の局面から打ち始める（テスト用。通常は初期局面から）。
    """
    rng = np.random.default_rng([seed, index])
    while True:
        target = int(rng.integers(lo, hi + 1))
        eps = float(rng.uniform(0.05, 0.4))
        b = Board.from_moves(start)
        ok = True
        while b.ply < target:
            if rng.random() < eps:
                col = int(rng.choice(b.legal_moves()))
            else:
                s = _analyze(b)
                m = max(v for v in s if v is not None)
                col = int(rng.choice([c for c, v in enumerate(s) if v == m]))
            b = b.play(col)
            if b.is_game_over():
                ok = False
                break
        if not ok:
            continue
        scores = _analyze(b)
        if is_informative(scores):
            return EvalPosition(b.moves_str(), b.ply, phase, list(scores))


def _task(args):
    return make_position(*args)


def generate(n_per_phase: int, seed: int = 20261224, workers: int = 1, phases=None,
             log_size: int = 24, cache_path: str | None = None, progress=None,
             start: str = "") -> list[EvalPosition]:
    """各局面区分 n_per_phase 個ずつ作る。手順が重複したものは作り直す。"""
    phases = phases or PHASES
    tasks = []
    for pi, (name, (lo, hi)) in enumerate(phases.items()):
        tasks += [(seed + pi * 1_000_003, i, name, lo, hi, start) for i in range(n_per_phase)]
    out: list[EvalPosition] = []
    seen = set()

    def accept(p: EvalPosition, t) -> bool:
        k = p.board.key  # 同じ局面（左右反転は区別する）は 1 つだけ
        if k in seen:
            return False
        seen.add(k)
        out.append(p)
        if progress:
            progress(len(out), len(tasks))
        return True

    if workers <= 1:
        _init_worker(log_size, cache_path)
        pending = list(tasks)
        while pending:
            retry = []
            for t in pending:
                if not accept(make_position(*t), t):
                    retry.append((t[0], t[1] + 10_000_000, *t[2:]))
            pending = retry
    else:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"),
                                 initializer=_init_worker, initargs=(log_size, cache_path)) as pool:
            pending = list(tasks)
            while pending:
                retry = []
                for t, p in zip(pending, pool.map(_task, pending, chunksize=1)):
                    if not accept(p, t):
                        retry.append((t[0], t[1] + 10_000_000, *t[2:]))
                pending = retry
    order = {name: i for i, name in enumerate(phases)}
    out.sort(key=lambda p: (order[p.phase], p.ply, p.moves))
    return out


def save(positions: list[EvalPosition], path: str = DEFAULT_PATH) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for p in positions:
            f.write(json.dumps(asdict(p)) + "\n")


def load(path: str = DEFAULT_PATH) -> list[EvalPosition]:
    with open(path, encoding="utf-8") as f:
        return [EvalPosition(**json.loads(line)) for line in f if line.strip()]
