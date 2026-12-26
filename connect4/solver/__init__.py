"""完全解析ソルバー（C++ の c4solver.dll）の Python ラッパー。

スコアは手番側（＝これから打つ側）から見た値:
  正 = 勝ち（22 - 勝ったときの自分の石の数。早く勝つほど大きい）
  0  = 引き分け
  負 = 負け（長く粘るほど 0 に近い）

  from connect4 import Board
  from connect4.solver import analyze, solve
  analyze(Board.from_moves("4453"))  # -> 7 列それぞれの MoveResult（打てない列は None）
"""
from __future__ import annotations

import ctypes
import threading
from dataclasses import dataclass

from ..bitboard import N_CELLS, WIDTH
from . import build as _build

INVALID = -1000
_lib = None
_lock = threading.Lock()  # DLL 内の置換表は 1 つなので、スレッド間では直列に呼ぶ


def _load():
    global _lib
    if _lib is None:
        if _build.needs_build():
            _build.build()
        lib = ctypes.CDLL(_build.LIB)
        lib.c4_init.argtypes = [ctypes.c_int]
        lib.c4_reset.argtypes = []
        lib.c4_node_count.restype = ctypes.c_uint64
        lib.c4_solve.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int]
        lib.c4_solve.restype = ctypes.c_int
        lib.c4_analyze.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
        _lib = lib
    return _lib


@dataclass(frozen=True)
class MoveResult:
    col: int
    score: int  # 打った側から見たスコア
    outcome: int  # +1 勝ち / 0 引き分け / -1 負け（打った側から見て）
    plies: int  # この手を含めて、双方最善で決着（または盤面が埋まる）までの手数

    @property
    def label(self) -> str:
        return {1: "勝ち", 0: "引き分け", -1: "負け"}[self.outcome]


def plies_to_end(score: int, ply: int) -> int:
    """ply 手打たれた局面で、手番側のスコアが score のとき、決着までの手数（双方最善）。"""
    p = ply % 2
    if score > 0:  # 自分が (22 - score) 個目の石で勝つ
        end = 2 * (22 - score) - 1 + p
    elif score < 0:  # 相手が (22 + score) 個目の石で勝つ
        end = 2 * (22 + score) - 1 + (1 - p)
    else:
        end = N_CELLS
    return end - ply


def _check(board) -> None:
    if board.is_game_over():
        raise ValueError("終局した盤面は解析できません")


def init(log_size: int = 24) -> None:
    """置換表を 2^log_size 以上の大きさで作り直す（既定は約 80MB）。"""
    with _lock:
        _load().c4_init(log_size)


def reset() -> None:
    """置換表を空にする（速度計測などで前回の結果を使わせたくないとき）。"""
    with _lock:
        _load().c4_reset()


def node_count() -> int:
    """これまでに探索したノード数の累計。"""
    return int(_load().c4_node_count())


def solve(board, weak: bool = False) -> int:
    """局面のスコア（手番側から見た値）。weak なら +1/0/-1 だけを求める（速い）。"""
    _check(board)
    with _lock:
        return _load().c4_solve(board.current, board.mask, int(weak))


def analyze_scores(board, weak: bool = False) -> list[int | None]:
    """各列のスコア（打った側から見た値）。打てない列は None。"""
    _check(board)
    out = (ctypes.c_int * WIDTH)()
    with _lock:
        _load().c4_analyze(board.current, board.mask, int(weak), out)
    return [None if v == INVALID else int(v) for v in out]


def results_from_scores(scores, ply: int) -> list[MoveResult | None]:
    """analyze_scores の結果を、勝敗と決着までの手数に直す。"""
    out = []
    for c, s in enumerate(scores):
        if s is None:
            out.append(None)
        else:
            outcome = (s > 0) - (s < 0)
            out.append(MoveResult(c, s, outcome, plies_to_end(s, ply)))
    return out


def analyze(board, cache=None) -> list[MoveResult | None]:
    """各列について 勝ち/引き分け/負け と決着までの手数を返す。cache（SolverCache）があれば使う。"""
    if cache is not None:
        scores = cache.analyze(board)
    else:
        scores = analyze_scores(board)
    return results_from_scores(scores, board.ply)


def best_moves(scores) -> list[int]:
    """スコア最大の列（同点はすべて）。"""
    valid = [s for s in scores if s is not None]
    m = max(valid)
    return [c for c, s in enumerate(scores) if s == m]
