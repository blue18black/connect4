"""フェーズ4（ソルバーを基準にした評価）のテスト。"""
import importlib.util
import os

import numpy as np
import pytest

from connect4 import Board, evalset
from connect4.az.mcts import search, search_batch
from connect4.az.network import UniformEvaluator
from connect4.players import SolverPlayer
from connect4.solver import analyze_scores
from connect4.solver.cache import SolverCache

# 終盤の途中局面（ここから先はソルバーが一瞬で解ける）
MID = "2552354651517435"


def _load_script(name):
    path = os.path.join(os.path.dirname(__file__), "..", "scripts", f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_judge():
    # 1 列目に打てば即勝ち（縦 4）。他の列は勝ちのまま／悪化のどちらか
    b = Board.from_moves("121212")
    s = analyze_scores(b)
    p = evalset.EvalPosition(b.moves_str(), b.ply, "opening", s)
    assert p.judge(0) == (True, True)  # 即勝ち = 最短の勝ち
    assert p.best == s[0]
    for c in range(1, 7):
        keep, exact = p.judge(c)
        assert exact is False
        assert keep == (s[c] > 0)
    assert p.critical == any(v is not None and v <= 0 for v in s)


def test_generate_and_roundtrip(tmp_path):
    cache = str(tmp_path / "c.sqlite")
    pos = evalset.generate(3, seed=5, workers=1, phases={"a": (20, 24), "b": (26, 30)},
                           cache_path=cache, start=MID)
    assert len(pos) == 6
    assert len({p.board.key for p in pos}) == 6
    for p in pos:
        lo, hi = {"a": (20, 24), "b": (26, 30)}[p.phase]
        assert lo <= p.ply <= hi
        assert p.moves.startswith(MID)
        assert not p.board.is_game_over()
        assert p.scores == analyze_scores(p.board)  # 保存したスコアはソルバーと一致
        assert evalset.is_informative(p.scores)
    # 同じシードなら同じ局面集
    again = evalset.generate(3, seed=5, workers=1, phases={"a": (20, 24), "b": (26, 30)},
                             cache_path=cache, start=MID)
    assert [p.moves for p in again] == [p.moves for p in pos]
    path = str(tmp_path / "e.jsonl")
    evalset.save(pos, path)
    assert [p.moves for p in evalset.load(path)] == [p.moves for p in pos]


def test_search_batch_matches_search():
    rng = np.random.default_rng(0)
    boards = []
    for _ in range(6):
        b = Board()
        for _ in range(int(rng.integers(0, 20))):
            if b.is_game_over():
                break
            b = b.play(int(rng.choice(b.legal_moves())))
        boards.append(b)
    ev = UniformEvaluator()
    trees = search_batch(ev, [(b.current, b.mask) for b in boards], 60)
    for b, t in zip(boards, trees):
        ref = search(UniformEvaluator(), b.current, b.mask, 60)
        n1, _ = t.child_stats()
        n2, _ = ref.child_stats()
        assert np.array_equal(n1, n2)
        if t.root.terminal is None:
            assert t.root.visits >= 60


def test_eval_solver_summarize():
    mod = _load_script("eval_solver")
    b = Board.from_moves("121212")
    p = evalset.EvalPosition(b.moves_str(), b.ply, "opening", analyze_scores(b))
    q_board = Board.from_moves(MID)
    q = evalset.EvalPosition(q_board.moves_str(), q_board.ply, "endgame", analyze_scores(q_board))
    best_q = int(np.argmax([-999 if s is None else s for s in q.scores]))
    summ = mod.summarize([p, q], [0, best_q])
    assert summ["all"]["exact"] == 1.0
    assert summ["opening"]["n"] == 1 and summ["endgame"]["n"] == 1


class _SolverAI:
    """vs_solver のテスト用: ソルバーの最善手を打つ AI。"""

    def __init__(self):
        self.p = SolverPlayer(use_cache=False, seed=0)
        self.last_value = 0.0

    def select_move(self, board):
        return self.p.select_move(board)


def test_vs_solver_play_one(tmp_path):
    mod = _load_script("vs_solver")
    mod._cache = SolverCache(str(tmp_path / "c.sqlite"))
    mod._ai = _SolverAI()
    b = Board.from_moves(MID)
    first_to_move = b.ply % 2 == 0
    best = max(s for s in analyze_scores(b) if s is not None)
    g = mod.play_one((1, 0, first_to_move, MID))
    assert all(m["keep"] and m["exact"] for m in g["ai_moves"])  # 最善手だけなら間違いなし
    assert g["result"] == evalset.sign(best)  # 双方最善なら結果はソルバーの判定どおり
    assert g["moves"].startswith(MID)
    assert Board.from_moves(g["moves"]).is_game_over()
