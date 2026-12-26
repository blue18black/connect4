"""完全解析ソルバー・キャッシュ・αβ・arena のテスト。

ソルバーの正しさは、枝刈りなしの全探索（bruteforce.py）と小さい局面で突き合わせて確かめる。
"""
import random

import numpy as np
import pytest

from connect4 import FIRST, SECOND, Board
from connect4 import solver as S
from connect4.match import random_openings, run_match
from connect4.players import AlphaBetaPlayer, SolverPlayer, make_player
from connect4.solver.bruteforce import brute_analyze
from connect4.solver.cache import SolverCache, canonical


def make_positions(seed: int, empties: int, n: int, mix_ab: bool = True):
    """残り empties マスの、決着していない局面を n 個作る。

    ランダムな手だけだと早く決着する局面に偏るので、半分は浅い αβ 同士の手順で作る。
    """
    rng = random.Random(seed)
    ab = AlphaBetaPlayer(2, seed)
    out = []
    while len(out) < n:
        use_ab = mix_ab and len(out) % 2 == 1
        b = Board()
        while not b.is_game_over() and b.ply < 42 - empties:
            if use_ab and rng.random() < 0.8:
                b = b.play(ab.select_move(b))
            else:
                b = b.play(rng.choice(b.legal_moves()))
        if not b.is_game_over():
            out.append(b)
    return out


def brute(board):
    out = np.zeros(7, dtype=np.int64)
    brute_analyze(board.current, board.mask, out)
    return [None if v == -1000 else int(v) for v in out]


# ---------------------------------------------------------------- ソルバー vs 全探索
@pytest.mark.parametrize("empties,n", [(1, 20), (2, 20), (4, 40), (6, 40), (8, 40), (10, 40), (12, 40), (14, 30),
                                       (16, 12)])
def test_solver_matches_bruteforce(empties, n):
    for b in make_positions(empties * 31 + 7, empties, n):
        assert S.analyze_scores(b) == brute(b), b.moves_str()


def test_solve_is_max_of_analyze():
    for b in make_positions(3, 14, 40) + make_positions(4, 20, 20):
        scores = S.analyze_scores(b)
        assert S.solve(b) == max(s for s in scores if s is not None)
        # weak（勝敗だけ）でも符号は一致する
        assert S.solve(b, weak=True) == np.sign(S.solve(b))


def test_immediate_win_and_forced_loss():
    # 先手は列 1 に、後手は列 2 に縦 3 つ。先手番
    b = Board.from_moves("121212")
    r = S.analyze(b)
    assert r[0].outcome == 1 and r[0].plies == 1 and r[0].score == (43 - 6) // 2  # 即勝ち
    # 列 1・2 以外に打つと、後手が列 2 で縦 4 つ（2 手で負け）
    for c in range(2, 7):
        assert r[c].outcome == -1 and r[c].plies == 2 and r[c].score == -(42 - 6) // 2


def test_plies_to_end_matches_playout():
    """双方が最善（勝つ側は最短、負ける側は最長）を打つと、予告した手数ちょうどで決着する。"""
    for b in make_positions(11, 18, 30):
        res = S.analyze(b)
        best = max((x for x in res if x is not None), key=lambda x: x.score)
        predicted, outcome = best.plies, best.outcome
        mover = b.to_move
        cur, n = b, 0
        while not cur.is_game_over():
            s = S.analyze_scores(cur)
            cur = cur.play(S.best_moves(s)[0])
            n += 1
        assert n == predicted, b.moves_str()
        if outcome == 1:
            assert cur.winner == mover
        elif outcome == -1:
            assert cur.winner == 1 - mover
        else:
            assert cur.is_draw()


def test_game_over_raises():
    with pytest.raises(ValueError):
        S.analyze_scores(Board.from_moves("1212121"))


# ---------------------------------------------------------------- キャッシュ
def test_cache_roundtrip_and_mirror(tmp_path):
    cache = SolverCache(str(tmp_path / "c.sqlite"), max_ply=42)
    b = make_positions(5, 16, 1, mix_ab=False)[0]
    s = cache.analyze(b)
    assert cache.misses == 1 and len(cache) == 1
    assert cache.analyze(b) == s and cache.hits == 1
    # 左右反転した局面は同じ記録を使い、列の並びが反転して返る
    m = b.mirror()
    assert canonical(m.current, m.mask)[0] == canonical(b.current, b.mask)[0]
    assert cache.analyze(m) == s[::-1] and cache.hits == 2
    assert cache.analyze(m) == S.analyze_scores(m)
    cache.close()
    # 開き直しても残っている
    cache2 = SolverCache(str(tmp_path / "c.sqlite"))
    assert cache2.get(b) == s
    cache2.close()


def test_cache_derive_from_children(tmp_path):
    """子の局面の解析結果から計算した親のスコアが、親を直接解析した結果と一致する。"""
    cache = SolverCache(str(tmp_path / "c.sqlite"), max_ply=42)
    for b in make_positions(9, 18, 20):
        assert cache.derive(b) is None or all(b.is_winning_move(c) or b.play(c).is_draw()
                                               for c in b.legal_moves())
        for c in b.legal_moves():
            child = b.play(c)
            if not child.is_game_over():
                cache.put(child, S.analyze_scores(child))
        assert cache.derive(b) == S.analyze_scores(b), b.moves_str()
    cache.close()


def test_cache_only_stores_early_or_slow(tmp_path):
    cache = SolverCache(str(tmp_path / "c.sqlite"), max_ply=10, min_seconds=999)
    late = make_positions(6, 10, 1, mix_ab=False)[0]  # ply 32
    cache.analyze(late)
    assert len(cache) == 0
    cache.close()


# ---------------------------------------------------------------- αβ・ソルバーのプレイヤー
def test_alphabeta_takes_win_and_blocks():
    ab = AlphaBetaPlayer(4, seed=0)
    assert ab.select_move(Board.from_moves("121212")) == 0  # 縦 4 つで勝つ
    assert ab.select_move(Board.from_moves("12121")) == 0  # 後手番: 先手の列 1 の縦 3 つを止める


def test_solver_player_picks_among_best():
    b = make_positions(8, 20, 1)[0]
    s = S.analyze_scores(b)
    best = S.best_moves(s)
    p = SolverPlayer(use_cache=False, seed=0)
    picks = {p.select_move(b) for _ in range(50)}
    assert picks <= set(best)
    if len(best) > 1:
        assert len(picks) > 1  # 同価値の手はランダムに選ばれる


# ---------------------------------------------------------------- arena
def test_match_sides_balanced():
    r = run_match("ab:2", "random", games=20, opening_plies=2, seed=1)
    assert r.games == 20
    assert sum(r.as_first) == sum(r.as_second) == 10
    assert r.wins + r.draws + r.losses == 20
    assert r.score_rate > 0.8


def test_match_parallel_equals_serial_counts():
    r = run_match("ab:2", "ab:1", games=16, opening_plies=3, seed=2, workers=2)
    assert r.games == 16 and sum(r.as_first) == sum(r.as_second) == 8


def test_random_openings_distinct():
    ops = random_openings(30, 3, seed=0)
    assert len(ops) == 30 and len(set(ops)) == 30
    assert all(len(o) == 3 for o in ops)


def test_make_player():
    assert make_player("random").name == "random"
    assert make_player("ab:5").name == "ab:5"
    assert make_player("solver:nocache").name == "solver:nocache"
    with pytest.raises(ValueError):
        make_player("xxx")


def test_first_second_constants():
    assert (FIRST, SECOND) == (0, 1)
