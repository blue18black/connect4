"""盤面エンジンの単体テスト。

素朴な 2 次元配列の参照実装とビットボード実装を突き合わせるほか、
全方向の勝利・列をまたぐ誤判定・満杯の列・引き分け・局面数（perft）を検証する。
"""
import random

import pytest

from connect4 import FIRST, SECOND, Board
from connect4 import bitboard as bb
from connect4.bitboard import H1, HEIGHT, WIDTH

DIRS = [(1, 0), (0, 1), (1, 1), (1, -1)]  # (dc, dr): 横, 縦, 右上がり, 右下がり


def bit(c: int, r: int) -> int:
    return 1 << (c * H1 + r)


def all_lines():
    """盤上の 4 つ並びのマスの組をすべて列挙する（参照用）。"""
    lines = []
    for c in range(WIDTH):
        for r in range(HEIGHT):
            for dc, dr in DIRS:
                cells = [(c + i * dc, r + i * dr) for i in range(4)]
                if all(0 <= x < WIDTH and 0 <= y < HEIGHT for x, y in cells):
                    lines.append(cells)
    return lines


LINES = all_lines()


# ---------------------------------------------------------------- 参照実装（遅いが自明に正しい）
class RefGame:
    """grid[c] = その列に積まれた石の持ち主（下から順）。"""

    def __init__(self):
        self.grid = [[] for _ in range(WIDTH)]
        self.turn = FIRST
        self.winner = None

    def legal(self):
        if self.winner is not None or all(len(g) == HEIGHT for g in self.grid):
            return []
        return [c for c in range(WIDTH) if len(self.grid[c]) < HEIGHT]

    def owner(self, c, r):
        return self.grid[c][r] if r < len(self.grid[c]) else None

    def wins_if(self, col):
        """手番側が col に打ったら 4 つ並ぶか。"""
        r0 = len(self.grid[col])
        for dc, dr in DIRS:
            n = 1
            for s in (1, -1):
                c, r = col + s * dc, r0 + s * dr
                while 0 <= c < WIDTH and 0 <= r < HEIGHT and self.owner(c, r) == self.turn:
                    n += 1
                    c, r = c + s * dc, r + s * dr
            if n >= 4:
                return True
        return False

    def play(self, col):
        if self.wins_if(col):
            self.winner = self.turn
        self.grid[col].append(self.turn)
        self.turn = 1 - self.turn


def assert_same(board: Board, ref: RefGame):
    for c in range(WIDTH):
        for r in range(HEIGHT):
            assert board.cell(c, r) == ref.owner(c, r), (board.moves_str(), c, r)
    assert board.to_move == ref.turn
    assert board.winner == ref.winner
    assert board.legal_moves() == ref.legal()


# ---------------------------------------------------------------- 勝利判定
def test_line_count():
    # 横 24 + 縦 21 + 斜め 12×2 = 69 通り
    assert len(LINES) == 69


@pytest.mark.parametrize("cells", LINES, ids=lambda cs: f"{cs[0]}->{cs[3]}")
def test_every_line_wins(cells):
    """全方向・全位置の 4 つ並びを勝ちと判定し、3 つでは勝ちにしない。"""
    pos = sum(bit(c, r) for c, r in cells)
    assert bb.alignment(pos)
    for drop in cells:
        assert not bb.alignment(pos - bit(*drop))


def test_sentinel_makes_every_bit_progression_geometric():
    """番兵があるので、有効マスだけでビット等間隔に 4 つ並ぶ組は必ず盤上でも一直線。"""
    geometric = {frozenset(c * H1 + r for c, r in cells) for cells in LINES}
    valid = {c * H1 + r for c in range(WIDTH) for r in range(HEIGHT)}
    n = 0
    for start in valid:
        for step in (1, H1 - 1, H1, H1 + 1):
            idx = [start + i * step for i in range(4)]
            if all(i in valid for i in idx):
                assert frozenset(idx) in geometric, idx
                assert bb.alignment(sum(1 << i for i in idx))
                n += 1
    assert n == 69


def test_no_wraparound_false_positive():
    """番兵が無い配置（1 列 6 ビット）なら等間隔に並んでしまう、列またぎの組をすべて試す。

    例: 列 0 の上 3 マス + 列 1 の最下段（縦の回り込み）、斜めの列またぎなど。
    本物の盤にその 4 マスを置いても勝ちと判定しないことを確かめる。
    """
    geometric = {frozenset(cells) for cells in LINES}
    n_fake = 0
    for start in range(WIDTH * HEIGHT):
        for step in (1, HEIGHT - 1, HEIGHT, HEIGHT + 1):  # 番兵なしの縦・斜め・横
            idx = [start + i * step for i in range(4)]
            if idx[-1] >= WIDTH * HEIGHT:
                continue
            cells = [divmod(i, HEIGHT) for i in idx]  # (列, 段)
            if frozenset(cells) in geometric:
                continue
            pos = sum(bit(c, r) for c, r in cells)
            assert not bb.alignment(pos), cells
            n_fake += 1
    assert n_fake == 42  # 列またぎになる組の総数（縦・斜め・横の回り込み）。すべて検査されたこと


def test_random_stone_sets_match_reference():
    """ランダムな石の集合 10 万通りで、4 つ並びの有無を参照実装（全ライン走査）と比較。"""
    rng = random.Random(1)
    line_bits = [sum(bit(c, r) for c, r in cells) for cells in LINES]
    for _ in range(100_000):
        pos = 0
        density = rng.random()
        for c in range(WIDTH):
            for r in range(HEIGHT):
                if rng.random() < density:
                    pos |= bit(c, r)
        expected = any(pos & lb == lb for lb in line_bits)
        assert bb.alignment(pos) == expected


def test_dense_board_without_line():
    """4 つ並びの無い市松的な配置（列ごとに 2 段ずつ交互）で誤判定しない。"""
    # 各列: 下から A A B B A A、列ごとに A/B を入れ替える → どの方向にも 4 つ並ばない
    pos = 0
    for c in range(WIDTH):
        for r in range(HEIGHT):
            if ((r // 2) + c) % 2 == 0:
                pos |= bit(c, r)
    full = int(bb.BOARD_MASK)
    assert not bb.alignment(pos)
    assert not bb.alignment(full ^ pos)


# ---------------------------------------------------------------- ランダム対局で参照実装と突き合わせ
def test_random_games_match_reference():
    rng = random.Random(0)
    for _ in range(3000):
        b, ref = Board(), RefGame()
        assert_same(b, ref)
        while ref.legal():
            for c in ref.legal():
                assert b.is_winning_move(c) == ref.wins_if(c)
            col = rng.choice(ref.legal())
            b = b.play(col)
            ref.play(col)
            assert_same(b, ref)
        assert b.is_game_over()
        assert b.is_draw() == (ref.winner is None)
        assert b.current & ~b.mask == 0
        assert b.mask & ~int(bb.BOARD_MASK) == 0  # 番兵に石が置かれていない


# ---------------------------------------------------------------- 満杯の列・引き分け
def test_full_column():
    b = Board()
    for _ in range(HEIGHT):  # 交互に積むので縦 4 つは並ばない
        assert b.can_play(3)
        b = b.play(3)
    assert b.height(3) == HEIGHT
    assert not b.can_play(3)
    assert 3 not in b.legal_moves()
    assert not bb.can_play(b.mask, 3)
    assert bb.legal_columns(b.mask) == 0b1110111
    with pytest.raises(ValueError):
        b.play(3)
    with pytest.raises(ValueError):
        b.play(7)
    with pytest.raises(ValueError):
        b.play(-1)


def find_draw_sequence(seed: int = 1):
    """勝負がつかないまま盤面を埋める手順を探す（深さ優先、勝ちになる手は避ける）。"""
    rng = random.Random(seed)

    def dfs(b: Board):
        if b.is_draw():
            return b
        cols = b.legal_moves()
        rng.shuffle(cols)
        for c in cols:
            if b.is_winning_move(c):
                continue
            nb = b.play(c)
            # 相手に即勝ちを残す手は避ける（探索を早く終わらせるための枝刈り）
            if any(nb.is_winning_move(x) for x in nb.legal_moves()):
                continue
            r = dfs(nb)
            if r is not None:
                return r
        return None

    return dfs(Board())


def test_draw():
    b = find_draw_sequence()
    assert b is not None and b.ply == 42
    assert b.is_draw() and b.is_game_over() and b.winner is None
    assert b.legal_moves() == []
    with pytest.raises(ValueError):
        b.play(0)
    # 同じ手順を参照実装で再生しても引き分け
    ref = RefGame()
    for c in b.history:
        ref.play(c)
    assert ref.winner is None and ref.legal() == []


def test_win_ends_game():
    # 先手が列 0 に縦 4 つ（後手は列 1）
    b = Board.from_moves("1212121")
    assert b.winner == FIRST and b.is_game_over() and not b.is_draw()
    assert b.legal_moves() == []
    with pytest.raises(ValueError):
        b.play(2)
    # 後手の横 4 つ: 先手は 7 列と 6 列に打ち、後手は最下段の 1..4 列
    b = Board.from_moves("71726364")
    assert b.winner == SECOND
    # 先手の斜め（右上がり）: 1a 2b 3c 4d
    b = Board.from_moves("12233434474")
    assert b.winner == FIRST
    assert all(b.cell(c, c) == FIRST for c in range(4))


# ---------------------------------------------------------------- 局面数（perft）
def test_distinct_positions():
    """初期局面から n 手後の異なる局面数（n = 0..6）。"""
    assert bb.count_distinct_positions(6) == [1, 7, 49, 238, 1120, 4263, 16422]


def test_distinct_positions_oeis():
    """n = 7..10 も OEIS A212693 の値と一致する。"""
    assert bb.count_distinct_positions(10)[7:] == [54859, 184275, 558186, 1662623]


def test_key_is_unique():
    """6 手後までの全局面で、(current, mask) が違えば key も違う。"""
    seen = {}
    frontier = [Board()]
    for _ in range(6):
        nxt = []
        for b in frontier:
            for c in b.legal_moves():
                nb = b.play(c)
                k = nb.key
                if k in seen:
                    assert seen[k] == (nb.current, nb.mask)
                else:
                    seen[k] = (nb.current, nb.mask)
                    nxt.append(nb)
        frontier = nxt
    assert len(frontier) == 16422


def test_perft_counts():
    # 6 手までは勝負がつかず列も埋まらないので 7^n
    for d in range(7):
        assert bb.perft(0, 0, d) == 7 ** d
    # 7 手目: 6 手とも同じ列に打った 7 通りでは、その列が満杯で打てない
    assert bb.perft(0, 0, 7) == 7 ** 7 - 7

    def ref_perft(ref_board: Board, d: int) -> int:
        if d == 0:
            return 1
        n = 0
        for c in ref_board.legal_moves():
            nb = ref_board.play(c)
            if d == 1:
                n += 1
            elif nb.winner is None:
                n += ref_perft(nb, d - 1)
        return n

    # 勝負がつく手順が出てくる深さで Board 版と比較
    start = Board.from_moves("444333")
    for d in range(1, 6):
        assert bb.perft(start.current, start.mask, d) == ref_perft(start, d)


# ---------------------------------------------------------------- 対称変換・入出力
def test_mirror():
    rng = random.Random(5)
    for _ in range(300):
        moves = []
        b = Board()
        for _ in range(rng.randint(0, 30)):
            if b.is_game_over():
                break
            c = rng.choice(b.legal_moves())
            moves.append(c)
            b = b.play(c)
        m = Board.from_moves([WIDTH - 1 - c for c in moves])
        assert b.mirror() == m
        assert b.mirror().mirror() == b
        assert m.winner == b.winner


def test_moves_string_roundtrip():
    b = Board.from_moves("4453")
    assert b.history == (3, 3, 4, 2)
    assert b.moves_str() == "4453"
    assert b.ply == 4 and b.to_move == FIRST
    assert b.cell(3, 0) == FIRST and b.cell(3, 1) == SECOND
    assert b.cell(4, 0) == FIRST and b.cell(2, 0) == SECOND
    text = str(b)
    assert text.splitlines()[-2] == "1 2 3 4 5 6 7"
    assert Board.from_bits(b.current, b.mask) == b


def test_from_bits_detects_winner():
    b = Board.from_moves("1212121")
    b2 = Board.from_bits(b.current, b.mask)
    assert b2.winner == FIRST
