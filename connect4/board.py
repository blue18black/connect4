"""Python から使う Board クラス（棋譜の入出力・表示・終局判定）。

- 列は内部では 0..6（左から）。棋譜文字列は Pons の形式に合わせて 1..7 の数字を並べる（例 "4453"）
- 先手 = FIRST(0, 表示 X)、後手 = SECOND(1, 表示 O)
- Board はイミュータブル。board.play(col) が新しい盤面を返す
"""
from __future__ import annotations

from . import bitboard as bb
from .bitboard import H1, HEIGHT, WIDTH

FIRST, SECOND = 0, 1
SYMBOLS = ("X", "O")


class Board:
    __slots__ = ("current", "mask", "winner", "history")

    def __init__(self, current: int = 0, mask: int = 0, winner: int | None = None, history: tuple = ()):
        self.current = int(current)  # 手番側の石
        self.mask = int(mask)  # すべての石
        self.winner = winner  # FIRST / SECOND / None（未決着または引き分け）
        self.history = history  # 初手からの着手列（0..6）。不明なら空

    # ---------------------------------------------------------------- 生成
    @classmethod
    def from_moves(cls, moves) -> Board:
        """棋譜から盤面を作る。文字列なら 1..7 の数字列、それ以外は 0..6 の整数列。"""
        cols = [int(ch) - 1 for ch in moves] if isinstance(moves, str) else list(moves)
        b = cls()
        for c in cols:
            b = b.play(c)
        return b

    @classmethod
    def from_bits(cls, current: int, mask: int) -> Board:
        """(current, mask) から盤面を作る（着手列は不明。勝敗は盤面から判定する）。"""
        b = cls(current, mask)
        if bb.last_mover_won(current, mask):
            b.winner = (b.ply - 1) % 2
        return b

    # ---------------------------------------------------------------- 状態
    @property
    def ply(self) -> int:
        """これまでに打たれた石の数。"""
        return bb.popcount(self.mask)

    @property
    def to_move(self) -> int:
        """手番（FIRST / SECOND）。"""
        return self.ply % 2

    @property
    def key(self) -> int:
        return bb.key(self.current, self.mask)

    def is_draw(self) -> bool:
        return self.winner is None and bb.is_full(self.mask)

    def is_game_over(self) -> bool:
        return self.winner is not None or bb.is_full(self.mask)

    def can_play(self, col: int) -> bool:
        return 0 <= col < WIDTH and not self.is_game_over() and bb.can_play(self.mask, col)

    def legal_moves(self) -> list[int]:
        """打てる列のリスト（終局なら空）。"""
        if self.is_game_over():
            return []
        m = bb.legal_columns(self.mask)
        return [c for c in range(WIDTH) if m >> c & 1]

    def is_winning_move(self, col: int) -> bool:
        return self.can_play(col) and bb.is_winning_move(self.current, self.mask, col)

    def stones(self, player: int) -> int:
        """player（FIRST / SECOND）の石のビットボード。"""
        return self.current if player == self.to_move else self.current ^ self.mask

    def cell(self, col: int, row: int) -> int | None:
        """(列, 段) の石の持ち主。空なら None。row 0 が最下段。"""
        bit = 1 << (col * H1 + row)
        if not self.mask & bit:
            return None
        return self.to_move if self.current & bit else 1 - self.to_move

    def height(self, col: int) -> int:
        """列 col に積まれている石の数。"""
        return bin(self.mask & int(bb.column_mask(col))).count("1")

    # ---------------------------------------------------------------- 着手
    def play(self, col: int) -> Board:
        """列 col に打った盤面を返す。打てない手なら ValueError。"""
        if self.is_game_over():
            raise ValueError("終局した盤面には打てません")
        if not (0 <= col < WIDTH) or not bb.can_play(self.mask, col):
            raise ValueError(f"列 {col} には打てません")
        win = bb.is_winning_move(self.current, self.mask, col)
        nc, nm = bb.play(self.current, self.mask, col)
        return Board(nc, nm, self.to_move if win else None, self.history + (col,))

    def mirror(self) -> Board:
        """左右反転した盤面。"""
        hist = tuple(WIDTH - 1 - c for c in self.history)
        return Board(bb.mirror(self.current), bb.mirror(self.mask), self.winner, hist)

    # ---------------------------------------------------------------- 入出力
    def moves_str(self) -> str:
        """棋譜文字列（1..7 の数字列）。"""
        return "".join(str(c + 1) for c in self.history)

    def __str__(self) -> str:
        rows = []
        for r in range(HEIGHT - 1, -1, -1):
            cells = []
            for c in range(WIDTH):
                v = self.cell(c, r)
                cells.append("." if v is None else SYMBOLS[v])
            rows.append(" ".join(cells))
        rows.append(" ".join(str(c + 1) for c in range(WIDTH)))
        if self.winner is not None:
            rows.append(f"{SYMBOLS[self.winner]} の勝ち")
        elif self.is_draw():
            rows.append("引き分け")
        else:
            rows.append(f"手番: {SYMBOLS[self.to_move]}（{self.ply} 手目まで）")
        return "\n".join(rows)

    def __repr__(self) -> str:
        return f"Board({self.moves_str()!r})" if self.history or not self.mask else \
            f"Board.from_bits({self.current:#x}, {self.mask:#x})"

    def __eq__(self, other) -> bool:
        return isinstance(other, Board) and (self.current, self.mask) == (other.current, other.mask)

    def __hash__(self) -> int:
        return hash(self.key)
