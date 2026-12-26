"""ソルバーの解析結果のキャッシュ（SQLite）。

序盤の局面は 1 つ解析するのに数秒〜数分かかるので、各列のスコアを保存して使い回す。
- 左右反転した局面は同じものとして保存する（キーの小さい方を代表にし、スコアの列順を反転）
- 保存するのは「ply <= max_ply の局面」か「解析に min_seconds 以上かかった局面」だけ
  （終盤は解析が一瞬なので、保存するとファイルが大きくなるだけ）
- 複数プロセスから同時に使えるよう WAL モードで開く
"""
from __future__ import annotations

import os
import sqlite3
import time

from .. import bitboard as bb
from ..bitboard import WIDTH

DEFAULT_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "data", "cache", "solver.sqlite")
_NONE = 127  # 打てない列


def _encode(scores) -> bytes:
    return bytes((_NONE if s is None else s) & 0xFF for s in scores)


def _decode(blob: bytes) -> list[int | None]:
    return [None if v == _NONE else (v - 256 if v > 127 else v) for v in blob]


def canonical(current: int, mask: int) -> tuple[int, bool]:
    """(代表キー, 反転したか)。左右反転した局面と同じキーになる。"""
    k = int(bb.key(current, mask))
    km = int(bb.key(bb.mirror(current), bb.mirror(mask)))
    return (km, True) if km < k else (k, False)


class SolverCache:
    def __init__(self, path: str = DEFAULT_PATH, max_ply: int = 16, min_seconds: float = 0.05):
        self.path = os.path.abspath(path)
        self.max_ply = max_ply
        self.min_seconds = min_seconds
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self.db = sqlite3.connect(self.path, timeout=60)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("CREATE TABLE IF NOT EXISTS scores (key INTEGER PRIMARY KEY, ply INTEGER, s BLOB)")
        self.db.commit()
        self.hits = 0
        self.misses = 0

    def get(self, board) -> list[int | None] | None:
        k, flipped = canonical(board.current, board.mask)
        row = self.db.execute("SELECT s FROM scores WHERE key=?", (k,)).fetchone()
        if row is None:
            return None
        s = _decode(row[0])
        return s[::-1] if flipped else s

    def put(self, board, scores) -> None:
        assert len(scores) == WIDTH
        k, flipped = canonical(board.current, board.mask)
        s = list(scores)[::-1] if flipped else list(scores)
        self.db.execute("INSERT OR REPLACE INTO scores VALUES (?, ?, ?)", (k, board.ply, _encode(s)))
        self.db.commit()

    def analyze(self, board) -> list[int | None]:
        """キャッシュにあればそれを、無ければソルバーで解析して（条件を満たせば）保存する。"""
        from . import analyze_scores

        s = self.get(board)
        if s is not None:
            self.hits += 1
            return s
        self.misses += 1
        t = time.perf_counter()
        s = analyze_scores(board)
        if board.ply <= self.max_ply or time.perf_counter() - t >= self.min_seconds:
            self.put(board, s)
        return s

    def derive(self, board) -> list[int | None] | None:
        """子の局面のキャッシュから board の各列のスコアを計算する（子が 1 つでも未解析なら None）。

        ある手のスコア = 即勝ちなら (43 - 石数) / 2、引き分けで盤が埋まるなら 0、
        それ以外は −(子の局面の最大スコア)。
        """
        out = []
        for c in range(WIDTH):
            if not board.can_play(c):
                out.append(None)
            elif board.is_winning_move(c):
                out.append((bb.N_CELLS + 1 - board.ply) // 2)
            else:
                child = board.play(c)
                if child.is_draw():
                    out.append(0)
                    continue
                cs = self.get(child)
                if cs is None:
                    return None
                out.append(-max(s for s in cs if s is not None))
        return out

    def __len__(self) -> int:
        return self.db.execute("SELECT COUNT(*) FROM scores").fetchone()[0]

    def close(self) -> None:
        self.db.close()
