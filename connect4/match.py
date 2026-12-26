"""AI 同士の対局と、N 局の対戦（勝率・Elo 差の集計）。

公平にするため、序盤局面ごとに A 先手・B 先手を 1 局ずつ打つ（先手・後手が必ず同数になる）。
序盤局面は opening_plies 手をランダムに打って作る（決定的な AI 同士が毎回同じ棋譜になるのを防ぐ）。
opening_plies=0 なら全局が初期局面から始まる。
"""
from __future__ import annotations

import math
import multiprocessing as mp
import random
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field

from .board import FIRST, Board
from .players import Player, make_player


@dataclass
class GameRecord:
    moves: str  # 棋譜（1..7）。序盤のランダム手順を含む
    opening_plies: int
    winner: int | None  # FIRST / SECOND / None（引き分け）
    time_first: float  # 先手の思考時間合計 [秒]
    time_second: float


def play_game(first: Player, second: Player, opening=(), seed: int | None = None) -> GameRecord:
    """1 局打つ。opening（0..6 の列）の手順を打った局面から開始する。"""
    first.reset(seed)
    second.reset(None if seed is None else seed + 1)
    b = Board.from_moves(list(opening))
    t = [0.0, 0.0]
    while not b.is_game_over():
        player = first if b.to_move == FIRST else second
        t0 = time.perf_counter()
        col = player.select_move(b)
        t[b.to_move] += time.perf_counter() - t0
        b = b.play(col)  # 打てない手なら ValueError
    return GameRecord(b.moves_str(), len(opening), b.winner, t[0], t[1])


def random_openings(n: int, plies: int, seed: int) -> list[tuple[int, ...]]:
    """重複しないランダムな序盤手順を n 個作る（決着がつくものは除く。足りなければ重複を許す）。"""
    rng = random.Random(seed)
    seen: set = set()
    out = []
    for _ in range(n * 50):
        if len(out) >= n:
            break
        b = Board()
        for _ in range(plies):
            b = b.play(rng.choice(b.legal_moves()))
            if b.is_game_over():
                break
        if b.is_game_over() or b.key in seen:
            continue
        seen.add(b.key)
        out.append(b.history)
    base = out or [()]
    while len(out) < n:  # 異なる序盤が足りない（opening_plies が小さい）ときは繰り返して使う
        out.append(base[len(out) % len(base)])
    return out


@dataclass
class MatchResult:
    spec_a: str
    spec_b: str
    wins: int = 0  # A から見た勝ち数
    draws: int = 0
    losses: int = 0
    # A が先手のとき / 後手のときの内訳 [勝, 分, 敗]
    as_first: list = field(default_factory=lambda: [0, 0, 0])
    as_second: list = field(default_factory=lambda: [0, 0, 0])
    time_a: float = 0.0
    time_b: float = 0.0
    games_log: list = field(default_factory=list)

    @property
    def games(self) -> int:
        return self.wins + self.draws + self.losses

    @property
    def score_rate(self) -> float:
        return (self.wins + 0.5 * self.draws) / self.games if self.games else 0.0

    @property
    def elo_diff(self) -> float:
        """勝率から求めた Elo 差（A − B）。全勝・全敗は ±800 で打ち切る。"""
        s = min(max(self.score_rate, 1e-3), 1 - 1e-3)
        return max(-800.0, min(800.0, -400 * math.log10(1 / s - 1)))

    def add(self, rec: GameRecord, a_first: bool) -> None:
        a_side = FIRST if a_first else 1 - FIRST
        idx = 1 if rec.winner is None else (0 if rec.winner == a_side else 2)  # 0 勝 / 1 分 / 2 敗
        if idx == 0:
            self.wins += 1
        elif idx == 1:
            self.draws += 1
        else:
            self.losses += 1
        (self.as_first if a_first else self.as_second)[idx] += 1
        ta, tb = (rec.time_first, rec.time_second) if a_first else (rec.time_second, rec.time_first)
        self.time_a += ta
        self.time_b += tb
        self.games_log.append({"a_first": a_first, **asdict(rec)})

    def summary(self) -> str:
        f, s = self.as_first, self.as_second
        return (f"{self.spec_a} vs {self.spec_b}: {self.games} 局  {self.wins}勝 {self.draws}分 {self.losses}敗  "
                f"勝率 {self.score_rate:.1%}  Elo差 {self.elo_diff:+.0f}\n"
                f"  A 先手: {f[0]}勝 {f[1]}分 {f[2]}敗 / A 後手: {s[0]}勝 {s[1]}分 {s[2]}敗\n"
                f"  思考時間 A {self.time_a / max(1, self.games):.3f}s/局  B {self.time_b / max(1, self.games):.3f}s/局")

    def to_dict(self) -> dict:
        return {"a": self.spec_a, "b": self.spec_b, "games": self.games, "wins": self.wins, "draws": self.draws,
                "losses": self.losses, "score_rate": self.score_rate, "elo_diff": self.elo_diff,
                "as_first": self.as_first, "as_second": self.as_second}


def _play_pairs(args):
    """ワーカーで実行: 各序盤について A 先手・B 先手の 2 局を打つ。"""
    spec_a, spec_b, openings, seed = args
    a = make_player(spec_a, seed)
    b = make_player(spec_b, seed + 7)
    out = []
    for i, op in enumerate(openings):
        s = seed * 1000 + 2 * i
        out.append((play_game(a, b, op, s), True))
        out.append((play_game(b, a, op, s + 1), False))
    return out


def run_match(spec_a: str, spec_b: str, games: int, opening_plies: int = 2, seed: int = 0,
              workers: int = 1) -> MatchResult:
    """A と B を games 局（奇数なら切り上げ）対戦させる。workers > 1 ならプロセス並列。"""
    pairs = (games + 1) // 2
    openings = random_openings(pairs, opening_plies, seed)
    res = MatchResult(spec_a, spec_b)
    if workers <= 1:
        chunks = [(spec_a, spec_b, openings, seed)]
        results = [_play_pairs(c) for c in chunks]
    else:
        w = min(workers, pairs)
        chunks = [(spec_a, spec_b, openings[i::w], seed + 101 * i) for i in range(w)]
        with ProcessPoolExecutor(w, mp_context=mp.get_context("spawn")) as pool:
            results = list(pool.map(_play_pairs, chunks))
    for part in results:
        for rec, a_first in part:
            res.add(rec, a_first)
    return res
