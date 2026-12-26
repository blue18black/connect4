"""複数局を同時に進め、MCTS の葉をまとめてバッチ推論する対局ランナー（オセロ版から流用・改造）。

自己対局（学習データ生成）にも、新旧モデルの対戦・αβ との評価対戦にも使う。
各局の手番側エージェントは
  - MCTSAgent: NN + MCTS（evaluator_key で使う Evaluator を指定）
  - Player    : 通常のプレイヤー（αβ など。その場で手を返す）
のどちらか。学習データは自己対局の MCTS の結果だけから作る（ソルバーは使わない）。
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field

import numpy as np

from ..board import Board
from .mcts import MCTS


@dataclass(eq=False)
class MCTSAgent:
    evaluator_key: str
    simulations: int = 200
    c_puct: float = 1.5
    fpu_reduction: float = 0.25
    add_noise: bool = False
    dirichlet_alpha: float = 1.0
    dirichlet_eps: float = 0.25
    temperature_moves: int = 0  # この手数（通算 ply）までは訪問回数に比例して確率的に選ぶ
    fresh_sims: bool = False  # True なら、再利用した木の訪問回数とは別に毎手 simulations 回を新たに探索する
    record: bool = False  # 学習データとして (局面, 方策) を記録するか


@dataclass
class GameResult:
    tag: object  # 呼び出し側が付けた識別子
    winner: int | None  # FIRST / SECOND / None（引き分け）
    plies: int
    moves: str  # 棋譜（1..7）
    # 学習データ: (current, mask, 方策7, 手番) のリスト。勝敗は outcome_targets で付ける
    samples: list = field(default_factory=list)


class _Game:
    def __init__(self, first, second, opening, tag, rng):
        self.agents = (first, second)
        self.board = Board.from_moves(list(opening))
        self.tag = tag
        self.rng = rng
        self.trees: dict[int, MCTS] = {}  # id(agent) -> 木（自己対局なら両者で 1 本を共有）
        self.samples = []
        self.goal = None  # 今の手番の探索を打ち切る根の訪問回数

    def tree_for(self, agent: MCTSAgent) -> MCTS:
        t = self.trees.get(id(agent))
        if t is None:
            b = self.board
            t = MCTS(b.current, b.mask, agent.c_puct, agent.fpu_reduction,
                     agent.add_noise, agent.dirichlet_alpha, agent.dirichlet_eps, self.rng)
            self.trees[id(agent)] = t
        return t

    def play(self, col: int) -> None:
        self.board = self.board.play(col)
        self.goal = None
        for t in self.trees.values():
            t.advance(col)


def run_games(make_game, n_games: int, evaluators: dict, concurrent: int = 64, seed=None, on_finish=None):
    """n_games 局を最大 concurrent 局同時に打ち、GameResult のリストを返す。

    make_game(i) -> (先手エージェント, 後手エージェント, 序盤手順(0..6 の列), tag)
    evaluators: evaluator_key -> Evaluator
    """
    rng = np.random.default_rng(seed)
    pending = deque(range(n_games))
    active: list[_Game] = []
    results = []

    while active or pending:
        while pending and len(active) < concurrent:
            first, second, opening, tag = make_game(pending.popleft())
            active.append(_Game(first, second, opening, tag, rng))

        requests = defaultdict(list)  # evaluator_key -> [(木, 葉)]
        still = []
        for g in active:
            finished = False
            while True:
                b = g.board
                if b.is_game_over():
                    finished = True
                    break
                agent = g.agents[b.to_move]
                if not isinstance(agent, MCTSAgent):
                    g.play(agent.select_move(b))
                    continue
                legal = b.legal_moves()
                if len(legal) == 1:  # 一手しかないなら探索しない（学習データにも入れない）
                    g.play(legal[0])
                    continue
                tree = g.tree_for(agent)
                if g.goal is None:
                    g.goal = agent.simulations + (tree.root.visits if agent.fresh_sims else 0)
                if tree.root.visits >= g.goal:
                    if agent.record:
                        g.samples.append((b.current, b.mask, tree.policy(), b.to_move))
                    temp = 1.0 if b.ply < agent.temperature_moves else 0.0
                    g.play(tree.choose_move(temp))
                    continue
                leaf = tree.select_leaf()
                if leaf is None:  # 終局ノードに当たった（内部でバックアップ済み）
                    continue
                requests[agent.evaluator_key].append((tree, leaf))
                break
            if finished:
                b = g.board
                r = GameResult(g.tag, b.winner, b.ply, b.moves_str(), g.samples)
                results.append(r)
                if on_finish:
                    on_finish(r)
            else:
                still.append(g)
        active = still

        for key, reqs in requests.items():
            curs = np.fromiter((leaf.cur for _, leaf in reqs), dtype=np.uint64, count=len(reqs))
            masks = np.fromiter((leaf.mask for _, leaf in reqs), dtype=np.uint64, count=len(reqs))
            pri, val = evaluators[key].evaluate(curs, masks)
            for (tree, leaf), p, v in zip(reqs, pri, val):
                tree.expand_backup(leaf, p, v)
    return results


def outcome_targets(result: GameResult):
    """GameResult の samples に勝敗（各局面の手番視点 +1/0/-1）を付けて配列化。"""
    n = len(result.samples)
    cur = np.empty(n, dtype=np.uint64)
    mask = np.empty(n, dtype=np.uint64)
    pi = np.empty((n, 7), dtype=np.float32)
    z = np.empty(n, dtype=np.float32)
    for i, (c, m, pol, side) in enumerate(result.samples):
        cur[i], mask[i], pi[i] = c, m, pol
        z[i] = 0.0 if result.winner is None else (1.0 if result.winner == side else -1.0)
    return cur, mask, pi, z

