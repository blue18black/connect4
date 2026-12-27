"""multiprocessing のワーカープロセスで実行するタスク（自己対局・対戦）。オセロ版から流用・改造。

ワーカーは学習ループの間ずっと生かしておき、モデルはファイルパスで受け取ってキャッシュする
（チェックポイントはイテレーションごとに別ファイルなので、パスが同じなら中身も同じ）。
Windows の spawn 方式で動くよう、すべてモジュールのトップレベル関数にしている。
"""
from __future__ import annotations

import os
import time
from collections import OrderedDict

import numpy as np

_device = None
_evaluators: "OrderedDict[str, object]" = OrderedDict()
_classic_players: dict = {}


def init_worker(device: str, cpu_threads: int = 1) -> None:
    """Pool の initializer: デバイス設定と CPU スレッド数の制限（過剰並列を防ぐ）。"""
    global _device
    import signal

    import torch

    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C は親プロセスだけが処理する
    torch.set_num_threads(cpu_threads)
    from .network import resolve_device

    _device = resolve_device(device)


def get_evaluator(path: str, seed=None):
    """モデルを読み込んで Evaluator を返す（直近 3 つまでキャッシュ）。"""
    from .network import Evaluator, load_model

    if path in _evaluators:
        _evaluators.move_to_end(path)
        return _evaluators[path]
    ev = Evaluator(load_model(path, _device), _device, seed=seed)
    _evaluators[path] = ev
    while len(_evaluators) > 3:
        _evaluators.popitem(last=False)
    return ev


def _agent(key: str, m: dict, **kw):
    from .games import MCTSAgent

    return MCTSAgent(key, simulations=m["simulations"], c_puct=m["c_puct"], fpu_reduction=m["fpu_reduction"],
                     dirichlet_alpha=m["dirichlet_alpha"], dirichlet_eps=m["dirichlet_eps"], **kw)


def selfplay_task(args):
    """自己対局 n_games 局。戻り値: (cur, mask, pi, z, 統計 dict)。"""
    from .games import outcome_targets, run_games

    model_path, mcts_cfg, n_games, concurrent, temperature_moves, seed, fresh_sims, *rest = args
    value_decay = rest[0] if rest else 0.0  # 決着までの手数で価値の目標を変える（改善案 B、0 なら通常）
    t = time.perf_counter()
    ev = get_evaluator(model_path, seed)
    n0 = ev.n_evals
    agent = _agent("m", mcts_cfg, add_noise=True, temperature_moves=temperature_moves, record=True,
                   fresh_sims=fresh_sims)
    results = run_games(lambda i: (agent, agent, (), i), n_games, {"m": ev}, concurrent, seed)
    parts = [outcome_targets(r, value_decay) for r in results]
    cur, mask, pi, z = (np.concatenate([p[k] for p in parts]) for k in range(4))
    winners = [r.winner for r in results]
    stats = {
        "games": len(results),
        "plies": int(sum(r.plies for r in results)),
        "first_wins": winners.count(0),
        "second_wins": winners.count(1),
        "draws": winners.count(None),
        "evals": ev.n_evals - n0,
        "seconds": time.perf_counter() - t,
        "pid": os.getpid(),
    }
    return cur, mask, pi, z, stats


def match_task(args):
    """モデル A と相手（'az:<path>' または 'ab:4' などのプレイヤー指定）の対戦。

    openings の各序盤で先後を入れ替えて 2 局ずつ打ち、A 視点の結果（+1/0/-1）と A が先手だったかのリストを返す。
    """
    from ..players import make_player
    from .games import run_games

    path_a, opponent, openings, sims, mcts_cfg, concurrent, seed = args
    evaluators = {"a": get_evaluator(path_a, seed)}
    agent_a = _agent("a", mcts_cfg | {"simulations": sims})
    if opponent.startswith("az:"):
        evaluators["b"] = get_evaluator(opponent[3:], seed)
        agent_b = _agent("b", mcts_cfg | {"simulations": sims})
    else:
        if opponent not in _classic_players:
            _classic_players[opponent] = make_player(opponent, seed)
        agent_b = _classic_players[opponent]

    def make(i):
        op = openings[i // 2]
        a_first = i % 2 == 0
        return (agent_a, agent_b, op, a_first) if a_first else (agent_b, agent_a, op, a_first)

    results = run_games(make, 2 * len(openings), evaluators, concurrent, seed)
    out = []
    for r in results:
        a_side = 0 if r.tag else 1
        out.append((0 if r.winner is None else (1 if r.winner == a_side else -1), bool(r.tag)))
    return out


def run_model_match(pool, workers: int, path_a: str, opponent: str, games: int, sims: int, opening_plies: int,
                    mcts_cfg: dict, concurrent: int, seed: int):
    """モデル path_a と opponent の対戦を pool のワーカーに分配し、A 視点の MatchResult を返す。"""
    from ..match import MatchResult, random_openings

    openings = random_openings((games + 1) // 2, opening_plies, seed)
    # 細かく分けると推論バッチが小さくなり GPU を奪い合うだけなので、1 タスク 16 ペア（32 局）以上にまとめる
    w = min(workers, max(1, len(openings) // 16))
    futs = [pool.submit(match_task, (path_a, opponent, openings[i::w], sims, mcts_cfg, concurrent, seed + i))
            for i in range(w)]
    res = MatchResult("az:" + path_a, opponent)
    for f in futs:
        for r, a_first in f.result():
            idx = {1: 0, 0: 1, -1: 2}[r]
            res.wins += r == 1
            res.draws += r == 0
            res.losses += r == -1
            (res.as_first if a_first else res.as_second)[idx] += 1
    return res
