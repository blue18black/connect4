"""AlphaZero 部分のテスト（CPU でも動く。GPU があれば CUDA Graph も検証する）。"""
import os
import random

import numpy as np
import pytest
import torch

from connect4 import Board
from connect4.az.config import load_config
from connect4.az.encode import encode, flip_policy
from connect4.az.games import MCTSAgent, outcome_targets, run_games
from connect4.az.mcts import MCTS, search
from connect4.az.network import AZNet, Evaluator, UniformEvaluator, load_model, save_model
from connect4.az.replay_buffer import ReplayBuffer

ROOT = os.path.join(os.path.dirname(__file__), "..")


def positions(n, seed=0):
    """決着していない局面を n 個。"""
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        b = Board()
        for _ in range(rng.randint(0, 35)):
            if b.is_game_over():
                break
            b = b.play(rng.choice(b.legal_moves()))
        if not b.is_game_over():
            out.append(b)
    return out


def arrays(boards):
    return (np.array([b.current for b in boards], dtype=np.uint64),
            np.array([b.mask for b in boards], dtype=np.uint64))


# ---------------------------------------------------------------- 入力・左右反転
def test_encode_planes():
    boards = positions(50)
    planes, legal = encode(*arrays(boards))
    assert planes.shape == (50, 2, 6, 7)
    for b, p, lg in zip(boards, planes, legal):
        for c in range(7):
            for r in range(6):
                owner = b.cell(c, r)
                assert p[0, r, c] == (owner == b.to_move)
                assert p[1, r, c] == (owner is not None and owner != b.to_move)
        assert list(np.flatnonzero(lg)) == b.legal_moves()


def test_flip_matches_mirrored_board():
    boards = positions(50, seed=1)
    flipped, _ = encode(*arrays(boards), np.ones(50, dtype=np.bool_))
    mirrored, _ = encode(*arrays([b.mirror() for b in boards]))
    assert (flipped == mirrored).all()
    pi = np.random.default_rng(0).random((50, 7)).astype(np.float32)
    f = np.arange(50) % 2 == 0
    assert (flip_policy(flip_policy(pi, f), f) == pi).all()
    assert (flip_policy(pi, f)[0] == pi[0, ::-1]).all() and (flip_policy(pi, f)[1] == pi[1]).all()


# ---------------------------------------------------------------- ネットワーク
def test_evaluator_output():
    ev = Evaluator(AZNet(1, 8), "cpu")
    boards = positions(30, seed=2)
    pri, v = ev.evaluate(*arrays(boards))
    assert pri.shape == (30, 7) and v.shape == (30,)
    assert np.allclose(pri.sum(1), 1, atol=1e-5)
    for b, p in zip(boards, pri):
        for c in range(7):
            assert (p[c] > 0) == (c in b.legal_moves())
    assert (np.abs(v) <= 1).all()


def test_flip_is_consistent_in_evaluator():
    """反転して推論した結果を元の列に戻すと、反転した盤を普通に推論した結果と一致する。"""
    torch.manual_seed(0)
    net = AZNet(1, 8)
    ev = Evaluator(net, "cpu", random_flip=False)
    boards = positions(20, seed=3)
    pri_m, v_m = ev.evaluate(*arrays([b.mirror() for b in boards]))
    ev_f = Evaluator(net, "cpu", random_flip=True, seed=0)
    ev_f.rng = type("R", (), {"random": staticmethod(lambda n: np.zeros(n))})()  # 全局面を反転させる
    pri_f, v_f = ev_f.evaluate(*arrays(boards))
    assert np.allclose(pri_f, pri_m[:, ::-1], atol=1e-6) and np.allclose(v_f, v_m, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA なし")
def test_cuda_graph_matches_eager():
    torch.manual_seed(0)
    net = AZNet(2, 16)
    boards = positions(37, seed=4)
    a = Evaluator(net, "cuda", random_flip=False, cuda_graph=True, amp=False)
    b = Evaluator(net, "cuda", random_flip=False, cuda_graph=False, amp=False)
    pa, va = a.evaluate(*arrays(boards))
    pb, vb = b.evaluate(*arrays(boards))
    assert np.allclose(pa, pb, atol=1e-5) and np.allclose(va, vb, atol=1e-5)


def test_save_load_roundtrip(tmp_path):
    net = AZNet(2, 16)
    p = tmp_path / "m.pt"
    save_model(net, str(p), iteration=3)
    net2 = load_model(str(p))
    x = torch.rand(4, 2, 6, 7)
    net.eval()
    with torch.no_grad():
        assert torch.allclose(net(x)[0], net2(x)[0]) and torch.allclose(net(x)[1], net2(x)[1])


# ---------------------------------------------------------------- MCTS
def test_mcts_takes_immediate_win():
    b = Board.from_moves("121212")  # 先手は列 1 で縦 4 つ
    tree = search(UniformEvaluator(), b.current, b.mask, 200)
    assert tree.choose_move() == 0
    assert tree.root_value() > 0.5


def test_mcts_blocks_immediate_loss():
    b = Board.from_moves("12121")  # 後手番。先手の列 1 の縦 3 つを止めるしかない
    tree = search(UniformEvaluator(), b.current, b.mask, 400)
    assert tree.choose_move() == 0


def test_mcts_terminal_root():
    b = Board.from_moves("1212121")  # 決着済み
    tree = MCTS(b.current, b.mask)
    assert tree.root.terminal == -1.0
    assert tree.select_leaf() is None


def test_mcts_tree_reuse():
    b = Board()
    tree = search(UniformEvaluator(), b.current, b.mask, 100)
    n, _ = tree.child_stats()
    best = tree.choose_move()
    tree.advance(best)
    assert tree.root.visits == n[best] - 1  # 子の訪問 = 自身の展開 1 回 + 孫への訪問
    assert tree.root.mask == b.play(best).mask


# ---------------------------------------------------------------- 対局ランナー・学習データ
def test_selfplay_samples_and_targets():
    agent = MCTSAgent("u", simulations=16, add_noise=True, temperature_moves=6, record=True)
    results = run_games(lambda i: (agent, agent, (), i), 12, {"u": UniformEvaluator()}, concurrent=5, seed=0)
    assert len(results) == 12 and sorted(r.tag for r in results) == list(range(12))
    for r in results:
        b = Board.from_moves(r.moves)
        assert b.is_game_over() and b.winner == r.winner and b.ply == r.plies
        cur, mask, pi, z = outcome_targets(r)
        assert np.allclose(pi.sum(1), 1)
        for c, m, zz in zip(cur, mask, z):
            side = bin(int(m)).count("1") % 2
            expected = 0 if r.winner is None else (1 if r.winner == side else -1)
            assert zz == expected
        # 方策は打てる列にしか確率を置かない
        _, legal = encode(cur, mask)
        assert (pi[~legal] == 0).all()


def test_value_decay_targets():
    """改善案 B: 決着までの手数で価値の大きさが変わる。勝つ側は早いほど、負ける側は粘るほど良い。"""
    from connect4.az.games import GameResult

    b, samples = Board(), []
    moves = "1212121"  # 先手が 7 手目で縦に 4 つ
    for ch in moves:
        samples.append((b.current, b.mask, np.full(7, 1 / 7, dtype=np.float32), b.ply % 2))
        b = b.play(int(ch) - 1)
    r = GameResult(0, b.winner, b.ply, moves, samples)
    _, _, _, z0 = outcome_targets(r)
    assert list(z0) == [1, -1, 1, -1, 1, -1, 1]  # 既定は通常の ±1
    _, _, _, z = outcome_targets(r, 0.5)
    # ply p の局面から決着まで r = 7 - p 手、大きさ = 1 - 0.5 * (r - 1) / 41
    expected = [(1 if p % 2 == 0 else -1) * (1 - 0.5 * (7 - p - 1) / 41) for p in range(7)]
    assert np.allclose(z, expected)
    assert z[-1] == 1.0  # 次の手で勝つ局面は満点
    assert all(0 < abs(v) <= 1 for v in z)
    assert 0 > z[1] > z[3] > z[5] > -1  # 負ける側は決着が遠い（粘れている）ほど 0 に近い
    # 引き分けは 0 のまま
    assert (outcome_targets(GameResult(0, None, 7, moves, samples), 0.5)[3] == 0).all()


def test_match_against_classic_player():
    from connect4.players import RandomPlayer

    agent = MCTSAgent("u", simulations=50)
    rp = RandomPlayer(0)
    results = run_games(lambda i: ((agent, rp) if i % 2 == 0 else (rp, agent)) + ((), i), 10,
                        {"u": UniformEvaluator()}, concurrent=4, seed=1)
    wins = sum(1 for r in results if r.winner == (0 if r.tag % 2 == 0 else 1))
    assert wins >= 7  # 一様な事前確率の MCTS でもランダムにはほぼ勝つ


def test_replay_buffer(tmp_path):
    buf = ReplayBuffer(100)
    boards = positions(150, seed=5)
    cur, mask = arrays(boards)
    _, legal = encode(cur, mask)
    pi = legal / legal.sum(1, keepdims=True)
    z = np.random.default_rng(0).choice([-1.0, 0.0, 1.0], 150).astype(np.float32)
    buf.add(cur[:60], mask[:60], pi[:60].astype(np.float32), z[:60])
    buf.add(cur[60:], mask[60:], pi[60:].astype(np.float32), z[60:])
    assert len(buf) == 100 and buf.total_added == 150
    rng = np.random.default_rng(1)
    planes, p, zz = buf.sample(64, rng)
    # 反転の有無にかかわらず、方策は「最上段が空いている列」にだけ確率がある
    top_empty = (planes[:, 0, 5, :] + planes[:, 1, 5, :]) == 0
    assert ((p > 0) == top_empty).all()
    path = str(tmp_path / "b.npz")
    buf.save(path)
    buf2 = ReplayBuffer(100)
    buf2.load(path)
    assert len(buf2) == 100 and set(buf2.cur.tolist()) == set(buf.cur.tolist())


# ---------------------------------------------------------------- 学習ループ（ごく小さい設定で通しで動かす）
def test_trainer_runs_and_resumes(tmp_path):
    from connect4.az.trainer import Trainer

    over = [
        f"run_name=t", "device=cpu", "iterations=2", "model.blocks=1", "model.channels=8",
        "mcts.simulations=8", "selfplay.workers=2", "selfplay.concurrent_games=4", "selfplay.games_per_iteration=8",
        "train.batch_size=32", "train.min_buffer=10", "train.amp=false",
        "gating.games=4", "gating.simulations=4", "evaluation.interval=1", "evaluation.games=4",
        "evaluation.simulations=4", "evaluation.opponents=['random']",
        f"paths.checkpoint_dir={tmp_path / 'ck'}", f"paths.log_dir={tmp_path / 'runs'}",
        f"paths.results={tmp_path / 'r.jsonl'}",
    ]
    cfg = load_config(os.path.join(ROOT, "config.yaml"), over)
    Trainer(cfg).run()
    d = tmp_path / "ck" / "t"
    assert (d / "state.pt").exists() and (d / "best.pt").exists() and (d / "iter_00002.pt").exists()
    cfg = load_config(os.path.join(ROOT, "config.yaml"), over + ["iterations=3"])
    tr = Trainer(cfg, resume=True)
    assert tr.iteration == 2
    tr.run()
    assert (d / "iter_00003.pt").exists()
    assert (tmp_path / "r.jsonl").exists()
