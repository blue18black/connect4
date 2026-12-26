"""自己対局と学習ステップの速度計測（学習時間の見積もりと、workers / concurrent_games の決定用）。

例:
  python scripts/bench_selfplay.py 4x64 6x128 8x128          # <ワーカー数>x<同時対局数>（GPU）
  python scripts/bench_selfplay.py 8x32 16x32 --device cpu   # CPU だけの場合
  python scripts/bench_selfplay.py --train-only --device cpu # 学習ステップだけ

ネットは未学習（ランダム重み）なので、学習が進んだ後とは 1 局の手数が変わりうる（目安として使う）。
"""
import argparse
import multiprocessing as mp
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from connect4.az.config import load_config, to_dict  # noqa: E402
from connect4.az.network import AZNet, resolve_device, save_model  # noqa: E402
from connect4.az.worker import init_worker, selfplay_task  # noqa: E402


def gpu_mem() -> str:
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader"],
                              capture_output=True, text=True).stdout.strip()
    except OSError:
        return "-"


def bench_train(cfg, device: str, steps: int = 50) -> float:
    """学習ステップ/秒（バッチサイズは config の値）。"""
    import torch
    import torch.nn.functional as F

    dev = resolve_device(device)
    model = AZNet(cfg.model.blocks, cfg.model.channels).to(dev).train()
    opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    bs = cfg.train.batch_size
    x = torch.rand(bs, 2, 6, 7, device=dev).round()
    pi = torch.softmax(torch.rand(bs, 7, device=dev), 1)
    z = torch.rand(bs, device=dev) * 2 - 1
    amp = cfg.train.amp and dev.type == "cuda"
    for i in range(steps + 5):
        if i == 5:
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t = time.perf_counter()
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            logits, v = model(x)
        loss = -(pi * F.log_softmax(logits.float(), 1)).sum(1).mean() + F.mse_loss(v.float(), z)
        opt.zero_grad()
        loss.backward()
        opt.step()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    return steps / (time.perf_counter() - t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("specs", nargs="*")
    ap.add_argument("--config", default=os.path.join(ROOT, "config.yaml"))
    ap.add_argument("--device", default=None, help="auto / cuda / cpu（省略時は config の値）")
    ap.add_argument("--games", type=int, default=0, help="1 ワーカーあたりの局数（既定 = 同時対局数）")
    ap.add_argument("--train-only", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cfg = load_config(args.config)
    device = args.device or cfg.device
    import torch

    torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
    print(f"学習: batch={cfg.train.batch_size}  {bench_train(cfg, device):.1f} step/s  (device={device})", flush=True)
    if args.train_only:
        return

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "m.pt")
        save_model(AZNet(cfg.model.blocks, cfg.model.channels), path)
        m = to_dict(cfg.mcts)
        for spec in args.specs or [f"{cfg.selfplay.workers}x{cfg.selfplay.concurrent_games}"]:
            w, c = map(int, spec.split("x"))
            games = args.games or c
            with ProcessPoolExecutor(w, mp_context=mp.get_context("spawn"),
                                     initializer=init_worker, initargs=(device,)) as pool:
                warm = dict(m, simulations=10)
                list(pool.map(selfplay_task, [(path, warm, 8, 8, 10, i, True) for i in range(w)]))  # 起動・JIT を除く
                t = time.perf_counter()
                fs = [pool.submit(selfplay_task, (path, m, games, c, cfg.selfplay.temperature_moves, 100 + i,
                                                  cfg.selfplay.fresh_simulations)) for i in range(w)]
                st = [f.result()[4] for f in fs]
                dt = time.perf_counter() - t
                mem = gpu_mem()
            g = sum(s["games"] for s in st)
            pos = sum(s["plies"] for s in st)
            print(f"workers={w:2d} concurrent={c:3d} sims={m['simulations']}: {g / dt:6.2f} 局/s  "
                  f"{sum(s['evals'] for s in st) / dt:8,.0f} 評価/s  平均 {pos / g:.1f} 手  (GPU メモリ {mem})",
                  flush=True)


if __name__ == "__main__":
    main()
