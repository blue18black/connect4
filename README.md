# connect4-ai

<img src="web/images/app/192.png" width="96" alt="Connect 4 — AI と対戦 のアイコン">

https://blue18black.github.io/connect4/

コネクト4（横7×縦6）の強い AI を、AlphaZero 方式（自己対局のみ）で作るプロジェクト。
完全解析ソルバーは「答え合わせ役」としてだけ使い、学習データには使わない。
ブラウザで遊べる対戦ページは [web/](web/) にある。

## ダウンロードして遊ぶ

[公開ページ](https://blue18black.github.io/connect4/)を開き、ブラウザのメニューの「ホーム画面に追加」や「アプリをインストール」で、スマホやパソコンに入れられます。中身はブラウザ版と同じで、全画面で開きます。電波があるときに一度開いておくと、電波がないときも遊べます。

ブラウザのまま遊ぶときも、スマホでは画面を押すと全画面になります（iPhone の Safari は対応していないことがあります。ホーム画面に追加してください）。

## セットアップ（Windows）

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest
```

## 盤面表現

- ビット番号 = `列 * 7 + 段`（列 0..6 が左から、段 0..5 が下から）。各列の段 6 は番兵（常に 0）
- `current` = 手番側の石、`mask` = すべての石（どちらも 64bit 整数）。相手の石は `current ^ mask`
- `key = current + mask` は局面ごとに一意
- 棋譜は 1..7 の数字列（例 `"4453"`）。`Board` はイミュータブルで、`board.play(col)` が新しい盤面を返す

```python
from connect4 import Board
b = Board.from_moves("4453")
print(b)
print(b.legal_moves(), b.is_winning_move(2))
```

## 完全解析ソルバー

C++ の `connect4/solver/solver.cpp` を、初回の import 時に g++（MSYS2）で `c4solver.dll` にビルドして ctypes で呼ぶ。
手で作り直すなら `python -m connect4.solver.build`。

```python
from connect4 import Board
from connect4 import solver as S
for r in S.analyze(Board.from_moves("4453")):   # 列ごとに 勝ち/引き分け/負け と決着までの手数
    print(r)
```

- スコアは打つ側から見た値。正 = 勝ち（22 − 勝ったときの自分の石数）、0 = 引き分け、負 = 負け
- 序盤は重いので、結果を `data/cache/solver.sqlite` に保存して使い回す（`SolverCache`、左右反転は同一視）
- 序盤のキャッシュをまとめて作る: `python scripts/build_cache.py --depth 6 --workers 16`（6 手目までの全局面。16 並列で約 1.5〜2 時間）

## AI 同士の対戦

```powershell
python scripts/arena.py ab:8 ab:4 --games 200 --workers 8 --out results/arena.jsonl
```

序盤 `--opening-plies` 手（既定 2）をランダムに打ち、各序盤で先後を入れ替えて 2 局ずつ打つ。

| 指定 | 内容 |
|---|---|
| `random` | ランダム |
| `ab:6` | αβ探索 深さ 6 |
| `solver` | 完全解析ソルバー（最善手が複数あればランダム、キャッシュを使う） |
| `solver:nocache` | 同上、キャッシュなし |

## AlphaZero の学習

GPU を使う場合は、先に CUDA 版 PyTorch を入れる（RTX 50 系は cu128 以降が必要）。

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install tensorboard
python scripts/train.py --config configs/small.yaml   # 動作確認用（数分）
python scripts/train.py                               # 本番（config.yaml）
python scripts/train.py --resume                      # 続きから（Ctrl+C で中断してよい。終わったイテレーションまでは保存済み）
tensorboard --logdir runs                             # 損失・勝率のグラフ
```

- 学習データは自己対局だけ（ソルバー・人間の棋譜は使わない）
- 入力は手番側から見た 2 プレーン（自分の石・相手の石）、出力は方策 7 列と価値。データ拡張は左右反転のみ
- 設定は `--set mcts.simulations=100` のように上書きできる。最強モデルは `checkpoints/<run_name>/best.pt`
- 公開している最終モデル `checkpoints/az5x64b/best.pt`（131 イテレーション目）と、その前のモデル `checkpoints/az5x64/best.pt`（146 イテレーション目）だけは git で管理している（どちらも 1.5 MB。他のチェックポイントは管理外）
- 学習済みモデルとの対戦: `python scripts/arena.py az:checkpoints/az5x64b/best.pt@200 ab:8 --games 100`（`@0` はネット単体）

### 決着までの手数を価値の目標に入れる（az5x64b）

`selfplay.value_decay`（既定 0 = 通常の AlphaZero）を正にすると、価値の目標の大きさを決着までの手数 r で変える。
早い勝ちほど +1 に近く、遅い負けほど 0 に近い（負けの中ではましな）値になり、負け局面で長く粘る手を覚える。

- 目標の大きさ = 1 − value_decay × (r − 1) / 41（勝ちは正、負けは負、引き分けは 0）。value_decay = 0.5 なら、どの手数でも 勝ち > 引き分け > 負け の順は崩れない
- `python scripts/train.py --config configs/az5x64b.yaml`（value_decay = 0.5。他は config.yaml と同じ）
- 実測（各 100 局、相手はソルバー。後手は理論上必ず負けるので、決着までの平均手数で比べる。完全プレイなら 41 手）

| | az5x64 | az5x64b |
| --- | --- | --- |
| 評価局面で勝敗を悪化させない手（ネット単体 / MCTS 800） | 87.5% / 95.6% | 92.6% / 96.8% |
| 評価局面で最善手と一致（ネット単体 / MCTS 800） | 77.2% / 84.3% | 84.4% / 88.6% |
| AI 先手（ネット単体） | 91勝 6分 3敗 | 96勝 2分 2敗 |
| AI 先手（MCTS 200 / 800） | 97勝 3分 0敗 / 100勝 0分 0敗 | 98勝 2分 0敗 / 100勝 0分 0敗 |
| AI 後手の平均手数（ネット単体 / MCTS 200 / MCTS 800） | 26.6 / 26.2 / 26.7 手 | 37.9 / **21.0** / 35.5 手 |

- MCTS 200 の後手だけは悪化した（100 局がほぼ同じ 4 通りの手順で 21 手目に負ける）。原因は未調査
- `exports/` の ONNX は az5x64 のまま（作り直していない）

## ソルバーを基準にした強さの評価

```powershell
python scripts/build_evalset.py --n 300 --workers 16                         # 評価局面を作る（序盤・中盤・終盤 各 300）
python scripts/eval_solver.py --run checkpoints/az5x64 --every 5 --sims 200  # 世代ごとの一致率
python scripts/eval_solver.py --models checkpoints/az5x64/best.pt --sims 200,800 --detail --out results/solver_eval_best.jsonl
python scripts/plot_solver_eval.py                                           # グラフ（results/solver_eval.png）
python scripts/vs_solver.py checkpoints/az5x64/best.pt --sims 200 --games 100 # AI が先手でソルバーと対戦
python scripts/mistakes.py --detail results/solver_eval_best_detail_best.jsonl --games results/vs_solver_best@200_first.jsonl
```

- 評価局面（`data/eval/positions.jsonl`）は、ソルバーの最善手とランダムな手を混ぜた対局から取り出した固定の局面。学習には使わない
  - 序盤 = 4〜12 手目、中盤 = 13〜24 手目、終盤 = 25〜36 手目。どの手を選んでも同じ結果になる局面は除く
- 測る指標（「ネット単体」と「ネット＋MCTS」の両方）
  - 勝敗を悪化させない手の割合（勝ち→引き分け・負け、引き分け→負け にしない）。勝敗の違う手が混ざった局面だけで集計
  - 最善手との一致率（勝ちなら最短で勝つ手、負けなら最も長く粘る手、引き分けなら引き分けを保つ手）
- `vs_solver.py` のソルバーは、同じスコアの手が複数あればランダムに選ぶ。AI の全部の手をソルバーで採点して記録する
- `mistakes.py` は間違いを「即勝ちを逃した／相手の即勝ちを許した／何手で負けるか」などに分類して `results/mistakes.md` に書く

## ONNX 書き出し

```powershell
python scripts/export_onnx.py checkpoints/az5x64/best.pt   # exports/ に書き出して PyTorch と照合
python scripts/vs_solver.py exports/connect4_az.onnx --sims 200 --games 100   # ONNX のモデルでソルバー戦
```

- 出力: `exports/connect4_az.onnx`（約 1.5 MB）、`model_meta.json`、`test_vectors.json`
- 入出力・MCTS の手順・実測の強さは [exports/MODEL_SPEC.md](exports/MODEL_SPEC.md) にまとめてある（Web 側はこれを見て実装する）
- `az:exports/connect4_az.onnx@200` のように、arena や vs_solver でも ONNX のモデルを使える（ONNX Runtime の CPU で推論）

## 速度計測

```powershell
python scripts/bench_engine.py              # 盤面エンジン
python scripts/bench_solver.py              # ソルバー（手数ごと）
python scripts/bench_solver.py --empty      # 初期局面の完全解析
python scripts/bench_selfplay.py 4x64 6x128 # 自己対局（<ワーカー数>x<同時対局数>）と学習ステップ
```

## ディレクトリ構成（フェーズ5時点）

```
connect4/
  bitboard.py      numba ビットボード中核（合法手・着手・勝利判定・左右反転・perft）
  board.py         Python 用 Board クラス（棋譜・表示・終局判定）
  search.py        αβ探索（numba、評価関数はライン上の石の数＋中央列）
  players.py       プレイヤーの共通インターフェースと文字列指定からの生成
  match.py         N 局対戦（先後同数）・勝率と Elo 差の集計
  evalset.py       ソルバー採点済みの評価局面（生成・読み書き・手の採点）
  solver/
    solver.cpp     完全解析ソルバー（negamax＋αβ＋置換表＋手の並べ替え＋窓幅 0 の反復探索）
    build.py       g++ で DLL をビルド
    __init__.py    ctypes ラッパー（analyze / solve）
    bruteforce.py  枝刈りなしの全探索（テストの答え合わせ用）
    cache.py       解析結果のキャッシュ（SQLite）
  az/              AlphaZero（オセロ版から流用・改造）
    config.py        config.yaml の読み込み
    encode.py        入力プレーン・左右反転
    network.py       ResNet と、バッチ推論 Evaluator（CUDA Graph）
    mcts.py          PUCT MCTS（多数の局面をまとめて探索する search_batch も）
    games.py         複数局を同時に進めてバッチ推論する対局ランナー
    worker.py        ワーカープロセスのタスク（自己対局・対戦）
    replay_buffer.py リプレイバッファ
    trainer.py       学習ループ（自己対局 → 学習 → 新旧対戦 → 定期評価 → 保存）
    player.py        学習済みモデルの Player（.pt / .onnx）
    onnx_eval.py     ONNX Runtime で推論する Evaluator
config.yaml        本番の学習設定
configs/small.yaml 動作確認用の小さい設定
scripts/
  train.py         学習の実行・再開
  bench_selfplay.py 自己対局・学習の速度計測
  arena.py         AI 同士の対戦
  build_cache.py   序盤の解析結果をまとめてキャッシュに入れる
  bench_engine.py  盤面エンジンの速度計測
  bench_solver.py  ソルバーの速度計測
  build_evalset.py 評価局面を作る
  eval_solver.py   世代ごとに、評価局面での最善手との一致率を測る
  plot_solver_eval.py その結果のグラフ
  vs_solver.py     AI とソルバーの対戦（AI の手を 1 手ずつ採点）
  mistakes.py      間違えた局面の分類と一覧
  export_onnx.py   ONNX 書き出しと PyTorch との照合・テストベクトル作成
exports/           Web 版に渡すモデルと仕様書（MODEL_SPEC.md）
data/
  cache/           ソルバーの解析結果のキャッシュ（git 管理外）
  eval/            評価局面
tests/
  test_bitboard.py 参照実装との突き合わせ・全方向の勝利・列またぎ・満杯・引き分け・局面数
  test_solver.py   ソルバーと全探索の一致・決着手数・キャッシュ・αβ・arena
  test_az.py       入力・反転・推論・MCTS・自己対局データ・バッファ・学習ループの通し
  test_phase4.py   評価局面の生成・採点・まとめて探索・ソルバー戦
  test_phase5.py   ONNX と PyTorch の一致、仕様書どおりの別実装とテストベクトルの一致
```

## 進捗

- [x] フェーズ1: 盤面エンジン
- [x] フェーズ2: ベースライン AI・完全解析ソルバー・arena
- [x] フェーズ3: AlphaZero 学習
- [x] フェーズ4: 強さの評価
- [x] フェーズ5: ONNX 書き出し（対戦ページは web/）
