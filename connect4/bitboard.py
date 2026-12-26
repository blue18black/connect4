"""ビットボードによるコネクト4盤面エンジンの中核（numba で JIT 高速化）。

盤面表現（Pascal Pons 方式）:
  - ビット番号 = col * 7 + row   （col 0..6 が左から右、row 0..5 が下から上）
  - 各列の row 6 は番兵（常に 0）。これがあるので縦・斜めのシフトが隣の列に回り込まない
  - 局面は 64bit 符号なし整数 2 つ
      current: 手番側の石
      mask   : 盤上のすべての石
    相手の石は current ^ mask。着手すると current と相手が入れ替わる（常に手番視点）
  - key = current + mask は局面ごとに一意（置換表・重複判定用）

       6 13 20 27 34 41 48   <- 番兵
       5 12 19 26 33 40 47   <- 最上段
       4 11 18 25 32 39 46
       3 10 17 24 31 38 45
       2  9 16 23 30 37 44
       1  8 15 22 29 36 43
       0  7 14 21 28 35 42   <- 最下段

公開関数は明示シグネチャ付きの njit なので、Python の int をそのまま渡せる。
"""
import numpy as np
from numba import boolean, int64, njit, uint64
from numba.types import UniTuple

U64 = np.uint64
WIDTH = 7
HEIGHT = 6
H1 = HEIGHT + 1  # 番兵を含む 1 列のビット数
N_CELLS = WIDTH * HEIGHT

# 各列の最下段のビットを集めたもの
BOTTOM = U64(sum(1 << (c * H1) for c in range(WIDTH)))
# 盤面として有効な 42 ビット（番兵を除く）
BOARD_MASK = U64(int(BOTTOM) * ((1 << HEIGHT) - 1))
# 番兵の段
SENTINEL = U64(int(BOTTOM) << HEIGHT)

_PAIR = UniTuple(uint64, 2)


# ---------------------------------------------------------------- 基本ビット演算
@njit(int64(uint64), cache=True)
def popcount(x):
    """立っているビット数（SWAR 法）。"""
    x = x - ((x >> U64(1)) & U64(0x5555555555555555))
    x = (x & U64(0x3333333333333333)) + ((x >> U64(2)) & U64(0x3333333333333333))
    x = (x + (x >> U64(4))) & U64(0x0F0F0F0F0F0F0F0F)
    return int64((x * U64(0x0101010101010101)) >> U64(56))


@njit(uint64(int64), cache=True)
def bottom_mask_col(col):
    """列 col の最下段のビット。"""
    return U64(1) << U64(col * H1)


@njit(uint64(int64), cache=True)
def top_mask_col(col):
    """列 col の最上段（row 5）のビット。"""
    return U64(1) << U64(col * H1 + HEIGHT - 1)


@njit(uint64(int64), cache=True)
def column_mask(col):
    """列 col の有効な 6 ビット。"""
    return U64((1 << HEIGHT) - 1) << U64(col * H1)


# ---------------------------------------------------------------- 合法手・着手
@njit(boolean(uint64, int64), cache=True)
def can_play(mask, col):
    """列 col に石を落とせるか（最上段が空いているか）。"""
    return (mask & top_mask_col(col)) == U64(0)


@njit(int64(uint64), cache=True)
def legal_columns(mask):
    """打てる列を 7 ビットのマスクで返す（bit c = 列 c）。終局判定はしない。"""
    m = 0
    for c in range(WIDTH):
        if (mask & top_mask_col(c)) == U64(0):
            m |= 1 << c
    return m


@njit(uint64(uint64), cache=True)
def possible(mask):
    """次に石が置かれるマスをビットで返す（各列の一番下の空きマス）。"""
    return (mask + BOTTOM) & BOARD_MASK


@njit(uint64(uint64, int64), cache=True)
def move_bit(mask, col):
    """列 col に落としたとき石が入るマスのビット（can_play 前提）。"""
    return (mask + bottom_mask_col(col)) & column_mask(col)


@njit(_PAIR(uint64, uint64, int64), cache=True)
def play(current, mask, col):
    """列 col に着手し、相手の手番から見た (current, mask) を返す（can_play 前提）。"""
    new_current = current ^ mask  # 相手の石 = 次の手番側の石
    new_mask = mask | (mask + bottom_mask_col(col))
    return new_current, new_mask


# ---------------------------------------------------------------- 勝利判定
@njit(boolean(uint64), cache=True)
def alignment(pos):
    """pos（片方の石）に 4 つ並びがあるか。

    シフト量: 1 = 縦, 7 = 横, 6 = 斜め（右下がり）, 8 = 斜め（右上がり）。
    番兵の段は常に 0 なので、列の境目をまたいだ並びは成立しない。
    """
    # 横
    m = pos & (pos >> U64(H1))
    if m & (m >> U64(2 * H1)):
        return True
    # 斜め（右下がり）
    m = pos & (pos >> U64(H1 - 1))
    if m & (m >> U64(2 * (H1 - 1))):
        return True
    # 斜め（右上がり）
    m = pos & (pos >> U64(H1 + 1))
    if m & (m >> U64(2 * (H1 + 1))):
        return True
    # 縦
    m = pos & (pos >> U64(1))
    if m & (m >> U64(2)):
        return True
    return False


@njit(boolean(uint64, uint64, int64), cache=True)
def is_winning_move(current, mask, col):
    """手番側が列 col に打つと 4 つ並ぶか（can_play 前提）。"""
    return alignment(current | move_bit(mask, col))


@njit(boolean(uint64, uint64), cache=True)
def last_mover_won(current, mask):
    """直前に打った側（= 手番でない側）が 4 つ並べているか。"""
    return alignment(current ^ mask)


@njit(boolean(uint64), cache=True)
def is_full(mask):
    """42 マスすべて埋まっているか（勝ちが無ければ引き分け）。"""
    return mask == BOARD_MASK


# ---------------------------------------------------------------- 局面キー・対称変換
@njit(uint64(uint64, uint64), cache=True)
def key(current, mask):
    """局面を一意に表すキー。各列で「石の上に 1 ビット足す」形になるので衝突しない。"""
    return current + mask


@njit(uint64(uint64), cache=True)
def mirror(x):
    """左右反転（列 c を列 6-c へ）。current・mask のどちらにも使える。"""
    out = U64(0)
    for c in range(WIDTH):
        col = (x >> U64(c * H1)) & U64((1 << H1) - 1)
        out |= col << U64((WIDTH - 1 - c) * H1)
    return out


# ---------------------------------------------------------------- 探索の道具（テスト・速度計測用）
@njit(int64(uint64, uint64, int64), cache=True)
def perft(current, mask, depth):
    """depth 手先までの手順の数（途中で勝負がついた手順はそこで打ち切り、数えない）。"""
    if depth == 0:
        return 1
    n = 0
    for c in range(WIDTH):
        if not can_play(mask, c):
            continue
        if depth > 1 and is_winning_move(current, mask, c):
            continue  # 勝負がついたので先には進めない
        if depth == 1:
            n += 1
            continue
        nc, nm = play(current, mask, c)
        n += perft(nc, nm, depth - 1)
    return n


@njit(cache=True)
def _expand(cur, msk):
    """局面の配列から、1 手進めた（勝負がついていない）局面の配列を作る。"""
    n = cur.shape[0]
    out_c = np.empty(n * WIDTH, dtype=np.uint64)
    out_m = np.empty(n * WIDTH, dtype=np.uint64)
    k = 0
    for i in range(n):
        c0 = cur[i]
        m0 = msk[i]
        if is_full(m0) or last_mover_won(c0, m0):
            continue  # 終局した局面は展開しない
        for col in range(WIDTH):
            if can_play(m0, col):
                nc, nm = play(c0, m0, col)
                out_c[k] = nc
                out_m[k] = nm
                k += 1
    return out_c[:k], out_m[:k]


def count_distinct_positions(max_depth: int) -> list[int]:
    """初期局面から n 手後（n = 0..max_depth）に現れる異なる局面の数。"""
    cur = np.zeros(1, dtype=np.uint64)
    msk = np.zeros(1, dtype=np.uint64)
    counts = [1]
    for _ in range(max_depth):
        cur, msk = _expand(cur, msk)
        keys = cur + msk  # key() と同じ式（配列で一括計算）
        _, idx = np.unique(keys, return_index=True)
        cur, msk = cur[idx], msk[idx]
        counts.append(len(cur))
    return counts


@njit(cache=True)
def random_playouts(n_games, seed):
    """ランダム対局を n_games 局（速度計測用）。戻り値: (先手勝ち, 後手勝ち, 引き分け, 総手数)。"""
    np.random.seed(seed)
    first = 0
    second = 0
    draws = 0
    plies = 0
    cols = np.empty(WIDTH, dtype=np.int64)
    for _ in range(n_games):
        cur = U64(0)
        msk = U64(0)
        ply = 0
        while True:
            k = 0
            for c in range(WIDTH):
                if can_play(msk, c):
                    cols[k] = c
                    k += 1
            col = cols[np.random.randint(k)]
            if is_winning_move(cur, msk, col):
                plies += ply + 1
                if ply % 2 == 0:
                    first += 1
                else:
                    second += 1
                break
            cur, msk = play(cur, msk, col)
            ply += 1
            if is_full(msk):
                plies += ply
                draws += 1
                break
    return first, second, draws, plies
