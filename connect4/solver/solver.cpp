// コネクト4 完全解析ソルバー（Pascal Pons の手法に沿った実装）。
//
// 手法:
//   - negamax + αβ（窓幅 0 の探索を繰り返してスコアを二分探索 = 反復深化の一種。
//     まず「早く決着するか」を狭い窓で調べ、0 付近へ窓を寄せていく）
//   - 置換表（上界・下界の両方を保存）
//   - 手の並べ替え: 着手後に自分の「あと 1 つで 4 つ並ぶ空きマス」が多い手を優先、同点は中央列優先
//   - 負けが確定する手の事前除外（相手の即勝ちを止めない手・相手の勝ちマスの真下に打つ手）
//
// スコアの意味（手番側から見た値）:
//   正 = 勝ち。値 = 22 - (勝ったときの自分の石の数)。早く勝つほど大きい
//   0  = 引き分け
//   負 = 負け。値 = -(22 - 相手が勝ったときの相手の石の数)。長く粘るほど 0 に近い
//
// Python からは ctypes で呼ぶ（extern "C" の関数群）。盤面のビット配置は bitboard.py と同じ。
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

constexpr int WIDTH = 7;
constexpr int HEIGHT = 6;
constexpr int H1 = HEIGHT + 1;
constexpr int N_CELLS = WIDTH * HEIGHT;
constexpr int MIN_SCORE = -(N_CELLS) / 2 + 3;  // -18
constexpr int MAX_SCORE = (N_CELLS + 1) / 2 - 3;  // 18

// ---------------------------------------------------------------- ビット定数
constexpr uint64_t bottom(int width, int height) {
    return width == 0 ? 0 : bottom(width - 1, height) | 1ULL << (width - 1) * (height + 1);
}
constexpr uint64_t BOTTOM_MASK = bottom(WIDTH, HEIGHT);
constexpr uint64_t BOARD_MASK = BOTTOM_MASK * ((1ULL << HEIGHT) - 1);

constexpr uint64_t top_mask_col(int col) { return 1ULL << (HEIGHT - 1 + col * H1); }
constexpr uint64_t bottom_mask_col(int col) { return 1ULL << col * H1; }
constexpr uint64_t column_mask(int col) { return ((1ULL << HEIGHT) - 1) << col * H1; }

inline int popcount(uint64_t m) { return __builtin_popcountll(m); }

// position（片方の石）があと 1 つで 4 つ並ぶ空きマス（mask 以外）
inline uint64_t compute_winning_position(uint64_t position, uint64_t mask) {
    // 縦
    uint64_t r = (position << 1) & (position << 2) & (position << 3);
    // 横
    uint64_t p = (position << H1) & (position << 2 * H1);
    r |= p & (position << 3 * H1);
    r |= p & (position >> H1);
    p = (position >> H1) & (position >> 2 * H1);
    r |= p & (position << H1);
    r |= p & (position >> 3 * H1);
    // 斜め（右下がり、シフト量 HEIGHT）
    p = (position << HEIGHT) & (position << 2 * HEIGHT);
    r |= p & (position << 3 * HEIGHT);
    r |= p & (position >> HEIGHT);
    p = (position >> HEIGHT) & (position >> 2 * HEIGHT);
    r |= p & (position << HEIGHT);
    r |= p & (position >> 3 * HEIGHT);
    // 斜め（右上がり、シフト量 HEIGHT+2）
    p = (position << (HEIGHT + 2)) & (position << 2 * (HEIGHT + 2));
    r |= p & (position << 3 * (HEIGHT + 2));
    r |= p & (position >> (HEIGHT + 2));
    p = (position >> (HEIGHT + 2)) & (position >> 2 * (HEIGHT + 2));
    r |= p & (position << (HEIGHT + 2));
    r |= p & (position >> 3 * (HEIGHT + 2));
    return r & (BOARD_MASK ^ mask);
}

// ---------------------------------------------------------------- 局面
struct Position {
    uint64_t current;  // 手番側の石
    uint64_t mask;     // すべての石
    int moves;         // 打たれた石の数

    uint64_t key() const { return current + mask; }
    uint64_t possible() const { return (mask + BOTTOM_MASK) & BOARD_MASK; }
    uint64_t winning_position() const { return compute_winning_position(current, mask); }
    uint64_t opponent_winning_position() const { return compute_winning_position(current ^ mask, mask); }
    bool can_win_next() const { return winning_position() & possible(); }
    bool can_play(int col) const { return (mask & top_mask_col(col)) == 0; }
    bool is_winning_move(int col) const {
        return winning_position() & possible() & column_mask(col);
    }
    void play(uint64_t move) {  // move = 石が入るマスのビット
        current ^= mask;
        mask |= move;
        moves++;
    }
    void play_col(int col) { play((mask + bottom_mask_col(col)) & column_mask(col)); }

    // 打っても次に即負けしない手（相手の勝ちマスを塞ぐ手を優先。塞ぐべき所が 2 つ以上なら 0）
    uint64_t possible_non_losing_moves() const {
        uint64_t possible_mask = possible();
        uint64_t opponent_win = opponent_winning_position();
        uint64_t forced = possible_mask & opponent_win;
        if (forced) {
            if (forced & (forced - 1)) return 0;
            possible_mask = forced;
        }
        return possible_mask & ~(opponent_win >> 1);  // 相手の勝ちマスの真下には打たない
    }
    // 手の並べ替え用の点数: 着手後の自分の勝ちマスの数
    int move_score(uint64_t move) const {
        return popcount(compute_winning_position(current | move, mask));
    }
};

// ---------------------------------------------------------------- 置換表
// key は 49 ビット。表の大きさを 2^24 以上の素数にすると、下位 32 ビットだけ保存しても
// （中国剰余定理により）異なる局面を取り違えない。
class TranspositionTable {
public:
    void init(int log_size) {
        size_t n = next_prime(size_t(1) << log_size);
        keys.assign(n, 0);
        values.assign(n, 0);
    }
    void reset() {
        std::fill(keys.begin(), keys.end(), 0);
        std::fill(values.begin(), values.end(), 0);
    }
    void put(uint64_t key, uint8_t value) {
        size_t i = key % keys.size();
        keys[i] = static_cast<uint32_t>(key);
        values[i] = value;
    }
    uint8_t get(uint64_t key) const {
        size_t i = key % keys.size();
        return keys[i] == static_cast<uint32_t>(key) ? values[i] : 0;
    }
    size_t size() const { return keys.size(); }

private:
    std::vector<uint32_t> keys;
    std::vector<uint8_t> values;
    static bool is_prime(size_t n) {
        for (size_t d = 2; d * d <= n; d++)
            if (n % d == 0) return false;
        return true;
    }
    static size_t next_prime(size_t n) {
        while (!is_prime(n)) n++;
        return n;
    }
};

// ---------------------------------------------------------------- 手の並べ替え（最大 7 手の挿入ソート）
class MoveSorter {
public:
    void add(uint64_t move, int score) {
        int pos = size++;
        for (; pos && entries[pos - 1].score > score; --pos) entries[pos] = entries[pos - 1];
        entries[pos].move = move;
        entries[pos].score = score;
    }
    uint64_t next() { return size ? entries[--size].move : 0; }

private:
    int size = 0;
    struct {
        uint64_t move;
        int score;
    } entries[WIDTH];
};

// 中央から外側への列の順（同点の手は中央寄りを先に読む）
constexpr int COLUMN_ORDER[WIDTH] = {3, 2, 4, 1, 5, 0, 6};

TranspositionTable g_table;
uint64_t g_nodes = 0;
bool g_ready = false;

// 前提: 手番側は次の 1 手で勝てない（呼び出し側で確認済み）
int negamax(const Position& P, int alpha, int beta) {
    g_nodes++;
    uint64_t next = P.possible_non_losing_moves();
    if (next == 0) return -(N_CELLS - P.moves) / 2;  // どこに打っても相手が次に勝つ
    if (P.moves >= N_CELLS - 2) return 0;  // 残り 2 手で双方勝てない → 引き分け

    int min = -(N_CELLS - 2 - P.moves) / 2;  // 相手が次に勝てないので、これより悪くはならない
    if (alpha < min) {
        alpha = min;
        if (alpha >= beta) return alpha;
    }
    int max = (N_CELLS - 1 - P.moves) / 2;  // 次の 1 手では勝てないので、これより良くはならない
    if (int val = g_table.get(P.key())) {
        if (val > MAX_SCORE - MIN_SCORE + 1) {  // 下界
            min = val + 2 * MIN_SCORE - MAX_SCORE - 2;
            if (alpha < min) {
                alpha = min;
                if (alpha >= beta) return alpha;
            }
        } else {  // 上界
            max = val + MIN_SCORE - 1;
            if (beta > max) {
                beta = max;
                if (alpha >= beta) return beta;
            }
        }
    }
    if (beta > max) {
        beta = max;
        if (alpha >= beta) return beta;
    }

    MoveSorter moves;
    for (int i = WIDTH; i--;)
        if (uint64_t move = next & column_mask(COLUMN_ORDER[i])) moves.add(move, P.move_score(move));

    while (uint64_t move = moves.next()) {
        Position P2(P);
        P2.play(move);
        int score = -negamax(P2, -beta, -alpha);
        if (score >= beta) {
            g_table.put(P.key(), uint8_t(score + MAX_SCORE - 2 * MIN_SCORE + 2));  // 下界として保存
            return score;
        }
        if (score > alpha) alpha = score;
    }
    g_table.put(P.key(), uint8_t(alpha - MIN_SCORE + 1));  // 上界として保存
    return alpha;
}

// 局面のスコアを求める。weak なら勝ち/引き分け/負けの符号（+1/0/-1）だけ
int solve_score(const Position& P, bool weak) {
    if (P.can_win_next()) return (N_CELLS + 1 - P.moves) / 2;
    int min = -(N_CELLS - P.moves) / 2;
    int max = (N_CELLS + 1 - P.moves) / 2;
    if (weak) {
        min = -1;
        max = 1;
    }
    while (min < max) {  // 窓幅 0 の探索でスコアの範囲を狭めていく
        int med = min + (max - min) / 2;
        if (med <= 0 && min / 2 < med)
            med = min / 2;
        else if (med >= 0 && max / 2 > med)
            med = max / 2;
        int r = negamax(P, med, med + 1);
        if (r <= med)
            max = r;
        else
            min = r;
    }
    return min;
}

// weak のときは途中の値が窓の外に出ることがあるので、符号だけにそろえる
int solve(const Position& P, bool weak) {
    int s = solve_score(P, weak);
    return weak ? (s > 0) - (s < 0) : s;
}

void ensure_ready() {
    if (!g_ready) {
        g_table.init(24);  // 約 1,677 万エントリ（約 80MB）
        g_ready = true;
    }
}

}  // namespace

// ---------------------------------------------------------------- Python から呼ぶ関数
extern "C" {

constexpr int INVALID = -1000;

// 置換表の大きさを 2^log_size 以上の素数にして初期化する（既存の内容は消える）
__declspec(dllexport) void c4_init(int log_size) {
    g_table.init(log_size);
    g_ready = true;
}

__declspec(dllexport) void c4_reset() {
    ensure_ready();
    g_table.reset();
}

__declspec(dllexport) uint64_t c4_node_count() { return g_nodes; }

// 局面のスコア（手番側から見た値）。終局していない局面であること
__declspec(dllexport) int c4_solve(uint64_t current, uint64_t mask, int weak) {
    ensure_ready();
    Position P{current, mask, popcount(mask)};
    return solve(P, weak != 0);
}

// 各列に打った場合のスコア（打った側＝今の手番側から見た値）を out[7] に書く。打てない列は INVALID
__declspec(dllexport) void c4_analyze(uint64_t current, uint64_t mask, int weak, int* out) {
    ensure_ready();
    Position P{current, mask, popcount(mask)};
    for (int col = 0; col < WIDTH; col++) {
        if (!P.can_play(col)) {
            out[col] = INVALID;
        } else if (P.is_winning_move(col)) {
            out[col] = weak ? 1 : (N_CELLS + 1 - P.moves) / 2;
        } else {
            Position P2(P);
            P2.play_col(col);
            out[col] = -solve(P2, weak != 0);
        }
    }
}

}  // extern "C"
