// Rules of one bughouse board: moves with drops, check, FEN. Checked against Fairy-Stockfish in tests/test_cpp.py.
#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace bh {

enum { PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING };
enum { WHITE, BLACK };
constexpr int WAIT = 0xFFFF;                 // the "sit" choice

// bits 0-5 from (or piece for a drop), 6-11 to, 12-14 promotion piece (KNIGHT..QUEEN) or 7 = drop
using Move = uint16_t;
inline Move mk(int from, int to, int promo = 0) { return Move(from | to << 6 | promo << 12); }
inline int from_(Move m) { return m & 63; }
inline int to_(Move m) { return m >> 6 & 63; }
inline int extra(Move m) { return m >> 12 & 7; }
inline bool is_drop(Move m) { return extra(m) == 7; }

// ---- move numbering, same as bughouse_bot/onemind.py ----
constexpr int N_MOVES = 69 * 64;
constexpr int DF[8] = {0, 1, 1, 1, 0, -1, -1, -1}, DR[8] = {1, 1, 0, -1, -1, -1, 0, 1};
constexpr int NF[8] = {1, 2, 2, 1, -1, -2, -2, -1}, NR[8] = {2, 1, -1, -2, -2, -1, 1, 2};

struct Tables {
    int16_t plane[64][64];
    int8_t ray[64][8][8];                    // squares along each direction, -1 ends
    int8_t knight[64][9], king[64][9];
    Tables() {
        memset(plane, -1, sizeof plane);
        for (int s = 0; s < 64; s++) {
            int f = s & 7, r = s >> 3, nk = 0, nn = 0;
            for (int d = 0; d < 8; d++) {
                int k = 0;
                for (int i = 1; i < 8; i++) {
                    int x = f + DF[d] * i, y = r + DR[d] * i;
                    if (x < 0 || x > 7 || y < 0 || y > 7) break;
                    ray[s][d][k++] = int8_t(y * 8 + x);
                    plane[s][y * 8 + x] = int16_t(d * 7 + i - 1);
                }
                ray[s][d][k] = -1;
                if (k) king[s][nk++] = ray[s][d][0];
                int x = f + NF[d], y = r + NR[d];
                if (x >= 0 && x < 8 && y >= 0 && y < 8) {
                    knight[s][nn++] = int8_t(y * 8 + x);
                    plane[s][y * 8 + x] = int16_t(56 + d);
                }
            }
            king[s][nk] = knight[s][nn] = -1;
        }
    }
};
inline const Tables T;

// flip = 56 shows the board turned round (for the board where the team is Black)
inline int move_index(Move m, int flip) {
    if (is_drop(m)) return (64 + from_(m)) * 64 + (to_(m) ^ flip);
    int a = from_(m) ^ flip;
    return T.plane[a][to_(m) ^ flip] * 64 + a;
}

inline std::string sq_name(int s) { return {char('a' + (s & 7)), char('1' + (s >> 3))}; }
inline std::string uci(Move m) {
    if (is_drop(m)) return std::string(1, "PNBRQ"[from_(m)]) + "@" + sq_name(to_(m));
    std::string s = sq_name(from_(m)) + sq_name(to_(m));
    if (extra(m)) s += "pnbrq"[extra(m)];
    return s;
}

struct Board {
    int8_t sq[64];                           // 0 empty, 1-6 white PNBRQK, 7-12 black
    uint64_t promoted;
    uint8_t hand[2][5];
    uint8_t castle;                          // bits K Q k q
    int8_t ep;                               // square behind a pawn that just moved two, or -1
    uint8_t stm, king[2];

    static int color(int p) { return p > 6; }
    static int type(int p) { return (p - 1) % 6; }

    void set(const std::string& fen) {
        memset(this, 0, sizeof *this);
        ep = -1;
        size_t i = 0;
        int r = 7, f = 0;
        for (; fen[i] != '[' && fen[i] != ' '; i++) {
            char c = fen[i];
            if (c == '/') { r--; f = 0; }
            else if (c == '~') promoted |= 1ull << (r * 8 + f - 1);
            else if (c >= '1' && c <= '8') f += c - '0';
            else put(r * 8 + f++, c);
        }
        if (fen[i] == '[')
            for (i++; fen[i] != ']'; i++) {
                const char* p = strchr("PNBRQpnbrq", fen[i]);
                if (p) hand[(p - "PNBRQpnbrq") > 4][letter(fen[i])]++;
            }
        i = fen.find(' ', i) + 1;
        stm = fen[i] == 'b';
        for (i += 2; fen[i] != ' '; i++) {
            const char* p = strchr("KQkq", fen[i]);
            if (p && *p) castle |= 1 << int(std::string("KQkq").find(fen[i]));
        }
        if (fen[++i] != '-') ep = int8_t(fen[i] - 'a' + 8 * (fen[i + 1] - '1'));
    }
    static int letter(char c) {
        const char* L = "pnbrqk";
        return int(strchr(L, c | 32) - L);
    }
    void put(int s, char c) {
        int t = letter(c), col = c > 'Z';
        sq[s] = int8_t(t + 1 + 6 * col);
        if (t == KING) king[col] = uint8_t(s);
    }
    std::string fen() const {
        std::string o;
        for (int r = 7; r >= 0; r--) {
            int e = 0;
            for (int f = 0; f < 8; f++) {
                int p = sq[r * 8 + f];
                if (!p) { e++; continue; }
                if (e) { o += char('0' + e); e = 0; }
                o += " PNBRQKpnbrqk"[p];
                if (promoted >> (r * 8 + f) & 1) o += '~';
            }
            if (e) o += char('0' + e);
            if (r) o += '/';
        }
        o += '[';
        for (int c = 0; c < 2; c++)
            for (int t = QUEEN; t >= 0; t--) o += std::string(hand[c][t], "PNBRQpnbrq"[c * 5 + t]);
        o += stm ? "] b " : "] w ";
        for (int k = 0; k < 4; k++) if (castle >> k & 1) o += "KQkq"[k];
        if (!castle) o += '-';
        o += ' ';
        o += ep_usable() ? sq_name(ep) : "-";
        return o + " 0 1";
    }
    bool ep_usable() const {
        if (ep < 0) return false;
        int d = stm == WHITE ? -8 : 8, f = ep & 7, me = PAWN + 1 + 6 * stm;
        return (f > 0 && sq[ep + d - 1] == me) || (f < 7 && sq[ep + d + 1] == me);
    }

    bool attacked(int s, int by) const {
        int o = 1 + 6 * by;
        for (const int8_t* p = T.knight[s]; *p >= 0; p++) if (sq[int(*p)] == o + KNIGHT) return true;
        for (int d = 0; d < 8; d++) {
            const int8_t* p = T.ray[s][d];
            for (int k = 0; p[k] >= 0; k++) {
                int x = sq[int(p[k])];
                if (!x) continue;
                if (color(x) == by) {
                    int t = type(x);
                    if (t == QUEEN || t == (d & 1 ? BISHOP : ROOK)) return true;
                    if (k == 0) {
                        if (t == KING) return true;
                        // a white pawn attacks upwards, so it stands below: directions 3 and 5 from s
                        if (t == PAWN && (by == WHITE ? d == 3 || d == 5 : d == 1 || d == 7)) return true;
                    }
                }
                break;
            }
        }
        return false;
    }
    bool in_check() const { return attacked(king[stm], !stm); }

    // Plays a move; returns the captured piece type as it goes to the partner (pawn if promoted), or -1.
    int play(Move m) {
        int us = stm, to = to_(m), cap = -1, old_ep = ep;
        ep = -1;
        stm ^= 1;
        if (is_drop(m)) {
            int t = from_(m);
            sq[to] = int8_t(t + 1 + 6 * us);
            hand[us][t]--;
            return -1;
        }
        int a = from_(m), p = sq[a], t = type(p);
        uint64_t ab = 1ull << a, tb = 1ull << to;
        if (sq[to]) cap = promoted & tb ? PAWN : type(sq[to]);
        bool prom = promoted & ab;
        promoted &= ~(ab | tb);
        if (prom) promoted |= tb;
        sq[a] = 0;
        sq[to] = int8_t(p);
        if (t == PAWN) {
            if (to == old_ep && (to ^ a) & 7 && cap < 0) { sq[to + (us ? 8 : -8)] = 0; cap = PAWN; }
            if (abs(to - a) == 16) ep = int8_t((a + to) / 2);
            if (extra(m)) { sq[to] = int8_t(extra(m) + 1 + 6 * us); promoted |= tb; }
        } else if (t == KING) {
            king[us] = uint8_t(to);
            if (abs(to - a) == 2) {
                int rf = to > a ? a + 3 : a - 4, rt = (a + to) / 2;
                sq[rt] = sq[rf];
                sq[rf] = 0;
            }
        }
        if (castle) {
            auto touch = [&](int s) {
                if (s == 4) castle &= ~3; else if (s == 60) castle &= ~12;
                else if (s == 7) castle &= ~1; else if (s == 0) castle &= ~2;
                else if (s == 63) castle &= ~4; else if (s == 56) castle &= ~8;
            };
            touch(a); touch(to);
        }
        return cap;
    }

    bool leaves_king_safe(Move m) const {
        Board b = *this;
        b.play(m);
        return !b.attacked(b.king[stm], !stm);
    }

    void legal(std::vector<Move>& out) const {
        out.clear();
        const int us = stm, base = 6 * us, ks = king[us];
        const bool chk = in_check();
        // Pieces that may be pinned: the first own piece on a line from the king. Everything else is safe to move.
        uint64_t care = 1ull << ks;
        for (int d = 0; d < 8; d++) {
            const int8_t* p = T.ray[ks][d];
            for (int k = 0; p[k] >= 0; k++) if (sq[int(p[k])]) {
                if (color(sq[int(p[k])]) == us) care |= 1ull << p[k];
                break;
            }
        }
        auto add = [&](Move m, bool force = false) {
            if ((chk || force || care >> from_(m) & 1) && !leaves_king_safe(m)) return;
            out.push_back(m);
        };
        for (int s = 0; s < 64; s++) {
            int p = sq[s];
            if (!p || color(p) != us) continue;
            int t = type(p);
            auto step = [&](int to) { if (!sq[to] || color(sq[to]) != us) add(mk(s, to)); };
            if (t == PAWN) {
                int up = us ? -8 : 8, r = us ? 7 - (s >> 3) : s >> 3, f = s & 7;
                auto pawn = [&](int to, bool ep_) {
                    if (r == 6) {
                        if ((chk || care >> s & 1) && !leaves_king_safe(mk(s, to, QUEEN))) return;
                        for (int q = QUEEN; q >= KNIGHT; q--) out.push_back(mk(s, to, q));
                    } else add(mk(s, to), ep_);
                };
                if (!sq[s + up]) {
                    pawn(s + up, false);
                    if (r == 1 && !sq[s + 2 * up]) pawn(s + 2 * up, false);
                }
                for (int df = -1; df <= 1; df += 2) {
                    if (f + df < 0 || f + df > 7) continue;
                    int to = s + up + df;
                    if (sq[to] ? color(sq[to]) != us : to == ep) pawn(to, to == ep);
                }
            } else if (t == KNIGHT) {
                for (const int8_t* q = T.knight[s]; *q >= 0; q++) step(*q);
            } else if (t == KING) {
                for (const int8_t* q = T.king[s]; *q >= 0; q++) step(*q);
                if (!chk && s == (us ? 60 : 4)) {
                    int R = base + ROOK + 1;
                    if (castle >> (2 * us) & 1 && sq[s + 3] == R && !sq[s + 1] && !sq[s + 2] && !attacked(s + 1, !us) && !attacked(s + 2, !us))
                        out.push_back(mk(s, s + 2));
                    if (castle >> (2 * us + 1) & 1 && sq[s - 4] == R && !sq[s - 1] && !sq[s - 2] && !sq[s - 3] && !attacked(s - 1, !us) && !attacked(s - 2, !us))
                        out.push_back(mk(s, s - 2));
                }
            } else {
                for (int d = 0; d < 8; d++) {
                    if ((t == ROOK && d & 1) || (t == BISHOP && !(d & 1))) continue;
                    for (const int8_t* q = T.ray[s][d]; *q >= 0; q++) {
                        step(*q);
                        if (sq[int(*q)]) break;
                    }
                }
            }
        }
        const uint8_t* h = hand[us];
        if (!(h[0] | h[1] | h[2] | h[3] | h[4])) return;
        for (int s = 0; s < 64; s++) {
            if (sq[s]) continue;
            if (chk) {                       // a drop must block; what is dropped makes no difference
                Board b = *this;
                b.sq[s] = int8_t(base + QUEEN + 1);
                if (b.attacked(ks, !us)) continue;
            }
            for (int t = 0; t < 5; t++)
                if (h[t] && (t != PAWN || (s >= 8 && s < 56))) out.push_back(mk(t, s, 7));
        }
    }
};

inline const char* START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR[] w KQkq - 0 1";

}  // namespace bh
