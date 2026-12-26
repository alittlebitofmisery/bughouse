// Plays many two-board games at once with the one-mind net.
//
// Every game is a small state machine: it runs until its search needs the net,
// then waits. One call to bh_step hands back the net's answers and moves every
// game on to its next question, so the GPU sees one large batch per call.
// The search, clocks and match rules mirror bughouse_bot/timed.py, onemind_player.py
// and sim/match.py; tests/test_cpp.py checks that they agree move for move.
//
//   g++ -O3 -march=native -std=c++17 -shared -fPIC -pthread -o libbughouse.so selfplay.cpp
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>

#include "rules.h"

namespace bh {

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed = 0) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ull);
        z = (z ^ z >> 30) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ z >> 27) * 0x94d049bb133111ebull;
        return z ^ z >> 31;
    }
    double uni() { return double(next() >> 11) * 0x1.0p-53; }
    int below(int n) { return int(next() % uint64_t(n)); }
    double normal() { return sqrt(-2 * log(1 - uni())) * cos(6.283185307179586 * uni()); }
    double gamma(double a) {                 // Marsaglia-Tsang
        if (a < 1) return gamma(a + 1) * pow(1 - uni(), 1 / a);
        double d = a - 1.0 / 3, c = 1 / sqrt(9 * d);
        for (;;) {
            double x = normal(), v = 1 + c * x;
            if (v <= 0) continue;
            v = v * v * v;
            if (log(1 - uni()) < 0.5 * x * x + d - d * v + d * log(v)) return d * v;
        }
    }
};

enum { INSTANT, NORMAL, LONG, SIT };
constexpr double MIN_MOVE_MS = 100;
constexpr int START_MOVES = 20;              // moves counted as played in a game begun from a given position (see temp_moves)

// All settings are doubles, in this order; cpp/engine.py fills them in by name.
struct TeamCfg {
    double external = 0;                     // moves come from outside (Fairy-Stockfish)
    double net = 0;                          // which of the nets answers
    double timed = 1;                        // 0: every move costs 1 s and gets `sims` looks
    double sims = 200, sims_per_s = 200, moves_to_go = 35, sit = 1;
    double cpuct = 1.5, fpu = 0.15;
    double noise = 0, noise_alpha = 10;      // share of random noise on the first choices; alpha / number of moves
    double temp_moves = 0, temp = 1;         // first moves of a game are drawn by visit count
    double style = 0;                        // vary the pace between games, and ignore the net's urge to play fast now and then
    double sit_gain = 0.02;                  // sit only if the search expects this much more from it than from the best move
    double study = 0, study_sims = 0;        // this share of positions gets a deeper look after the move is chosen, to learn from
};
struct Cfg {
    double games = 1, seed = 1, minutes = 1, spread = 0, random_plies = 2, max_games = 0;
    double paired = 0;                       // teams swap sides every second game, same opening and clocks
    double record = 0, ply_cap = 600;
    double start_share = 0;                  // share of games that begin from a given position (bh_starts) instead of move 1
    TeamCfg team[2];
};
struct Start { Board bs[2]; double clock[2][2]; };       // clocks in ms, by board and color

struct Eval {                                // the net's answer for one position
    const float* logits;                     // one per listed move
    float value;                             // logit
    float think[2][4];                       // boards A and B, softmaxed
};
struct Query {                               // what the net is asked
    int net = 0;
    int8_t sq[2][64], hand[2][10], castle[2][4], tm[2];
    float clock[2][2];
    std::vector<int32_t> idx;
};

struct Edge { double W; float P; int32_t N, kid; Move mv; };
struct Node {
    Board b[2];
    double clk[2][2];
    double value = 0.5;
    int32_t first = 0, n = 0, visits = 0;
    uint8_t at = 0, ours = 0, over = 0, no_wait = 0;             // no_wait: the partner sits, so sitting too changes nothing
};

inline double sigmoid(double x) { return 1 / (1 + exp(-x)); }

struct Search {
    std::vector<Node> nodes;
    std::vector<Edge> edges;
    std::vector<std::pair<int, int>> path;
    std::vector<Move> mv;
    Query q;
    TeamCfg c;
    int team = 0, leaf = -1, done = 0, target = 0, stage = 0, kind = 0;
    int best_quick = -1, best_half = -1, half_at = 0;
    double me = 0, normal = 0, cap = 0, want[4];
    bool ignore_instant = false, studying = false;
    int best_normal = -1, normal_at = 0;
    Rng* rng = nullptr;

    static double step_ms(double ms) { return std::min(1500.0, std::max(MIN_MOVE_MS, ms / 35)); }

    void ask(int i) {                        // fill in the question for node i
        leaf = i;
        const Node& n = nodes[i];
        q.net = int(c.net);
        q.idx.clear();
        for (int s = 0; s < 2; s++) {        // s = 0: the board where the team is White
            int b = team ^ s;
            const Board& B = n.b[b];
            if (!s) memcpy(q.sq[0], B.sq, 64);
            else for (int k = 0; k < 64; k++) { int p = B.sq[k ^ 56]; q.sq[1][k] = int8_t(p ? (p > 6 ? p - 6 : p + 6) : 0); }
            for (int k = 0; k < 5; k++) { q.hand[s][k] = int8_t(B.hand[s][k]); q.hand[s][5 + k] = int8_t(B.hand[!s][k]); }
            for (int k = 0; k < 4; k++) q.castle[s][k] = B.castle >> (k ^ (s ? 2 : 0)) & 1;
            q.clock[s][0] = float(n.clk[b][s]);
            q.clock[s][1] = float(n.clk[b][!s]);
            q.tm[s] = B.stm == s;
        }
        n.b[n.at].legal(mv);
        int s = n.at ^ team;
        for (Move m : mv) q.idx.push_back(s * N_MOVES + move_index(m, s ? 56 : 0));
    }

    double expand(const Eval& e) {
        Node& n = nodes[leaf];
        n.value = sigmoid(e.value);
        n.first = int(edges.size());
        int s = n.at ^ team, k = int(mv.size());
        if (!k) edges.push_back({0, 1.f, 0, -1, Move(WAIT)});      // stuck but not mated: this board waits
        else {
            double top = -1e30, sum = 0;
            for (int i = 0; i < k; i++) top = std::max(top, double(e.logits[i]));
            for (int i = 0; i < k; i++) sum += exp(e.logits[i] - top);
            const bool may = c.timed && !n.no_wait;
            double p = may ? e.think[s][SIT] : 0;              // the net's own guess that this is a time to sit
            for (int i = 0; i < k; i++) edges.push_back({0, float(exp(e.logits[i] - top) / sum * (1 - p)), 0, -1, mv[i]});
            if (may) edges.push_back({0, float(p), 0, -1, Move(WAIT)});
        }
        n.n = int(edges.size()) - n.first;
        return n.value;
    }

    void begin(const Board* bs, const double clk[2][2], int b, const TeamCfg& cfg, Rng* r, bool partner_sits) {
        c = cfg; rng = r;
        nodes.clear(); edges.clear();
        nodes.emplace_back();
        Node& n = nodes[0];
        n.b[0] = bs[0]; n.b[1] = bs[1];
        memcpy(n.clk, clk, sizeof n.clk);
        n.at = uint8_t(b);
        team = b ^ bs[b].stm;                // team t is White on board t
        n.ours = 1;
        n.no_wait = partner_sits;
        me = clk[b][bs[b].stm];
        done = target = stage = kind = 0;
        best_quick = best_half = best_normal = -1;
        studying = clear = false;
        ask(0);
    }

    int run_to(double until_ms) { return int(std::max(0.0, until_ms) * c.sims_per_s / 1000); }

    void begin_plan(const Eval& e) {         // root is expanded: how long to think
        for (int i = 0; i < 4; i++) want[i] = e.think[nodes[0].at ^ team][i];
        Node& n = nodes[0];
        if (c.timed && !c.sit && edges[n.first + n.n - 1].mv == WAIT) edges[n.first + n.n - 1].P = 0;
        if (c.noise > 0 && n.n > 1) {
            std::vector<double> d(n.n);
            double sum = 0;
            for (double& x : d) sum += x = rng->gamma(c.noise_alpha / n.n);
            for (int i = 0; i < n.n; i++) {
                Edge& x = edges[n.first + i];
                if (x.mv == WAIT && !c.sit) continue;
                x.P = float(x.P * (1 - c.noise) + c.noise * d[i] / sum);
            }
        }
        ignore_instant = c.style > 0 && rng->uni() < 0.25;
        if (!c.timed) { target = n.n == 1 ? 0 : int(c.sims); stage = 9; return; }
        normal = std::max(0.0, me / c.moves_to_go - MIN_MOVE_MS);
        cap = std::min(me * 0.2, normal * (want[LONG] > want[NORMAL] ? 3 : 1));
        target = run_to(std::min(100.0, cap));
    }

    int best() const {                       // most looks, then the net's own order
        const Node& n = nodes[0];
        int j = 0;
        double top = -1;
        for (int i = 0; i < n.n; i++) {
            double x = edges[n.first + i].N + 1e-3 * edges[n.first + i].P;
            if (x > top) { top = x; j = i; }
        }
        return j;
    }

    // Whether the search found sitting better than the move it liked most. Looks alone don't show it: where
    // all choices are equally bad they follow the net's first guess, and learning from them feeds that guess.
    bool sit_pays() const {
        const Node& n = nodes[0];
        const Edge *w = nullptr, *m = nullptr;
        for (int i = 0; i < n.n; i++) {
            const Edge& e = edges[n.first + i];
            if (e.mv == WAIT) w = &e;
            else if (!m || e.N + 1e-3 * e.P > m->N + 1e-3 * m->P) m = &e;
        }
        if (!m) return true;
        return w && w->N && m->N && w->W / w->N >= m->W / m->N + c.sit_gain;
    }

    // One pass down the tree. True if it ended at a position the net must judge.
    bool simulate() {
        path.clear();
        int at = 0;
        double v;
        for (;;) {
            Node& n = nodes[at];
            double q0 = (n.ours ? n.value : 1 - n.value) - c.fpu, best = -1e30;
            double sq = sqrt(double(n.visits) + 1);
            int bi = 0;
            for (int i = 0; i < n.n; i++) {
                const Edge& e = edges[n.first + i];
                double x = (e.N ? e.W / e.N : q0) + c.cpuct * e.P * sq / (1 + e.N);
                if (x > best) { best = x; bi = i; }
            }
            int ei = n.first + bi;
            path.push_back({at, ei});
            int kid = edges[ei].kid;
            if (kid < 0) {
                kid = edges[ei].kid = make_child(at, edges[ei].mv);
                if (!nodes[kid].over) { ask(kid); return true; }
                v = nodes[kid].value;
                break;
            }
            at = kid;
            if (nodes[at].over) { v = nodes[at].value; break; }
        }
        back(v);
        return false;
    }

    void back(double v) {
        for (auto [ni, ei] : path) {
            nodes[ni].visits++;
            edges[ei].N++;
            edges[ei].W += nodes[ni].ours ? v : 1 - v;
        }
        done++;
    }

    int make_child(int at, Move m) {
        nodes.emplace_back();
        Node& n = nodes.back();
        const Node& p = nodes[at];
        memcpy(n.b, p.b, sizeof n.b);
        memcpy(n.clk, p.clk, sizeof n.clk);
        int b = p.at, side = p.b[b].stm;
        n.at = uint8_t(1 - b);
        n.ours = n.b[1 - b].stm == ((1 - b) ^ team);
        n.no_wait = m == WAIT && n.ours == p.ours;
        if (c.timed) {
            n.clk[b][side] -= step_ms(n.clk[b][side]);
            if (n.clk[b][side] <= 0) { n.over = 1; n.value = p.ours ? 0 : 1; return int(nodes.size()) - 1; }
        }
        if (m != WAIT) {
            int cp = n.b[b].play(m);
            if (cp >= 0) n.b[1 - b].hand[!side][cp]++;      // the partner plays the other colour
            if (n.b[b].in_check()) {
                n.b[b].legal(mv);
                if (mv.empty()) { n.over = 1; n.value = p.ours ? 1 : 0; }
            }
        }
        return int(nodes.size()) - 1;
    }

    // The move is decided; look further only to have something better to learn from.
    void study() {
        studying = true;
        target = int(c.study_sims);
        normal_at = std::max(done, run_to(normal));
    }

    // Carries on until the net is needed (true) or the time is used up (false).
    bool advance() {
        for (;;) {
            while (done < target) {
                if (stage == 1 && !studying && done == half_at) best_half = best();
                if (studying && done == normal_at) best_normal = best();
                if (simulate()) return true;
            }
            if (studying) return false;
            const Node& n = nodes[0];
            if (stage == 0) {
                kind = INSTANT;
                int mx = 0;
                float mp = 0;
                for (int i = 0; i < n.n; i++) { mx = std::max(mx, edges[n.first + i].N); mp = std::max(mp, edges[n.first + i].P); }
                clear = mx > 0.85 * std::max(1, n.visits) || mp > 0.9;
                best_quick = best();
                if (!done || clear || (want[INSTANT] > 0.6 && !ignore_instant)) return false;
                stage = 1; kind = NORMAL;
                target = run_to(normal);
                half_at = std::max(done, target / 2);
            } else if (stage == 1) {
                int a = 0, b = 0;
                for (int i = 0; i < n.n; i++) {
                    int x = edges[n.first + i].N;
                    if (x > a) { b = a; a = x; } else if (x > b) b = x;
                }
                if (!(n.n > 1 && b > 0.6 * a && cap > normal)) return false;
                stage = 2; kind = LONG;
                target = std::max(done, run_to(cap));
            } else return false;
        }
    }
    bool clear = false;
};

// One decision, kept as training data (White's view of both boards, as in the .npz files).
constexpr int TOP = 24;
struct Row {
    int8_t sq[2][64], hand[2][10], castle[2][4], white[2], mover, kind;
    int16_t played, sims, idx[TOP];
    float clock[2][2], prob[TOP], think[4], q, result, spent;
    int32_t game;
};
struct Done { int32_t game, winner, how, plies, swap; float ms; int32_t stats[2][8]; };       // winner: -1 none, else settings 0 or 1
enum { S_MOVES, S_SITS, S_FORCED, S_INSTANT, S_LONG, S_SIMS, S_THINK_MS };

struct Pending { double t = 0; Move mv = 0; bool sit = false; };

struct Game {
    int id = 0, swap = 0, plies = 0, moves = 0, active = -1, waiting = -1, stats[2][8];
    bool ended = false;
    Board bs[2];
    double clock[2][2], start[2], now;
    Pending pend[2];
    std::vector<int> todo;
    std::vector<Row> rows;
    double pace[2][2];
    Rng rng;
    Search s;
    std::vector<Move> mv;

    int team_of(int b) const { return b ^ bs[b].stm; }
    int cfg_of(int team) const { return team ^ swap; }

    void begin(int gid, const Cfg& c, const std::vector<Start>& starts) {
        id = gid; plies = moves = 0; active = waiting = -1; ended = false; now = 0;
        swap = c.paired ? gid & 1 : 0;
        memset(stats, 0, sizeof stats);
        uint64_t seed = uint64_t(c.seed) * 1000003 + uint64_t(c.paired ? gid / 2 : gid);
        rng = Rng(seed * 0x9e3779b97f4a7c15ull);
        for (bool ok = false; !ok;) {
            ok = true;
            for (int b = 0; b < 2; b++) {
                bs[b].set(START);
                for (int i = 0; i < int(c.random_plies); i++) {
                    bs[b].legal(mv);
                    if (mv.empty()) { ok = false; break; }
                    bs[b].play(mv[rng.below(int(mv.size()))]);
                }
                bs[b].legal(mv);
                if (mv.empty()) ok = false;
            }
        }
        for (int b = 0; b < 2; b++) {
            start[b] = 0;
            for (int k = 0; k < 2; k++) clock[b][k] = c.minutes * 60000 * (1 - c.spread * rng.uni());
        }
        if (!starts.empty() && rng.uni() < c.start_share) {
            const Start& p = starts[rng.below(int(starts.size()))];
            for (int b = 0; b < 2; b++) {
                bs[b] = p.bs[b];             // the clocks vary a little, so the same position isn't always the same game
                for (int k = 0; k < 2; k++) clock[b][k] = p.clock[b][k] * (0.8 + 0.4 * rng.uni());
            }
            moves = START_MOVES;
        }
        rng = Rng(rng.next() + uint64_t(gid) * 7919);
        for (int b = 0; b < 2; b++) for (int k = 0; k < 2; k++) pace[b][k] = rng.uni();
        rows.clear();
        pend[0] = pend[1] = Pending();
        todo = {1, 0};                       // board 0 first
    }

    void clocks(double out[2][2]) const {
        for (int b = 0; b < 2; b++) for (int k = 0; k < 2; k++) out[b][k] = clock[b][k] - (bs[b].stm == k ? now - start[b] : 0);
    }

    enum Stop { NET, OUTSIDE, OVER };

    Stop run(const Cfg& c) {
        for (;;) {
            if (active >= 0) {
                if (s.advance()) return NET;
                if (!s.studying) {
                    decide(c);
                    if (c.record && s.c.study > 0 && s.done < s.c.study_sims && s.nodes[0].n > 1 && rng.uni() < s.c.study) { s.study(); continue; }
                }
                if (c.record) record(active);
                active = -1;
            } else if (!todo.empty()) {
                int b = todo.back();
                todo.pop_back();
                int t = cfg_of(team_of(b));
                TeamCfg tc = c.team[t];
                bs[b].legal(mv);
                if (mv.empty()) {
                    stats[t][S_FORCED]++;
                    pend[b] = {now + (tc.external || !tc.timed ? 1000 : 500), 0, true};
                } else if (tc.external) { waiting = b; return OUTSIDE; }
                else {
                    if (tc.style > 0) tc.moves_to_go = 20 + 35 * pace[b][bs[b].stm];
                    double clk[2][2];
                    clocks(clk);
                    active = b;
                    s.begin(bs, clk, b, tc, &rng, pend[1 - b].sit && team_of(1 - b) == team_of(b));
                    return NET;              // the first position is always asked
                }
            } else if (event(c)) return OVER;
        }
    }

    int chosen = -1;                         // choice at the root, and what it cost
    double cost = 0;

    void decide(const Cfg&) {                // the search on board `active` is over
        int b = active, t = cfg_of(team_of(b));
        const Node& n = s.nodes[0];
        const Edge* e = &s.edges[n.first];
        const TeamCfg& tc = s.c;
        int j = s.best();
        double spent = tc.timed ? MIN_MOVE_MS + s.done * 1000 / tc.sims_per_s : 1000;
        if (moves < tc.temp_moves && s.done > 0) {
            double sum = 0;
            for (int i = 0; i < n.n; i++) sum += pow(double(e[i].N), 1 / tc.temp);
            double x = rng.uni() * sum;
            for (int i = 0; i < n.n; i++) {
                x -= pow(double(e[i].N), 1 / tc.temp);
                if (x < 0) { j = i; break; }
            }
        }
        bool sit = e[j].mv == WAIT;
        if (sit && !(tc.sit && s.me > 2000 && s.sit_pays())) {
            sit = false;
            double top = -1;
            for (int i = 0; i < n.n; i++)
                if (e[i].mv != WAIT && e[i].N + 1e-3 * e[i].P > top) { top = e[i].N + 1e-3 * e[i].P; j = i; }
        }
        stats[t][S_SIMS] += s.done;
        stats[t][S_THINK_MS] += int(spent);
        if (sit) { stats[t][S_SITS]++; spent = std::max(spent, 500.0); }
        else { stats[t][S_MOVES]++; stats[t][S_INSTANT] += s.kind == INSTANT; stats[t][S_LONG] += s.kind == LONG; }
        chosen = sit ? -1 : j;
        cost = spent;
        pend[b] = {now + spent, sit ? Move(0) : e[j].mv, sit};
    }

    void record(int b) {
        const Node& n = s.nodes[0];
        const Edge* e = &s.edges[n.first];
        const int j = chosen;
        Row r;
        memset(&r, 0, sizeof r);
        for (int k = 0; k < 2; k++) {
            const Board& B = bs[k];
            memcpy(r.sq[k], B.sq, 64);
            for (int i = 0; i < 10; i++) r.hand[k][i] = int8_t(B.hand[i / 5][i % 5]);
            for (int i = 0; i < 4; i++) r.castle[k][i] = B.castle >> i & 1;
            r.white[k] = !B.stm;
            for (int i = 0; i < 2; i++) r.clock[k][i] = float(n.clk[k][i]);
        }
        r.mover = int8_t(b);
        r.kind = int8_t(j < 0 ? SIT : s.kind);
        r.played = int16_t(j < 0 ? -1 : move_index(e[j].mv, 0));
        r.sims = int16_t(std::min(s.done, 32767));
        r.game = id;
        r.spent = float(cost);
        // Moves by looks received. Promotions share one number, so their looks are added up.
        int sits = 0, total = 0, seen = 0;
        double W = 0;
        std::vector<std::pair<int, int>> v;
        for (int i = 0; i < n.n; i++) {
            W += e[i].W;
            seen += e[i].N;
            if (e[i].mv == WAIT) { sits = e[i].N; continue; }
            if (!e[i].N) continue;
            int x = move_index(e[i].mv, 0);
            auto it = std::find_if(v.begin(), v.end(), [&](auto& p) { return p.second == x; });
            if (it == v.end()) v.push_back({e[i].N, x}); else it->first += e[i].N;
            total += e[i].N;
        }
        std::sort(v.rbegin(), v.rend());
        int k = std::min(int(v.size()), TOP), kept = 0;
        for (int i = 0; i < k; i++) kept += v[i].first;
        for (int i = 0; i < TOP; i++) {
            r.idx[i] = int16_t(i < k ? v[i].second : -1);
            r.prob[i] = i < k ? float(v[i].first) / float(kept) : 0;
        }
        double q = seen ? W / seen : n.value;                       // the mover's team
        r.q = float(s.team == 0 ? q : 1 - q);
        // How long this position deserved, read off the search itself: a quick look was enough,
        // or the choice was still changing late on. Unknown (all zero) if it never looked further.
        int top = s.best();
        double share = seen ? double(e[top].N) / seen : 0;
        int cls = -1;
        if (s.studying) cls = s.best_quick == top && share > 0.5 ? INSTANT : s.best_normal >= 0 && s.best_normal != top ? LONG : NORMAL;
        else if (s.clear) cls = INSTANT;
        else if (s.stage >= 1) cls = s.best_quick == top && share > 0.7 ? INSTANT : s.best_half >= 0 && s.best_half != top ? LONG : NORMAL;
        if (seen && s.stage < 9 && cls >= 0) {
            float ps = s.sit_pays() ? float(sits) / float(seen) : 0;
            r.think[SIT] = ps;
            r.think[cls] += 1 - ps;
        }
        rows.push_back(r);
    }

    int loser = -1, how = 0;                 // how: 0 mate, 1 flag, 2 ply cap
    bool event(const Cfg& c) {
        int b = 0;
        double t = 1e300;
        bool flag = false;
        for (int k = 0; k < 2; k++) {
            double ft = start[k] + clock[k][bs[k].stm], x = std::min(ft, pend[k].t);
            if (x < t) { t = x; b = k; flag = ft < pend[k].t; }
        }
        now = t;
        if (flag) { loser = team_of(b); how = 1; return true; }
        clock[b][bs[b].stm] -= now - start[b];
        start[b] = now;
        if (pend[b].sit) { todo = {b}; return false; }
        int side = bs[b].stm, cp = bs[b].play(pend[b].mv);
        plies++; moves++;
        todo = {b};
        if (cp >= 0) {
            bs[1 - b].hand[!side][cp]++;
            if (pend[1 - b].sit) {           // a sitting player looks again when a piece lands
                clock[1 - b][bs[1 - b].stm] -= now - start[1 - b];
                start[1 - b] = now;
                todo = {b, 1 - b};
            }
        }
        if (bs[b].in_check()) {
            bs[b].legal(mv);
            if (mv.empty()) { loser = team_of(b); how = 0; return true; }
        }
        if (plies > c.ply_cap) { loser = -1; how = 2; return true; }
        return false;
    }
};

struct Pool {                                // runs f(i) for i < n on all threads
    std::vector<std::thread> th;
    std::mutex m;
    std::condition_variable go, fin;
    std::function<void(int)> f;
    std::atomic<int> next{0};
    int n = 0, busy = 0, round = 0;
    bool quit = false;
    explicit Pool(int k) { for (int i = 1; i < k; i++) th.emplace_back([this] { loop(); }); }
    ~Pool() {
        { std::lock_guard<std::mutex> l(m); quit = true; }
        go.notify_all();
        for (auto& t : th) t.join();
    }
    void work() { for (int i; (i = next.fetch_add(8)) < n;) for (int k = i; k < std::min(n, i + 8); k++) f(k); }
    void loop() {
        for (int seen = 0;;) {
            { std::unique_lock<std::mutex> l(m); go.wait(l, [&] { return quit || round != seen; }); if (quit) return; seen = round; }
            work();
            { std::lock_guard<std::mutex> l(m); if (!--busy) fin.notify_one(); }
        }
    }
    void run(int count, std::function<void(int)> g) {
        { std::lock_guard<std::mutex> l(m); f = std::move(g); n = count; next = 0; busy = int(th.size()); round++; }
        go.notify_all();
        work();
        std::unique_lock<std::mutex> l(m);
        fin.wait(l, [&] { return !busy; });
    }
};

struct Engine {
    Cfg c;
    Pool pool;
    std::vector<std::unique_ptr<Game>> g;
    std::vector<Game::Stop> st;
    std::vector<int> slot, off;              // batch row and first move of each waiting game
    std::mutex m;
    int next_id = 0;
    std::vector<Start> starts;
    std::vector<Row> rows;
    std::vector<Done> over;
    std::vector<int8_t> live;

    Engine(const Cfg& cfg, int threads) : c(cfg), pool(threads) {
        int n = int(c.games);
        st.assign(n, Game::OVER); live.assign(n, 0); slot.assign(n, -1); off.assign(n + 1, 0);
        for (int i = 0; i < n; i++) g.push_back(std::make_unique<Game>());
        for (int i = 0; i < n; i++) fresh(i);
    }
    bool fresh(int i) {
        std::lock_guard<std::mutex> l(m);
        live[i] = !c.max_games || next_id < c.max_games;
        if (live[i]) g[i]->begin(next_id++, c, starts);
        return live[i];
    }
    void go_on(int i) {
        while (live[i]) {
            Game& G = *g[i];
            st[i] = G.run(c);
            if (st[i] != Game::OVER) return;
            Done d;
            memset(&d, 0, sizeof d);
            d.game = G.id; d.how = G.how; d.plies = G.plies; d.swap = G.swap; d.ms = float(G.now);
            d.winner = G.loser < 0 ? -1 : G.cfg_of(1 - G.loser);
            memcpy(d.stats, G.stats, sizeof d.stats);
            float res = G.loser < 0 ? 0.5f : G.loser == 1 ? 1.f : 0.f;       // team 0's result
            for (Row& r : G.rows) r.result = res;
            { std::lock_guard<std::mutex> l(m); over.push_back(d); rows.insert(rows.end(), G.rows.begin(), G.rows.end()); }
            fresh(i);
        }
    }
};

}  // namespace bh

using namespace bh;
extern "C" {

int bh_cfg_size() { return int(sizeof(Cfg) / sizeof(double)); }
int bh_row_size() { return int(sizeof(Row)); }
int bh_done_size() { return int(sizeof(Done)); }

Engine* bh_new(const double* cfg, int threads) {
    Cfg c;
    memcpy(&c, cfg, sizeof c);
    return new Engine(c, threads);
}
void bh_free(Engine* e) { delete e; }
// Positions that `start_share` of the games begin from. fens: 256 bytes each (both boards, "\n" between);
// clocks: ms, by board and color. Call it before the first step: all games are set up again.
// Returns how many were kept; positions where a player to move has no legal move are left out.
int bh_starts(Engine* e, int n, const char* fens, const double* clocks) {
    std::vector<Move> v;
    e->starts.clear();
    for (int i = 0; i < n; i++) {
        std::string f = fens + 256 * i;
        size_t cut = f.find('\n');
        Start p;
        p.bs[0].set(f.substr(0, cut)); p.bs[1].set(f.substr(cut + 1));
        memcpy(p.clock, clocks + 4 * i, sizeof p.clock);
        bool ok = true;
        for (int b = 0; b < 2; b++) { p.bs[b].legal(v); ok = ok && !v.empty(); }
        if (ok) e->starts.push_back(p);
    }
    e->next_id = 0;
    for (int i = 0; i < int(e->g.size()); i++) e->fresh(i);
    return int(e->starts.size());
}

// Takes the net's answers to the last batch (row order as given out), moves every game on, and
// writes the next batch. logits: one per entry of idx. Returns the number of rows; *n_idx their moves.
int bh_step(Engine* e, const float* logits, const float* value, const float* think, int8_t* sq, int8_t* hand,
            int8_t* castle, int8_t* tm, float* clock, int32_t* net, int32_t* row, int32_t* idx, int cap_idx, int* n_idx) {
    int n = int(e->g.size());
    e->pool.run(n, [&](int i) {
        int s = e->slot[i];
        if (s >= 0) {
            Eval ev;
            ev.logits = logits + e->off[i];
            ev.value = value[s];
            for (int k = 0; k < 2; k++) {
                const float* t = think + s * 8 + k * 4;
                double top = std::max({t[0], t[1], t[2], t[3]}), sum = 0;
                for (int j = 0; j < 4; j++) sum += exp(t[j] - top);
                for (int j = 0; j < 4; j++) ev.think[k][j] = float(exp(t[j] - top) / sum);
            }
            Search& S = e->g[i]->s;
            bool root = S.leaf == 0;
            double v = S.expand(ev);
            if (root) S.begin_plan(ev); else S.back(v);
            e->slot[i] = -1;
        } else if (e->live[i] && e->st[i] == Game::OUTSIDE && e->g[i]->waiting >= 0) return;
        e->go_on(i);
    });
    int k = 0, m = 0;
    for (int i = 0; i < n; i++) {
        if (!e->live[i] || e->st[i] != Game::NET) continue;
        int len = int(e->g[i]->s.q.idx.size());
        if (m + len > cap_idx) return -1;
        e->slot[i] = k++;
        e->off[i] = m;
        m += len;
    }
    e->pool.run(n, [&](int i) {
        int s = e->slot[i];
        if (s < 0) return;
        const Query& q = e->g[i]->s.q;
        memcpy(sq + s * 128, q.sq, 128);
        memcpy(hand + s * 20, q.hand, 20);
        memcpy(castle + s * 8, q.castle, 8);
        memcpy(tm + s * 2, q.tm, 2);
        memcpy(clock + s * 4, q.clock, 16);
        net[s] = q.net;
        for (size_t j = 0; j < q.idx.size(); j++) { row[e->off[i] + j] = s; idx[e->off[i] + j] = q.idx[j]; }
    });
    *n_idx = m;
    return k;
}

// Positions waiting for an outside player. fens: 256 bytes per game (both boards, "\n" between).
// clocks: mover, opponent, partner, partner's opponent.
int bh_outside(Engine* e, int32_t* game, int32_t* on, char* fens, double* clocks) {
    int k = 0;
    for (int i = 0; i < int(e->g.size()); i++) {
        Game& G = *e->g[i];
        if (!e->live[i] || e->st[i] != Game::OUTSIDE || G.waiting < 0) continue;
        int b = G.waiting, me = G.bs[b].stm;
        std::string f = G.bs[b].fen() + "\n" + G.bs[1 - b].fen();
        snprintf(fens + 256 * k, 256, "%s", f.c_str());
        double c[2][2];
        G.clocks(c);
        clocks[4 * k] = c[b][me]; clocks[4 * k + 1] = c[b][!me];
        clocks[4 * k + 2] = c[1 - b][!me]; clocks[4 * k + 3] = c[1 - b][me];
        game[k] = i;
        on[k++] = b;
    }
    return k;
}
// The outside player's move (UCI), at a cost in ms. Returns 0 if the move is not legal.
int bh_answer(Engine* e, int i, const char* move, double ms) {
    Game& G = *e->g[i];
    int b = G.waiting, t = G.cfg_of(G.team_of(b));
    G.bs[b].legal(G.mv);
    for (Move m : G.mv)
        if (uci(m) == move) {
            G.pend[b] = {G.now + ms, m, false};
            G.stats[t][S_MOVES]++;
            G.stats[t][S_THINK_MS] += int(ms);
            G.waiting = -1;
            return 1;
        }
    return 0;
}

int bh_live(Engine* e) { int k = 0; for (int8_t x : e->live) k += x; return k; }
int bh_rows(Engine* e) { return int(e->rows.size()); }
int bh_dones(Engine* e) { return int(e->over.size()); }
void bh_take(Engine* e, void* rows, void* dones) {
    memcpy(rows, e->rows.data(), e->rows.size() * sizeof(Row));
    memcpy(dones, e->over.data(), e->over.size() * sizeof(Done));
    e->rows.clear(); e->over.clear();
}

// ---- for the tests ----
int bh_legal(const char* fen, char* out) {
    Board b;
    b.set(fen);
    std::vector<Move> v;
    b.legal(v);
    std::string s;
    for (Move m : v) s += uci(m) + " ";
    strcpy(out, s.c_str());
    return int(v.size());
}
int bh_index(const char* fen, const char* move, int flip) {
    Board b; b.set(fen);
    std::vector<Move> v; b.legal(v);
    for (Move m : v) if (uci(m) == move) return move_index(m, flip ? 56 : 0);
    return -1;
}
// Returns captured piece type (or -1) + 10 if it gives check; the new FEN goes to out.
int bh_play(const char* fen, const char* move, char* out) {
    Board b; b.set(fen);
    std::vector<Move> v; b.legal(v);
    for (Move m : v) if (uci(m) == move) {
        int cp = b.play(m);
        strcpy(out, b.fen().c_str());
        return cp + (b.in_check() ? 10 : 0);
    }
    return -99;
}
// A single search, driven one position at a time.
struct One { Search s; Rng r{1}; };
One* bh_one(const char* f0, const char* f1, const double* clk, int b, int partner_sits, const double* team_cfg) {
    One* o = new One;
    Board bs[2];
    bs[0].set(f0); bs[1].set(f1);
    double c[2][2];
    memcpy(c, clk, sizeof c);
    TeamCfg t;
    memcpy(&t, team_cfg, sizeof t);
    o->s.begin(bs, c, b, t, &o->r, partner_sits);
    return o;
}
int bh_one_ask(One* o, int8_t* sq, int8_t* hand, int8_t* castle, int8_t* tm, float* clock, int32_t* idx) {
    const Query& q = o->s.q;
    memcpy(sq, q.sq, 128); memcpy(hand, q.hand, 20); memcpy(castle, q.castle, 8); memcpy(tm, q.tm, 2); memcpy(clock, q.clock, 16);
    std::copy(q.idx.begin(), q.idx.end(), idx);
    return int(q.idx.size());
}
int bh_one_tell(One* o, const float* logits, float value, const float* think) {
    Eval e;
    e.logits = logits; e.value = value;
    memcpy(e.think, think, sizeof e.think);
    bool root = o->s.leaf == 0;
    double v = o->s.expand(e);
    if (root) o->s.begin_plan(e); else o->s.back(v);
    return o->s.advance();
}
// Visit counts at the root; out gets "move:looks " pairs. Returns looks taken.
int bh_one_result(One* o, char* out, int* kind) {
    std::string s;
    const Node& n = o->s.nodes[0];
    for (int i = 0; i < n.n; i++) {
        const Edge& e = o->s.edges[n.first + i];
        s += (e.mv == WAIT ? std::string("wait") : uci(e.mv)) + ":" + std::to_string(e.N) + " ";
    }
    strcpy(out, s.c_str());
    *kind = o->s.kind;
    return o->s.done;
}
void bh_one_free(One* o) { delete o; }
}
