// The one-mind net and its search for the browser: one search at a time, run in slices so the page can stop it.
// The search itself is cpp/selfplay.cpp, the same code that plays the training games.
#include "../../cpp/selfplay.cpp"
#include "net.h"

#include <chrono>

namespace {
Net net;
struct Job {
    Search s;
    Rng r{1};
    bool done = true;
} job;
std::string out;

double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

void answer(Search& S) {                      // asks the net about the waiting position and passes the answer on
    static std::vector<float> logits;
    const Query& q = S.q;
    Eval e;
    float t[2][4];
    logits.resize(q.idx.size() + 1);
    net.eval(q.sq, q.hand, q.castle, q.tm, q.clock, q.idx, logits.data(), &e.value, t);
    e.logits = logits.data();
    for (int k = 0; k < 2; k++) {
        double top = *std::max_element(t[k], t[k] + 4), sum = 0;
        for (int j = 0; j < 4; j++) sum += exp(t[k][j] - top);
        for (int j = 0; j < 4; j++) e.think[k][j] = float(exp(t[k][j] - top) / sum);
    }
    const bool root = S.leaf == 0;
    const double v = S.expand(e);
    if (root) S.begin_plan(e); else S.back(v);
}
std::string name(Move m) { return m == WAIT ? "wait" : uci(m); }
}  // namespace

extern "C" {

int web_load(const uint8_t* p, int len) { return net.load(p, size_t(len)); }

// clk: ms left as white 0, black 0, white 1, black 1. timed: use the clocks and choose how long to think, else take `sims` looks.
int web_begin(const char* f0, const char* f1, const double* clk, int b, int partner_sits, int timed, double sims, double sims_per_s,
              double moves_to_go, int sit) {
    Board bs[2];
    bs[0].set(f0); bs[1].set(f1);
    std::vector<Move> m;
    bs[b].legal(m);
    if (m.empty()) return 0;
    double c[2][2];
    memcpy(c, clk, sizeof c);
    TeamCfg t;
    t.timed = timed; t.sims = sims; t.sims_per_s = sims_per_s; t.moves_to_go = moves_to_go; t.sit = sit;
    job.s.begin(bs, c, b, t, &job.r, partner_sits);
    job.done = false;
    return 1;
}

// Searches for up to `ms`. Returns 1 when the search has ended by itself.
int web_run(double ms) {
    const double end = now_ms() + ms;
    while (!job.done) {
        answer(job.s);
        job.done = !job.s.advance();
        if (now_ms() >= end) break;
    }
    return job.done;
}

// What the search says now, as JSON. Picks the move the way Game::decide does.
const char* web_result() {
    const Search& s = job.s;
    if (s.nodes.empty() || !s.nodes[0].n) return "null";
    const Node& n = s.nodes[0];
    const Edge* e = &s.edges[n.first];
    auto rank = [](const Edge& x) { return x.N + 1e-3 * x.P; };
    int j = s.best();
    if (e[j].mv == WAIT && !(s.c.sit && s.me > 2000 && s.sit_pays())) {
        double top = -1;
        for (int i = 0; i < n.n; i++) if (e[i].mv != WAIT && rank(e[i]) > top) { top = rank(e[i]); j = i; }
    }
    std::vector<int> o(n.n);
    for (int i = 0; i < n.n; i++) o[i] = i;
    std::sort(o.begin(), o.end(), [&](int a, int b) { return rank(e[a]) > rank(e[b]); });
    double W = 0;
    int N = 0;
    for (int i = 0; i < n.n; i++) { W += e[i].W; N += e[i].N; }
    char t[160];
    snprintf(t, sizeof t, "{\"move\":\"%s\",\"looks\":%d,\"win\":%.4f,\"kind\":%d,\"top\":[", name(e[j].mv).c_str(), s.done, N ? W / N : n.value, s.kind);
    out = t;
    for (int k = 0; k < std::min(4, n.n); k++) {
        const Edge& x = e[o[k]];
        snprintf(t, sizeof t, "%s{\"m\":\"%s\",\"n\":%d,\"p\":%.4f,\"q\":%.4f}", k ? "," : "", name(x.mv).c_str(), x.N, x.P, x.N ? x.W / x.N : -1);
        out += t;
    }
    out += "],\"line\":[";                    // what it expects next, on both boards
    int at = 0, ei = n.first + j;
    for (int k = 0; k < 7 && ei >= 0; k++) {
        const Edge& x = s.edges[ei];
        snprintf(t, sizeof t, "%s[%d,\"%s\"]", k ? "," : "", s.nodes[at].at, name(x.mv).c_str());
        out += t;
        at = x.kid;
        if (at < 0) break;
        const Node& c = s.nodes[at];
        int top = 0;
        ei = -1;
        for (int i = 0; i < c.n; i++) if (s.edges[c.first + i].N > top) { top = s.edges[c.first + i].N; ei = c.first + i; }
    }
    return (out += "]}").c_str();
}
}
