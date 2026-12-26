// The one-mind net (train/onemind_net.py) on one CPU core, for the browser. Reads the file made by play/export_net.py.
// 3x3 layers use Winograd's F(4x4, 3x3): the 8x8 board is 2x2 tiles, and each layer needs a quarter of the multiplications.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace bh {

typedef float v4 __attribute__((vector_size(16), aligned(16)));
inline v4 splat(float x) { return v4{x, x, x, x}; }

struct Buf {                                  // 16-byte aligned floats
    std::vector<v4> d;
    void size(size_t n) { d.assign((n + 3) / 4, splat(0)); }
    float* f() { return reinterpret_cast<float*>(d.data()); }
    const float* f() const { return reinterpret_cast<const float*>(d.data()); }
};

struct Linear {
    int in = 0, out = 0;
    std::vector<float> w, b;
    void run(const float* x, float* y) const {
        for (int o = 0; o < out; o++) {
            const float* r = &w[size_t(o) * in];
            v4 s = splat(0);
            int i = 0;
            for (; i + 4 <= in; i += 4) { v4 p, q; memcpy(&p, r + i, 16); memcpy(&q, x + i, 16); s += p * q; }
            float t = s[0] + s[1] + s[2] + s[3];
            for (; i < in; i++) t += r[i] * x[i];
            y[o] = t + b[o];
        }
    }
};

struct Conv {                                 // both boards at once; channels last, counts are multiples of 4 (in) and 8 (out)
    int in = 0, out = 0;
    Buf w;                                    // [36][out / 8][in][8]
    std::vector<float> bias;

    void set(int real_in, int out_, const float* k, const float* b) {        // k: [out][real_in][3][3]
        static const float G[6][3] = {{.25f, 0, 0}, {-1 / 6.f, -1 / 6.f, -1 / 6.f}, {-1 / 6.f, 1 / 6.f, -1 / 6.f},
                                      {1 / 24.f, 1 / 12.f, 1 / 6.f}, {1 / 24.f, -1 / 12.f, 1 / 6.f}, {0, 0, 1}};
        in = (real_in + 3) & ~3; out = out_;
        w.size(size_t(36) * in * out);
        bias.assign(b, b + out);
        for (int o = 0; o < out; o++) for (int i = 0; i < real_in; i++) {
            const float* c = k + (size_t(o) * real_in + i) * 9;
            float t[6][3];
            for (int a = 0; a < 6; a++) for (int x = 0; x < 3; x++) t[a][x] = G[a][0] * c[x] + G[a][1] * c[3 + x] + G[a][2] * c[6 + x];
            for (int a = 0; a < 6; a++) for (int e = 0; e < 6; e++)
                w.f()[((size_t(a * 6 + e) * (out / 8) + o / 8) * in + i) * 8 + o % 8] = t[a][0] * G[e][0] + t[a][1] * G[e][1] + t[a][2] * G[e][2];
        }
    }

    // x: [2][64][in] -> y: [2][64][out]
    void run(const float* x, float* y, Buf& tmp) const {
        const int ni = in / 4, no = out / 4;
        const size_t need = size_t(36) * 8 * (in + out);
        if (tmp.d.size() * 4 < need) tmp.size(need);
        v4* V = tmp.d.data();                 // [36][8][in]
        v4* U = V + size_t(36) * 8 * ni;      // [36][8][out]
        static const v4 zero[256] = {};
        for (int t = 0; t < 8; t++) {
            const v4* X = reinterpret_cast<const v4*>(x) + size_t(t >> 2) * 64 * ni;
            const int r0 = (t >> 1 & 1) * 4 - 1, c0 = (t & 1) * 4 - 1;
            const v4* p[36];
            for (int r = 0; r < 6; r++) for (int c = 0; c < 6; c++) {
                int R = r0 + r, C = c0 + c;
                p[r * 6 + c] = R < 0 || R > 7 || C < 0 || C > 7 ? zero : X + size_t(R * 8 + C) * ni;
            }
            for (int i = 0; i < ni; i++) {
                v4 a[36], b[36];
                for (int k = 0; k < 36; k++) a[k] = p[k][i];
                for (int k = 0; k < 6; k++) in6(a + k, 6, b + k, 6);
                for (int k = 0; k < 6; k++) in6(b + 6 * k, 1, a + 6 * k, 1);
                for (int k = 0; k < 36; k++) V[(size_t(k) * 8 + t) * ni + i] = a[k];
            }
        }
        for (int k = 0; k < 36; k++) {
            const float* A = reinterpret_cast<const float*>(V + size_t(k) * 8 * ni);
            v4* O = U + size_t(k) * 8 * no;
            const v4* W = w.d.data() + size_t(k) * (out / 4) * in;
            for (int o = 0; o < out / 8; o++, W += 2 * in)
                for (int t = 0; t < 8; t += 4) {
                    const float *a0 = A + size_t(t) * in, *a1 = a0 + in, *a2 = a1 + in, *a3 = a2 + in;
                    v4 s0{}, s1{}, s2{}, s3{}, s4{}, s5{}, s6{}, s7{};
                    for (int i = 0; i < in; i++) {
                        const v4 w0 = W[2 * i], w1 = W[2 * i + 1];
                        v4 z = splat(a0[i]); s0 += z * w0; s1 += z * w1;
                        z = splat(a1[i]); s2 += z * w0; s3 += z * w1;
                        z = splat(a2[i]); s4 += z * w0; s5 += z * w1;
                        z = splat(a3[i]); s6 += z * w0; s7 += z * w1;
                    }
                    v4* q = O + size_t(t) * no + 2 * o;
                    q[0] = s0; q[1] = s1; q[no] = s2; q[no + 1] = s3; q[2 * no] = s4; q[2 * no + 1] = s5; q[3 * no] = s6; q[3 * no + 1] = s7;
                }
        }
        for (int t = 0; t < 8; t++) {
            v4* Y = reinterpret_cast<v4*>(y) + size_t(t >> 2) * 64 * no;
            const int r0 = (t >> 1 & 1) * 4, c0 = (t & 1) * 4;
            for (int i = 0; i < no; i++) {
                v4 a[36], b[24], c[16], bs;
                memcpy(&bs, &bias[size_t(i) * 4], 16);
                for (int k = 0; k < 36; k++) a[k] = U[(size_t(k) * 8 + t) * no + i];
                for (int k = 0; k < 6; k++) out6(a + k, 6, b + k, 6);
                for (int k = 0; k < 4; k++) out6(b + 6 * k, 1, c + 4 * k, 1);
                for (int r = 0; r < 4; r++) for (int s = 0; s < 4; s++) Y[size_t((r0 + r) * 8 + c0 + s) * no + i] = c[r * 4 + s] + bs;
            }
        }
    }
    static void in6(const v4* a, int s, v4* o, int q) {
        const v4 two = splat(2), four = splat(4), five = splat(5);
        const v4 a0 = a[0], a1 = a[s], a2 = a[2 * s], a3 = a[3 * s], a4 = a[4 * s], a5 = a[5 * s];
        o[0] = four * a0 - five * a2 + a4;
        v4 p = a4 - four * a2, r = a3 - four * a1;
        o[q] = p + r; o[2 * q] = p - r;
        p = a4 - a2; r = two * (a3 - a1);
        o[3 * q] = p + r; o[4 * q] = p - r;
        o[5 * q] = four * a1 - five * a3 + a5;
    }
    static void out6(const v4* a, int s, v4* o, int q) {
        const v4 two = splat(2), four = splat(4), eight = splat(8);
        const v4 p = a[s] + a[2 * s], m = a[s] - a[2 * s], P = a[3 * s] + a[4 * s], M = a[3 * s] - a[4 * s];
        o[0] = a[0] + p + P;
        o[q] = m + two * M;
        o[2 * q] = p + four * P;
        o[3 * q] = m + eight * M + a[5 * s];
    }
};

struct Net {
    int ch = 0, blocks = 0, cross = 1;
    Conv stem, pol;
    struct Block { Conv c1, c2; Linear m0, m2; };
    std::vector<Block> b;
    Linear pol1, v0, v2, k0, k2, g0, g2, t0, t2;
    Buf x, y, z, in, tmp;

    // File: "BHN2", ch, blocks, cross (int32), then every weight as a 16-bit float, in the order read here.
    bool load(const uint8_t* p, size_t len) {
        int32_t h[3];
        if (len < 16 || memcmp(p, "BHN2", 4)) return false;
        memcpy(h, p + 4, 12);
        ch = h[0]; blocks = h[1]; cross = h[2];
        if (ch < 8 || ch > 1024 || ch % 8 || blocks < 1 || blocks > 100) return false;
        const uint8_t *q = p + 16, *end = p + len;
        bool ok = true;
        auto take = [&](size_t n) {
            std::vector<float> v(n);
            if (size_t(end - q) < 2 * n) { ok = false; return v; }
            for (size_t i = 0; i < n; i++, q += 2) v[i] = half(uint16_t(q[0] | q[1] << 8));
            return v;
        };
        auto conv = [&](Conv& c, int i, int o) { auto w = take(size_t(i) * o * 9), s = take(o); if (ok) c.set(i, o, w.data(), s.data()); };
        auto lin = [&](Linear& l, int i, int o) { l.in = i; l.out = o; l.w = take(size_t(i) * o); l.b = take(o); };
        const int two = cross ? 2 : 1;
        conv(stem, 31, ch);
        lin(k0, 12, 32); lin(k2, 32, ch);
        lin(g0, 10, 32); lin(g2, 32, ch);
        b.assign(blocks, {});
        for (Block& B : b) { conv(B.c1, ch, ch); conv(B.c2, ch, ch); lin(B.m0, 2 * ch * two, ch); lin(B.m2, ch, 2 * ch); }
        conv(pol, ch, ch); lin(pol1, ch, 69);
        lin(v0, 2 * ch * two, 128); lin(v2, 128, 1);
        lin(t0, 2 * ch, 64); lin(t2, 64, 4);
        x.size(size_t(128) * ch); y.size(size_t(128) * ch); z.size(size_t(128) * ch); in.size(128 * 32);
        return ok && q == end;
    }
    static float half(uint16_t h) {
        int e = h >> 10 & 31, m = h & 1023;
        float f = e == 0 ? std::ldexp(float(m), -24) : std::ldexp(float(m + 1024), e - 25);
        return h >> 15 ? -f : f;
    }

    // Same inputs as OneMind.forward for one position; logits only for the moves in idx (board * 4416 + move number).
    void eval(const int8_t (*sq)[64], const int8_t (*hand)[10], const int8_t (*castle)[4], const int8_t* tm, const float (*clock)[2],
              const std::vector<int32_t>& idx, float* logits, float* value, float (*think)[4]) {
        const int n4 = ch / 4;
        float* I = in.f();
        memset(I, 0, 128 * 32 * sizeof(float));
        for (int s = 0; s < 2; s++) {
            float f[19] = {};
            for (int i = 0; i < 10; i++) f[i] = float(std::min<int>(hand[s][i], 4)) / 4;
            for (int i = 0; i < 4; i++) f[10 + i] = castle[s][i];
            f[14] = tm[s];
            for (int i = 0; i < 2; i++) { f[15 + i] = clock[s][i] / 60000; f[17 + i] = cross ? clock[!s][i] / 60000 : 0; }
            for (int k = 0; k < 64; k++) {
                float* r = I + (s * 64 + k) * 32;
                if (sq[s][k]) r[sq[s][k] - 1] = 1;
                memcpy(r + 12, f, sizeof f);
            }
        }
        stem.run(I, x.f(), tmp);
        for (int s = 0; s < 2; s++) {
            float c[12], h[32];
            std::vector<float> o(ch), e(ch);
            for (int i = 0; i < 4; i++) {
                float t = i < 2 ? clock[s][i] : cross ? clock[!s][i - 2] : 60000.f, u = std::max(t, 0.f);
                c[i] = std::min(t / 60000, 4.f); c[4 + i] = std::exp(-u / 3000); c[8 + i] = std::exp(-u / 15000);
            }
            k0.run(c, h);
            for (float& v : h) v = std::max(v, 0.f);
            k2.run(h, o.data());
            float q[10] = {};                 // clock gaps: how long this team, then the other, can sit on this board
            if (cross) {
                for (int i = 0; i < 2; i++) {
                    const float gap = clock[s][i] - clock[!s][!i], pace = std::max(clock[!s][i] / 35, 100.f);
                    q[4 * i] = gap / 60000; q[4 * i + 1] = std::tanh(gap / 2000); q[4 * i + 2] = std::tanh(gap / 10000);
                    q[4 * i + 3] = std::min(std::max(gap / pace / 40, -1.f), 1.f);
                }
                q[8] = tm[s]; q[9] = tm[!s];
            }
            g0.run(q, h);
            for (float& v : h) v = std::max(v, 0.f);
            g2.run(h, e.data());
            for (int k = 0; k < 64; k++) { float* r = x.f() + size_t(s * 64 + k) * ch; for (int i = 0; i < ch; i++) r[i] = std::max(r[i], 0.f) + o[i] + e[i]; }
        }
        std::vector<float> sum(4 * ch), a(4 * ch), h(std::max(ch, 128)), g(2 * ch);
        for (const Block& B : b) {
            B.c1.run(x.f(), y.f(), tmp);
            relu(y.d);
            B.c2.run(y.f(), z.f(), tmp);
            for (int s = 0; s < 2; s++) pool(z.d.data() + size_t(s) * 64 * n4, &sum[size_t(s) * 2 * ch]);
            for (int s = 0; s < 2; s++) {
                memcpy(a.data(), &sum[size_t(s) * 2 * ch], sizeof(float) * 2 * ch);
                memcpy(a.data() + 2 * ch, &sum[size_t(!s) * 2 * ch], sizeof(float) * 2 * ch);
                B.m0.run(a.data(), h.data());
                for (int i = 0; i < ch; i++) h[i] = std::max(h[i], 0.f);
                B.m2.run(h.data(), g.data());
                for (int i = 0; i < ch; i++) g[i] = 1 / (1 + std::exp(-g[i]));
                v4 *X = x.d.data() + size_t(s) * 64 * n4, *Z = z.d.data() + size_t(s) * 64 * n4;
                for (int k = 0; k < 64; k++) for (int i = 0; i < n4; i++) {
                    v4 m, c;
                    memcpy(&m, &g[size_t(i) * 4], 16); memcpy(&c, &g[ch + size_t(i) * 4], 16);
                    v4& r = X[size_t(k) * n4 + i];
                    r = pos(r + Z[size_t(k) * n4 + i] * m + c);
                }
            }
        }
        pol.run(x.f(), y.f(), tmp);
        relu(y.d);
        for (size_t i = 0; i < idx.size(); i++) {
            const int s = idx[i] / 4416, m = idx[i] % 4416, pl = m >> 6;
            const float *r = y.f() + size_t(s * 64 + (m & 63)) * ch, *w = &pol1.w[size_t(pl) * ch];
            float t = pol1.b[pl];
            for (int c = 0; c < ch; c++) t += r[c] * w[c];
            logits[i] = t;
        }
        for (int s = 0; s < 2; s++) {
            pool(x.d.data() + size_t(s) * 64 * n4, &sum[size_t(s) * 2 * ch]);
            t0.run(&sum[size_t(s) * 2 * ch], h.data());
            for (int i = 0; i < 64; i++) h[i] = std::max(h[i], 0.f);
            t2.run(h.data(), think[s]);
        }
        float v = 0;
        for (int s = 0; s < (cross ? 1 : 2); s++) {
            float o;
            v0.run(&sum[size_t(s) * 2 * ch], h.data());
            for (int i = 0; i < 128; i++) h[i] = std::max(h[i], 0.f);
            v2.run(h.data(), &o);
            v += o / (cross ? 1 : 2);
        }
        *value = v;
    }
    static v4 pos(v4 a) { return (v4)((a > splat(0)) & (decltype(a > a))a); }
    static void relu(std::vector<v4>& d) { for (v4& a : d) a = pos(a); }
    void pool(const v4* p, float* o) const {                 // average, then largest, over the 64 squares
        const int n4 = ch / 4;
        for (int i = 0; i < n4; i++) {
            v4 s = p[i], m = p[i];
            for (int k = 1; k < 64; k++) { const v4 a = p[size_t(k) * n4 + i]; s += a; const auto g = a > m; m = (v4)((g & (decltype(g))a) | (~g & (decltype(g))m)); }
            s *= splat(1 / 64.f);
            memcpy(o + 4 * i, &s, 16); memcpy(o + ch + 4 * i, &m, 16);
        }
    }
};

}  // namespace bh
