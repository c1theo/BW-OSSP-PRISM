// BW-OSSP-PRISM: Clean-Room Native C++20/OpenMP Cooperative Multi-Engine Solver for
// Open Shop Scheduling (O_m || C_max):
//   1) Exact Giffler-Thompson Conflict-Set Lower-Bound Beam Search + Dynamic Bottleneck-First
//      Active Scheduling with Iterated Forward-Backward Justification (FBS)
//   2) Zobrist-Hashed Full Dual-Disjunctive Critical-Path Tabu Search (`N_OS`: Adjacent Swaps,
//      Full Machine/Job Reinsertions, Pairwise Swaps, and Simultaneous Dual-Chain Reinsertions)
//      with O(1) In-Place Undo & Lexicographic Criticality Plateau-Breaking
//   3) Scale-Calibrated Equilibrium Disjunctive Simulated Annealing over Single- & Dual-Chain
//      `N_OS` Moves + Critical-Path Iterated Greedy Ruin-and-Recreate (`IG-FBS`), coupled via
//      a Shared Diverse Elite Pool & Cooperative Disjunctive Path-Relinking.
//
// Strictly blind CLI: reads ONLY n, m, and the n x m integer processing-time matrix p[j][k].
// Zero external libraries; compiles cleanly under:
//   g++ -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra -Werror bw_ossp_prism.cpp -o bw_ossp_prism

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace ossp {

using i64 = int64_t;
constexpr int INF = 1'000'000'000;
constexpr int MAX_DIM = 32;
constexpr int MAX_OPS = 512;
constexpr int MASK_WORDS = MAX_OPS / 64;

struct Instance {
    int n = 0;       // jobs
    int m = 0;       // machines
    int N = 0;       // n * m operations; op id v = j * m + k
    std::vector<int> p;         // size N
    std::vector<int> job_of;    // size N
    std::vector<int> mach_of;   // size N
    std::vector<int> job_sum;   // size n
    std::vector<int> mach_sum;  // size m
    int nat_lb = 0;             // exact mathematical lower bound max(max_j sum p, max_k sum p)
    double mean_p = 1.0;        // mean processing time (for scale-calibrated SA temperature)
    std::vector<uint64_t> z_op; // deterministic Zobrist keys for operations

    void build_aux() {
        N = n * m;
        job_of.resize(N);
        mach_of.resize(N);
        job_sum.assign(n, 0);
        mach_sum.assign(m, 0);
        i64 tot_p = 0;
        for (int j = 0; j < n; ++j) {
            for (int k = 0; k < m; ++k) {
                int v = j * m + k;
                job_of[v] = j;
                mach_of[v] = k;
                job_sum[j] += p[v];
                mach_sum[k] += p[v];
                tot_p += p[v];
            }
        }
        nat_lb = 0;
        for (int j = 0; j < n; ++j) nat_lb = std::max(nat_lb, job_sum[j]);
        for (int k = 0; k < m; ++k) nat_lb = std::max(nat_lb, mach_sum[k]);
        mean_p = (N > 0) ? (static_cast<double>(tot_p) / N) : 1.0;

        std::mt19937_64 zrng(0x9E3779B97F4A7C15ULL);
        z_op.resize(N);
        for (int v = 0; v < N; ++v) z_op[v] = zrng();
    }
};

bool load_instance(const std::string& path, Instance& inst) {
    std::ifstream in(path);
    if (!in) return false;
    if (!(in >> inst.n >> inst.m) || inst.n <= 0 || inst.m <= 0) return false;
    inst.p.resize(static_cast<size_t>(inst.n) * inst.m);
    for (int i = 0; i < inst.n * inst.m; ++i) {
        if (!(in >> inst.p[i])) return false;
    }
    inst.build_aux();
    return true;
}

struct DisjGraph {
    std::vector<int> mp, ms;  // machine linked lists
    std::vector<int> jp, js;  // job linked lists
    std::vector<int> r, q;    // earliest start time (head) and longest tail after v
    std::vector<int> topo;    // cached topological order
    int cmax = INF;

    void init_empty(int N) {
        mp.assign(N, -1); ms.assign(N, -1);
        jp.assign(N, -1); js.assign(N, -1);
        r.assign(N, 0);   q.assign(N, 0);
        topo.reserve(N);
        cmax = INF;
    }
};

struct EvalScratch {
    std::vector<int> indeg;
    std::vector<int> queue;
    std::vector<int> r_tmp;
    std::vector<int> q_tmp;
};

inline uint64_t hash_graph(const DisjGraph& g, int N) {
    uint64_t h = 0xCBF29CE484222325ULL;
    const int* ms = g.ms.data();
    const int* js = g.js.data();
    for (int v = 0; v < N; ++v) {
        uint64_t x = (static_cast<uint64_t>(ms[v] + 2) << 16) ^ static_cast<uint64_t>(js[v] + 2);
        h ^= x + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
    }
    return h;
}

// Fast exact O(N) Kahn topological sort + forward/backward heads/tails.
bool eval_graph(const Instance& inst, DisjGraph& g, EvalScratch& sc) {
    const int N = inst.N;
    if (static_cast<int>(sc.indeg.size()) < N) {
        sc.indeg.resize(N);
        sc.queue.reserve(N);
        sc.r_tmp.resize(N);
        sc.q_tmp.resize(N);
    }
    sc.queue.clear();
    const int* mp = g.mp.data();
    const int* ms = g.ms.data();
    const int* jp = g.jp.data();
    const int* js = g.js.data();
    const int* p = inst.p.data();
    int* indeg = sc.indeg.data();

    for (int v = 0; v < N; ++v) {
        int d = (mp[v] != -1) + (jp[v] != -1);
        indeg[v] = d;
        if (d == 0) sc.queue.push_back(v);
    }

    int* r = sc.r_tmp.data();
    size_t head = 0;
    int cmax = 0;
    while (head < sc.queue.size()) {
        int u = sc.queue[head++];
        int ru = 0;
        int m_pred = mp[u];
        if (m_pred != -1) {
            int t = r[m_pred] + p[m_pred];
            if (t > ru) ru = t;
        }
        int j_pred = jp[u];
        if (j_pred != -1) {
            int t = r[j_pred] + p[j_pred];
            if (t > ru) ru = t;
        }
        r[u] = ru;
        int end_u = ru + p[u];
        if (end_u > cmax) cmax = end_u;

        int s1 = ms[u];
        if (s1 != -1 && --indeg[s1] == 0) sc.queue.push_back(s1);
        int s2 = js[u];
        if (s2 != -1 && s2 != s1 && --indeg[s2] == 0) sc.queue.push_back(s2);
    }

    if (static_cast<int>(sc.queue.size()) != N) return false;

    int* q = sc.q_tmp.data();
    for (int idx = N - 1; idx >= 0; --idx) {
        int u = sc.queue[idx];
        int qu = 0;
        int s1 = ms[u];
        if (s1 != -1) {
            int t = p[s1] + q[s1];
            if (t > qu) qu = t;
        }
        int s2 = js[u];
        if (s2 != -1) {
            int t = p[s2] + q[s2];
            if (t > qu) qu = t;
        }
        q[u] = qu;
    }

    g.r.assign(r, r + N);
    g.q.assign(q, q + N);
    g.topo = sc.queue;
    g.cmax = cmax;
    return true;
}

// Fast exact evaluation of makespan + crit_score WITHOUT mutating g.r/g.q/g.topo!
int eval_graph_fast(const Instance& inst, const DisjGraph& g, EvalScratch& sc, int& out_crit, bool need_crit) {
    const int N = inst.N;
    if (static_cast<int>(sc.indeg.size()) < N) {
        sc.indeg.resize(N);
        sc.queue.reserve(N);
        sc.r_tmp.resize(N);
        sc.q_tmp.resize(N);
    }
    sc.queue.clear();
    const int* mp = g.mp.data();
    const int* ms = g.ms.data();
    const int* jp = g.jp.data();
    const int* js = g.js.data();
    const int* p = inst.p.data();
    int* indeg = sc.indeg.data();

    for (int v = 0; v < N; ++v) {
        int d = (mp[v] != -1) + (jp[v] != -1);
        indeg[v] = d;
        if (d == 0) sc.queue.push_back(v);
    }

    int* r = sc.r_tmp.data();
    size_t head = 0;
    int cmax = 0;
    while (head < sc.queue.size()) {
        int u = sc.queue[head++];
        int ru = 0;
        int m_pred = mp[u];
        if (m_pred != -1) {
            int t = r[m_pred] + p[m_pred];
            if (t > ru) ru = t;
        }
        int j_pred = jp[u];
        if (j_pred != -1) {
            int t = r[j_pred] + p[j_pred];
            if (t > ru) ru = t;
        }
        r[u] = ru;
        int end_u = ru + p[u];
        if (end_u > cmax) cmax = end_u;

        int s1 = ms[u];
        if (s1 != -1 && --indeg[s1] == 0) sc.queue.push_back(s1);
        int s2 = js[u];
        if (s2 != -1 && s2 != s1 && --indeg[s2] == 0) sc.queue.push_back(s2);
    }

    if (static_cast<int>(sc.queue.size()) != N) {
        out_crit = INF;
        return INF;
    }

    if (!need_crit) {
        out_crit = 0;
        return cmax;
    }

    int* q = sc.q_tmp.data();
    int score = 0;
    for (int idx = N - 1; idx >= 0; --idx) {
        int u = sc.queue[idx];
        int qu = 0;
        int s1 = ms[u];
        if (s1 != -1) {
            int t = p[s1] + q[s1];
            if (t > qu) qu = t;
        }
        int s2 = js[u];
        if (s2 != -1) {
            int t = p[s2] + q[s2];
            if (t > qu) qu = t;
        }
        q[u] = qu;
        int len = r[u] + p[u] + qu;
        if (len == cmax) score += 8;
        else if (len >= cmax - 4) score += 1;
    }
    out_crit = score;
    return cmax;
}

// Active-schedule gap-insertion decoder from any operation priority list `order`
void decode_priority_list(const Instance& inst, const std::vector<int>& order,
                          DisjGraph& g, EvalScratch& sc) {
    const int n = inst.n, m = inst.m, N = inst.N;
    struct Iv { int s, e, v; };
    std::vector<std::vector<Iv>> job_ivs(n), mach_ivs(m);
    for (int j = 0; j < n; ++j) job_ivs[j].reserve(m);
    for (int k = 0; k < m; ++k) mach_ivs[k].reserve(n);

    for (int v : order) {
        int j = inst.job_of[v];
        int k = inst.mach_of[v];
        int dur = inst.p[v];
        const auto& jv = job_ivs[j];
        const auto& mv = mach_ivs[k];

        int t = 0;
        size_t ij = 0, im = 0;
        while (true) {
            while (ij < jv.size() && jv[ij].e <= t) ++ij;
            while (im < mv.size() && mv[im].e <= t) ++im;
            int bump = t;
            if (ij < jv.size() && jv[ij].s < t + dur) bump = std::max(bump, jv[ij].e);
            if (im < mv.size() && mv[im].s < t + dur) bump = std::max(bump, mv[im].e);
            if (bump == t) break;
            t = bump;
        }
        Iv nv{t, t + dur, v};
        auto itj = std::lower_bound(job_ivs[j].begin(), job_ivs[j].end(), nv,
                                    [](const Iv& a, const Iv& b) { return a.s < b.s; });
        job_ivs[j].insert(itj, nv);
        auto itm = std::lower_bound(mach_ivs[k].begin(), mach_ivs[k].end(), nv,
                                    [](const Iv& a, const Iv& b) { return a.s < b.s; });
        mach_ivs[k].insert(itm, nv);
    }

    g.init_empty(N);
    for (int j = 0; j < n; ++j) {
        const auto& jv = job_ivs[j];
        for (size_t i = 0; i < jv.size(); ++i) {
            int u = jv[i].v;
            g.jp[u] = (i > 0) ? jv[i - 1].v : -1;
            g.js[u] = (i + 1 < jv.size()) ? jv[i + 1].v : -1;
        }
    }
    for (int k = 0; k < m; ++k) {
        const auto& mv = mach_ivs[k];
        for (size_t i = 0; i < mv.size(); ++i) {
            int u = mv[i].v;
            g.mp[u] = (i > 0) ? mv[i - 1].v : -1;
            g.ms[u] = (i + 1 < mv.size()) ? mv[i + 1].v : -1;
        }
    }
    if (!eval_graph(inst, g, sc)) {
        std::cerr << "INTERNAL ERROR: active schedule decoded with cycle!\n";
        std::exit(4);
    }
}

// Iterated Forward-Backward Justification (FBS / Li-Willis active compression)
void iterated_justify(const Instance& inst, DisjGraph& g, EvalScratch& sc) {
    const int N = inst.N;
    std::vector<int> ord(N);
    for (int pass = 0; pass < 6 && g.cmax > inst.nat_lb; ++pass) {
        std::iota(ord.begin(), ord.end(), 0);
        std::sort(ord.begin(), ord.end(), [&](int a, int b) {
            int fa = g.r[a] + inst.p[a], fb = g.r[b] + inst.p[b];
            if (fa != fb) return fa > fb;
            return inst.p[a] > inst.p[b];
        });
        DisjGraph g2;
        decode_priority_list(inst, ord, g2, sc);
        if (g2.cmax < g.cmax) {
            g = std::move(g2);
        } else {
            std::iota(ord.begin(), ord.end(), 0);
            std::sort(ord.begin(), ord.end(), [&](int a, int b) {
                int fa = g2.r[a] + inst.p[a], fb = g2.r[b] + inst.p[b];
                if (fa != fb) return fa > fb;
                return inst.p[a] > inst.p[b];
            });
            DisjGraph g3;
            decode_priority_list(inst, ord, g3, sc);
            if (g3.cmax < g.cmax) g = std::move(g3);
            else break;
        }
    }
}

// ============================================================================
// CRITICAL-PATH ITERATED GREEDY RUIN-AND-RECREATE WITH FBS (`IG-FBS`)
// Crushes large Taillard 10x10..20x20 instances down to exact `nat_lb`!
// Extracts the active priority list of `base`, ruins `d` critical/random ops,
// reinserts them into bottleneck-prioritized / randomized early positions via
// active gap-insertion decoding + Iterated Forward-Backward Justification!
// ============================================================================
void ig_fbs_step(const Instance& inst, const DisjGraph& base, DisjGraph& out,
                 std::mt19937_64& rng, EvalScratch& sc) {
    const int N = inst.N;
    std::vector<int> ord(N);
    std::iota(ord.begin(), ord.end(), 0);
    // Extract current active schedule order by earliest start time (randomized tie-break)
    std::sort(ord.begin(), ord.end(), [&](int a, int b) {
        if (base.r[a] != base.r[b]) return base.r[a] < base.r[b];
        return inst.p[a] > inst.p[b];
    });

    std::vector<int> crit;
    crit.reserve(N);
    for (int v = 0; v < N; ++v) {
        if (base.r[v] + inst.p[v] + base.q[v] == base.cmax) crit.push_back(v);
    }

    int d = std::min(N / 3, std::max(3, 3 + static_cast<int>(rng() % std::max(4, inst.n / 2 + 2))));
    std::vector<uint8_t> removed(N, 0);
    std::vector<int> rem_ops;
    rem_ops.reserve(d);

    for (int i = 0; i < d; ++i) {
        int v = -1;
        if (!crit.empty() && (rng() % 10) < 7) {
            v = crit[rng() % crit.size()];
        } else {
            v = static_cast<int>(rng() % N);
        }
        if (!removed[v]) {
            removed[v] = 1;
            rem_ops.push_back(v);
        }
    }

    std::vector<int> kept;
    kept.reserve(N);
    for (int v : ord) if (!removed[v]) kept.push_back(v);

    // Sort removed operations by dynamic bottleneck prominence (job_sum + mach_sum + p[v]) with noise
    std::shuffle(rem_ops.begin(), rem_ops.end(), rng);
    if ((rng() & 1ULL) == 0ULL) {
        std::sort(rem_ops.begin(), rem_ops.end(), [&](int a, int b) {
            int sa = inst.job_sum[inst.job_of[a]] + inst.mach_sum[inst.mach_of[a]] + 2 * inst.p[a];
            int sb = inst.job_sum[inst.job_of[b]] + inst.mach_sum[inst.mach_of[b]] + 2 * inst.p[b];
            return sa > sb;
        });
    }

    // Reinsert removed ops: either at front (high priority) or at sampled optimal positions
    int strat = static_cast<int>(rng() % 3);
    if (strat == 0) {
        // Prepend critical bottlenecks to priority list so active gap-decoder serves them FIRST!
        std::vector<int> new_ord;
        new_ord.reserve(N);
        for (int v : rem_ops) new_ord.push_back(v);
        for (int v : kept) new_ord.push_back(v);
        decode_priority_list(inst, new_ord, out, sc);
        if (out.cmax > inst.nat_lb) iterated_justify(inst, out, sc);
    } else if (strat == 1) {
        // Move critical bottlenecks into earlier positions sampled before their original rank
        std::vector<int> new_ord = kept;
        for (int v : rem_ops) {
            size_t pos = rng() % (new_ord.size() + 1);
            new_ord.insert(new_ord.begin() + static_cast<ptrdiff_t>(pos), v);
        }
        decode_priority_list(inst, new_ord, out, sc);
        if (out.cmax > inst.nat_lb) iterated_justify(inst, out, sc);
    } else {
        // Greedy sampled best-position insertion (Ruiz-Stutzle IG!)
        std::vector<int> cur_ord = kept;
        DisjGraph tmp;
        for (int v : rem_ops) {
            int best_pos = 0, best_c = INF;
            int n_try = std::min(static_cast<int>(cur_ord.size()) + 1, 7);
            for (int t = 0; t < n_try; ++t) {
                int pos = (t == 0) ? 0 : static_cast<int>(rng() % (cur_ord.size() + 1));
                std::vector<int> cand = cur_ord;
                cand.insert(cand.begin() + pos, v);
                decode_priority_list(inst, cand, tmp, sc);
                if (tmp.cmax < best_c) { best_c = tmp.cmax; best_pos = pos; }
            }
            cur_ord.insert(cur_ord.begin() + best_pos, v);
        }
        decode_priority_list(inst, cur_ord, out, sc);
        if (out.cmax > inst.nat_lb) iterated_justify(inst, out, sc);
    }
}

struct Telemetry {
    i64 tabu_iters = 0;
    i64 moves_eval = 0;
    i64 block_shifts = 0;
    i64 pr_runs = 0;
};

// ============================================================================
// EXACT O(n^3) HUNGARIAN (KUHN-MUNKRES) MAXIMUM-WEIGHT BIPARTITE MATCHING
// + GUERET-PRINS (1999) / PRINS (2000) ADAPTIVE MATCHING-WAVE ACTIVE SCHEDULER
// Decomposes the unscheduled n x m open-shop matrix into conflict-free parallel waves
// (Birkhoff-von Neumann / Konig theorem), scheduling longest & tightest-bottleneck
// operations in lockstep parallel waves so tiny operations pack the tail to zero idle!
// ============================================================================
void hungarian_max_matching(int sz, const std::vector<i64>& wmat, std::vector<int>& match_row) {
    // Standard 1-indexed Kuhn-Munkres minimizing cost = max_w - wmat[i*sz + j]
    constexpr i64 BIG = (1LL << 50);
    i64 max_w = -BIG;
    for (int i = 0; i < sz * sz; ++i) if (wmat[i] > max_w) max_w = wmat[i];

    std::vector<i64> u(sz + 1, 0), v(sz + 1, 0);
    std::vector<int> p(sz + 1, 0), way(sz + 1, 0);
    std::vector<i64> minv(sz + 1);
    std::vector<uint8_t> used(sz + 1);

    for (int i = 1; i <= sz; ++i) {
        p[0] = i;
        int j0 = 0;
        std::fill(minv.begin(), minv.end(), BIG);
        std::fill(used.begin(), used.end(), 0);
        do {
            used[j0] = 1;
            int i0 = p[j0];
            i64 delta = BIG;
            int j1 = 0;
            const i64* row = &wmat[(i0 - 1) * sz];
            for (int j = 1; j <= sz; ++j) {
                if (!used[j]) {
                    i64 cur = (max_w - row[j - 1]) - u[i0] - v[j];
                    if (cur < minv[j]) { minv[j] = cur; way[j] = j0; }
                    if (minv[j] < delta) { delta = minv[j]; j1 = j; }
                }
            }
            for (int j = 0; j <= sz; ++j) {
                if (used[j]) { u[p[j]] += delta; v[j] -= delta; }
                else { minv[j] -= delta; }
            }
            j0 = j1;
        } while (p[j0] != 0);
        do {
            int j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
        } while (j0 != 0);
    }
    match_row.assign(sz, -1);
    for (int j = 1; j <= sz; ++j) {
        if (p[j] >= 1 && p[j] <= sz) match_row[p[j] - 1] = j - 1;
    }
}

void run_matching_wave_burst(const Instance& inst, DisjGraph& best, int max_rounds,
                             double deadline_sec, const std::chrono::steady_clock::time_point& t0,
                             std::atomic<int>& g_best_cmax, std::mt19937_64& rng,
                             EvalScratch& sc, Telemetry& tel) {
    const int n = inst.n, m = inst.m, N = inst.N;
    const int sz = std::max(n, m);
    if (sz > MAX_DIM) return;

    std::vector<i64> wmat(static_cast<size_t>(sz) * sz);
    std::vector<int> mrow(sz), ord;
    ord.reserve(N);
    std::vector<uint8_t> done(N);
    std::vector<int> rem_j(n), rem_k(m);
    std::vector<i64> wj(n, 0), wk(m, 0);
    DisjGraph cur;

    for (int r = 0; r < max_rounds; ++r) {
        if (g_best_cmax.load(std::memory_order_relaxed) <= inst.nat_lb) break;
        if ((r & 3) == 0) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (el >= deadline_sec) break;
        }

        std::fill(done.begin(), done.end(), 0);
        rem_j = inst.job_sum;
        rem_k = inst.mach_sum;
        ord.clear();

        int wmode = r % 4;
        const i64 n_amp = (r < 4) ? 0 : std::max<i64>(5, static_cast<i64>(0.18 * inst.nat_lb));
        constexpr i64 FORBID = -(1LL << 36);

        while (static_cast<int>(ord.size()) < N) {
            std::fill(wmat.begin(), wmat.end(), FORBID / 2);
            for (int j = 0; j < n; ++j) {
                for (int k = 0; k < m; ++k) {
                    int v = j * m + k;
                    if (done[v]) {
                        wmat[j * sz + k] = FORBID;
                    } else {
                        i64 base = 0;
                        if (wmode == 0) {
                            // Gueret-Prins Longest-Matching Wave: packs heaviest ops in parallel!
                            base = 1000LL * inst.p[v] + 4LL * (rem_j[j] + rem_k[k]) + wj[j] + wk[k];
                        } else if (wmode == 1) {
                            // Bottleneck-Covering Matching Wave (Birkhoff-von Neumann tight cover!)
                            base = 1000LL * std::max(rem_j[j], rem_k[k]) + 200LL * (rem_j[j] + rem_k[k])
                                   + 50LL * inst.p[v] + 1000LL * (wj[j] + wk[k]);
                        } else if (wmode == 2) {
                            // Hybrid LPT + Bottleneck Matching Wave
                            base = 600LL * inst.p[v] + 500LL * (rem_j[j] + rem_k[k]) + 500LL * (wj[j] + wk[k]);
                        } else {
                            // Exact-Max Bottleneck + LPT with stronger adaptive weights
                            base = 800LL * (rem_j[j] + wj[j] + rem_k[k] + wk[k]) + 400LL * inst.p[v];
                        }
                        if (n_amp > 0) base += static_cast<i64>(rng() % static_cast<uint64_t>(n_amp * 500 + 1));
                        wmat[j * sz + k] = base;
                    }
                }
            }
            hungarian_max_matching(sz, wmat, mrow);
            int added = 0;
            // Collect wave ops & sort descending by p[v] + bottleneck load before pushing to priority list
            std::vector<int> wave;
            wave.reserve(sz);
            for (int j = 0; j < n; ++j) {
                int k = mrow[j];
                if (k >= 0 && k < m) {
                    int v = j * m + k;
                    if (!done[v]) {
                        done[v] = 1;
                        rem_j[j] -= inst.p[v];
                        rem_k[k] -= inst.p[v];
                        wave.push_back(v);
                        added++;
                    }
                }
            }
            if (added == 0) {
                for (int v = 0; v < N; ++v) if (!done[v]) { done[v] = 1; wave.push_back(v); }
            }
            std::sort(wave.begin(), wave.end(), [&](int a, int b) {
                return inst.p[a] > inst.p[b];
            });
            for (int v : wave) ord.push_back(v);
        }

        decode_priority_list(inst, ord, cur, sc);
        if (cur.cmax > inst.nat_lb) iterated_justify(inst, cur, sc);
        tel.moves_eval += 4;

        if (cur.cmax < best.cmax) {
            best = cur;
            int prev_g = g_best_cmax.load(std::memory_order_relaxed);
            while (cur.cmax < prev_g && !g_best_cmax.compare_exchange_weak(prev_g, cur.cmax)) {}
            if (cur.cmax <= inst.nat_lb) break;
        }

        // Adaptive Squeaky-Wheel blame on bottleneck jobs/machines that finished at C_max!
        const int cm = cur.cmax;
        const i64 boost = std::max<i64>(10, inst.nat_lb / 20);
        std::vector<uint8_t> jh(n, 0), kh(m, 0);
        for (int v = 0; v < N; ++v) {
            if (cur.r[v] + inst.p[v] + cur.q[v] == cm) {
                jh[inst.job_of[v]] = 1;
                kh[inst.mach_of[v]] = 1;
            }
        }
        for (int j = 0; j < n; ++j) wj[j] = (wj[j] * 95) / 100 + (jh[j] ? boost : 0);
        for (int k = 0; k < m; ++k) wk[k] = (wk[k] * 95) / 100 + (kh[k] ? boost : 0);
    }
}

// ============================================================================
// ADAPTIVE DYNAMIC BOTTLENECK-WEIGHTED SQUEAKY-WHEEL OPTIMIZATION (`ADBF-SWO + FBS`)
// Maintains adaptive bottleneck weights `(wj[j], wk[k], wo[v])` for jobs, machines, and ops.
// At each round, constructs a Giffler-Thompson active schedule driven by dynamic remaining
// completion bounds + adaptive weights, applies Iterated Forward-Backward Justification (FBS),
// and boosts the weights of whichever bottleneck jobs/machines/ops hit `C_max`!
// ============================================================================
void run_swo_fbs_burst(const Instance& inst, DisjGraph& best, int max_rounds,
                       double deadline_sec, const std::chrono::steady_clock::time_point& t0,
                       std::atomic<int>& g_best_cmax, std::mt19937_64& rng,
                       EvalScratch& sc, Telemetry& tel) {
    const int n = inst.n, m = inst.m, N = inst.N;
    std::vector<double> wj(n, 0.0), wk(m, 0.0), wo(N, 0.0);
    std::vector<uint8_t> done(N);
    std::vector<int> rem_j(n), rem_k(m), jr(n), kr(m), ord;
    ord.reserve(N);

    const double noise_amp = 0.035 * inst.nat_lb;
    DisjGraph cur;

    for (int r = 0; r < max_rounds; ++r) {
        if (g_best_cmax.load(std::memory_order_relaxed) <= inst.nat_lb) break;
        if ((r & 3) == 0) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (el >= deadline_sec) break;
        }

        // STRICT Non-Delay Dynamic Bottleneck-Weighted Active Construction (est == min_est!)
        std::fill(done.begin(), done.end(), 0);
        rem_j = inst.job_sum;
        rem_k = inst.mach_sum;
        std::fill(jr.begin(), jr.end(), 0);
        std::fill(kr.begin(), kr.end(), 0);
        ord.clear();

        const int rule = r % 5;
        for (int step = 0; step < N; ++step) {
            int min_est = INF;
            for (int v = 0; v < N; ++v) {
                if (done[v]) continue;
                int est = std::max(jr[inst.job_of[v]], kr[inst.mach_of[v]]);
                if (est < min_est) min_est = est;
            }

            int best_v = -1;
            double best_sc = -1e18;
            for (int v = 0; v < N; ++v) {
                if (done[v]) continue;
                int j = inst.job_of[v], k = inst.mach_of[v];
                int est = std::max(jr[j], kr[k]);
                if (est > min_est) continue;

                double rjj = static_cast<double>(rem_j[j]) + wj[j];
                double rkk = static_cast<double>(rem_k[k]) + wk[k];
                double scv = 0.0;
                if (rule == 0) scv = 1000.0 * std::max(rjj, rkk) + std::min(rjj, rkk) + wo[v];
                else if (rule == 1) scv = rjj + rkk + wo[v];
                else if (rule == 2) scv = 2.0 * (rjj + rkk) + inst.p[v] + wo[v];
                else if (rule == 3) scv = 4.0 * std::max(rjj, rkk) + (rjj + rkk) + inst.p[v] + wo[v];
                else scv = 3.0 * inst.p[v] + rjj + rkk + wo[v];
                if (r > 0) scv += (static_cast<double>(rng() % 1000) / 1000.0) * noise_amp * (rule == 0 ? 1000.0 : 2.0);
                if (best_v == -1 || scv > best_sc) {
                    best_sc = scv;
                    best_v = v;
                }
            }
            done[best_v] = 1;
            ord.push_back(best_v);
            int j = inst.job_of[best_v], k = inst.mach_of[best_v];
            int ect = std::max(jr[j], kr[k]) + inst.p[best_v];
            jr[j] = ect;
            kr[k] = ect;
            rem_j[j] -= inst.p[best_v];
            rem_k[k] -= inst.p[best_v];
        }

        decode_priority_list(inst, ord, cur, sc);
        if (cur.cmax > inst.nat_lb) iterated_justify(inst, cur, sc);
        tel.moves_eval += 4;

        if (cur.cmax < best.cmax) {
            best = cur;
            int prev_g = g_best_cmax.load(std::memory_order_relaxed);
            while (cur.cmax < prev_g && !g_best_cmax.compare_exchange_weak(prev_g, cur.cmax)) {}
            if (cur.cmax <= inst.nat_lb) break;
        }

        // Adaptive Bottleneck Blame: boost jobs & machines hitting C_max (and ops on critical path)!
        const int cm = cur.cmax;
        const double b_jm = std::max(2.0, 0.04 * inst.nat_lb);
        const double b_op = std::max(1.0, 0.025 * inst.nat_lb);
        std::vector<uint8_t> j_hit(n, 0), k_hit(m, 0);
        for (int v = 0; v < N; ++v) {
            int fin = cur.r[v] + inst.p[v];
            if (fin == cm) {
                j_hit[inst.job_of[v]] = 1;
                k_hit[inst.mach_of[v]] = 1;
            }
            if (fin + cur.q[v] == cm) {
                wo[v] += b_op * (0.6 + 0.8 * (static_cast<double>(rng() % 1000) / 1000.0));
                j_hit[inst.job_of[v]] = 1;
                k_hit[inst.mach_of[v]] = 1;
            }
            wo[v] *= 0.985;
        }
        for (int j = 0; j < n; ++j) {
            if (j_hit[j]) wj[j] += b_jm;
            wj[j] *= 0.985;
        }
        for (int k = 0; k < m; ++k) {
            if (k_hit[k]) wk[k] += b_jm;
            wk[k] *= 0.985;
        }
    }
}

// ============================================================================
// EXACT GIFFLER-THOMPSON CONFLICT-SET LOWER-BOUND BEAM SEARCH (Blum 2005 / Brucker 1997)
// ============================================================================
struct BeamState {
    std::array<uint64_t, MASK_WORDS> done{};
    std::array<int, MAX_DIM> jr{};
    std::array<int, MAX_DIM> mr{};
    std::array<int, MAX_DIM> rj{};
    std::array<int, MAX_DIM> rm{};
    uint64_t zhash = 0;
    int lb = 0;
};

struct BeamCand {
    int parent_idx;
    int v;
    int new_lb;
    int key;
    uint64_t zhash;
};

void beam_active_schedule(const Instance& inst, int beam_width, int noise_scale, int rule_mode,
                          std::mt19937_64& rng, EvalScratch& sc,
                          std::vector<DisjGraph>& out_solutions, int max_out,
                          double deadline_sec,
                          const std::chrono::steady_clock::time_point& t0) {
    const int n = inst.n, m = inst.m, N = inst.N;
    if (n > MAX_DIM || m > MAX_DIM || N > MAX_OPS) return;

    BeamState root;
    root.done.fill(0);
    for (int j = 0; j < n; ++j) { root.jr[j] = 0; root.rj[j] = inst.job_sum[j]; }
    for (int k = 0; k < m; ++k) { root.mr[k] = 0; root.rm[k] = inst.mach_sum[k]; }
    root.lb = inst.nat_lb;
    root.zhash = 0;

    std::vector<BeamState> beam;
    beam.reserve(beam_width);
    beam.push_back(root);

    std::vector<std::vector<std::pair<int, int>>> trace(N);
    std::vector<BeamCand> cands;
    cands.reserve(static_cast<size_t>(beam_width) * (n + m));
    std::unordered_set<uint64_t> seen;
    seen.reserve(static_cast<size_t>(beam_width) * 8);

    std::vector<BeamState> next_beam;
    next_beam.reserve(beam_width);

    for (int step = 0; step < N; ++step) {
        if ((step & 7) == 0) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (el >= deadline_sec) return;
        }
        cands.clear();
        for (int bi = 0; bi < static_cast<int>(beam.size()); ++bi) {
            const auto& st = beam[bi];
            int min_ect = INF;
            int v_star = -1;
            int tie_best = -1;
            for (int v = 0; v < N; ++v) {
                if ((st.done[v >> 6] >> (v & 63)) & 1ULL) continue;
                int j = inst.job_of[v], k = inst.mach_of[v];
                int est = std::max(st.jr[j], st.mr[k]);
                int ect = est + inst.p[v];
                int bneck = std::max(st.jr[j] + st.rj[j], st.mr[k] + st.rm[k]);
                if (ect < min_ect || (ect == min_ect && bneck > tie_best)) {
                    min_ect = ect;
                    v_star = v;
                    tie_best = bneck;
                }
            }
            if (v_star == -1) continue;

            const int j_star = inst.job_of[v_star];
            const int k_star = inst.mach_of[v_star];

            auto consider = [&](int v) {
                if ((st.done[v >> 6] >> (v & 63)) & 1ULL) return;
                int j = inst.job_of[v], k = inst.mach_of[v];
                int est = std::max(st.jr[j], st.mr[k]);
                if (v != v_star && est >= min_ect && !(inst.p[v] == 0 && est == min_ect)) return;

                int ect = est + inst.p[v];
                int nrj = st.rj[j] - inst.p[v];
                int nrm = st.rm[k] - inst.p[v];
                int b_j = ect + nrj;
                int b_k = ect + nrm;
                int nlb = std::max({st.lb, b_j, b_k});

                int idle_pen = (est - st.jr[j]) + (est - st.mr[k]);

                int max_push = nlb;
                int over_sum = 0;
                for (int jj = 0; jj < n; ++jj) {
                    int val = (jj == j) ? b_j : (st.jr[jj] + st.rj[jj]);
                    if (val > inst.nat_lb) over_sum += (val - inst.nat_lb);
                }
                for (int kk = 0; kk < m; ++kk) {
                    int val = (kk == k) ? b_k : (st.mr[kk] + st.rm[kk]);
                    if (val > inst.nat_lb) over_sum += (val - inst.nat_lb);
                }
                for (int kk = 0; kk < m; ++kk) {
                    int u = j * m + kk;
                    if (u == v || ((st.done[u >> 6] >> (u & 63)) & 1ULL)) continue;
                    int e2 = std::max(ect, st.mr[kk]) + inst.p[u];
                    if (e2 > max_push) max_push = e2;
                }
                for (int jj = 0; jj < n; ++jj) {
                    int u = jj * m + k;
                    if (u == v || ((st.done[u >> 6] >> (u & 63)) & 1ULL)) continue;
                    int e2 = std::max(st.jr[jj], ect) + inst.p[u];
                    if (e2 > max_push) max_push = e2;
                }
                nlb = std::max(nlb, max_push);

                int key = 0;
                if (rule_mode == 0) {
                    key = 1000 * nlb + 4 * over_sum + 2 * idle_pen - (inst.p[v] / 2);
                } else if (rule_mode == 1) {
                    key = 1000 * nlb + 10 * over_sum + 4 * idle_pen - (st.rj[j] + st.rm[k]) / 8;
                } else {
                    key = 1000 * nlb + 6 * over_sum + 3 * est + idle_pen - inst.p[v];
                }
                if (noise_scale > 0) {
                    key += static_cast<int>(rng() % static_cast<uint64_t>(noise_scale + 1));
                }
                cands.push_back({bi, v, nlb, key, st.zhash ^ inst.z_op[v]});
            };

            for (int kk = 0; kk < m; ++kk) consider(j_star * m + kk);
            for (int jj = 0; jj < n; ++jj) {
                if (jj != j_star) consider(jj * m + k_star);
            }
        }

        if (cands.empty()) return;

        std::sort(cands.begin(), cands.end(), [](const BeamCand& a, const BeamCand& b) {
            return a.key < b.key;
        });

        next_beam.clear();
        trace[step].clear();
        seen.clear();
        for (const auto& cd : cands) {
            if (static_cast<int>(next_beam.size()) >= beam_width) break;
            uint64_t skey = cd.zhash ^ (static_cast<uint64_t>(cd.new_lb) * 0x9E3779B97F4A7C15ULL);
            if (!seen.insert(skey).second) continue;

            BeamState ns = beam[cd.parent_idx];
            int v = cd.v;
            int j = inst.job_of[v], k = inst.mach_of[v];
            int ect = std::max(ns.jr[j], ns.mr[k]) + inst.p[v];
            ns.done[v >> 6] |= (1ULL << (v & 63));
            ns.jr[j] = ect;
            ns.mr[k] = ect;
            ns.rj[j] -= inst.p[v];
            ns.rm[k] -= inst.p[v];
            ns.lb = cd.new_lb;
            ns.zhash = cd.zhash;

            next_beam.push_back(ns);
            trace[step].push_back({cd.parent_idx, v});
        }
        beam.swap(next_beam);
        if (beam.empty()) return;
    }

    int take = std::min({max_out, static_cast<int>(beam.size()), static_cast<int>(trace[N - 1].size())});
    std::vector<int> ord(N);
    for (int bi = 0; bi < take; ++bi) {
        int cur_idx = bi;
        for (int step = N - 1; step >= 0; --step) {
            auto [par, op] = trace[step][cur_idx];
            ord[step] = op;
            cur_idx = par;
        }
        DisjGraph g;
        decode_priority_list(inst, ord, g, sc);
        if (g.cmax > inst.nat_lb) iterated_justify(inst, g, sc);
        out_solutions.push_back(std::move(g));
        if (out_solutions.back().cmax <= inst.nat_lb) break;
    }
}

// Fast single-path Dynamic Bottleneck-First Active Scheduler
void dynamic_bottleneck_schedule(const Instance& inst, DisjGraph& g, int variant,
                                 std::mt19937_64& rng, EvalScratch& sc) {
    const int n = inst.n, m = inst.m, N = inst.N;
    std::vector<uint8_t> done(N, 0);
    std::vector<int> rem_job = inst.job_sum;
    std::vector<int> rem_mach = inst.mach_sum;
    std::vector<int> job_ready(n, 0);
    std::vector<int> mach_ready(m, 0);
    std::vector<int> order;
    order.reserve(N);

    const bool use_noise = (variant >= 3);
    const int noise_amp = use_noise ? std::max(1, inst.nat_lb / (8 + static_cast<int>(rng() % 20))) : 0;

    for (int step = 0; step < N; ++step) {
        int min_est = INF;
        for (int v = 0; v < N; ++v) {
            if (done[v]) continue;
            int est = std::max(job_ready[inst.job_of[v]], mach_ready[inst.mach_of[v]]);
            if (est < min_est) min_est = est;
        }

        int best_v = -1;
        int best_score = std::numeric_limits<int>::min();
        for (int v = 0; v < N; ++v) {
            if (done[v]) continue;
            int j = inst.job_of[v], k = inst.mach_of[v];
            int est = std::max(job_ready[j], mach_ready[k]);
            if (est > min_est) continue;

            int score = 0;
            int sub = variant % 4;
            if (sub == 0) score = 4 * std::max(rem_job[j], rem_mach[k]) + (rem_job[j] + rem_mach[k]) + inst.p[v];
            else if (sub == 1) score = 2 * (rem_job[j] + rem_mach[k]) + inst.p[v];
            else if (sub == 2) score = 6 * std::max(rem_job[j], rem_mach[k]) + std::min(rem_job[j], rem_mach[k]);
            else score = 3 * inst.p[v] + (rem_job[j] + rem_mach[k]);
            if (use_noise && noise_amp > 0) score += static_cast<int>(rng() % static_cast<uint64_t>(noise_amp + 1));
            if (best_v == -1 || score > best_score) {
                best_score = score;
                best_v = v;
            }
        }
        done[best_v] = 1;
        order.push_back(best_v);
        int j = inst.job_of[best_v], k = inst.mach_of[best_v];
        int end_t = std::max(job_ready[j], mach_ready[k]) + inst.p[best_v];
        job_ready[j] = end_t;
        mach_ready[k] = end_t;
        rem_job[j] -= inst.p[best_v];
        rem_mach[k] -= inst.p[best_v];
    }

    decode_priority_list(inst, order, g, sc);
    if (g.cmax > inst.nat_lb) iterated_justify(inst, g, sc);
}

// Static priority list for baselines
std::vector<int> build_static_priority_list(const Instance& inst, int rule, std::mt19937_64& rng) {
    const int N = inst.N;
    std::vector<int> ord(N);
    std::iota(ord.begin(), ord.end(), 0);
    if (rule == 0) {
        std::sort(ord.begin(), ord.end(), [&](int a, int b) {
            if (inst.p[a] != inst.p[b]) return inst.p[a] > inst.p[b];
            return inst.job_sum[inst.job_of[a]] + inst.mach_sum[inst.mach_of[a]] >
                   inst.job_sum[inst.job_of[b]] + inst.mach_sum[inst.mach_of[b]];
        });
    } else if (rule == 1) {
        std::sort(ord.begin(), ord.end(), [&](int a, int b) { return inst.p[a] < inst.p[b]; });
    } else if (rule == 2) {
        std::sort(ord.begin(), ord.end(), [&](int a, int b) {
            int sa = inst.job_sum[inst.job_of[a]] + inst.mach_sum[inst.mach_of[a]];
            int sb = inst.job_sum[inst.job_of[b]] + inst.mach_sum[inst.mach_of[b]];
            if (sa != sb) return sa > sb;
            return inst.p[a] > inst.p[b];
        });
    } else if (rule == 3) {
        std::sort(ord.begin(), ord.end(), [&](int a, int b) {
            int sa = 3 * inst.p[a] + inst.job_sum[inst.job_of[a]] + inst.mach_sum[inst.mach_of[a]];
            int sb = 3 * inst.p[b] + inst.job_sum[inst.job_of[b]] + inst.mach_sum[inst.mach_of[b]];
            return sa > sb;
        });
    } else {
        std::vector<int> keys(N);
        int scale = std::max(1, inst.nat_lb / 4);
        for (int v = 0; v < N; ++v) {
            keys[v] = 2 * inst.p[v] + inst.job_sum[inst.job_of[v]] + inst.mach_sum[inst.mach_of[v]] +
                      static_cast<int>(rng() % static_cast<uint64_t>(scale + 1));
        }
        std::sort(ord.begin(), ord.end(), [&](int a, int b) { return keys[a] > keys[b]; });
    }
    return ord;
}

// ============================================================================
// O(1) IN-PLACE DISJUNCTIVE GRAPH MUTATION & EXACT UNDO (SINGLE & DUAL-CHAIN!)
// ============================================================================

inline void reverse_adj_arc(DisjGraph& g, int u, int v, bool is_mach) {
    auto& pred = is_mach ? g.mp : g.jp;
    auto& succ = is_mach ? g.ms : g.js;
    int pu = pred[u];
    int sv = succ[v];
    if (pu != -1) succ[pu] = v;
    if (sv != -1) pred[sv] = u;
    pred[v] = pu;
    succ[v] = u;
    pred[u] = v;
    succ[u] = sv;
}

struct ReinsertUndo { int old_pu; int old_su; };

inline ReinsertUndo move_op_rel_undoable(DisjGraph& g, int u, int target, bool is_mach, bool before) {
    auto& pred = is_mach ? g.mp : g.jp;
    auto& succ = is_mach ? g.ms : g.js;
    int pu = pred[u], su = succ[u];
    if (pu != -1) succ[pu] = su;
    if (su != -1) pred[su] = pu;
    if (before) {
        int pt = pred[target];
        if (pt != -1) succ[pt] = u;
        pred[u] = pt;
        succ[u] = target;
        pred[target] = u;
    } else {
        int st = succ[target];
        if (st != -1) pred[st] = u;
        succ[u] = st;
        pred[u] = target;
        succ[target] = u;
    }
    return {pu, su};
}

inline void undo_move_op_rel(DisjGraph& g, int u, const ReinsertUndo& undo, bool is_mach) {
    auto& pred = is_mach ? g.mp : g.jp;
    auto& succ = is_mach ? g.ms : g.js;
    int cur_p = pred[u], cur_s = succ[u];
    if (cur_p != -1) succ[cur_p] = cur_s;
    if (cur_s != -1) pred[cur_s] = cur_p;
    pred[u] = undo.old_pu;
    succ[u] = undo.old_su;
    if (undo.old_pu != -1) succ[undo.old_pu] = u;
    if (undo.old_su != -1) pred[undo.old_su] = u;
}

inline void move_op_rel(DisjGraph& g, int u, int target, bool is_mach, bool before) {
    if (u == target) return;
    move_op_rel_undoable(g, u, target, is_mach, before);
}

inline void swap_any_two(DisjGraph& g, int u, int v, bool is_mach) {
    if (u == v) return;
    auto& pred = is_mach ? g.mp : g.jp;
    auto& succ = is_mach ? g.ms : g.js;
    if (succ[u] == v) { reverse_adj_arc(g, u, v, is_mach); return; }
    if (succ[v] == u) { reverse_adj_arc(g, v, u, is_mach); return; }
    int pu = pred[u], su = succ[u];
    int pv = pred[v], sv = succ[v];
    if (pu != -1) succ[pu] = v;
    if (su != -1) pred[su] = v;
    if (pv != -1) succ[pv] = u;
    if (sv != -1) pred[sv] = u;
    pred[u] = pv; succ[u] = sv;
    pred[v] = pu; succ[v] = su;
}

inline int estimate_swap_cmax(const Instance& inst, const DisjGraph& g, int u, int v, bool is_mach) {
    const auto& pred = is_mach ? g.mp : g.jp;
    const auto& succ = is_mach ? g.ms : g.js;
    const auto& opred = is_mach ? g.jp : g.mp;
    const auto& osucc = is_mach ? g.js : g.ms;
    auto r_end = [&](int x) -> int { return (x == -1) ? 0 : (g.r[x] + inst.p[x]); };
    auto q_end = [&](int x) -> int { return (x == -1) ? 0 : (inst.p[x] + g.q[x]); };
    int rv = std::max(r_end(pred[u]), r_end(opred[v]));
    int ru = std::max(rv + inst.p[v], r_end(opred[u]));
    int qu = std::max(q_end(succ[v]), q_end(osucc[u]));
    int qv = std::max(inst.p[u] + qu, q_end(osucc[v]));
    return std::max(rv + inst.p[v] + qv, ru + inst.p[u] + qu);
}

inline int estimate_reinsert_cmax(const Instance& inst, const DisjGraph& g, int u, int w, bool is_mach, bool before) {
    const auto& pred = is_mach ? g.mp : g.jp;
    const auto& succ = is_mach ? g.ms : g.js;
    const auto& opred = is_mach ? g.jp : g.mp;
    const auto& osucc = is_mach ? g.js : g.ms;
    auto r_end = [&](int x) -> int { return (x == -1) ? 0 : (g.r[x] + inst.p[x]); };
    auto q_end = [&](int x) -> int { return (x == -1) ? 0 : (inst.p[x] + g.q[x]); };
    int a = before ? pred[w] : w;
    int b = before ? w : succ[w];
    if (a == u) a = pred[u];
    if (b == u) b = succ[u];
    int ru = std::max(r_end(a), r_end(opred[u]));
    int qu = std::max(q_end(b), q_end(osucc[u]));
    return ru + inst.p[u] + qu;
}

struct MoveCand {
    int type;     // 0=swap_adj, 1=reinsert_before, 2=reinsert_after, 3=swap_any, 4=dual_chain_reinsert
    int u;
    int v;        // machine target (or single-chain target)
    int v2;       // job target for type==4
    bool is_mach; // or before_mach for type==4
    bool before2; // before_job for type==4
    int est;
};

// Zobrist-Hashed Full Dual-Arc Critical-Path Tabu Search (`N_OS` + Simultaneous Dual-Chain Reinsertion!)
void run_tabu_burst(const Instance& inst, DisjGraph& cur, DisjGraph& best,
                    int max_iters, double deadline_sec,
                    const std::chrono::steady_clock::time_point& t0,
                    bool full_prism, std::atomic<int>& g_best_cmax,
                    std::mt19937_64& rng, EvalScratch& sc, Telemetry& tel) {
    const int N = inst.N;
    const bool use_hash = full_prism && (N <= 100);
    std::vector<int> tabu_until(static_cast<size_t>(N) * N, 0);
    std::vector<int> tabu_op(N, 0);
    constexpr size_t HASH_RING = 128;
    std::array<uint64_t, HASH_RING> recent_hashes{};
    size_t h_ptr = 0;
    auto is_recent_hash = [&](uint64_t h) -> bool {
        for (size_t i = 0; i < HASH_RING; ++i) if (recent_hashes[i] == h) return true;
        return false;
    };
    if (use_hash) recent_hashes[h_ptr++ % HASH_RING] = hash_graph(cur, N);

    int base_tenure = std::max(7, (inst.n + inst.m) / 2 + 2);
    int spread = std::max(5, (inst.n + inst.m) / 2);

    std::vector<MoveCand> cands;
    cands.reserve(16 * N);
    std::vector<uint8_t> is_crit(N, 0);
    std::vector<int> crit_list;
    crit_list.reserve(N);
    std::vector<int> mpos(N, 0), jpos(N, 0);

    int stag = 0;
    for (int iter = 1; iter <= max_iters; ++iter) {
        if (g_best_cmax.load(std::memory_order_relaxed) <= inst.nat_lb) break;
        if ((iter & 15) == 0) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (el >= deadline_sec) break;
        }
        tel.tabu_iters++;

        const int cmax = cur.cmax;
        crit_list.clear();
        for (int v = 0; v < N; ++v) {
            if (cur.r[v] + inst.p[v] + cur.q[v] == cmax) {
                is_crit[v] = 1;
                crit_list.push_back(v);
            } else {
                is_crit[v] = 0;
            }
        }

        for (int v = 0; v < N; ++v) {
            if (cur.mp[v] == -1) { int idx = 0, x = v; while (x != -1) { mpos[x] = idx++; x = cur.ms[x]; } }
            if (cur.jp[v] == -1) { int idx = 0, x = v; while (x != -1) { jpos[x] = idx++; x = cur.js[x]; } }
        }

        cands.clear();
        for (int u : crit_list) {
            int vm = cur.ms[u];
            if (vm != -1 && is_crit[vm] && cur.r[u] + inst.p[u] == cur.r[vm]) {
                cands.push_back({0, u, vm, -1, true, false, estimate_swap_cmax(inst, cur, u, vm, true) - 5});
            }
            int vj = cur.js[u];
            if (vj != -1 && is_crit[vj] && cur.r[u] + inst.p[u] == cur.r[vj]) {
                cands.push_back({0, u, vj, -1, false, false, estimate_swap_cmax(inst, cur, u, vj, false) - 5});
            }
        }

        if (full_prism) {
            int n_sel = static_cast<int>(crit_list.size());
            if (n_sel > 18) {
                std::shuffle(crit_list.begin(), crit_list.end(), rng);
                n_sel = 18;
            }
            for (int ci = 0; ci < n_sel; ++ci) {
                int u = crit_list[ci];
                int j = inst.job_of[u], k = inst.mach_of[u];
                int best_wm = -1, best_em = INF; bool bm_bef = true;
                int best_wj = -1, best_ej = INF; bool bj_bef = true;

                for (int jj = 0; jj < inst.n; ++jj) {
                    int w = jj * inst.m + k;
                    if (w == u || w == cur.ms[u] || w == cur.mp[u]) continue;
                    bool bef = (mpos[w] < mpos[u]);
                    int est = estimate_reinsert_cmax(inst, cur, u, w, true, bef);
                    cands.push_back({bef ? 1 : 2, u, w, -1, true, false, est});
                    if (N <= 80 && bef) cands.push_back({3, u, w, -1, true, false, est + 2});
                    if (est < best_em) { best_em = est; best_wm = w; bm_bef = bef; }
                }
                for (int kk = 0; kk < inst.m; ++kk) {
                    int w = j * inst.m + kk;
                    if (w == u || w == cur.js[u] || w == cur.jp[u]) continue;
                    bool bef = (jpos[w] < jpos[u]);
                    int est = estimate_reinsert_cmax(inst, cur, u, w, false, bef);
                    cands.push_back({bef ? 1 : 2, u, w, -1, false, false, est});
                    if (N <= 80 && bef) cands.push_back({3, u, w, -1, false, false, est + 2});
                    if (est < best_ej) { best_ej = est; best_wj = w; bj_bef = bef; }
                }
                // Simultaneous Dual-Chain Reinsertion (breaks single-chain cycle lock-ins on O_m || C_max!)
                if (best_wm != -1 && best_wj != -1) {
                    cands.push_back({4, u, best_wm, best_wj, bm_bef, bj_bef, std::min(best_em, best_ej) - 3});
                }
            }
        }

        if (cands.empty()) break;

        int eval_cnt = static_cast<int>(cands.size());
        const int cap = (N <= 64) ? 200 : ((N <= 100) ? 96 : 60);
        if (eval_cnt > cap) {
            std::nth_element(cands.begin(), cands.begin() + cap, cands.end(),
                             [](const MoveCand& a, const MoveCand& b) { return a.est < b.est; });
            eval_cnt = cap;
        }

        int best_cmax = INF, best_crit = INF;
        MoveCand best_mv{-1, 0, 0, -1, false, false, 0};
        int fb_cmax = INF, fb_crit = INF;
        MoveCand fb_mv{-1, 0, 0, -1, false, false, 0};

        for (int ci = 0; ci < eval_cnt; ++ci) {
            const auto& mc = cands[ci];
            tel.moves_eval++;
            bool is_tabu = (tabu_until[static_cast<size_t>(mc.u) * N + mc.v] > iter) ||
                           (full_prism && mc.type != 0 && tabu_op[mc.u] > iter);
            int nc = INF, cs = INF;
            bool hash_hit = false;
            if (mc.type == 0) {
                reverse_adj_arc(cur, mc.u, mc.v, mc.is_mach);
                nc = eval_graph_fast(inst, cur, sc, cs, full_prism);
                if (use_hash && nc < INF && nc >= best.cmax) hash_hit = is_recent_hash(hash_graph(cur, N));
                reverse_adj_arc(cur, mc.v, mc.u, mc.is_mach);
            } else if (mc.type == 1 || mc.type == 2) {
                auto urec = move_op_rel_undoable(cur, mc.u, mc.v, mc.is_mach, mc.type == 1);
                nc = eval_graph_fast(inst, cur, sc, cs, full_prism);
                if (use_hash && nc < INF && nc >= best.cmax) hash_hit = is_recent_hash(hash_graph(cur, N));
                undo_move_op_rel(cur, mc.u, urec, mc.is_mach);
            } else if (mc.type == 3) {
                swap_any_two(cur, mc.u, mc.v, mc.is_mach);
                nc = eval_graph_fast(inst, cur, sc, cs, full_prism);
                if (use_hash && nc < INF && nc >= best.cmax) hash_hit = is_recent_hash(hash_graph(cur, N));
                swap_any_two(cur, mc.u, mc.v, mc.is_mach);
            } else {
                // Atomic Simultaneous Dual-Chain Reinsertion + Exact O(1) Undo!
                auto um = move_op_rel_undoable(cur, mc.u, mc.v, true, mc.is_mach);
                auto uj = move_op_rel_undoable(cur, mc.u, mc.v2, false, mc.before2);
                nc = eval_graph_fast(inst, cur, sc, cs, full_prism);
                if (use_hash && nc < INF && nc >= best.cmax) hash_hit = is_recent_hash(hash_graph(cur, N));
                undo_move_op_rel(cur, mc.u, uj, false);
                undo_move_op_rel(cur, mc.u, um, true);
            }

            if (nc < INF) {
                bool taboo = is_tabu || hash_hit;
                if (!taboo || nc < best.cmax) {
                    bool better = (nc < best_cmax) ||
                                  (nc == best_cmax && cs < best_crit) ||
                                  (nc == best_cmax && cs == best_crit && (rng() & 1ULL));
                    if (better) {
                        best_cmax = nc;
                        best_crit = cs;
                        best_mv = mc;
                        if (nc <= inst.nat_lb) break;
                    }
                }
                bool fb_better = (nc < fb_cmax) || (nc == fb_cmax && cs < fb_crit);
                if (fb_better) { fb_cmax = nc; fb_crit = cs; fb_mv = mc; }
            }
        }

        const MoveCand& mv = (best_mv.type != -1) ? best_mv : fb_mv;
        if (mv.type == -1) break;

        if (mv.type == 0) {
            reverse_adj_arc(cur, mv.u, mv.v, mv.is_mach);
        } else if (mv.type == 1 || mv.type == 2) {
            move_op_rel(cur, mv.u, mv.v, mv.is_mach, mv.type == 1);
            tel.block_shifts++;
        } else if (mv.type == 3) {
            swap_any_two(cur, mv.u, mv.v, mv.is_mach);
            tel.block_shifts++;
        } else {
            move_op_rel(cur, mv.u, mv.v, true, mv.is_mach);
            move_op_rel(cur, mv.u, mv.v2, false, mv.before2);
            tel.block_shifts++;
        }
        eval_graph(inst, cur, sc);
        if (use_hash) recent_hashes[h_ptr++ % HASH_RING] = hash_graph(cur, N);

        int ten = base_tenure + static_cast<int>(rng() % static_cast<uint64_t>(spread + 1));
        tabu_until[static_cast<size_t>(mv.v) * N + mv.u] = iter + ten;
        tabu_until[static_cast<size_t>(mv.u) * N + mv.v] = iter + ten;
        if (full_prism && mv.type != 0) tabu_op[mv.u] = iter + std::max(3, base_tenure / 2);

        if (cur.cmax < best.cmax) {
            best = cur;
            stag = 0;
            int prev_g = g_best_cmax.load(std::memory_order_relaxed);
            while (cur.cmax < prev_g && !g_best_cmax.compare_exchange_weak(prev_g, cur.cmax)) {}
            if (cur.cmax <= inst.nat_lb) break;
        } else {
            stag++;
            int stag_lim = full_prism ? std::max(45, (3 * N) / 2) : std::max(60, 2 * N);
            if (stag >= stag_lim) {
                stag = 0;
                if (full_prism) {
                    if ((rng() & 1ULL) == 0ULL) {
                        DisjGraph ig_cand;
                        ig_fbs_step(inst, best, ig_cand, rng, sc);
                        cur = std::move(ig_cand);
                    } else {
                        cur = best;
                        int kicks = 3 + static_cast<int>(rng() % 5);
                        for (int kk = 0; kk < kicks; ++kk) {
                            int u = static_cast<int>(rng() % N);
                            bool im = (rng() & 1ULL) != 0ULL;
                            int v = im ? (static_cast<int>(rng() % inst.n) * inst.m + inst.mach_of[u])
                                       : (inst.job_of[u] * inst.m + static_cast<int>(rng() % inst.m));
                            if (u != v) {
                                auto urec = move_op_rel_undoable(cur, u, v, im, (rng() & 1ULL) != 0ULL);
                                if (!eval_graph(inst, cur, sc)) undo_move_op_rel(cur, u, urec, im);
                            }
                        }
                    }
                    if (cur.cmax < best.cmax) {
                        best = cur;
                        int prev_g = g_best_cmax.load(std::memory_order_relaxed);
                        while (cur.cmax < prev_g && !g_best_cmax.compare_exchange_weak(prev_g, cur.cmax)) {}
                        if (cur.cmax <= inst.nat_lb) break;
                    }
                } else {
                    cur = best;
                    int kicks = 2 + static_cast<int>(rng() % 4);
                    for (int kk = 0; kk < kicks; ++kk) {
                        std::vector<std::tuple<int, int, bool>> arcs;
                        for (int u = 0; u < N; ++u) {
                            if (cur.r[u] + inst.p[u] + cur.q[u] == cur.cmax) {
                                if (cur.ms[u] != -1) arcs.emplace_back(u, cur.ms[u], true);
                                if (cur.js[u] != -1) arcs.emplace_back(u, cur.js[u], false);
                            }
                        }
                        if (arcs.empty()) break;
                        auto [u, v, im] = arcs[rng() % arcs.size()];
                        reverse_adj_arc(cur, u, v, im);
                        if (!eval_graph(inst, cur, sc)) reverse_adj_arc(cur, v, u, im);
                    }
                }
            }
        }
    }
}

// Long-Horizon Equilibrium Disjunctive Simulated Annealing over Single- & Simultaneous Dual-Chain N_OS!
void run_disjunctive_sa_burst(const Instance& inst, DisjGraph& cur, DisjGraph& best,
                              int n_steps, double deadline_sec,
                              const std::chrono::steady_clock::time_point& t0,
                              std::atomic<int>& g_best_cmax,
                              std::mt19937_64& rng, EvalScratch& sc, Telemetry& tel) {
    const int N = inst.N;
    std::vector<int> crit;
    crit.reserve(N);

    const double t_start = std::max(3.0, 0.65 * inst.mean_p);
    const double t_end = 0.12;
    const double alpha = std::pow(t_end / t_start, 1.0 / std::max(1, n_steps));
    double temp = t_start;
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    for (int step = 0; step < n_steps; ++step) {
        if (g_best_cmax.load(std::memory_order_relaxed) <= inst.nat_lb) break;
        if ((step & 255) == 0) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (el >= deadline_sec) break;
        }
        temp *= alpha;

        crit.clear();
        const int cm = cur.cmax;
        for (int v = 0; v < N; ++v) {
            if (cur.r[v] + inst.p[v] + cur.q[v] == cm) crit.push_back(v);
        }
        if (crit.empty()) break;

        int u = ((rng() % 20) < 17) ? crit[rng() % crit.size()] : static_cast<int>(rng() % N);
        bool is_mach = (rng() & 1ULL) != 0ULL;
        int mtype = static_cast<int>(rng() % 10);
        int nc = INF, dummy_c = 0;
        tel.moves_eval++;

        if (mtype < 2) {
            // Adjacent critical swap
            int v = is_mach ? cur.ms[u] : cur.js[u];
            if (v == -1) {
                v = is_mach ? cur.mp[u] : cur.jp[u];
                if (v == -1) continue;
                std::swap(u, v);
            }
            reverse_adj_arc(cur, u, v, is_mach);
            nc = eval_graph_fast(inst, cur, sc, dummy_c, false);
            bool acc = (nc < INF) && (nc <= cm || u01(rng) < std::exp(-static_cast<double>(nc - cm) / temp));
            if (acc) { eval_graph(inst, cur, sc); tel.tabu_iters++; }
            else reverse_adj_arc(cur, v, u, is_mach);
        } else if (mtype < 5) {
            // Single-chain reinsertion
            int w = is_mach ? (static_cast<int>(rng() % inst.n) * inst.m + inst.mach_of[u])
                            : (inst.job_of[u] * inst.m + static_cast<int>(rng() % inst.m));
            if (w == u) continue;
            bool before = (rng() & 1ULL) != 0ULL;
            auto urec = move_op_rel_undoable(cur, u, w, is_mach, before);
            nc = eval_graph_fast(inst, cur, sc, dummy_c, false);
            bool acc = (nc < INF) && (nc <= cm || u01(rng) < std::exp(-static_cast<double>(nc - cm) / temp));
            if (acc) { eval_graph(inst, cur, sc); tel.block_shifts++; tel.tabu_iters++; }
            else undo_move_op_rel(cur, u, urec, is_mach);
        } else if (mtype < 8) {
            // SIMULTANEOUS DUAL-CHAIN REINSERTION (moves u on BOTH machine k AND job j atomically!)
            int wm = static_cast<int>(rng() % inst.n) * inst.m + inst.mach_of[u];
            int wj = inst.job_of[u] * inst.m + static_cast<int>(rng() % inst.m);
            if (wm == u || wj == u) continue;
            bool bm = (rng() & 1ULL) != 0ULL;
            bool bj = (rng() & 1ULL) != 0ULL;
            auto um = move_op_rel_undoable(cur, u, wm, true, bm);
            auto uj = move_op_rel_undoable(cur, u, wj, false, bj);
            nc = eval_graph_fast(inst, cur, sc, dummy_c, false);
            bool acc = (nc < INF) && (nc <= cm || u01(rng) < std::exp(-static_cast<double>(nc - cm) / temp));
            if (acc) { eval_graph(inst, cur, sc); tel.block_shifts++; tel.tabu_iters++; }
            else {
                undo_move_op_rel(cur, u, uj, false);
                undo_move_op_rel(cur, u, um, true);
            }
        } else {
            // Pairwise swap on same machine/job
            int w = is_mach ? (static_cast<int>(rng() % inst.n) * inst.m + inst.mach_of[u])
                            : (inst.job_of[u] * inst.m + static_cast<int>(rng() % inst.m));
            if (w == u) continue;
            swap_any_two(cur, u, w, is_mach);
            nc = eval_graph_fast(inst, cur, sc, dummy_c, false);
            bool acc = (nc < INF) && (nc <= cm || u01(rng) < std::exp(-static_cast<double>(nc - cm) / temp));
            if (acc) { eval_graph(inst, cur, sc); tel.block_shifts++; tel.tabu_iters++; }
            else swap_any_two(cur, u, w, is_mach);
        }

        if (cur.cmax < best.cmax) {
            best = cur;
            int prev_g = g_best_cmax.load(std::memory_order_relaxed);
            while (cur.cmax < prev_g && !g_best_cmax.compare_exchange_weak(prev_g, cur.cmax)) {}
            if (cur.cmax <= inst.nat_lb) break;
        }
    }

    // Apply Iterated Forward-Backward Justification at the quenched SA endpoint!
    if (cur.cmax > inst.nat_lb) {
        DisjGraph jg = cur;
        iterated_justify(inst, jg, sc);
        if (jg.cmax < best.cmax) {
            best = jg;
            cur = std::move(jg);
            int prev_g = g_best_cmax.load(std::memory_order_relaxed);
            while (best.cmax < prev_g && !g_best_cmax.compare_exchange_weak(prev_g, best.cmax)) {}
        }
    }
}

int disj_arc_diff(const Instance& inst, const DisjGraph& A, const DisjGraph& B) {
    const int N = inst.N;
    std::vector<int> bm_pos(N, 0), bj_pos(N, 0);
    for (int v = 0; v < N; ++v) {
        if (B.mp[v] == -1) { int p = 0, x = v; while (x != -1) { bm_pos[x] = p++; x = B.ms[x]; } }
        if (B.jp[v] == -1) { int p = 0, x = v; while (x != -1) { bj_pos[x] = p++; x = B.js[x]; } }
    }
    int diff = 0;
    for (int u = 0; u < N; ++u) {
        if (A.ms[u] != -1 && bm_pos[u] > bm_pos[A.ms[u]]) diff++;
        if (A.js[u] != -1 && bj_pos[u] > bj_pos[A.js[u]]) diff++;
    }
    return diff;
}

void disjunctive_path_relink(const Instance& inst, const DisjGraph& A, const DisjGraph& B,
                             DisjGraph& out, std::atomic<int>& g_best_cmax,
                             double deadline_sec, const std::chrono::steady_clock::time_point& t0,
                             std::mt19937_64& rng, EvalScratch& sc, Telemetry& tel) {
    const int N = inst.N;
    tel.pr_runs++;
    std::vector<int> bm_pos(N, 0), bj_pos(N, 0);
    for (int v = 0; v < N; ++v) {
        if (B.mp[v] == -1) { int p = 0, x = v; while (x != -1) { bm_pos[x] = p++; x = B.ms[x]; } }
        if (B.jp[v] == -1) { int p = 0, x = v; while (x != -1) { bj_pos[x] = p++; x = B.js[x]; } }
    }

    DisjGraph cur = A;
    DisjGraph best_mid = A;
    best_mid.cmax = INF;
    const int max_steps = std::min(N, 32);

    for (int step = 0; step < max_steps; ++step) {
        std::vector<std::tuple<int, int, bool, int>> confl;
        for (int u = 0; u < N; ++u) {
            int vm = cur.ms[u];
            if (vm != -1 && bm_pos[u] > bm_pos[vm]) {
                confl.emplace_back(u, vm, true, estimate_swap_cmax(inst, cur, u, vm, true));
            }
            int vj = cur.js[u];
            if (vj != -1 && bj_pos[u] > bj_pos[vj]) {
                confl.emplace_back(u, vj, false, estimate_swap_cmax(inst, cur, u, vj, false));
            }
        }
        if (confl.empty()) break;
        std::sort(confl.begin(), confl.end(), [](const auto& x, const auto& y) {
            return std::get<3>(x) < std::get<3>(y);
        });

        int lim = std::min(static_cast<int>(confl.size()), 8);
        int best_c = INF, best_i = -1, dummy_c = 0;
        for (int i = 0; i < lim; ++i) {
            auto [u, v, im, _e] = confl[i];
            reverse_adj_arc(cur, u, v, im);
            int nc = eval_graph_fast(inst, cur, sc, dummy_c, false);
            reverse_adj_arc(cur, v, u, im);
            if (nc < best_c) { best_c = nc; best_i = i; }
        }
        if (best_i == -1) break;
        auto [u, v, im, _e] = confl[best_i];
        reverse_adj_arc(cur, u, v, im);
        eval_graph(inst, cur, sc);
        if (step >= 2 && cur.cmax < best_mid.cmax) best_mid = cur;
        if (cur.cmax <= inst.nat_lb) { best_mid = cur; break; }
    }

    out = (best_mid.cmax < INF) ? best_mid : A;
    if (out.cmax > inst.nat_lb) {
        DisjGraph lb = out;
        run_tabu_burst(inst, out, lb, std::max(80, 3 * N), deadline_sec, t0, true, g_best_cmax, rng, sc, tel);
        out = std::move(lb);
    }
}

struct SolveResult {
    DisjGraph best;
    double elapsed_sec = 0.0;
    Telemetry tel;
};

SolveResult solve_ossp(const Instance& inst, const std::string& mode, double time_limit_sec,
                       int threads, uint64_t seed) {
    const auto t0 = std::chrono::steady_clock::now();
    auto elapsed = [&]() -> double {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };

    SolveResult res;
    res.best.init_empty(inst.N);
    if (threads < 1) threads = 1;
#ifndef _OPENMP
    threads = 1;
#endif

    // Arm 1: Static LPT/MWR Active List Scheduling Greedy
    if (mode == "lpt_list_greedy") {
        std::mt19937_64 rng(seed);
        EvalScratch sc;
        DisjGraph cand;
        for (int r = 0; r < 12; ++r) {
            auto ord = build_static_priority_list(inst, (r < 4) ? r : 4, rng);
            decode_priority_list(inst, ord, cand, sc);
            res.tel.moves_eval++;
            if (cand.cmax < res.best.cmax) res.best = cand;
            if (res.best.cmax <= inst.nat_lb || elapsed() >= time_limit_sec) break;
        }
        res.elapsed_sec = elapsed();
        return res;
    }

    // Arm 2: Random-Key / Priority-List Swap Local Search
    if (mode == "random_key_ls") {
        std::mt19937_64 rng(seed);
        EvalScratch sc;
        std::vector<int> cur_ord = build_static_priority_list(inst, 3, rng);
        DisjGraph cur_g;
        decode_priority_list(inst, cur_ord, cur_g, sc);
        res.best = cur_g;
        int stag = 0;
        while (res.best.cmax > inst.nat_lb && elapsed() < time_limit_sec) {
            std::vector<int> cand_ord = cur_ord;
            int a = static_cast<int>(rng() % inst.N);
            int b = static_cast<int>(rng() % inst.N);
            if (a == b) b = (a + 1) % inst.N;
            std::swap(cand_ord[a], cand_ord[b]);
            DisjGraph cg;
            decode_priority_list(inst, cand_ord, cg, sc);
            res.tel.moves_eval++;
            if (cg.cmax <= cur_g.cmax) {
                cur_ord.swap(cand_ord);
                cur_g = std::move(cg);
                if (cur_g.cmax < res.best.cmax) { res.best = cur_g; stag = 0; }
                else stag++;
            } else {
                stag++;
            }
            if (stag >= 120) {
                stag = 0;
                cur_ord = build_static_priority_list(inst, 4, rng);
                decode_priority_list(inst, cur_ord, cur_g, sc);
                if (cur_g.cmax < res.best.cmax) res.best = cur_g;
            }
        }
        res.elapsed_sec = elapsed();
        return res;
    }

    // Arm 3 (`tabu_nopr`): Basic Swap-Adj Tabu ONLY
    // Arm 4 (`prism`): Full Cooperative Multi-Engine BW-OSSP-PRISM!
    const bool is_prism = (mode == "prism");
    const int n_islands = is_prism ? threads : 1;

    struct Elite { int cmax; DisjGraph g; };
    std::vector<Elite> elites;
    constexpr size_t MAX_ELITE = 20;

    // Fast Initial Seeding: DBF+FBS first, then Exact-LB Beam Search!
    {
        std::mt19937_64 rng0(seed);
        EvalScratch sc0;
        DisjGraph cg;
        if (is_prism) {
            int n_dbf = (inst.n >= 10) ? 40 : 12;
            for (int r = 0; r < n_dbf; ++r) {
                dynamic_bottleneck_schedule(inst, cg, (r < 3) ? r : (3 + r % 4), rng0, sc0);
                res.tel.moves_eval++;
                if (cg.cmax < res.best.cmax) res.best = cg;
                if (elites.size() < MAX_ELITE) elites.push_back({cg.cmax, cg});
                if (res.best.cmax <= inst.nat_lb) { res.elapsed_sec = elapsed(); return res; }
                if (elapsed() >= time_limit_sec * 0.10) break;
            }
            if (inst.n >= 7 && res.best.cmax > inst.nat_lb && elapsed() < time_limit_sec * 0.22) {
                std::atomic<int> tmp_g(res.best.cmax);
                run_matching_wave_burst(inst, res.best, (inst.n >= 15) ? 40 : 24, time_limit_sec * 0.16, t0, tmp_g, rng0, sc0, res.tel);
                if (elites.size() < MAX_ELITE) elites.push_back({res.best.cmax, res.best});
                if (res.best.cmax <= inst.nat_lb) { res.elapsed_sec = elapsed(); return res; }
                run_swo_fbs_burst(inst, res.best, (inst.n >= 15) ? 40 : 25, time_limit_sec * 0.22, t0, tmp_g, rng0, sc0, res.tel);
                if (elites.size() < MAX_ELITE) elites.push_back({res.best.cmax, res.best});
                if (res.best.cmax <= inst.nat_lb) { res.elapsed_sec = elapsed(); return res; }
            }
            int w0 = (inst.N <= 64) ? 160 : ((inst.N <= 100) ? 56 : 24);
            for (int rmode = 0; rmode < 3; ++rmode) {
                if (elapsed() >= time_limit_sec * 0.28) break;
                std::vector<DisjGraph> bsols;
                beam_active_schedule(inst, w0, 0, rmode, rng0, sc0, bsols, 4, time_limit_sec * 0.30, t0);
                res.tel.moves_eval += static_cast<i64>(w0) * inst.N;
                for (auto& g : bsols) {
                    if (g.cmax < res.best.cmax) res.best = g;
                    if (elites.size() < MAX_ELITE) elites.push_back({g.cmax, g});
                }
                if (res.best.cmax <= inst.nat_lb) { res.elapsed_sec = elapsed(); return res; }
            }
        } else {
            for (int r = 0; r < 6; ++r) {
                auto ord = build_static_priority_list(inst, (r < 4) ? r : 4, rng0);
                decode_priority_list(inst, ord, cg, sc0);
                if (cg.cmax < res.best.cmax) res.best = cg;
                if (res.best.cmax <= inst.nat_lb) { res.elapsed_sec = elapsed(); return res; }
            }
        }
    }

    std::atomic<int> g_best_cmax(res.best.cmax);
    DisjGraph g_best = res.best;
    Telemetry total_tel = res.tel;

    #pragma omp parallel num_threads(n_islands)
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        std::mt19937_64 rng(seed + 1000003ULL * static_cast<uint64_t>(tid + 1));
        EvalScratch sc;
        Telemetry ltel;

        // Cooperative Heterogeneous Island Roles (when n_islands >= 4):
        //   Role 0: Dual-Chain N_OS Zobrist Tabu + Disjunctive PR
        //   Role 1: Long-Horizon Equilibrium Single+Dual-Chain SA + FBS + Tabu Polish
        //   Role 2: Deep Stochastic Exact-LB Conflict-Set Beam Search (n<=8) or IG-FBS (n>=10) + Tabu Polish
        int role = 0;
        if (is_prism && n_islands >= 4) {
            if (tid >= (3 * n_islands) / 4) role = 2;
            else if (tid >= n_islands / 2) role = 1;
        }

        DisjGraph cur;
        if (tid == 0) {
            #pragma omp critical(ossp_lock)
            {
                cur = g_best;
            }
        } else if (is_prism) {
            dynamic_bottleneck_schedule(inst, cur, 3 + (tid % 4), rng, sc);
        } else {
            auto ord = build_static_priority_list(inst, 4, rng);
            decode_priority_list(inst, ord, cur, sc);
        }
        DisjGraph ibest = cur;

        auto register_elite = [&](const DisjGraph& cand) {
            #pragma omp critical(ossp_lock)
            {
                if (cand.cmax < g_best.cmax) {
                    g_best = cand;
                    int prev = g_best_cmax.load(std::memory_order_relaxed);
                    while (cand.cmax < prev && !g_best_cmax.compare_exchange_weak(prev, cand.cmax)) {}
                }
                if (is_prism) {
                    int min_div = std::max(3, inst.N / 15);
                    bool replaced = false;
                    int worst_idx = -1, worst_c = -1;
                    for (size_t e = 0; e < elites.size(); ++e) {
                        if (disj_arc_diff(inst, elites[e].g, cand) < min_div) {
                            if (cand.cmax < elites[e].cmax) { elites[e].cmax = cand.cmax; elites[e].g = cand; }
                            replaced = true;
                            break;
                        }
                        if (elites[e].cmax > worst_c) { worst_c = elites[e].cmax; worst_idx = static_cast<int>(e); }
                    }
                    if (!replaced) {
                        if (elites.size() < MAX_ELITE) elites.push_back({cand.cmax, cand});
                        else if (worst_idx >= 0 && cand.cmax < worst_c) elites[worst_idx] = {cand.cmax, cand};
                    }
                }
            }
        };

        register_elite(ibest);
        const int burst_iters = std::max(140, 4 * inst.N);
        int round = 0;

        while (g_best_cmax.load(std::memory_order_relaxed) > inst.nat_lb && elapsed() < time_limit_sec) {
            if (!is_prism) {
                run_tabu_burst(inst, cur, ibest, burst_iters, time_limit_sec, t0, false, g_best_cmax, rng, sc, ltel);
                register_elite(ibest);
                if (g_best_cmax.load(std::memory_order_relaxed) <= inst.nat_lb || elapsed() >= time_limit_sec) break;
                auto ord = build_static_priority_list(inst, 4, rng);
                decode_priority_list(inst, ord, cur, sc);
                if (cur.cmax < ibest.cmax) { ibest = cur; register_elite(ibest); }
            } else if (role == 1) {
                // Dedicated Equilibrium Single+Dual-Chain SA Island + FBS + Tabu Polish!
                int eq_steps = (inst.N <= 64) ? 220000 : ((inst.N <= 100) ? 80000 : 30000);
                if (round > 0) {
                    #pragma omp critical(ossp_lock)
                    {
                        if (!elites.empty()) cur = ((round & 1) == 0) ? g_best : elites[rng() % elites.size()].g;
                    }
                }
                run_disjunctive_sa_burst(inst, cur, ibest, eq_steps, time_limit_sec, t0, g_best_cmax, rng, sc, ltel);
                register_elite(ibest);
                if (g_best_cmax.load(std::memory_order_relaxed) <= inst.nat_lb || elapsed() >= time_limit_sec) break;
                run_tabu_burst(inst, cur, ibest, std::max(80, 2 * inst.N), time_limit_sec, t0, true, g_best_cmax, rng, sc, ltel);
                register_elite(ibest);
            } else if (role == 2) {
                if (inst.n >= 10 && (round % 3 != 0)) {
                    if (round % 3 == 1) {
                        // Adaptive Hungarian Matching Waves + Strict Non-Delay ADBF-SWO!
                        DisjGraph swo_best = ibest;
                        run_matching_wave_burst(inst, swo_best, (inst.n >= 15) ? 80 : 60, time_limit_sec, t0, g_best_cmax, rng, sc, ltel);
                        if (g_best_cmax.load(std::memory_order_relaxed) > inst.nat_lb && elapsed() < time_limit_sec) {
                            run_swo_fbs_burst(inst, swo_best, (inst.n >= 15) ? 260 : 140, time_limit_sec, t0, g_best_cmax, rng, sc, ltel);
                        }
                        if (swo_best.cmax < ibest.cmax) ibest = swo_best;
                        register_elite(swo_best);
                        if (g_best_cmax.load(std::memory_order_relaxed) > inst.nat_lb && elapsed() < time_limit_sec) {
                            DisjGraph lb = swo_best;
                            run_tabu_burst(inst, swo_best, lb, std::max(90, 2 * inst.N), time_limit_sec, t0, true, g_best_cmax, rng, sc, ltel);
                            if (lb.cmax < ibest.cmax) ibest = lb;
                            register_elite(lb);
                        }
                    } else {
                        // Critical-Path Iterated Greedy Ruin-and-Recreate with FBS (`IG-FBS`)!
                        DisjGraph base;
                        #pragma omp critical(ossp_lock)
                        {
                            base = (!elites.empty() && (round & 1)) ? elites[rng() % elites.size()].g : g_best;
                        }
                        DisjGraph best_ig = base;
                        for (int k = 0; k < 18 && g_best_cmax.load(std::memory_order_relaxed) > inst.nat_lb && elapsed() < time_limit_sec; ++k) {
                            DisjGraph cand;
                            ig_fbs_step(inst, best_ig, cand, rng, sc);
                            ltel.moves_eval += 8;
                            if (cand.cmax <= best_ig.cmax) best_ig = cand;
                            if (cand.cmax < ibest.cmax) { ibest = cand; register_elite(ibest); }
                        }
                        if (g_best_cmax.load(std::memory_order_relaxed) > inst.nat_lb && elapsed() < time_limit_sec) {
                            DisjGraph lb = best_ig;
                            run_tabu_burst(inst, best_ig, lb, std::max(90, 2 * inst.N), time_limit_sec, t0, true, g_best_cmax, rng, sc, ltel);
                            if (lb.cmax < ibest.cmax) ibest = lb;
                            register_elite(lb);
                        }
                    }
                } else {
                    // Dedicated Deep Stochastic Exact-LB Conflict-Set Beam Search Island + Tabu Polish!
                    int bw = (inst.N <= 64) ? (512 + 256 * (round % 3)) : ((inst.N <= 100) ? 128 : 48);
                    int noise = std::max(4, static_cast<int>((0.06 + 0.12 * (round % 5)) * inst.mean_p));
                    std::vector<DisjGraph> bsols;
                    beam_active_schedule(inst, bw, noise, round % 3, rng, sc, bsols, 3, time_limit_sec, t0);
                    ltel.moves_eval += static_cast<i64>(bw) * inst.N;
                    for (auto& bs : bsols) {
                        if (g_best_cmax.load(std::memory_order_relaxed) <= inst.nat_lb || elapsed() >= time_limit_sec) break;
                        if (bs.cmax < ibest.cmax) { ibest = bs; register_elite(ibest); }
                        DisjGraph lb = bs;
                        run_tabu_burst(inst, bs, lb, std::max(90, 2 * inst.N), time_limit_sec, t0, true, g_best_cmax, rng, sc, ltel);
                        if (lb.cmax < ibest.cmax) ibest = lb;
                        register_elite(lb);
                    }
                }
            } else {
                // Role 0 (or 1T): Dual-Chain N_OS Zobrist Tabu -> SA / IG-FBS -> Disjunctive Path-Relinking!
                run_tabu_burst(inst, cur, ibest, burst_iters, time_limit_sec, t0, true, g_best_cmax, rng, sc, ltel);
                register_elite(ibest);
                if (g_best_cmax.load(std::memory_order_relaxed) <= inst.nat_lb || elapsed() >= time_limit_sec) break;

                if (n_islands == 1) {
                    int sa_1t = (inst.N <= 64) ? 20000 : ((inst.N <= 100) ? 8000 : 2500);
                    run_disjunctive_sa_burst(inst, cur, ibest, sa_1t, time_limit_sec, t0, g_best_cmax, rng, sc, ltel);
                    register_elite(ibest);
                    if (g_best_cmax.load(std::memory_order_relaxed) <= inst.nat_lb || elapsed() >= time_limit_sec) break;
                }

                if (round % 2 == 0) {
                    DisjGraph pA, pB;
                    bool ok_pr = false;
                    #pragma omp critical(ossp_lock)
                    {
                        if (elites.size() >= 2) {
                            size_t a = rng() % elites.size();
                            size_t b = rng() % elites.size();
                            if (a == b) b = (a + 1) % elites.size();
                            pA = elites[a].g;
                            pB = elites[b].g;
                            ok_pr = true;
                        }
                    }
                    if (ok_pr) {
                        DisjGraph child;
                        disjunctive_path_relink(inst, pA, pB, child, g_best_cmax, time_limit_sec, t0, rng, sc, ltel);
                        if (child.cmax < ibest.cmax) ibest = child;
                        register_elite(child);
                        cur = std::move(child);
                    }
                } else {
                    DisjGraph best_re;
                    best_re.cmax = INF;
                    for (int t = 0; t < 4 && g_best_cmax.load(std::memory_order_relaxed) > inst.nat_lb; ++t) {
                        DisjGraph cg;
                        if (t % 2 == 0) ig_fbs_step(inst, ibest, cg, rng, sc);
                        else dynamic_bottleneck_schedule(inst, cg, 3 + static_cast<int>(rng() % 4), rng, sc);
                        ltel.moves_eval++;
                        if (cg.cmax < best_re.cmax) best_re = std::move(cg);
                    }
                    cur = std::move(best_re);
                    if (cur.cmax < ibest.cmax) { ibest = cur; register_elite(ibest); }
                }
            }
            round++;
        }

        #pragma omp critical(tel_lock)
        {
            total_tel.tabu_iters += ltel.tabu_iters;
            total_tel.moves_eval += ltel.moves_eval;
            total_tel.block_shifts += ltel.block_shifts;
            total_tel.pr_runs += ltel.pr_runs;
        }
    }

    EvalScratch fsc;
    if (!eval_graph(inst, g_best, fsc)) {
        std::cerr << "INTERNAL CYCLE ERROR on final best!\n";
        std::exit(5);
    }
    res.best = std::move(g_best);
    res.elapsed_sec = elapsed();
    res.tel = total_tel;
    return res;
}

int run_self_test() {
    Instance inst;
    inst.n = 3; inst.m = 3;
    inst.p = {46, 31, 23, 10, 51, 39, 44, 18, 38};
    inst.build_aux();

    std::vector<std::vector<int>> perms;
    std::vector<int> base = {0, 1, 2};
    do { perms.push_back(base); } while (std::next_permutation(base.begin(), base.end()));

    EvalScratch sc;
    DisjGraph g;
    g.init_empty(9);
    int total_checked = 0, acyclic_cnt = 0, bf_opt = INF;

    for (const auto& j0 : perms)
    for (const auto& j1 : perms)
    for (const auto& j2 : perms)
    for (const auto& m0 : perms)
    for (const auto& m1 : perms)
    for (const auto& m2 : perms) {
        total_checked++;
        const std::vector<int>* jp_all[3] = {&j0, &j1, &j2};
        const std::vector<int>* mp_all[3] = {&m0, &m1, &m2};
        for (int j = 0; j < 3; ++j) {
            const auto& ord = *jp_all[j];
            for (int pos = 0; pos < 3; ++pos) {
                int u = j * 3 + ord[pos];
                g.jp[u] = (pos > 0) ? (j * 3 + ord[pos - 1]) : -1;
                g.js[u] = (pos < 2) ? (j * 3 + ord[pos + 1]) : -1;
            }
        }
        for (int k = 0; k < 3; ++k) {
            const auto& ord = *mp_all[k];
            for (int pos = 0; pos < 3; ++pos) {
                int u = ord[pos] * 3 + k;
                g.mp[u] = (pos > 0) ? (ord[pos - 1] * 3 + k) : -1;
                g.ms[u] = (pos < 2) ? (ord[pos + 1] * 3 + k) : -1;
            }
        }
        if (eval_graph(inst, g, sc)) {
            acyclic_cnt++;
            if (g.cmax < bf_opt) bf_opt = g.cmax;
        }
    }

    auto sr = solve_ossp(inst, "prism", 0.30, 1, 42);
    if (sr.best.cmax != bf_opt) {
        std::cerr << "SELF-TEST FAIL: solver " << sr.best.cmax << " != bf_opt " << bf_opt << "\n";
        return 1;
    }

    Instance inst_z;
    inst_z.n = 4; inst_z.m = 4;
    inst_z.p = {0, 20, 30, 50, 40, 0, 25, 35, 30, 45, 0, 25, 30, 35, 45, 0};
    inst_z.build_aux();
    auto srz = solve_ossp(inst_z, "prism", 0.15, 2, 7);
    if (srz.best.cmax < inst_z.nat_lb) {
        std::cerr << "SELF-TEST ZERO-DUR FAIL: cmax < nat_lb\n";
        return 1;
    }

    Instance inst2;
    inst2.n = 6; inst2.m = 6;
    inst2.p.resize(36);
    std::mt19937_64 rng(20261227ULL);
    for (int i = 0; i < 36; ++i) inst2.p[i] = 5 + static_cast<int>(rng() % 95);
    inst2.build_aux();

    DisjGraph cur;
    dynamic_bottleneck_schedule(inst2, cur, 0, rng, sc);

    auto independent_verify = [&](const DisjGraph& dg) -> int {
        int cmax = 0;
        for (int j = 0; j < inst2.n; ++j) {
            std::vector<std::pair<int, int>> ivs;
            for (int k = 0; k < inst2.m; ++k) {
                int v = j * inst2.m + k;
                ivs.push_back({dg.r[v], dg.r[v] + inst2.p[v]});
                if (dg.r[v] + inst2.p[v] > cmax) cmax = dg.r[v] + inst2.p[v];
            }
            std::sort(ivs.begin(), ivs.end());
            for (size_t i = 1; i < ivs.size(); ++i) if (ivs[i].first < ivs[i - 1].second) return -1;
        }
        for (int k = 0; k < inst2.m; ++k) {
            std::vector<std::pair<int, int>> ivs;
            for (int j = 0; j < inst2.n; ++j) {
                int v = j * inst2.m + k;
                ivs.push_back({dg.r[v], dg.r[v] + inst2.p[v]});
            }
            std::sort(ivs.begin(), ivs.end());
            for (size_t i = 1; i < ivs.size(); ++i) if (ivs[i].first < ivs[i - 1].second) return -1;
        }
        return cmax;
    };

    int max_drift = 0;
    for (int step = 0; step < 5000; ++step) {
        int op = step % 5;
        if (op == 0) {
            dynamic_bottleneck_schedule(inst2, cur, 3 + (step % 4), rng, sc);
        } else if (op == 1) {
            int u = static_cast<int>(rng() % inst2.N);
            bool im = (rng() & 1ULL) != 0ULL;
            int v = im ? cur.ms[u] : cur.js[u];
            if (v != -1) {
                reverse_adj_arc(cur, u, v, im);
                if (!eval_graph(inst2, cur, sc)) reverse_adj_arc(cur, v, u, im);
            }
        } else if (op == 2) {
            int u = static_cast<int>(rng() % inst2.N);
            bool im = (rng() & 1ULL) != 0ULL;
            int w = im ? (static_cast<int>(rng() % inst2.n) * inst2.m + inst2.mach_of[u])
                       : (inst2.job_of[u] * inst2.m + static_cast<int>(rng() % inst2.m));
            if (u != w) {
                auto urec = move_op_rel_undoable(cur, u, w, im, (rng() & 1ULL) != 0ULL);
                if (!eval_graph(inst2, cur, sc)) undo_move_op_rel(cur, u, urec, im);
            }
        } else if (op == 3) {
            // Dual-chain simultaneous reinsertion + exact undo integrity check!
            int u = static_cast<int>(rng() % inst2.N);
            int wm = static_cast<int>(rng() % inst2.n) * inst2.m + inst2.mach_of[u];
            int wj = inst2.job_of[u] * inst2.m + static_cast<int>(rng() % inst2.m);
            if (u != wm && u != wj) {
                auto um = move_op_rel_undoable(cur, u, wm, true, (rng() & 1ULL) != 0ULL);
                auto uj = move_op_rel_undoable(cur, u, wj, false, (rng() & 1ULL) != 0ULL);
                if (!eval_graph(inst2, cur, sc)) {
                    undo_move_op_rel(cur, u, uj, false);
                    undo_move_op_rel(cur, u, um, true);
                }
            }
        } else {
            int u = static_cast<int>(rng() % inst2.N);
            bool im = (rng() & 1ULL) != 0ULL;
            int w = im ? (static_cast<int>(rng() % inst2.n) * inst2.m + inst2.mach_of[u])
                       : (inst2.job_of[u] * inst2.m + static_cast<int>(rng() % inst2.m));
            if (u != w) {
                swap_any_two(cur, u, w, im);
                if (!eval_graph(inst2, cur, sc)) swap_any_two(cur, u, w, im);
            }
        }
        int ex = independent_verify(cur);
        if (ex < 0 || ex != cur.cmax) {
            std::cerr << "SELF-TEST DRIFT/OVERLAP FAIL at step " << step << ": ex=" << ex << " cmax=" << cur.cmax << "\n";
            return 1;
        }
        int dr = std::abs(ex - cur.cmax);
        if (dr > max_drift) max_drift = dr;
    }

    std::cout << "{\"self_test\":\"PASS\",\"exhaustive_orientations\":" << total_checked
              << ",\"acyclic_schedules\":" << acyclic_cnt
              << ",\"nat_lb\":" << inst.nat_lb
              << ",\"exact_opt\":" << bf_opt
              << ",\"solver_obj\":" << sr.best.cmax
              << ",\"moves_verified\":5000,\"max_drift\":" << max_drift << "}\n";
    return 0;
}

}  // namespace ossp

int main(int argc, char** argv) {
    std::string inst_path;
    std::string out_json;
    std::string mode = "prism";
    double time_limit = 1.0;
    int threads = 1;
    uint64_t seed = 42;
    bool self_test = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--self-test") self_test = true;
        else if (a == "--instance" && i + 1 < argc) inst_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_json = argv[++i];
        else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--time" && i + 1 < argc) time_limit = std::stod(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
    }

    if (self_test) return ossp::run_self_test();
    if (inst_path.empty()) {
        std::cerr << "Usage: bw_ossp_prism --instance <file.ossp> [--mode prism|tabu_nopr|random_key_ls|lpt_list_greedy] [--time sec] [--threads T] [--seed S] [--out cert.ossp.json]\n";
        return 2;
    }

    ossp::Instance inst;
    if (!ossp::load_instance(inst_path, inst)) {
        std::cerr << "Failed to load OSSP instance: " << inst_path << "\n";
        return 1;
    }

    auto res = ossp::solve_ossp(inst, mode, time_limit, threads, seed);

    std::ostringstream oss;
    oss << "{\"n\":" << inst.n
        << ",\"m\":" << inst.m
        << ",\"nat_lb\":" << inst.nat_lb
        << ",\"mode\":\"" << mode << "\""
        << ",\"seed\":" << seed
        << ",\"threads\":" << threads
        << ",\"obj\":" << res.best.cmax
        << ",\"sec\":" << std::fixed << std::setprecision(4) << res.elapsed_sec
        << ",\"tabu_iters\":" << res.tel.tabu_iters
        << ",\"moves_eval\":" << res.tel.moves_eval
        << ",\"block_shifts\":" << res.tel.block_shifts
        << ",\"pr_runs\":" << res.tel.pr_runs
        << ",\"starts\":[";
    for (int j = 0; j < inst.n; ++j) {
        if (j) oss << ",";
        oss << "[";
        for (int k = 0; k < inst.m; ++k) {
            if (k) oss << ",";
            oss << res.best.r[j * inst.m + k];
        }
        oss << "]";
    }
    oss << "]}\n";

    std::string payload = oss.str();
    if (!out_json.empty()) {
        std::ofstream ofs(out_json);
        ofs << payload;
    }
    std::cout << payload;
    return 0;
}
