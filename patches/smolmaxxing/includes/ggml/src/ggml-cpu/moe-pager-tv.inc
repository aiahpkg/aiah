// tvbox: expert pager for mixture-of-experts models bigger than RAM (EXPERIMENT.md section 19, included in ops.cpp).
// A token uses a few of 128 experts per layer, so what a token touches fits in RAM even if the model doesn't:
//  * the whole-page interior of every *_exps tensor in a model mapping is overlaid with empty anonymous memory;
//  * right after a layer's routing (the argsort hook) its selected experts are made resident; each layer keeps an LRU of
//    GGML_MOE_POOL experts and frees the rest (MADV_DONTNEED);
//  * pre-gating (GGML_MOE_PREFETCH_AHEAD=a, GGML_MOE_PREFETCH_K=k): at layer L's router, layer L+a's router is applied to layer L's
//    input; its top k experts that aren't resident are read in the background, so most reads finish before layer L+a needs them
//    (simulated: 94 % of pool misses predicted two layers ahead with k=6, E110).
// Pages have a state (empty / pending / filled). An expert is used only when every page it covers is filled. Pages an expert shares
// with a neighbour at its edges are read with a buffered pread (two O_DIRECT reads into one page corrupt it, E48); whole pages with
// O_DIRECT. A page is freed only if no cached or loading expert covers it. Unloaded pages read as zeros, so nothing may touch an expert
// that wasn't made resident: GGML_MOE_VERIFY=1 compares every expert with the file when it is first used.
// GGML_MOE_READERS=n reader threads (default 4), GGML_MOE_STATS=1 prints totals at exit.
// GGML_MOE_READER_CPUS=<hex mask>: CPUs for the reader threads. They are created from a compute thread and inherit its affinity,
// which with --cpu-strict is one core shared with the matmuls; on big.LITTLE they belong on the little cores (phone, E163).
#include <atomic>
#include <condition_variable>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <fcntl.h>
#include <sched.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

namespace {
constexpr size_t MP_PG = 4096;
enum : uint8_t { PG_EMPTY = 0, PG_PENDING = 1, PG_FILLED = 2 };
struct mp_tensor {
    char * base; size_t len; size_t stride; char * map0; std::string name; int fd = -1, bfd = -1, vfd = -1;
    size_t npages = 0; std::unique_ptr<std::atomic<uint8_t>[]> pg;
};
struct mp_layer { std::vector<std::unique_ptr<mp_tensor>> t; std::vector<int> lru; std::vector<uint8_t> cached, verified, pf; const float * router = nullptr; const float * selbias = nullptr;
#if defined(__ARM_NEON) && defined(__aarch64__)
    std::vector<__fp16> router16;
#endif
    int64_t router_ne0 = 0, router_ne1 = 0; };
struct mp_job { mp_tensor * t; size_t p0, p1; bool direct; std::atomic<bool> started{false}; };
struct mp_state {
    std::vector<mp_layer> layers = std::vector<mp_layer>(256);
    std::mutex mu; std::condition_variable cv_work, cv_done;
    std::deque<std::shared_ptr<mp_job>> q;
    bool started = false, verify = false;
    std::atomic<long> rd_bytes{0}, wait_ns{0}, hits{0}, miss{0}, drop_bytes{0}, pf_req{0}, pf_used{0}, late{0};
};
mp_state & mp_get() { static mp_state s; return s; }
int64_t mp_now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (int64_t) t.tv_sec * 1000000000 + t.tv_nsec; }
inline char * mp_first(const mp_tensor & t) { return (char *) (((uintptr_t) t.base + MP_PG - 1) & ~(uintptr_t) (MP_PG - 1)); }

void mp_reader() {
    mp_state & s = mp_get();
    if (const char * m = getenv("GGML_MOE_READER_CPUS")) {
        const unsigned long mask = strtoul(m, nullptr, 16);
        cpu_set_t cs; CPU_ZERO(&cs);
        for (int c = 0; c < 64; c++) { if (mask >> c & 1) { CPU_SET(c, &cs); } }
        sched_setaffinity(0, sizeof(cs), &cs);
    }
    for (;;) {
        std::shared_ptr<mp_job> j;
        {
            std::unique_lock<std::mutex> lk(s.mu);
            s.cv_work.wait(lk, [&] { return !s.q.empty(); });
            j = s.q.front(); s.q.pop_front();
            j->started = true;
        }
        mp_tensor & t = *j->t;
        char * a = mp_first(t) + j->p0 * MP_PG; size_t left = (j->p1 - j->p0) * MP_PG; off_t off = (off_t) (a - t.map0);
        while (left) {
            const ssize_t r = pread(j->direct ? t.fd : t.bfd, a, left, off);
            if (r <= 0) { GGML_ABORT("moe pager: read failed at %lld", (long long) off); }
            a += r; left -= (size_t) r; off += r; s.rd_bytes += r;
        }
        for (size_t p = j->p0; p < j->p1; p++) { t.pg[p].store(PG_FILLED, std::memory_order_release); }
        { std::lock_guard<std::mutex> lk(s.mu); }
        s.cv_done.notify_all();
    }
}
// pages [p0, p1) of tensor t covering expert e, clipped to the overlay
inline void mp_pages(const mp_tensor & t, int e, size_t & p0, size_t & p1) {
    const char * a = t.base + (size_t) e * t.stride, * b = a + t.stride;
    const char * first = mp_first(t);
    const char * last  = (const char *) ((uintptr_t) (t.base + t.len) & ~(uintptr_t) (MP_PG - 1));
    const char * pa = (const char *) ((uintptr_t) a & ~(uintptr_t) (MP_PG - 1));
    const char * pb = (const char *) (((uintptr_t) b + MP_PG - 1) & ~(uintptr_t) (MP_PG - 1));
    if (pa < first) { pa = first; }
    if (pb > last)  { pb = last; }
    p0 = pa < pb ? (size_t) (pa - first) / MP_PG : 0;
    p1 = pa < pb ? (size_t) (pb - first) / MP_PG : 0;
}
// is page pg of t (partly) covered by an expert other than e that is cached or loading?
inline bool mp_shared_live(const mp_layer & L, const mp_tensor & t, size_t pg, int e) {
    const size_t bo = (size_t) (mp_first(t) + pg * MP_PG - t.base);
    const int e0 = (int) (bo / t.stride), e1 = (int) std::min((bo + MP_PG - 1) / t.stride, (size_t) L.cached.size() - 1);
    for (int x = e0; x <= e1; x++) { if (x != e && L.cached[x]) { return true; } }
    return false;
}
// queue reads for every empty page of expert e (caller: thread 0 only). front = urgent.
void mp_request(mp_layer & L, int e, bool front) {
    mp_state & s = mp_get();
    std::vector<std::shared_ptr<mp_job>> jobs;
    for (auto & tp : L.t) {
        mp_tensor & t = *tp;
        size_t p0, p1; mp_pages(t, e, p0, p1);
        for (size_t p = p0; p < p1; ) {
            if (t.pg[p].load(std::memory_order_acquire) != PG_EMPTY) { p++; continue; }
            // an edge page (shared with a neighbour) on its own, buffered; whole interior runs with O_DIRECT
            const bool edge = p == p0 || p + 1 == p1;
            size_t q = p + 1;
            if (!edge) { while (q < p1 - 1 && t.pg[q].load(std::memory_order_acquire) == PG_EMPTY) { q++; } }
            for (size_t x = p; x < q; x++) { t.pg[x].store(PG_PENDING, std::memory_order_release); }
            auto j = std::make_shared<mp_job>(); j->t = &t; j->p0 = p; j->p1 = q; j->direct = !edge;
            jobs.push_back(j);
            p = q;
        }
    }
    if (jobs.empty()) { return; }
    {
        std::lock_guard<std::mutex> lk(s.mu);
        for (auto & j : jobs) { if (front) { s.q.push_front(j); } else { s.q.push_back(j); } }
    }
    s.cv_work.notify_all();
}
// urgent: move not-yet-started jobs of expert e to the front of the queue
void mp_promote(mp_layer & L, int e) {
    mp_state & s = mp_get();
    std::lock_guard<std::mutex> lk(s.mu);
    std::deque<std::shared_ptr<mp_job>> mine, rest;
    for (auto & j : s.q) {
        bool hit = false;
        for (auto & tp : L.t) {
            if (j->t != tp.get()) { continue; }
            size_t p0, p1; mp_pages(*tp, e, p0, p1);
            hit = j->p0 < p1 && j->p1 > p0;
        }
        (hit ? mine : rest).push_back(j);
    }
    for (auto it = mine.rbegin(); it != mine.rend(); ++it) { rest.push_front(*it); }
    s.q.swap(rest);
}
bool mp_ready(const mp_layer & L, int e) {
    for (auto & tp : L.t) {
        size_t p0, p1; mp_pages(*tp, e, p0, p1);
        for (size_t p = p0; p < p1; p++) { if (tp->pg[p].load(std::memory_order_acquire) != PG_FILLED) { return false; } }
    }
    return true;
}
bool mp_pending(const mp_layer & L, int e) {
    for (auto & tp : L.t) {
        size_t p0, p1; mp_pages(*tp, e, p0, p1);
        for (size_t p = p0; p < p1; p++) { if (tp->pg[p].load(std::memory_order_acquire) == PG_PENDING) { return true; } }
    }
    return false;
}
void mp_evict(mp_layer & L, int e) {
    mp_state & s = mp_get();
    L.cached[e] = 0; L.verified[e] = 0; L.pf[e] = 0;
    for (auto & tp : L.t) {
        mp_tensor & t = *tp;
        size_t p0, p1; mp_pages(t, e, p0, p1);
        for (size_t p = p0; p < p1; ) {
            size_t q = p;
            while (q < p1 && t.pg[q].load(std::memory_order_acquire) == PG_FILLED && !mp_shared_live(L, t, q, e)) { t.pg[q].store(PG_EMPTY, std::memory_order_release); q++; }
            if (q > p) { madvise(mp_first(t) + p * MP_PG, (q - p) * MP_PG, MADV_DONTNEED); s.drop_bytes += (long) ((q - p) * MP_PG); p = q; } else { p++; }
        }
    }
}
// make room for one more expert in layer L: evict the least recently used one that isn't in `keep` and has no read in flight
void mp_make_room(mp_layer & L, int cap, const std::vector<int> & keep) {
    while ((int) L.lru.size() > cap) {
        int vi = -1;
        for (int i = 0; i < (int) L.lru.size(); i++) {
            const int v = L.lru[i];
            if (std::find(keep.begin(), keep.end(), v) != keep.end() || mp_pending(L, v)) { continue; }
            vi = i; break;
        }
        if (vi < 0) { return; }   // everything is in use or loading: let the pool run over for now
        const int v = L.lru[vi]; L.lru.erase(L.lru.begin() + vi);
        mp_evict(L, v);
    }
}
void mp_verify(mp_layer & L, int e) {
    for (auto & tp : L.t) {
        mp_tensor & t = *tp;
        std::vector<char> ref(t.stride);
        const char * a = t.base + (size_t) e * t.stride;
        const ssize_t r = pread(t.vfd, ref.data(), t.stride, (off_t) (a - t.map0));
        if (r != (ssize_t) t.stride || memcmp(ref.data(), a, t.stride) != 0) {
            GGML_ABORT("moe pager VERIFY: %s expert %d differs from the file", t.name.c_str(), e);
        }
    }
}
}  // namespace

extern "C" int ggml_cpu_moe_pager_active = 0;
extern "C" void ggml_cpu_moe_pager_stats(void) {
    mp_state & s = mp_get();
    fprintf(stderr, "moe-pager: %ld hits, %ld misses (%.1f %%), %ld waited on a read already started; read %.1f MB, waited %.2f s; prefetched %ld, %ld of them used\n",
            s.hits.load(), s.miss.load(), 100.0 * s.miss.load() / (s.hits.load() + s.miss.load() + 1e-9), s.late.load(), s.rd_bytes.load() / 1e6,
            s.wait_ns.load() / 1e9, s.pf_req.load(), s.pf_used.load());
}
extern "C" void ggml_cpu_moe_pager_register(const struct ggml_tensor * t, int fd, int64_t file_off) {
    mp_state & s = mp_get();
    static std::map<int, std::tuple<int, int, int>> fds;   // source fd -> O_DIRECT fd, buffered fd, verify fd
    auto fit = fds.find(fd);
    if (fit == fds.end()) {
        const std::string path = "/proc/self/fd/" + std::to_string(fd);
#if defined(O_DIRECT)
        const int dfd = open(path.c_str(), O_RDONLY | O_DIRECT);
#else
        const int dfd = dup(fd);
#endif
        const int bfd = dup(fd), vfd = dup(fd);
        GGML_ASSERT(dfd >= 0 && bfd >= 0 && vfd >= 0);
        fit = fds.emplace(fd, std::make_tuple(dfd, bfd, vfd)).first;
    }
    if (!s.started) {
        s.started = true;
        s.verify = getenv("GGML_MOE_VERIFY") != nullptr;
        const int n = getenv("GGML_MOE_READERS") ? atoi(getenv("GGML_MOE_READERS")) : 4;
        for (int i = 0; i < n; i++) { std::thread(mp_reader).detach(); }
        if (getenv("GGML_MOE_STATS")) { atexit(ggml_cpu_moe_pager_stats); }
    }
    const int il = atoi(t->name + 4) & 255;
    mp_layer & L = s.layers[il];
    auto x = std::make_unique<mp_tensor>();
    x->base = (char *) t->data; x->len = ggml_nbytes(t); x->stride = t->nb[2]; x->map0 = x->base - file_off; x->name = t->name;
    x->fd = std::get<0>(fit->second); x->bfd = std::get<1>(fit->second); x->vfd = std::get<2>(fit->second);
    GGML_ASSERT(((uintptr_t) x->map0 & (MP_PG - 1)) == 0 && t->ne[2] <= 1024 && x->stride * (size_t) t->ne[2] == x->len);
    char * a = mp_first(*x), * e = (char *) ((uintptr_t) (x->base + x->len) & ~(uintptr_t) (MP_PG - 1));
    void * q = mmap(a, (size_t) (e - a), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
    GGML_ASSERT(q == a);
    x->npages = (size_t) (e - a) / MP_PG;
    x->pg.reset(new std::atomic<uint8_t>[x->npages]);
    for (size_t i = 0; i < x->npages; i++) { x->pg[i].store(PG_EMPTY); }
    L.t.push_back(std::move(x));
    L.cached.assign((size_t) t->ne[2], 0); L.verified.assign((size_t) t->ne[2], 0); L.pf.assign((size_t) t->ne[2], 0);
    ggml_cpu_moe_pager_active = 1;
}

// GGML_MOE_WARM=<file> (lines: il e e e ..., most used first, tools/moe_keep.py on calibration text): each layer's pool starts full.
static std::vector<int> mp_warm_list(int il, int pool) {
    static std::vector<std::vector<int>> w = [] {
        std::vector<std::vector<int>> v(256);
        if (const char * kf = getenv("GGML_MOE_WARM")) {
            FILE * f = fopen(kf, "r");
            GGML_ASSERT(f);
            char line[8192];
            while (fgets(line, sizeof line, f)) {
                char * sv = nullptr; char * tok = strtok_r(line, " \n", &sv);
                if (!tok) { continue; }
                const int l = atoi(tok) & 255;
                while ((tok = strtok_r(nullptr, " \n", &sv))) { v[l].push_back(atoi(tok)); }
            }
            fclose(f);
        }
        return v;
    }();
    std::vector<int> r(w[il & 255].begin(), w[il & 255].begin() + std::min((size_t) pool, w[il & 255].size()));
    std::reverse(r.begin(), r.end());   // least used first: the LRU's eviction end
    return r;
}
static bool mp_is_cached(int il, int e) {
    const mp_layer & L = mp_get().layers[il & 255];
    return !L.t.empty() && e < (int) L.cached.size() && L.cached[e];
}
// synchronous on purpose: experts with reads in flight can't be evicted, so an asynchronous warm start let the first token's experts
// pile up on top of a full pool (+~100 MB, guard kill at 108 MB during start-up, E110). The server's warm-up run pays for this.
static void mp_warm(mp_layer & L, int il, int pool) {
    if (!L.lru.empty()) { return; }
    mp_state & s = mp_get();
    std::vector<int> w = mp_warm_list(il, pool);
    for (int e : w) { L.cached[e] = 1; L.lru.push_back(e); mp_request(L, e, true); }
    for (int e : w) {
        if (mp_ready(L, e)) { continue; }
        std::unique_lock<std::mutex> lk(s.mu);
        s.cv_done.wait(lk, [&] { return mp_ready(L, e); });
    }
}
// GGML_MOE_OVERLAP=1 (E166): the routing hook queues a layer's missing experts and returns; each expert matmul (MUL_MAT_ID) does the
// experts already in RAM first and waits for the others one by one, for just the tensor it multiplies (gate, up or down), so the
// reads overlap with the experts' compute instead of all finishing before it starts.
static bool mp_overlap() { static const bool on = getenv("GGML_MOE_OVERLAP") && atoi(getenv("GGML_MOE_OVERLAP")) != 0; return on; }
// experts of layer il selected for the current batch: make them resident (waiting for reads in flight), keep the LRU at `pool`
static void mp_touch(int il, const std::vector<int> & set, int pool) {
    mp_state & s = mp_get();
    mp_layer & L = s.layers[il];
    if (L.t.empty()) { return; }
    mp_warm(L, il, pool);
    for (int e : set) {
        auto it = std::find(L.lru.begin(), L.lru.end(), e);
        const bool was = it != L.lru.end();
        if (was) { L.lru.erase(it); if (mp_ready(L, e)) { s.hits++; } else { s.late++; } if (L.pf[e]) { s.pf_used++; L.pf[e] = 0; } } else { s.miss++; }
        L.lru.push_back(e);
        if (!L.cached[e]) { L.cached[e] = 1; }
    }
    mp_make_room(L, std::max(pool, (int) set.size()), set);
    const int64_t t0 = mp_now();
    for (int e : set) { mp_request(L, e, true); }
    for (int e : set) { if (!mp_ready(L, e)) { mp_promote(L, e); } }
    if (mp_overlap() && !s.verify) { return; }   // the expert matmuls wait per expert and tensor (ggml_cpu_moe_expert_wait)
    for (int e : set) {
        if (mp_ready(L, e)) { continue; }
        std::unique_lock<std::mutex> lk(s.mu);
        s.cv_done.wait(lk, [&] { return mp_ready(L, e); });
    }
    s.wait_ns += mp_now() - t0;
    if (s.verify) { for (int e : set) { if (!L.verified[e]) { mp_verify(L, e); L.verified[e] = 1; } } }
}
extern "C" void ggml_cpu_moe_selbias(const struct ggml_tensor * b) {
    mp_get().layers[atoi(b->name + 4) & 255].selbias = (const float *) b->data;
}
static void moe_pregate_sim(const struct ggml_tensor * w, const struct ggml_tensor * x, int k);   // ops.cpp, without the pager
static void mp_pregate_one(int il, int ahead, const struct ggml_tensor * x, int k, const float * pre = nullptr);
// pre-gating: at layer il's router, x is the router's input. Predict layer il+ahead's experts and read the missing ones in the background.
extern "C" void ggml_cpu_moe_pregate(const struct ggml_tensor * w, const struct ggml_tensor * x, int k) {
    if (!ggml_cpu_moe_pager_active) { moe_pregate_sim(w, x, k); return; }
    mp_state & s = mp_get();
    const int il = atoi(w->name + 4) & 255;
    mp_layer & Lc = s.layers[il];
    Lc.router = (const float *) w->data; Lc.router_ne0 = w->ne[0]; Lc.router_ne1 = w->ne[1];
    // GGML_MOE_PREFETCH_AHEAD=a or a comma list (e.g. "2,1"): predict each of those layers ahead, in that order (E163)
    static const std::vector<int> aheads = [] {
        std::vector<int> v; const char * e = getenv("GGML_MOE_PREFETCH_AHEAD");
        for (const char * c = e ? e : "2"; *c; ) { v.push_back(atoi(c)); while (*c && *c != ',') { c++; } if (*c) { c++; } }
        return v;
    }();
    for (int ahead : aheads) { mp_pregate_one(il, ahead, x, k); }
}
static void mp_pregate_one(int il, int ahead, const struct ggml_tensor * x, int k, const float * pre) {
    mp_state & s = mp_get();
    static const int pool = getenv("GGML_MOE_POOL") ? atoi(getenv("GGML_MOE_POOL")) : 0;
    const int lt = il + ahead;
    if (lt >= 256 || x->ne[1] != 1 || pool <= 0) { return; }
    mp_layer & L = s.layers[lt];
    if (L.t.empty() || !L.router || L.router_ne0 != x->ne[0]) { return; }
    mp_warm(L, lt, pool);
    static const float cache_bonus = getenv("GGML_MOE_BIAS") ? (float) atof(getenv("GGML_MOE_BIAS")) : 0.0f;
    const float * xv = (const float *) x->data;
    std::vector<std::pair<float, int>> sc((size_t) L.router_ne1);
    // GGML_MOE_PREGATE_F16 (default on): the predictor reads an fp16 copy of the router, half the bytes of the f32 one. It runs
    // on one thread inside the router matmul while the others wait, and reading two layers' 2 MB routers per layer cost about
    // as much as the reads it saved (E164). Products and sums stay in fp32.
#if defined(__ARM_NEON) && defined(__aarch64__)
    static const bool use16 = !getenv("GGML_MOE_PREGATE_F16") || atoi(getenv("GGML_MOE_PREGATE_F16")) != 0;
#endif
    if (pre) {
        for (int64_t e = 0; e < L.router_ne1; e++) { sc[(size_t) e] = { pre[e], (int) e }; }
    } else
#if defined(__ARM_NEON) && defined(__aarch64__)
    if (use16 && L.router_ne0 % 16 == 0) {
        if (L.router16.empty()) {
            L.router16.resize((size_t) (L.router_ne0 * L.router_ne1));
            for (size_t i = 0; i < L.router16.size(); i++) { L.router16[i] = (__fp16) L.router[i]; }
        }
        for (int64_t e = 0; e < L.router_ne1; e++) {
            const __fp16 * r = L.router16.data() + e * L.router_ne0;
            float32x4_t s0 = vdupq_n_f32(0), s1 = s0, s2 = s0, s3 = s0;
            for (int64_t j = 0; j < L.router_ne0; j += 16) {
                const float16x8_t h0 = vld1q_f16(r + j), h1 = vld1q_f16(r + j + 8);
                s0 = vfmaq_f32(s0, vcvt_f32_f16(vget_low_f16(h0)),  vld1q_f32(xv + j));
                s1 = vfmaq_f32(s1, vcvt_high_f32_f16(h0),           vld1q_f32(xv + j + 4));
                s2 = vfmaq_f32(s2, vcvt_f32_f16(vget_low_f16(h1)),  vld1q_f32(xv + j + 8));
                s3 = vfmaq_f32(s3, vcvt_high_f32_f16(h1),           vld1q_f32(xv + j + 12));
            }
            sc[(size_t) e] = { vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3))), (int) e };
        }
    } else
#endif
    for (int64_t e = 0; e < L.router_ne1; e++) {
        const float * r = L.router + e * L.router_ne0;
        float a = 0.0f;
#if defined(__ARM_NEON)
        float32x4_t s0 = vdupq_n_f32(0), s1 = s0, s2 = s0, s3 = s0; int64_t j = 0;
        for (; j + 16 <= L.router_ne0; j += 16) {
            s0 = vfmaq_f32(s0, vld1q_f32(r + j), vld1q_f32(xv + j)); s1 = vfmaq_f32(s1, vld1q_f32(r + j + 4), vld1q_f32(xv + j + 4));
            s2 = vfmaq_f32(s2, vld1q_f32(r + j + 8), vld1q_f32(xv + j + 8)); s3 = vfmaq_f32(s3, vld1q_f32(r + j + 12), vld1q_f32(xv + j + 12));
        }
        a = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
        for (; j < L.router_ne0; j++) { a += r[j] * xv[j]; }
#else
        for (int64_t j = 0; j < L.router_ne0; j++) { a += r[j] * xv[j]; }
#endif
        sc[(size_t) e] = { a, (int) e };
    }
    // the same decision the router will make at layer lt (gating function, the model's selection bias, the cache bonus), so only
    // experts that would really be picked are read; a plain top-k read ~4x more than the misses and saturated the flash (E110).
    // Models with a selection bias (Ling, DeepSeek style) gate with a sigmoid; the others (Qwen3.5/3.6) with a softmax over all
    // experts, whose probabilities are on a much smaller scale, so the bonus must be compared with those (E162).
    if (L.selbias) {
        for (auto & v : sc) { v.first = 1.0f / (1.0f + expf(-v.first)) + L.selbias[v.second]; }
    } else {
        float mx = -INFINITY, sum = 0.0f;
        for (auto & v : sc) { mx = std::max(mx, v.first); }
        for (auto & v : sc) { v.first = expf(v.first - mx); sum += v.first; }
        for (auto & v : sc) { v.first /= sum; }
    }
    for (auto & v : sc) { if (L.cached[v.second]) { v.first += cache_bonus; } }
    std::partial_sort(sc.begin(), sc.begin() + k, sc.end(), [](auto & a, auto & b) { return a.first > b.first; });
    // never grow the pool for a guess: a prefetch only takes the slot of an expert that can be evicted right now (not in flight),
    // and at most GGML_MOE_PREFETCH_INFLIGHT background reads are queued at once (the first version let warm-start reads and
    // prefetches pile up past the pool, and the guard stopped the server at 130 MB, E110)
    static const int max_inflight = getenv("GGML_MOE_PREFETCH_INFLIGHT") ? atoi(getenv("GGML_MOE_PREFETCH_INFLIGHT")) : 24;
    size_t queued;
    { std::lock_guard<std::mutex> lk(s.mu); queued = s.q.size(); }
    for (int i = 0; i < k && (int) queued < max_inflight; i++) {
        const int e = sc[i].second;
        if (L.cached[e]) { continue; }
        // a victim: least recently used, not pending, not among this prediction
        int vi = -1;
        if ((int) L.lru.size() >= pool) {
            for (int j = 0; j < (int) L.lru.size(); j++) {
                const int v = L.lru[j];
                bool predicted = false;
                for (int m = 0; m < k; m++) { if (sc[m].second == v) { predicted = true; break; } }
                if (predicted || mp_pending(L, v)) { continue; }
                vi = j; break;
            }
            if (vi < 0) { break; }
            const int v = L.lru[vi]; L.lru.erase(L.lru.begin() + vi); mp_evict(L, v);
        }
        L.cached[e] = 1; L.pf[e] = 1; L.lru.push_back(e); s.pf_req++;
        mp_request(L, e, false);
        queued += 3;
    }
}

// GGML_MOE_ROUTER16=1 (E166): a paged model's one-token router matmul runs here instead of ggml's f32 mul_mat. The router is read from
// an fp16 copy (half the bytes; the f32 pages are never touched again), and the pre-gating predictor's dot products for the layers
// ahead are split across the compute threads too (before, thread 0 ran them alone inside the router op while the others waited).
// Thread 0 then makes the prefetch decisions from those scores. Products and sums stay in fp32.
#if defined(__ARM_NEON) && defined(__aarch64__)
static std::once_flag mp_r16_once[256];
static const __fp16 * mp_r16(int il, const float * src, int64_t n) {
    mp_layer & L = mp_get().layers[il & 255];
    std::call_once(mp_r16_once[il & 255], [&] {
        L.router16.resize((size_t) n);
        for (int64_t i = 0; i < n; i++) { L.router16[(size_t) i] = (__fp16) src[i]; }
    });
    return L.router16.data();
}
static inline float mp_dot16(const __fp16 * r, const float * xv, int64_t n) {
    float32x4_t s0 = vdupq_n_f32(0), s1 = s0, s2 = s0, s3 = s0;
    for (int64_t j = 0; j < n; j += 16) {
        const float16x8_t h0 = vld1q_f16(r + j), h1 = vld1q_f16(r + j + 8);
        s0 = vfmaq_f32(s0, vcvt_f32_f16(vget_low_f16(h0)),  vld1q_f32(xv + j));
        s1 = vfmaq_f32(s1, vcvt_high_f32_f16(h0),           vld1q_f32(xv + j + 4));
        s2 = vfmaq_f32(s2, vcvt_f32_f16(vget_low_f16(h1)),  vld1q_f32(xv + j + 8));
        s3 = vfmaq_f32(s3, vcvt_high_f32_f16(h1),           vld1q_f32(xv + j + 12));
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
}
#endif
extern "C" int ggml_cpu_moe_router(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
#if defined(__ARM_NEON) && defined(__aarch64__)
    static const bool on = getenv("GGML_MOE_ROUTER16") && atoi(getenv("GGML_MOE_ROUTER16")) != 0;
    const ggml_tensor * w = dst->src[0], * x = dst->src[1];
    if (!on || !ggml_cpu_moe_pager_active || x->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || x->ne[1] != 1 || x->ne[2] != 1 ||
        x->ne[3] != 1 || w->ne[2] != 1 || w->ne[3] != 1 || !ggml_is_contiguous(x) || !ggml_is_contiguous(w) || w->ne[0] % 16 != 0 ||
        w->ne[1] > 1024) {
        return 0;
    }
    mp_state & s = mp_get();
    const int il = atoi(w->name + 4) & 255, ith = params->ith, nth = params->nth;
    const int64_t n0 = w->ne[0], n1 = w->ne[1];
    static const int k = getenv("GGML_MOE_PREFETCH_K") ? atoi(getenv("GGML_MOE_PREFETCH_K")) : 0;
    static const std::vector<int> aheads = [] {
        std::vector<int> v; const char * e = getenv("GGML_MOE_PREFETCH_AHEAD");
        for (const char * c = e ? e : "2"; *c; ) { v.push_back(atoi(c)); while (*c && *c != ',') { c++; } if (*c) { c++; } }
        return v;
    }();
    static const __fp16 * pr[8];             // routers of the layers to predict (null: skip), decided by thread 0
    static float pscore[8][1024];
    const int na = std::min((int) aheads.size(), 8);
    if (ith == 0) {
        mp_layer & Lc = s.layers[il];
        Lc.router = (const float *) w->data; Lc.router_ne0 = n0; Lc.router_ne1 = n1;
        for (int a = 0; a < na; a++) {
            pr[a] = nullptr;
            const int lt = il + aheads[a];
            if (k <= 0 || lt >= 256) { continue; }
            mp_layer & L = s.layers[lt];
            if (L.t.empty() || !L.router || L.router_ne0 != n0 || L.router_ne1 > 1024) { continue; }
            pr[a] = mp_r16(lt, L.router, L.router_ne0 * L.router_ne1);
        }
    }
    const __fp16 * r = mp_r16(il, (const float *) w->data, n0 * n1);
    ggml_barrier(params->threadpool);
    const float * xv = (const float *) x->data;
    float * out = (float *) dst->data;
    for (int64_t e = n1 * ith / nth; e < n1 * (ith + 1) / nth; e++) { out[e] = mp_dot16(r + e * n0, xv, n0); }
    for (int a = 0; a < na; a++) {
        if (!pr[a]) { continue; }
        const int64_t m = s.layers[il + aheads[a]].router_ne1;
        for (int64_t e = m * ith / nth; e < m * (ith + 1) / nth; e++) { pscore[a][e] = mp_dot16(pr[a] + e * n0, xv, n0); }
    }
    ggml_barrier(params->threadpool);
    if (ith == 0) {
        for (int a = 0; a < na; a++) { if (pr[a]) { mp_pregate_one(il, aheads[a], x, k, pscore[a]); } }
    }
    return 1;
#else
    (void) params; (void) dst; return 0;
#endif
}

static const mp_tensor * mp_find(const struct ggml_tensor * src0) {
    if (!ggml_cpu_moe_pager_active || strncmp(src0->name, "blk.", 4) != 0) { return nullptr; }
    const mp_layer & L = mp_get().layers[atoi(src0->name + 4) & 255];
    for (auto & tp : L.t) { if (tp->base == (const char *) src0->data) { return tp.get(); } }
    return nullptr;
}
static bool mp_tready(const mp_tensor & t, int e) {
    size_t p0, p1; mp_pages(t, e, p0, p1);
    for (size_t p = p0; p < p1; p++) { if (t.pg[p].load(std::memory_order_acquire) != PG_FILLED) { return false; } }
    return true;
}
// 1 if expert e's slice of src0 can be used now (or src0 isn't paged)
extern "C" int ggml_cpu_moe_expert_ready(const struct ggml_tensor * src0, int e) {
    const mp_tensor * t = mp_find(src0);
    return !t || mp_tready(*t, e);
}
extern "C" void ggml_cpu_moe_expert_wait(const struct ggml_tensor * src0, int e, int ith) {
    const mp_tensor * t = mp_find(src0);
    if (!t || mp_tready(*t, e)) { return; }
    // an empty page here was never requested (the routing hook ran on thread 0 before this op and nothing evicts in between):
    // waiting would never end, so say why instead of hanging (E167)
    {
        size_t p0, p1; mp_pages(*t, e, p0, p1);
        for (size_t p = p0; p < p1; p++) {
            if (t->pg[p].load(std::memory_order_acquire) == PG_EMPTY) {
                GGML_ABORT("moe pager: %s expert %d is used but was never loaded; is GGML_MOE_USED (%s) below the model's experts per token?",
                           t->name.c_str(), e, getenv("GGML_MOE_USED") ? getenv("GGML_MOE_USED") : "unset");
            }
        }
    }
    mp_state & s = mp_get();
    const int64_t t0 = mp_now();
    {
        std::unique_lock<std::mutex> lk(s.mu);
        s.cv_done.wait(lk, [&] { return mp_tready(*t, e); });
    }
    if (ith == 0) { s.wait_ns += mp_now() - t0; }
}
