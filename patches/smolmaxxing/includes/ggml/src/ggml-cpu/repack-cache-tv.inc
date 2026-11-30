// tvbox: file-backed repack cache. GGML_REPACK_CACHE=<prefix> puts the repacked weights in a MAP_SHARED file
// <prefix>.<bytes> instead of anonymous RAM. The first run repacks into it (each tensor is written back and its
// pages released as it goes) and marks it complete (<prefix>.<bytes>.ok) when the buffer is freed; later runs map
// it read-only and skip the repack. The weights are then page cache, not anonymous memory: the kernel can drop
// and re-read pages under pressure instead of the process being killed, and the model loads in seconds.
// GGML_REPACK_STREAM_MB=<n> additionally treats the last <n> MB of the cache as a stream zone (see
// ggml_repack_stream_*): those tensors are prefetched ahead of use and dropped after use, so they never push
// the resident part out of the page cache.
#if defined(__linux__)
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <map>
#include <string>
struct repack_cache_info { size_t size; std::string path; bool loaded; };
static std::map<void *, repack_cache_info> & repack_caches() { static std::map<void *, repack_cache_info> m; return m; }
static bool repack_cache_loaded(ggml_backend_buffer_t b) {
    auto & m = repack_caches(); auto it = m.find(b->context);
    return it != m.end() && it->second.loaded;
}
static bool repack_cache_building(ggml_backend_buffer_t b) {
    auto & m = repack_caches(); auto it = m.find(b->context);
    return it != m.end() && !it->second.loaded;
}
static void repack_cache_free(ggml_backend_buffer_t b) {
    auto & m = repack_caches(); auto it = m.find(b->context);
    if (it == m.end()) { return; }
    if (!it->second.loaded) {
        msync(b->context, it->second.size, MS_SYNC);
        FILE * f = fopen((it->second.path + ".ok").c_str(), "w");
        if (f) { fprintf(f, "%zu\n", it->second.size); fclose(f); }
        GGML_LOG_INFO("%s: repack cache %s complete\n", __func__, it->second.path.c_str());
    }
    ggml_cpu_stream_stats();
    munmap(b->context, it->second.size);
    m.erase(it);
}
// tvbox: GGML_MOE_PAGER=1 with a built cache: experts are demand-loaded from the cache file (ggml-cpu/moe-pager-tv.inc), every other
// tensor is copied into anonymous RAM here. A page shared by two tensors is copied once and stays valid for both; a page an expert only
// shares stays mapped from the file. Addresses in the buffer equal file offsets, which is what O_DIRECT into them needs.
static void repack_cache_moe_place(ggml_backend_buffer_t b, struct ggml_tensor * t) {
    static const bool on = getenv("GGML_MOE_PAGER") && atoi(getenv("GGML_MOE_PAGER"));
    if (!on) { return; }
    auto & m = repack_caches(); auto it = m.find(b->context);
    if (it == m.end()) { return; }
    // one descriptor per cache file: a draft model (MTP) has its own repack cache next to the main model's
    static std::map<std::string, int> fds;
    int & fd = fds[it->second.path];
    if (fd <= 0) { fd = open(it->second.path.c_str(), O_RDONLY); GGML_ASSERT(fd > 0); }
    char * base = (char *) b->context;
    const size_t off = (size_t) ((char *) t->data - base);
    if (strstr(t->name, "_exps.weight") && t->ne[2] > 1) {
        ggml_cpu_moe_pager_register(t, fd, (int64_t) off);
        return;
    }
    static std::map<void *, std::vector<bool>> anon_pages;
    std::vector<bool> & ap = anon_pages[b->context];
    const size_t pg = 4096;
    if (ap.empty()) { ap.assign(it->second.size / pg + 1, false); }
    const size_t len = ggml_backend_buft_get_alloc_size(b->buft, t);
    size_t p0 = off / pg, p1 = (off + len + pg - 1) / pg;
    p1 = std::min(p1, it->second.size / pg);
    for (size_t p = p0; p < p1; ) {
        if (ap[p]) { p++; continue; }
        size_t q = p;
        while (q < p1 && !ap[q]) { ap[q] = true; q++; }
        void * r = mmap(base + p * pg, (q - p) * pg, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
        GGML_ASSERT(r == base + p * pg);
        size_t done = 0;
        while (done < (q - p) * pg) {
            const ssize_t n = pread(fd, base + p * pg + done, std::min((q - p) * pg - done, (size_t) 8 << 20), (off_t) (p * pg + done));
            GGML_ASSERT(n > 0);
            done += (size_t) n;
        }
        posix_fadvise(fd, (off_t) (p * pg), (off_t) ((q - p) * pg), POSIX_FADV_DONTNEED);
        p = q;
    }
}
static ggml_backend_buffer_t repack_cache_alloc(size_t size) {
    const char * cp = getenv("GGML_REPACK_CACHE");
    if (!cp || !*cp || size == 0) { return nullptr; }
    const std::string path = std::string(cp) + "." + std::to_string(size), ok = path + ".ok";
    struct stat st;
    const bool have = stat(ok.c_str(), &st) == 0 && stat(path.c_str(), &st) == 0 && (size_t) st.st_size == size;
    if (!have) { unlink(ok.c_str()); }
    const int fd = open(path.c_str(), have ? O_RDONLY : (O_RDWR | O_CREAT | O_TRUNC), 0644);
    if (fd < 0) { GGML_LOG_ERROR("%s: cannot open %s\n", __func__, path.c_str()); return nullptr; }
    if (!have && ftruncate(fd, (off_t) size) != 0) { close(fd); GGML_LOG_ERROR("%s: ftruncate %s failed\n", __func__, path.c_str()); return nullptr; }
    void * p = mmap(nullptr, size, have ? PROT_READ : (PROT_READ | PROT_WRITE), MAP_SHARED, fd, 0);
    close(fd);
    if (p == MAP_FAILED) { GGML_LOG_ERROR("%s: mmap %s failed\n", __func__, path.c_str()); return nullptr; }
    // GGML_REPACK_RESIDENT_MB=<n> (cache already built): copy the first n MB into anonymous RAM and stream the rest
    const char * rm = getenv("GGML_REPACK_RESIDENT_MB");
    if (have && rm) {
        size_t res = std::min(size, (size_t) atoll(rm) << 20) & ~(size_t) 4095;
        if (res > 0) {
            void * q = mmap(p, res, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
            GGML_ASSERT(q == p);
            const int rfd = open(path.c_str(), O_RDONLY);
            size_t done = 0;
            while (done < res) {
                const ssize_t r = pread(rfd, (char *) p + done, std::min(res - done, (size_t) 8 << 20), (off_t) done);
                if (r <= 0) { break; }
                posix_fadvise(rfd, (off_t) done, r, POSIX_FADV_DONTNEED);
                done += (size_t) r;
            }
            GGML_ASSERT(done == res);
            GGML_LOG_INFO("%s: %.1f MB resident in RAM, %.1f MB streamed from %s\n", __func__, res / 1e6, (size - res) / 1e6, path.c_str());
            if (res < size) {
                ggml_cpu_stream_register((char *) p + res, size - res, rfd, (int64_t) res);
            }
            close(rfd);
        }
    }
    ggml_backend_buffer_t buffer = ggml_backend_cpu_buffer_from_ptr(p, size);
    buffer->iface.free_buffer = repack_cache_free;
    repack_caches()[p] = { size, path, have };
    GGML_LOG_INFO("%s: repack cache %s (%.1f MB) %s\n", __func__, path.c_str(), size / 1e6, have ? "mapped, repack skipped" : "building");
    return buffer;
}
#else
static bool repack_cache_loaded(ggml_backend_buffer_t) { return false; }
static bool repack_cache_building(ggml_backend_buffer_t) { return false; }
static ggml_backend_buffer_t repack_cache_alloc(size_t) { return nullptr; }
#endif
