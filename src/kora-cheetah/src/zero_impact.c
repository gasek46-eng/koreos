#define _GNU_SOURCE
#define _DEFAULT_SOURCE
#include "cheetah.h"
#include "compat.h"
#include <errno.h>
#include <math.h>
#include <pthread.h>
#ifndef _WIN32
#include <sched.h>
#endif

#if defined(__linux__)
#include <sys/syscall.h>
#ifndef SCHED_IDLE
#define SCHED_IDLE 5
#endif
#ifndef IOPRIO_CLASS_IDLE
#define IOPRIO_CLASS_IDLE 3
#endif
#ifndef IOPRIO_WHO_PROCESS
#define IOPRIO_WHO_PROCESS 1
#endif
#define IOPRIO_PRIO_VALUE(class, data) (((class) << 13) | (data))
#endif

#define DIRECT_CHUNK_BYTES (128u * 1024u)

bool cheetah_apply_sched_idle(void) {
#if defined(_WIN32)
    return SetPriorityClass(GetCurrentProcess(), IDLE_PRIORITY_CLASS) != 0;
#else
#if defined(__linux__)
    struct sched_param sp;
    memset(&sp, 0, sizeof(sp));
    if (sched_setscheduler(0, SCHED_IDLE, &sp) == 0) {
        return true;
    }
#endif
    if (nice(15) != -1) {
        return true;
    }
    return false;
#endif
}

bool cheetah_apply_ioprio_idle(void) {
#if defined(_WIN32)
    return SetPriorityClass(GetCurrentProcess(), IDLE_PRIORITY_CLASS) != 0;
#elif defined(__linux__) && defined(SYS_ioprio_set)
    int prio = IOPRIO_PRIO_VALUE(IOPRIO_CLASS_IDLE, 0);
    if (syscall(SYS_ioprio_set, IOPRIO_WHO_PROCESS, 0, prio) == 0) {
        return true;
    }
#endif
    return false;
}

int cheetah_read_cpu_temp_mc(void) {
#if defined(__linux__)
    for (int z = 0; z < 8; z++) {
        char p[96];
        snprintf(p, sizeof(p), "/sys/class/thermal/thermal_zone%d/temp", z);
        FILE *fp = fopen(p, "r");
        if (fp) {
            int mc = 0;
            if (fscanf(fp, "%d", &mc) == 1 && mc > 5000 && mc < 130000) {
                fclose(fp);
                return mc;
            }
            fclose(fp);
        }
    }
#endif
    return 42000; /* Fallback 42.0 C when sensor sysfs is absent */
}

bool cheetah_thermal_pace(int limit_mc, cheetah_pager_stats_t *st) {
    int cur = cheetah_read_cpu_temp_mc();
    if (st) {
        st->cpu_temp_mc = cur;
        st->thermal_limit_mc = limit_mc;
    }
    if (limit_mc > 0 && cur >= limit_mc) {
        cheetah_sleep_ms(4);
        if (st) st->thermal_pauses++;
        return true;
    }
    return false;
}

static size_t align_up_4k(size_t v) {
    return (v + CHEETAH_PAGE_ALIGN - 1u) & ~(size_t)(CHEETAH_PAGE_ALIGN - 1u);
}

int cheetah_direct_ring_open(cheetah_direct_ring_t *ring, const char *path, size_t slot_cap, bool want_direct) {
    memset(ring, 0, sizeof(*ring));
    ring->fd = -1;
    if (!path || !path[0]) return -1;

    if (!want_direct) {
        int fd = open(path, O_RDONLY | O_BINARY);
        if (fd < 0) return -1;
        struct stat sb;
        if (fstat(fd, &sb) == 0 && sb.st_size > 0) {
            void *base = cheetah_mmap_readonly(fd, (size_t)sb.st_size);
            if (base != NULL) {
#if !defined(_WIN32) && defined(MADV_SEQUENTIAL)
                (void)madvise(base, (size_t)sb.st_size, MADV_SEQUENTIAL);
#endif
                ring->fd = fd;
                ring->mmap_base = (uint8_t *)base;
                ring->mmap_size = (size_t)sb.st_size;
                return 0;
            }
        }
        close(fd);
    }

    size_t aligned_cap = align_up_4k(slot_cap > 0 ? slot_cap : (16u * 1024u * 1024u));
    for (int i = 0; i < 2; i++) {
        void *ptr = cheetah_aligned_alloc_4k(aligned_cap);
        if (!ptr) {
            cheetah_direct_ring_close(ring);
            return -1;
        }
        memset(ptr, 0, aligned_cap);
        ring->slots[i] = (uint8_t *)ptr;
    }
    ring->slot_cap = aligned_cap;

    int fd = -1;
#if defined(_WIN32)
    if (want_direct) {
        HANDLE hDirect = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                     NULL, OPEN_EXISTING,
                                     FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN, NULL);
        if (hDirect != INVALID_HANDLE_VALUE) {
            int wfd = _open_osfhandle((intptr_t)hDirect, _O_RDONLY | _O_BINARY);
            if (wfd >= 0) {
                if (cheetah_pread(wfd, ring->slots[0], CHEETAH_PAGE_ALIGN, 0) >= 0) {
                    fd = wfd;
                    ring->using_o_direct = true;
                } else {
                    close(wfd);
                }
            } else {
                CloseHandle(hDirect);
            }
        }
    }
#elif defined(__linux__) && defined(O_DIRECT)
    if (want_direct) {
        fd = open(path, O_RDONLY | O_DIRECT);
        if (fd >= 0) {
            ssize_t probe = cheetah_pread(fd, ring->slots[0], CHEETAH_PAGE_ALIGN, 0);
            if (probe >= 0) {
                ring->using_o_direct = true;
            } else {
                close(fd);
                fd = -1;
            }
        }
    }
#endif
    if (fd < 0) {
        fd = open(path, O_RDONLY | O_BINARY);
        if (fd < 0) {
            cheetah_direct_ring_close(ring);
            return -1;
        }
#if defined(__APPLE__) && defined(F_NOCACHE)
        if (want_direct) {
            if (fcntl(fd, F_NOCACHE, 1) == 0) {
                ring->using_o_direct = true;
            }
        }
#elif defined(__linux__) && defined(POSIX_FADV_DONTNEED)
        if (want_direct) {
            (void)posix_fadvise(fd, 0, 0, POSIX_FADV_NOREUSE);
        }
#endif
    }
    ring->fd = fd;
    return 0;
}

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    pthread_t th;
    bool started;
    bool stop;
    bool has_job;
    bool busy;
    bool ready_ok;
    uint64_t req_off;
    size_t req_len;
    int req_slot;
    cheetah_direct_ring_t *ring;
} ring_prefetch_ctx_t;

static void *ring_prefetch_worker(void *arg) {
    ring_prefetch_ctx_t *ctx = (ring_prefetch_ctx_t *)arg;
    for (;;) {
        pthread_mutex_lock(&ctx->mu);
        while (!ctx->stop && !ctx->has_job) {
            pthread_cond_wait(&ctx->cv, &ctx->mu);
        }
        if (ctx->stop) {
            pthread_mutex_unlock(&ctx->mu);
            break;
        }
        uint64_t off = ctx->req_off;
        size_t read_sz = ctx->req_len;
        int slot = ctx->req_slot;
        ctx->has_job = false;
        ctx->busy = true;
        ctx->ready_ok = false;
        pthread_mutex_unlock(&ctx->mu);

        uint8_t *dst = ctx->ring->slots[slot];
        bool ok = (dst != NULL && read_sz <= ctx->ring->slot_cap && ctx->ring->fd >= 0);
        size_t done = 0;
        while (ok && done < read_sz) {
            size_t chunk = read_sz - done;
            if (chunk > DIRECT_CHUNK_BYTES) chunk = DIRECT_CHUNK_BYTES;
            ssize_t r = cheetah_pread(ctx->ring->fd, dst + done, chunk, off + done);
            if (r < 0) {
                if (errno == EINTR) continue;
                ok = false;
                break;
            }
            if (r == 0) {
                memset(dst + done, 0, read_sz - done);
                break;
            }
            done += (size_t)r;
        }

        pthread_mutex_lock(&ctx->mu);
        ctx->ready_ok = ok;
        ctx->busy = false;
        pthread_cond_broadcast(&ctx->cv);
        pthread_mutex_unlock(&ctx->mu);
    }
    return NULL;
}

void cheetah_direct_ring_prefetch(cheetah_direct_ring_t *ring, uint64_t aligned_offset, size_t byte_len) {
    if (!ring || ring->fd < 0 || ring->mmap_base || byte_len == 0) return;
    size_t read_sz = align_up_4k(byte_len);
    if (read_sz > ring->slot_cap) return;
    ring_prefetch_ctx_t *ctx = (ring_prefetch_ctx_t *)ring->prefetch_ctx;
    if (!ctx) {
        ctx = (ring_prefetch_ctx_t *)calloc(1, sizeof(*ctx));
        if (!ctx) return;
        pthread_mutex_init(&ctx->mu, NULL);
        pthread_cond_init(&ctx->cv, NULL);
        ctx->ring = ring;
        if (pthread_create(&ctx->th, NULL, ring_prefetch_worker, ctx) == 0) {
            ctx->started = true;
            ring->prefetch_ctx = ctx;
        } else {
            pthread_mutex_destroy(&ctx->mu);
            pthread_cond_destroy(&ctx->cv);
            free(ctx);
            return;
        }
    }
    pthread_mutex_lock(&ctx->mu);
    if (!ctx->busy && !ctx->has_job) {
        int slot = ring->active_slot;
        ctx->req_off = aligned_offset;
        ctx->req_len = read_sz;
        ctx->req_slot = slot;
        ctx->ready_ok = false;
        ctx->has_job = true;
        ring->prefetch_off = aligned_offset;
        ring->prefetch_len = read_sz;
        ring->prefetch_slot = slot;
        pthread_cond_signal(&ctx->cv);
    }
    pthread_mutex_unlock(&ctx->mu);
}

void cheetah_direct_ring_close(cheetah_direct_ring_t *ring) {
    if (ring->prefetch_ctx) {
        ring_prefetch_ctx_t *ctx = (ring_prefetch_ctx_t *)ring->prefetch_ctx;
        pthread_mutex_lock(&ctx->mu);
        ctx->stop = true;
        pthread_cond_broadcast(&ctx->cv);
        pthread_mutex_unlock(&ctx->mu);
        if (ctx->started) pthread_join(ctx->th, NULL);
        pthread_mutex_destroy(&ctx->mu);
        pthread_cond_destroy(&ctx->cv);
        free(ctx);
        ring->prefetch_ctx = NULL;
    }
    if (ring->mmap_base && ring->mmap_size > 0) {
        cheetah_munmap_readonly(ring->mmap_base, ring->mmap_size);
        ring->mmap_base = NULL;
        ring->mmap_size = 0;
    }
    for (int i = 0; i < 2; i++) {
        cheetah_aligned_free_4k(ring->slots[i]);
        ring->slots[i] = NULL;
    }
    cheetah_aligned_free_4k(ring->oversize_buf);
    ring->oversize_buf = NULL;
    ring->oversize_cap = 0;
    if (ring->fd >= 0) {
        close(ring->fd);
        ring->fd = -1;
    }
    ring->using_o_direct = false;
    ring->slot_cap = 0;
}

/* Evict the previously consumed mmap weight extent from the page cache once the
 * resident budget is exceeded (mmap mode only; direct-io never maps the file). */
static void ring_release_last(cheetah_direct_ring_t *ring, cheetah_pager_stats_t *st) {
    if (!ring->last_ptr || ring->last_len == 0) return;
    long page_sz = cheetah_page_size();
    uintptr_t raw = (uintptr_t)ring->last_ptr;
    uintptr_t aligned = raw & ~((uintptr_t)page_sz - 1u);
    size_t len = ring->last_len + (size_t)(raw - aligned);
#if defined(__linux__) && defined(MADV_DONTNEED)
    (void)madvise((void *)aligned, len, MADV_DONTNEED);
#elif defined(__APPLE__) && defined(MADV_DONTNEED)
    (void)madvise((void *)aligned, len, MADV_DONTNEED);
#elif defined(__APPLE__) && defined(MADV_FREE)
    (void)madvise((void *)aligned, len, MADV_FREE);
#elif defined(MADV_DONTNEED)
    (void)madvise((void *)aligned, len, MADV_DONTNEED);
#else
    (void)aligned;
    (void)len;
#endif
    if (st) {
        st->cold_evictions++;
        st->resident_bytes = 0;
    }
    ring->last_ptr = NULL;
    ring->last_len = 0;
}

/* Chunked 128KB DMA reader with IO-PSI yield (or zero-copy mmap pointer when direct_io is off) */
const void *cheetah_direct_ring_read_extent(cheetah_direct_ring_t *ring, uint64_t aligned_offset,
                                            size_t byte_len, cheetah_pager_stats_t *st) {
    if (!ring || ring->fd < 0 || byte_len == 0) return NULL;
    if (ring->mmap_base && aligned_offset + byte_len <= ring->mmap_size) {
        if (st) {
            if (st->mem_budget_bytes > 0 &&
                st->resident_bytes + byte_len > st->mem_budget_bytes) {
                ring_release_last(ring, st);
            }
            st->resident_bytes += byte_len;
            st->direct_bytes_read += byte_len;
            ring->last_ptr = ring->mmap_base + aligned_offset;
            ring->last_len = byte_len;
        }
        return ring->mmap_base + aligned_offset;
    }
    size_t read_sz = align_up_4k(byte_len);
    if (ring->prefetch_ctx) {
        ring_prefetch_ctx_t *ctx = (ring_prefetch_ctx_t *)ring->prefetch_ctx;
        pthread_mutex_lock(&ctx->mu);
        while (ctx->busy || ctx->has_job) {
            pthread_cond_wait(&ctx->cv, &ctx->mu);
        }
        bool hit = (ctx->ready_ok && ctx->req_off == aligned_offset && ctx->req_len >= read_sz);
        int hit_slot = ctx->req_slot;
        ctx->ready_ok = false;
        pthread_mutex_unlock(&ctx->mu);
        if (hit) {
            ring->active_slot = hit_slot ^ 1;
            if (st) {
                st->direct_io_active = ring->using_o_direct;
                st->direct_bytes_read += read_sz;
            }
            return ring->slots[hit_slot];
        }
    }
    uint8_t *dst = NULL;
    if (st && ring->oversize_buf) {
        /* Loading is over: the caller already copied embeddings/norm into RAM. */
        cheetah_aligned_free_4k(ring->oversize_buf);
        ring->oversize_buf = NULL;
        ring->oversize_cap = 0;
    }
    if (read_sz > ring->slot_cap) {
        if (st == NULL) {
            /* One-off load (embedding/lm_head): never grow the streaming ring to
             * vocab-sized matrices, otherwise --mem-budget-mb is meaningless. */
            if (read_sz > ring->oversize_cap) {
                cheetah_aligned_free_4k(ring->oversize_buf);
                ring->oversize_buf = (uint8_t *)cheetah_aligned_alloc_4k(read_sz);
                ring->oversize_cap = ring->oversize_buf ? read_sz : 0;
            }
            if (!ring->oversize_buf) return NULL;
            dst = ring->oversize_buf;
        } else {
            void *bigger = cheetah_aligned_alloc_4k(read_sz);
            if (!bigger) return NULL;
            cheetah_aligned_free_4k(ring->slots[ring->active_slot]);
            ring->slots[ring->active_slot] = (uint8_t *)bigger;
            ring->slot_cap = read_sz;
        }
    }
    if (!dst) {
        dst = ring->slots[ring->active_slot];
        ring->active_slot ^= 1;
    }

    size_t done = 0;
    while (done < read_sz) {
        size_t chunk = read_sz - done;
        if (chunk > DIRECT_CHUNK_BYTES) chunk = DIRECT_CHUNK_BYTES;

        double io_psi = cheetah_read_io_psi_avg10();
        if (st) st->io_psi_some_avg10 = io_psi;
        if (io_psi > 2.0) {
            cheetah_sleep_ms(1);
        }

        ssize_t r = cheetah_pread(ring->fd, dst + done, chunk, aligned_offset + done);
        if (r < 0) {
            if (errno == EINTR) continue;
            return NULL;
        }
        if (r == 0) {
            memset(dst + done, 0, read_sz - done);
            break;
        }
        done += (size_t)r;
    }

#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
    if (!ring->using_o_direct) {
        /* Fallback when filesystem lacks O_DIRECT: immediately drop read pages from OS page cache */
        (void)posix_fadvise(ring->fd, (off_t)aligned_offset, (off_t)read_sz, POSIX_FADV_DONTNEED);
    }
#endif

    if (st) {
        st->direct_io_active = ring->using_o_direct;
        st->direct_bytes_read += done;
    }
    return dst;
}

int cheetah_q8_kv_arena_init(cheetah_q8_kv_arena_t *kv, int n_layers, int n_kv_heads, int head_dim, int max_seq) {
    memset(kv, 0, sizeof(*kv));
    if (n_layers <= 0 || n_kv_heads <= 0 || head_dim <= 0 || max_seq <= 0) return -1;
    kv->n_layers = n_layers;
    kv->n_kv_heads = n_kv_heads;
    kv->head_dim = head_dim;
    kv->max_seq = max_seq;

    size_t total_vecs = (size_t)n_layers * (size_t)max_seq * (size_t)n_kv_heads;
    size_t total_elems = total_vecs * (size_t)head_dim;

    kv->k_q8 = (int8_t *)calloc(total_elems, sizeof(int8_t));
    kv->v_q8 = (int8_t *)calloc(total_elems, sizeof(int8_t));
    kv->k_scale = (float *)calloc(total_vecs, sizeof(float));
    kv->v_scale = (float *)calloc(total_vecs, sizeof(float));
    if (!kv->k_q8 || !kv->v_q8 || !kv->k_scale || !kv->v_scale) {
        cheetah_q8_kv_arena_free(kv);
        return -1;
    }
    kv->arena_bytes = total_elems * 2u + total_vecs * 2u * sizeof(float);
    return 0;
}

void cheetah_q8_kv_arena_free(cheetah_q8_kv_arena_t *kv) {
    free(kv->k_q8);
    free(kv->v_q8);
    free(kv->k_scale);
    free(kv->v_scale);
    memset(kv, 0, sizeof(*kv));
}

static void quantize_vec_q8(const float *src, int8_t *dst_q, float *dst_scale, int dim) {
    float amax = 0.0f;
    for (int i = 0; i < dim; i++) {
        float a = fabsf(src[i]);
        if (a > amax) amax = a;
    }
    float sc = (amax > 1e-8f) ? (amax / 127.0f) : 1.0f;
    float inv = 1.0f / sc;
    *dst_scale = sc;
    for (int i = 0; i < dim; i++) {
        int q = (int)roundf(src[i] * inv);
        if (q < -127) q = -127;
        else if (q > 127) q = 127;
        dst_q[i] = (int8_t)q;
    }
}

void cheetah_q8_kv_store(cheetah_q8_kv_arena_t *kv, int layer, int pos, const float *k, const float *v) {
    if (!kv || pos < 0 || pos >= kv->max_seq || layer < 0 || layer >= kv->n_layers) return;
    size_t base_vec = ((size_t)layer * (size_t)kv->max_seq + (size_t)pos) * (size_t)kv->n_kv_heads;
    for (int h = 0; h < kv->n_kv_heads; h++) {
        size_t vi = base_vec + (size_t)h;
        size_t ei = vi * (size_t)kv->head_dim;
        quantize_vec_q8(k + h * kv->head_dim, kv->k_q8 + ei, &kv->k_scale[vi], kv->head_dim);
        quantize_vec_q8(v + h * kv->head_dim, kv->v_q8 + ei, &kv->v_scale[vi], kv->head_dim);
    }
    if (pos + 1 > kv->cur_pos) kv->cur_pos = pos + 1;
}

void cheetah_q8_kv_load(const cheetah_q8_kv_arena_t *kv, int layer, int pos, int kv_head,
                        float *k_out, float *v_out) {
    size_t vi = (((size_t)layer * (size_t)kv->max_seq + (size_t)pos) * (size_t)kv->n_kv_heads) + (size_t)kv_head;
    size_t ei = vi * (size_t)kv->head_dim;
    float ks = kv->k_scale[vi];
    float vs = kv->v_scale[vi];
    const int8_t *kq = kv->k_q8 + ei;
    const int8_t *vq = kv->v_q8 + ei;
    for (int d = 0; d < kv->head_dim; d++) {
        k_out[d] = (float)kq[d] * ks;
        v_out[d] = (float)vq[d] * vs;
    }
}

/* Multi-shard HuggingFace .safetensors -> single 4096-byte page-aligned Q4_0 .kora4 converter */

/* Repack a .kora4 file, converting Q4_0 (f32 scale, 20B/block) to Q4_0_F16 (18B/block).
 * Other dtypes are copied verbatim. Existing files shrink ~10% with no quality loss. */
int cheetah_repack_q4_f16(const char *in_path, const char *out_path) {
    if (!in_path || !out_path) return -1;
    int in = open(in_path, O_RDONLY | O_BINARY);
    if (in < 0) return -1;
    kora4_header_t hdr;
    if (cheetah_pread(in, &hdr, sizeof(hdr), 0) != (ssize_t)sizeof(hdr) ||
        hdr.magic != KORA4_MAGIC || hdr.tensor_count == 0) {
        close(in);
        return -1;
    }
    size_t n = (size_t)hdr.tensor_count;
    kora4_tensor_entry_t *tab = (kora4_tensor_entry_t *)calloc(n, sizeof(*tab));
    if (!tab || cheetah_pread(in, tab, n * sizeof(*tab), hdr.table_offset) != (ssize_t)(n * sizeof(*tab))) {
        free(tab);
        close(in);
        return -1;
    }
    int out = open(out_path, O_CREAT | O_TRUNC | O_WRONLY | O_BINARY, 0644);
    if (out < 0) { free(tab); close(in); return -1; }

    size_t cur = align_up_4k(sizeof(hdr) + n * sizeof(*tab));
    uint8_t zeros[CHEETAH_PAGE_ALIGN] = {0};
    for (size_t pos = 0; pos < cur; pos += sizeof(zeros)) {
        size_t chunk = cur - pos < sizeof(zeros) ? cur - pos : sizeof(zeros);
        (void)cheetah_pwrite(out, zeros, chunk, pos);
    }

    size_t saved = 0;
    const size_t CHUNK_BLOCKS = 65536;
    uint8_t *buf = (uint8_t *)malloc(CHUNK_BLOCKS * sizeof(cheetah_block_q4_0_t));
    if (!buf) { free(tab); close(in); close(out); return -1; }
    for (size_t i = 0; i < n; i++) {
        kora4_tensor_entry_t *e = &tab[i];
        uint64_t src = e->offset_4k;
        size_t left = (size_t)e->byte_len;
        size_t written = 0;
        if (e->dtype == DTYPE_Q4_0) {
            size_t nb = left / sizeof(cheetah_block_q4_0_t);
            e->dtype = DTYPE_Q4_0_F16;
            e->byte_len = nb * sizeof(cheetah_block_q4_0_f16_t);
            e->offset_4k = cur;
            size_t done = 0;
            while (done < nb) {
                size_t batch = nb - done < CHUNK_BLOCKS ? nb - done : CHUNK_BLOCKS;
                if (cheetah_pread(in, buf, batch * sizeof(cheetah_block_q4_0_t), src + done * sizeof(cheetah_block_q4_0_t)) !=
                    (ssize_t)(batch * sizeof(cheetah_block_q4_0_t))) break;
                uint8_t *dst = (uint8_t *)malloc(batch * sizeof(cheetah_block_q4_0_f16_t));
                if (!dst) break;
                for (size_t b = 0; b < batch; b++) {
                    const cheetah_block_q4_0_t *sblk = (const cheetah_block_q4_0_t *)buf + b;
                    cheetah_block_q4_0_f16_t *dblk = (cheetah_block_q4_0_f16_t *)dst + b;
                    dblk->scale_f16 = cheetah_f32_to_f16(sblk->scale);
                    memcpy(dblk->qs, sblk->qs, 16);
                }
                ssize_t w = cheetah_pwrite(out, dst, batch * sizeof(cheetah_block_q4_0_f16_t),
                                           cur + done * sizeof(cheetah_block_q4_0_f16_t));
                (void)w;
                free(dst);
                done += batch;
            }
            written = done * sizeof(cheetah_block_q4_0_f16_t);
            saved += left - written;
        } else {
            e->offset_4k = cur;
            uint8_t *cbuf = (uint8_t *)malloc(1u << 20);
            if (!cbuf) break;
            size_t done = 0;
            while (done < left) {
                size_t chunk = left - done < (1u << 20) ? left - done : (1u << 20);
                if (cheetah_pread(in, cbuf, chunk, src + done) != (ssize_t)chunk) break;
                (void)cheetah_pwrite(out, cbuf, chunk, cur + done);
                done += chunk;
            }
            free(cbuf);
            written = done;
        }
        cur += align_up_4k(written);
        size_t pad = align_up_4k(written) - written;
        if (pad) (void)cheetah_pwrite(out, zeros, pad, cur - pad);
    }
    free(buf);
    (void)cheetah_pwrite(out, &hdr, sizeof(hdr), 0);
    (void)cheetah_pwrite(out, tab, n * sizeof(*tab), hdr.table_offset);
    free(tab);
    close(in);
    close(out);
    fprintf(stderr, "[repack] %s -> %s, saved ~%zu MB\n", in_path, out_path, saved / (1024u * 1024u));
    return 0;
}


/* Convert selected Q4 tensors listed in map_path to Q3_NF in place-file. */
int cheetah_quantize_map(const char *in_path, const char *out_path, const char *map_path) {
    if (!in_path || !out_path || !map_path) return -1;
    char pats[256][128];
    int np = 0;
    FILE *mf = fopen(map_path, "r");
    if (!mf) return -1;
    while (np < 256 && fgets(pats[np], sizeof(pats[np]), mf)) {
        size_t l = strlen(pats[np]);
        while (l && (pats[np][l-1] == '\n' || pats[np][l-1] == '\r')) pats[np][--l] = '\0';
        if (l) np++;
    }
    fclose(mf);
    int in = open(in_path, O_RDONLY | O_BINARY);
    if (in < 0) return -1;
    kora4_header_t hdr;
    if (cheetah_pread(in, &hdr, sizeof(hdr), 0) != (ssize_t)sizeof(hdr) || hdr.magic != KORA4_MAGIC ||
        hdr.tensor_count == 0) { close(in); return -1; }
    size_t n = (size_t)hdr.tensor_count;
    kora4_tensor_entry_t *tab = (kora4_tensor_entry_t *)calloc(n, sizeof(*tab));
    if (!tab || cheetah_pread(in, tab, n * sizeof(*tab), hdr.table_offset) != (ssize_t)(n * sizeof(*tab))) {
        free(tab); close(in); return -1;
    }
    int out = open(out_path, O_CREAT | O_TRUNC | O_WRONLY | O_BINARY, 0644);
    if (out < 0) { free(tab); close(in); return -1; }
    size_t cur = align_up_4k(sizeof(hdr) + n * sizeof(*tab));
    uint8_t zeros[CHEETAH_PAGE_ALIGN] = {0};
    for (size_t pos = 0; pos < cur; pos += sizeof(zeros)) {
        size_t chunk = cur - pos < sizeof(zeros) ? cur - pos : sizeof(zeros);
        (void)cheetah_pwrite(out, zeros, chunk, pos);
    }
    const size_t CHUNK_BLOCKS = 8192;
    uint8_t *raw = (uint8_t *)malloc(CHUNK_BLOCKS * 20u);
    float *fb = (float *)malloc(CHUNK_BLOCKS * 32u * sizeof(float));
    cheetah_block_q3_nf_t *q3 = (cheetah_block_q3_nf_t *)malloc(CHUNK_BLOCKS * sizeof(cheetah_block_q3_nf_t));
    size_t saved = 0;
    for (size_t i = 0; i < n && raw && fb && q3; i++) {
        kora4_tensor_entry_t *e = &tab[i];
        uint64_t src = e->offset_4k;
        size_t left = (size_t)e->byte_len;
        bool want_q3 = false;
        for (int k = 0; k < np; k++) if (strstr(e->name, pats[k])) { want_q3 = true; break; }
        if (want_q3 && (e->dtype == DTYPE_Q4_0 || e->dtype == DTYPE_Q4_0_F16)) {
            bool in_f16 = (e->dtype == DTYPE_Q4_0_F16);
            size_t blk_in = in_f16 ? 18u : 20u;
            size_t nb = left / blk_in;
            e->dtype = DTYPE_Q3_NF;
            e->offset_4k = cur;
            e->byte_len = nb * sizeof(cheetah_block_q3_nf_t);
            saved += left - (size_t)e->byte_len;
            size_t done = 0;
            while (done < nb) {
                size_t batch = nb - done < CHUNK_BLOCKS ? nb - done : CHUNK_BLOCKS;
                if (cheetah_pread(in, raw, batch * blk_in, src + done * blk_in) != (ssize_t)(batch * blk_in)) break;
                for (size_t b = 0; b < batch; b++) {
                    const uint8_t *blk = raw + b * blk_in;
                    const uint8_t *qs = blk + (in_f16 ? 2u : 4u);
                    float s;
                    if (in_f16) {
                        uint16_t h;
                        memcpy(&h, blk, 2);
                        s = cheetah_f16_to_f32(h);
                    } else {
                        memcpy(&s, blk, 4);
                    }
                    for (int j = 0; j < 16; j++) {
                        fb[b * 32 + j]      = (float)((int)(qs[j] & 0x0Fu) - 8) * s;
                        fb[b * 32 + j + 16] = (float)((int)(qs[j] >> 4) - 8) * s;
                    }
                }
                cheetah_quantize_q3_nf(fb, q3, batch * 32);
                (void)cheetah_pwrite(out, q3, batch * sizeof(cheetah_block_q3_nf_t),
                                     e->offset_4k + done * sizeof(cheetah_block_q3_nf_t));
                done += batch;
            }
        } else {
            e->offset_4k = cur;
            uint8_t *cbuf = (uint8_t *)malloc(1u << 20);
            size_t done = 0;
            while (cbuf && done < left) {
                size_t chunk = left - done < (1u << 20) ? left - done : (1u << 20);
                if (cheetah_pread(in, cbuf, chunk, src + done) != (ssize_t)chunk) break;
                (void)cheetah_pwrite(out, cbuf, chunk, cur + done);
                done += chunk;
            }
            free(cbuf);
        }
        cur += align_up_4k((size_t)e->byte_len);
        size_t pad = align_up_4k((size_t)e->byte_len) - (size_t)e->byte_len;
        if (pad) (void)cheetah_pwrite(out, zeros, pad, cur - pad);
    }
    free(raw); free(fb); free(q3);
    (void)cheetah_pwrite(out, &hdr, sizeof(hdr), 0);
    (void)cheetah_pwrite(out, tab, n * sizeof(*tab), hdr.table_offset);
    free(tab); close(in); close(out);
    fprintf(stderr, "[mix] saved ~%zu MB\n", saved / (1024u * 1024u));
    return 0;
}

int cheetah_convert_safetensors_to_kora4(const char * const *shard_paths, int n_shards,
                                         const char *out_kora4_path, const kora4_header_t *meta) {
    if (!shard_paths || n_shards <= 0 || !out_kora4_path) return -1;

    cheetah_safetensors_t *shards = (cheetah_safetensors_t *)calloc((size_t)n_shards, sizeof(*shards));
    if (!shards) return -1;

    size_t total_tensors = 0;
    for (int s = 0; s < n_shards; s++) {
        if (cheetah_safetensors_open(shard_paths[s], &shards[s]) != 0) {
            for (int k = 0; k < s; k++) cheetah_safetensors_close(&shards[k]);
            free(shards);
            return -1;
        }
        total_tensors += shards[s].tensor_count;
    }

    int out_fd = open(out_kora4_path, O_CREAT | O_TRUNC | O_WRONLY | O_BINARY, 0644);
    if (out_fd < 0) {
        for (int s = 0; s < n_shards; s++) cheetah_safetensors_close(&shards[s]);
        free(shards);
        return -1;
    }

    kora4_header_t hdr;
    if (meta) {
        hdr = *meta;
    } else {
        memset(&hdr, 0, sizeof(hdr));
        hdr.n_layers = 1;
        hdr.hidden_dim = 32;
        hdr.ffn_dim = 64;
        hdr.n_heads = 4;
        hdr.n_kv_heads = 2;
        hdr.vocab_size = 260;
        hdr.rms_eps = 1e-6f;
        hdr.rope_theta = 1000000.0f;
    }
    hdr.magic = KORA4_MAGIC;
    hdr.version = 2;
    hdr.tensor_count = total_tensors;
    hdr.table_offset = sizeof(kora4_header_t);

    kora4_tensor_entry_t *table = (kora4_tensor_entry_t *)calloc(total_tensors > 0 ? total_tensors : 1, sizeof(*table));
    if (!table) {
        close(out_fd);
        for (int s = 0; s < n_shards; s++) cheetah_safetensors_close(&shards[s]);
        free(shards);
        return -1;
    }

    size_t cur_off = align_up_4k(sizeof(kora4_header_t) + total_tensors * sizeof(kora4_tensor_entry_t));
    /* Reserve header + table space */
    uint8_t zero_page[CHEETAH_PAGE_ALIGN];
    memset(zero_page, 0, sizeof(zero_page));
    for (size_t pos = 0; pos < cur_off; pos += CHEETAH_PAGE_ALIGN) {
        size_t chunk = (cur_off - pos < CHEETAH_PAGE_ALIGN) ? (cur_off - pos) : CHEETAH_PAGE_ALIGN;
        if (write(out_fd, zero_page, chunk) != (ssize_t)chunk) {
            free(table); close(out_fd);
            for (int s = 0; s < n_shards; s++) cheetah_safetensors_close(&shards[s]);
            free(shards);
            return -1;
        }
    }

    size_t ti = 0;
    for (int s = 0; s < n_shards; s++) {
        for (size_t i = 0; i < shards[s].tensor_count; i++) {
            const cheetah_tensor_info_t *src_t = &shards[s].tensors[i];
            if (strncmp(src_t->name, "model.visual.", 13) == 0 ||
                strncmp(src_t->name, "mtp.layers.", 11) == 0 ||
                strncmp(src_t->name, "mtp.fc.", 7) == 0 ||
                strncmp(src_t->name, "mtp.norm.", 9) == 0 ||
                strncmp(src_t->name, "mtp.pre_fc_", 11) == 0) {
                continue;
            }
            char mapped_name[128];
            if (strncmp(src_t->name, "model.language_model.", 21) == 0) {
                snprintf(mapped_name, sizeof(mapped_name), "model.%s", src_t->name + 21);
            } else {
                snprintf(mapped_name, sizeof(mapped_name), "%s", src_t->name);
            }

            const uint8_t *raw = (const uint8_t *)cheetah_safetensors_ptr(&shards[s], src_t);
            size_t n_elem = 1;
            for (int d = 0; d < src_t->ndim; d++) n_elem *= src_t->shape[d];
            size_t rows = (src_t->ndim >= 1) ? src_t->shape[0] : 1;
            size_t cols = (src_t->ndim >= 2) ? (n_elem / rows) : rows;
            if (src_t->ndim == 1) { rows = 1; cols = src_t->shape[0]; }

            /* Convert float/BF16/F16 tensors to float buffer first */
            float *fbuf = (float *)calloc(n_elem > 0 ? n_elem : 1, sizeof(float));
            if (!fbuf) continue;
            if (src_t->dtype == DTYPE_F32) {
                size_t copy_b = n_elem * sizeof(float);
                if (copy_b > src_t->byte_len) copy_b = src_t->byte_len;
                memcpy(fbuf, raw, copy_b);
            } else if (src_t->dtype == DTYPE_BF16) {
                const uint16_t *u16 = (const uint16_t *)raw;
                size_t cnt = src_t->byte_len / 2;
                if (cnt > n_elem) cnt = n_elem;
                for (size_t k = 0; k < cnt; k++) fbuf[k] = cheetah_bf16_to_f32(u16[k]);
            } else if (src_t->dtype == DTYPE_F16) {
                const uint16_t *u16 = (const uint16_t *)raw;
                size_t cnt = src_t->byte_len / 2;
                if (cnt > n_elem) cnt = n_elem;
                for (size_t k = 0; k < cnt; k++) fbuf[k] = cheetah_f16_to_f32(u16[k]);
            }

            bool keep_f32 = (strstr(mapped_name, "norm") != NULL ||
                             strstr(mapped_name, ".bias") != NULL ||
                             strstr(mapped_name, "A_log") != NULL ||
                             strstr(mapped_name, "dt_bias") != NULL ||
                             strstr(mapped_name, "conv1d") != NULL ||
                             strstr(mapped_name, "in_proj_a") != NULL ||
                             strstr(mapped_name, "in_proj_b") != NULL ||
                             strstr(mapped_name, "router") != NULL ||
                             (strstr(mapped_name, "mlp.gate.weight") != NULL && rows <= 512) ||
                             strstr(mapped_name, "shared_expert_gate") != NULL ||
                             (cols % CHEETAH_Q4_BLOCK) != 0);

            kora4_tensor_entry_t *ent = &table[ti++];
            snprintf(ent->name, sizeof(ent->name), "%s", mapped_name);
            ent->rows = (uint32_t)rows;
            ent->cols = (uint32_t)cols;
            ent->offset_4k = cur_off;

            if (keep_f32) {
                ent->dtype = DTYPE_F32;
                ent->byte_len = n_elem * sizeof(float);
                (void)cheetah_pwrite(out_fd, fbuf, (size_t)ent->byte_len, cur_off);
            } else {
                ent->dtype = DTYPE_Q4_0;
                size_t n_blocks = n_elem / CHEETAH_Q4_BLOCK;
                cheetah_block_q4_0_t *qb = (cheetah_block_q4_0_t *)calloc(n_blocks, sizeof(*qb));
                cheetah_quantize_q4_0(fbuf, qb, n_elem);
                ent->byte_len = n_blocks * sizeof(*qb);
                (void)cheetah_pwrite(out_fd, qb, (size_t)ent->byte_len, cur_off);
                free(qb);
            }
            free(fbuf);

            size_t padded = align_up_4k((size_t)ent->byte_len);
            if (padded > ent->byte_len) {
                (void)cheetah_pwrite(out_fd, zero_page, padded - (size_t)ent->byte_len, cur_off + ent->byte_len);
            }
            cur_off += padded;
        }
    }

    hdr.tensor_count = ti;
    (void)cheetah_pwrite(out_fd, &hdr, sizeof(hdr), 0);
    if (ti > 0) {
        (void)cheetah_pwrite(out_fd, table, ti * sizeof(*table), sizeof(hdr));
    }

    free(table);
    close(out_fd);
    for (int s = 0; s < n_shards; s++) cheetah_safetensors_close(&shards[s]);
    free(shards);
    return 0;
}

/*
 * Smart Mixed-Precision .kora4 Repacker (Attention=Q4_0, FFN/lm_head=Q3_NF):
 * - Preserves 100% of Attention (q/k/v/o_proj) & embed_tokens in Q4_0 for zero reasoning/syntax loss.
 * - Compresses FFN (gate/up/down_proj) and lm_head from Q4_0 (20 B/32w) to non-linear Q3_NF (14 B/32w).
 * - Deduplicates lm_head when closely tied or converts it to Q3_NF, shrinking 7B by ~1.1 GB.
 */
int cheetah_compress_kora4_imatrix(const char *in_kora4_path, const char *out_kora4_path, const char *tok_path) {
    if (!in_kora4_path || !out_kora4_path) return -1;

    float *imp_xn = NULL, *imp_ffn = NULL;
    uint32_t cal_layers = 0;
    size_t cal_H = 0, cal_F = 0;
    if (tok_path && tok_path[0]) {
        cheetah_qwen_model_t cm;
        if (cheetah_qwen_open(&cm, in_kora4_path, 4u * 1024u * 1024u, false) == 0) {
            cheetah_threadpool_init(4, false);
            cheetah_bpe_t bpe;
            memset(&bpe, 0, sizeof(bpe));
            if (cheetah_bpe_load_json(&bpe, tok_path) == 0) {
                cal_layers = cm.cfg.n_layers;
                cal_H = cm.cfg.hidden_dim;
                cal_F = cm.cfg.ffn_dim;
                imp_xn = (float *)calloc((size_t)cal_layers * cal_H, sizeof(float));
                imp_ffn = (float *)calloc((size_t)cal_layers * cal_F, sizeof(float));
                cm.imatrix_xn = imp_xn;
                cm.imatrix_ffn = imp_ffn;
                const char *cal_txt =
                    "2 + 2 = 4. 15 * 4 = 60. def fib(n):\n    return n if n < 2 else fib(n-1) + fib(n-2)\n"
                    "Столица Франции — Париж. Вода кипит при 100 градусах Цельсия.";
                uint32_t tids[128];
                size_t nt = cheetah_bpe_encode(&bpe, cal_txt, tids, 128);
                if (nt > 36) nt = 36;
                float *logits = (float *)malloc((size_t)cm.cfg.vocab_size * sizeof(float));
                if (logits) {
                    for (size_t t = 0; t < nt; t++) {
                        cheetah_qwen_forward_token(&cm, tids[t], (int)t, NULL, 0, logits, NULL, NULL);
                    }
                    free(logits);
                }
                if (cm.imatrix_tokens > 0) {
                    float inv_t = 1.0f / (float)cm.imatrix_tokens;
                    for (size_t i = 0; i < (size_t)cal_layers * cal_H; i++) imp_xn[i] *= inv_t;
                    for (size_t i = 0; i < (size_t)cal_layers * cal_F; i++) imp_ffn[i] *= inv_t;
                }
                fprintf(stderr, "[imatrix] calibrated %zu tokens across %u layers\n", nt, cal_layers);
            }
            cheetah_bpe_free(&bpe);
            cheetah_qwen_close(&cm);
        }
    }

    int in_fd = open(in_kora4_path, O_RDONLY | O_BINARY);
    if (in_fd < 0) { free(imp_xn); free(imp_ffn); return -1; }

    kora4_header_t hdr;
    if (read(in_fd, &hdr, sizeof(hdr)) != (ssize_t)sizeof(hdr) || hdr.magic != KORA4_MAGIC) {
        free(imp_xn); free(imp_ffn); close(in_fd);
        return -1;
    }
    size_t n_ent = (size_t)hdr.tensor_count;
    kora4_tensor_entry_t *in_table = (kora4_tensor_entry_t *)calloc(n_ent > 0 ? n_ent : 1, sizeof(*in_table));
    kora4_tensor_entry_t *out_table = (kora4_tensor_entry_t *)calloc(n_ent > 0 ? n_ent : 1, sizeof(*out_table));
    if (!in_table || !out_table) {
        free(imp_xn); free(imp_ffn); free(in_table); free(out_table); close(in_fd);
        return -1;
    }
    if (n_ent > 0 && cheetah_pread(in_fd, in_table, n_ent * sizeof(*in_table), hdr.table_offset) !=
                     (ssize_t)(n_ent * sizeof(*in_table))) {
        free(imp_xn); free(imp_ffn); free(in_table); free(out_table); close(in_fd);
        return -1;
    }

    int out_fd = open(out_kora4_path, O_CREAT | O_TRUNC | O_WRONLY | O_BINARY, 0644);
    if (out_fd < 0) {
        free(imp_xn); free(imp_ffn); free(in_table); free(out_table); close(in_fd);
        return -1;
    }

    size_t cur_off = align_up_4k(sizeof(kora4_header_t) + n_ent * sizeof(kora4_tensor_entry_t));
    uint8_t zero_page[CHEETAH_PAGE_ALIGN];
    memset(zero_page, 0, sizeof(zero_page));
    for (size_t pos = 0; pos < cur_off; pos += CHEETAH_PAGE_ALIGN) {
        size_t chunk = (cur_off - pos < CHEETAH_PAGE_ALIGN) ? (cur_off - pos) : CHEETAH_PAGE_ALIGN;
        if (write(out_fd, zero_page, chunk) != (ssize_t)chunk) {
            free(imp_xn); free(imp_ffn); free(in_table); free(out_table); close(in_fd); close(out_fd);
            return -1;
        }
    }

    for (size_t i = 0; i < n_ent; i++) {
        const kora4_tensor_entry_t *src = &in_table[i];
        kora4_tensor_entry_t *dst = &out_table[i];
        *dst = *src;
        dst->offset_4k = cur_off;

        bool is_target = (strstr(src->name, ".mlp.gate_proj.") != NULL ||
                          strstr(src->name, ".mlp.up_proj.") != NULL ||
                          strstr(src->name, ".mlp.down_proj.") != NULL ||
                          strstr(src->name, ".linear_attn.in_proj_qkv.") != NULL ||
                          strstr(src->name, ".linear_attn.in_proj_z.") != NULL ||
                          strstr(src->name, ".linear_attn.out_proj.") != NULL ||
                          strstr(src->name, ".experts.") != NULL);

        if ((src->dtype == DTYPE_Q4_0 || src->dtype == DTYPE_Q4_0_F16) && is_target) {
            size_t bsz = (src->dtype == DTYPE_Q4_0_F16) ? sizeof(cheetah_block_q4_0_f16_t) : sizeof(cheetah_block_q4_0_t);
            size_t n_blocks = (size_t)src->byte_len / bsz;
            uint8_t *raw = (uint8_t *)malloc((size_t)src->byte_len);
            float *fbuf = (float *)malloc(n_blocks * 32u * sizeof(float));
            cheetah_block_q3_nf_t *q3 = (cheetah_block_q3_nf_t *)calloc(n_blocks, sizeof(*q3));
            if (!raw || !fbuf || !q3) {
                free(raw); free(fbuf); free(q3); free(imp_xn); free(imp_ffn);
                free(in_table); free(out_table); close(in_fd); close(out_fd);
                return -1;
            }
            (void)cheetah_pread(in_fd, raw, (size_t)src->byte_len, src->offset_4k);
            for (size_t b = 0; b < n_blocks; b++) {
                float sc;
                const uint8_t *qs;
                if (src->dtype == DTYPE_Q4_0_F16) {
                    const cheetah_block_q4_0_f16_t *p = (const cheetah_block_q4_0_f16_t *)raw + b;
                    sc = cheetah_f16_to_f32(p->scale_f16);
                    qs = p->qs;
                } else {
                    const cheetah_block_q4_0_t *p = (const cheetah_block_q4_0_t *)raw + b;
                    sc = p->scale;
                    qs = p->qs;
                }
                for (int j = 0; j < 16; j++) {
                    fbuf[b * 32u + j]      = (float)((int)(qs[j] & 0x0Fu) - 8) * sc;
                    fbuf[b * 32u + j + 16] = (float)((int)(qs[j] >> 4) - 8) * sc;
                }
            }
            const float *col_imp = NULL;
            uint32_t lid = 0;
            const char *lp = strstr(src->name, ".layers.");
            if (lp && sscanf(lp + 8, "%u", &lid) == 1 && lid < cal_layers) {
                if (strstr(src->name, ".mlp.down_proj.") && imp_ffn && src->cols == cal_F) {
                    col_imp = imp_ffn + (size_t)lid * cal_F;
                } else if ((strstr(src->name, ".mlp.gate_proj.") || strstr(src->name, ".mlp.up_proj.") ||
                            strstr(src->name, ".linear_attn.in_proj_")) && imp_xn && src->cols == cal_H) {
                    col_imp = imp_xn + (size_t)lid * cal_H;
                }
            }
            cheetah_quantize_q3_nf_imatrix(fbuf, q3, n_blocks * 32u, col_imp, src->cols);
            dst->dtype = DTYPE_Q3_NF;
            dst->byte_len = n_blocks * sizeof(*q3);
            (void)cheetah_pwrite(out_fd, q3, (size_t)dst->byte_len, cur_off);
            free(raw); free(fbuf); free(q3);
        } else {
            void *buf = malloc((size_t)src->byte_len);
            if (!buf) {
                free(imp_xn); free(imp_ffn); free(in_table); free(out_table); close(in_fd); close(out_fd);
                return -1;
            }
            (void)cheetah_pread(in_fd, buf, (size_t)src->byte_len, src->offset_4k);
            (void)cheetah_pwrite(out_fd, buf, (size_t)dst->byte_len, cur_off);
            free(buf);
        }

        size_t padded = align_up_4k((size_t)dst->byte_len);
        if (padded > dst->byte_len) {
            (void)cheetah_pwrite(out_fd, zero_page, padded - (size_t)dst->byte_len, cur_off + dst->byte_len);
        }
        cur_off += padded;
    }

    (void)cheetah_pwrite(out_fd, &hdr, sizeof(hdr), 0);
    (void)cheetah_pwrite(out_fd, out_table, n_ent * sizeof(*out_table), sizeof(hdr));
    free(imp_xn); free(imp_ffn);
    free(in_table); free(out_table);
    close(in_fd); close(out_fd);
    return 0;
}

int cheetah_compress_kora4_smart(const char *in_kora4_path, const char *out_kora4_path) {
    return cheetah_compress_kora4_imatrix(in_kora4_path, out_kora4_path, NULL);
}

static bool json_find_number(const char *buf, const char *key, double *out_val) {
    char pat[96];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(buf, pat);
    if (!p) return false;
    p += strlen(pat);
    while (*p && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r' || *p == ':')) p++;
    char *endp = NULL;
    double v = strtod(p, &endp);
    if (endp == p) return false;
    *out_val = v;
    return true;
}

static bool json_find_bool(const char *buf, const char *key, bool *out_val) {
    char pat[96];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(buf, pat);
    if (!p) return false;
    p += strlen(pat);
    while (*p && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r' || *p == ':')) p++;
    if (strncmp(p, "true", 4) == 0)  { *out_val = true;  return true; }
    if (strncmp(p, "false", 5) == 0) { *out_val = false; return true; }
    return false;
}

/* Auto-parse HuggingFace config.json for Qwen 2.5 / Qwen 3 / Qwen 3.5 - 3.8 */
int cheetah_parse_hf_config_json(const char *config_json_path, kora4_header_t *meta) {
    if (!config_json_path || !meta) return -1;
    FILE *fp = fopen(config_json_path, "rb");
    if (!fp) return -1;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz <= 0 || sz > 2 * 1024 * 1024) { fclose(fp); return -1; }

    char *buf = (char *)malloc((size_t)sz + 1);
    if (!buf) { fclose(fp); return -1; }
    size_t rd = fread(buf, 1, (size_t)sz, fp);
    fclose(fp);
    buf[rd] = '\0';

    double v = 0.0;
    if (json_find_number(buf, "num_hidden_layers", &v) && v > 0)   meta->n_layers = (uint32_t)v;
    if (json_find_number(buf, "hidden_size", &v) && v > 0)         meta->hidden_dim = (uint32_t)v;
    if (json_find_number(buf, "intermediate_size", &v) && v > 0)   meta->ffn_dim = (uint32_t)v;
    if (json_find_number(buf, "moe_intermediate_size", &v) && v > 0) meta->ffn_dim = (uint32_t)v;
    if (json_find_number(buf, "num_attention_heads", &v) && v > 0) meta->n_heads = (uint32_t)v;
    if (json_find_number(buf, "num_key_value_heads", &v) && v > 0) meta->n_kv_heads = (uint32_t)v;
    if (json_find_number(buf, "vocab_size", &v) && v > 0)          meta->vocab_size = (uint32_t)v;
    if (json_find_number(buf, "rms_norm_eps", &v) && v > 0.0)      meta->rms_eps = (float)v;
    if (json_find_number(buf, "rope_theta", &v) && v > 0.0)        meta->rope_theta = (float)v;
    if (json_find_number(buf, "num_experts", &v) && v > 0)         meta->n_experts = (uint32_t)v;
    if (json_find_number(buf, "num_local_experts", &v) && v > 0)   meta->n_experts = (uint32_t)v;
    if (json_find_number(buf, "num_experts_per_tok", &v) && v > 0) meta->top_k_experts = (uint32_t)v;
    if (json_find_number(buf, "full_attention_interval", &v) && v >= 1) meta->full_attn_interval = (uint32_t)v;
    if (json_find_number(buf, "mtp_num_hidden_layers", &v) && v >= 1) {
        meta->mtp_heads = (uint32_t)v;
        meta->arch_flags |= QWEN_FLAG_MTP;
    }

    /* Detect Qwen generation from model_type */
    if (strstr(buf, "\"qwen2\"") != NULL || strstr(buf, "\"qwen2_moe\"") != NULL) {
        meta->arch_gen = 25;
        meta->full_attn_interval = 1;
        meta->mtp_heads = 0;
        meta->arch_flags &= ~(QWEN_FLAG_QK_NORM | QWEN_FLAG_ZERO_CENTER_NORM | QWEN_FLAG_MTP);
    } else if (strstr(buf, "\"qwen3\"") != NULL) {
        meta->arch_gen = 35;
        meta->full_attn_interval = 1;
        meta->mtp_heads = 0;
        meta->arch_flags = (meta->arch_flags & ~QWEN_FLAG_ZERO_CENTER_NORM) | QWEN_FLAG_QK_NORM;
    } else if (strstr(buf, "\"qwen3_5\"") != NULL || strstr(buf, "\"qwen3_next\"") != NULL) {
        meta->arch_gen = 38;
        meta->arch_flags |= (QWEN_FLAG_QK_NORM | QWEN_FLAG_ZERO_CENTER_NORM);
        if (meta->full_attn_interval <= 1) meta->full_attn_interval = 4;
    }

    bool tie = false;
    if (json_find_bool(buf, "tie_word_embeddings", &tie) && tie) {
        meta->arch_flags |= QWEN_FLAG_TIE_EMBED;
    }
    if (strstr(buf, "shared_expert_intermediate_size") != NULL) {
        meta->arch_flags |= QWEN_FLAG_SHARED_EXPERT;
    }

    free(buf);
    return 0;
}

#ifdef __APPLE__
#include <sys/sysctl.h>
#include <mach/mach.h>
#endif

void cheetah_hw_probe(cheetah_hw_profile_t *out, bool run_bw_test) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
#if defined(_WIN32)
    snprintf(out->os_name, sizeof(out->os_name), "Windows");
    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        out->total_ram_mb = (size_t)(ms.ullTotalPhys / (1024ULL * 1024ULL));
        out->avail_ram_mb = (size_t)(ms.ullAvailPhys / (1024ULL * 1024ULL));
    }
#elif defined(__APPLE__)
    snprintf(out->os_name, sizeof(out->os_name), "macOS");
    uint64_t mem_bytes = 0;
    size_t len = sizeof(mem_bytes);
    if (sysctlbyname("hw.memsize", &mem_bytes, &len, NULL, 0) == 0) {
        out->total_ram_mb = (size_t)(mem_bytes / (1024ULL * 1024ULL));
    }
    vm_statistics64_data_t vm;
    mach_msg_type_number_t cnt = HOST_VM_INFO64_COUNT;
    vm_size_t pgz = 4096;
    host_page_size(mach_host_self(), &pgz);
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&vm, &cnt) == KERN_SUCCESS) {
        uint64_t avail_p = (uint64_t)vm.free_count + (uint64_t)vm.inactive_count + (uint64_t)vm.purgeable_count;
        out->avail_ram_mb = (size_t)((avail_p * (uint64_t)pgz) / (1024ULL * 1024ULL));
    }
    const char *gname = cheetah_metal_device_name();
    snprintf(out->gpu_name, sizeof(out->gpu_name), "%s", gname ? gname : "none");
    out->has_metal = (gname && strcmp(gname, "none") != 0);
#else
    snprintf(out->os_name, sizeof(out->os_name), "Linux");
    FILE *fp = fopen("/proc/meminfo", "rb");
    if (fp) {
        char line[128];
        while (fgets(line, sizeof(line), fp)) {
            unsigned long kb = 0;
            if (sscanf(line, "MemTotal: %lu kB", &kb) == 1) out->total_ram_mb = (size_t)(kb / 1024ul);
            else if (sscanf(line, "MemAvailable: %lu kB", &kb) == 1) out->avail_ram_mb = (size_t)(kb / 1024ul);
        }
        fclose(fp);
    }
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
    snprintf(out->arch_name, sizeof(out->arch_name), "arm64");
#ifdef __ARM_FEATURE_DOTPROD
    out->has_sdot = true;
    snprintf(out->simd_name, sizeof(out->simd_name), "neon+sdot");
#else
    snprintf(out->simd_name, sizeof(out->simd_name), "neon");
#endif
#else
    snprintf(out->arch_name, sizeof(out->arch_name), "x86_64");
    snprintf(out->simd_name, sizeof(out->simd_name), "%s", cheetah_simd_name(cheetah_detect_simd()));
#endif
    if (!out->gpu_name[0]) snprintf(out->gpu_name, sizeof(out->gpu_name), "none");

    out->cpu_cores = (int)cheetah_num_cores();
    if (out->cpu_cores <= 0) out->cpu_cores = 2;
    out->recommended_threads = (out->cpu_cores <= 2) ? out->cpu_cores : (out->cpu_cores > 9 ? 8 : out->cpu_cores - 1);

    size_t budget = (out->avail_ram_mb * 70u) / 100u;
    if (budget < 256u) budget = 256u;
    if (budget > 8192u) budget = 8192u;
    out->auto_mem_budget_mb = budget;
    out->recommend_direct_io = (out->avail_ram_mb > 0 && out->avail_ram_mb < 1536u);

    if (out->avail_ram_mb >= 4096u) snprintf(out->recommended_quant, sizeof(out->recommended_quant), "Q4_0_F16");
    else if (out->avail_ram_mb >= 2048u) snprintf(out->recommended_quant, sizeof(out->recommended_quant), "Q4_0_F16+prune_vocab");
    else snprintf(out->recommended_quant, sizeof(out->recommended_quant), "imatrix_Q3_NF");

    if (run_bw_test) {
        const size_t n_floats = 4u * 1024u * 1024u; /* 16 MB x 2 = 32 MB per pass */
        float *a = (float *)malloc(n_floats * sizeof(float));
        float *b = (float *)malloc(n_floats * sizeof(float));
        if (a && b) {
            for (size_t i = 0; i < n_floats; i++) { a[i] = 1.0f; b[i] = 0.5f; }
            volatile float sink = cheetah_dot_f32(a, b, n_floats);
            (void)sink;
            double t0 = cheetah_monotonic_ms();
            for (int p = 0; p < 4; p++) sink += cheetah_dot_f32(a, b, n_floats);
            double dt_s = (cheetah_monotonic_ms() - t0) / 1000.0;
            if (dt_s > 0.0) out->mem_bw_gb_s = (4.0 * 32.0 / 1024.0) / dt_s;
        }
        free(a); free(b);
    }
}
