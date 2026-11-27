#define _GNU_SOURCE
#define _DEFAULT_SOURCE
#include "cheetah.h"
#include "compat.h"
#include <errno.h>
#include <math.h>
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

void cheetah_direct_ring_close(cheetah_direct_ring_t *ring) {
    if (ring->mmap_base && ring->mmap_size > 0) {
        cheetah_munmap_readonly(ring->mmap_base, ring->mmap_size);
        ring->mmap_base = NULL;
        ring->mmap_size = 0;
    }
    for (int i = 0; i < 2; i++) {
        cheetah_aligned_free_4k(ring->slots[i]);
        ring->slots[i] = NULL;
    }
    if (ring->fd >= 0) {
        close(ring->fd);
        ring->fd = -1;
    }
    ring->using_o_direct = false;
    ring->slot_cap = 0;
}

/* Chunked 128KB DMA reader with IO-PSI yield (or zero-copy mmap pointer when direct_io is off) */
const void *cheetah_direct_ring_read_extent(cheetah_direct_ring_t *ring, uint64_t aligned_offset,
                                            size_t byte_len, cheetah_pager_stats_t *st) {
    if (!ring || ring->fd < 0 || byte_len == 0) return NULL;
    if (ring->mmap_base && aligned_offset + byte_len <= ring->mmap_size) {
        if (st) st->direct_bytes_read += byte_len;
        return ring->mmap_base + aligned_offset;
    }
    size_t read_sz = align_up_4k(byte_len);
    if (read_sz > ring->slot_cap) {
        void *bigger = cheetah_aligned_alloc_4k(read_sz);
        if (!bigger) return NULL;
        cheetah_aligned_free_4k(ring->slots[ring->active_slot]);
        ring->slots[ring->active_slot] = (uint8_t *)bigger;
        ring->slot_cap = read_sz;
    }

    uint8_t *dst = ring->slots[ring->active_slot];
    ring->active_slot ^= 1;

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
            const uint8_t *raw = (const uint8_t *)cheetah_safetensors_ptr(&shards[s], src_t);
            size_t rows = (src_t->ndim >= 1) ? src_t->shape[0] : 1;
            size_t cols = (src_t->ndim >= 2) ? src_t->shape[1] : rows;
            if (src_t->ndim == 1) { rows = 1; cols = src_t->shape[0]; }
            size_t n_elem = rows * cols;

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

            bool keep_f32 = (strstr(src_t->name, "norm") != NULL ||
                             strstr(src_t->name, ".bias") != NULL ||
                             strstr(src_t->name, "router") != NULL ||
                             (strstr(src_t->name, "mlp.gate.weight") != NULL && rows <= 512) ||
                             strstr(src_t->name, "shared_expert_gate") != NULL ||
                             (cols % CHEETAH_Q4_BLOCK) != 0);

            kora4_tensor_entry_t *ent = &table[ti++];
            snprintf(ent->name, sizeof(ent->name), "%s", src_t->name);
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
