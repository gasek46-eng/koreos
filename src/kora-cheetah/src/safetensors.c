#define _DEFAULT_SOURCE
#include "cheetah.h"
#include "compat.h"
#include <ctype.h>

static const char *skip_ws(const char *p, const char *end) {
    while (p < end && isspace((unsigned char)*p)) p++;
    return p;
}

static const char *parse_json_str(const char *p, const char *end, char *out, size_t cap) {
    p = skip_ws(p, end);
    if (p >= end || *p != '"') return NULL;
    p++;
    size_t len = 0;
    while (p < end && *p != '"') {
        if (*p == '\\' && p + 1 < end) p++;
        if (len + 1 < cap) out[len++] = *p;
        p++;
    }
    if (p >= end || *p != '"') return NULL;
    if (cap > 0) out[len] = '\0';
    return p + 1;
}

static const char *skip_json_value(const char *p, const char *end) {
    p = skip_ws(p, end);
    if (p >= end) return end;
    if (*p == '"') {
        char dummy[4];
        return parse_json_str(p, end, dummy, sizeof(dummy));
    }
    if (*p == '{' || *p == '[') {
        char open = *p, close = (*p == '{') ? '}' : ']';
        int depth = 1;
        p++;
        while (p < end && depth > 0) {
            if (*p == '"') {
                char dummy[4];
                p = parse_json_str(p, end, dummy, sizeof(dummy));
                if (!p) return NULL;
                continue;
            }
            if (*p == open) depth++;
            else if (*p == close) depth--;
            p++;
        }
        return p;
    }
    while (p < end && *p != ',' && *p != '}' && *p != ']' && !isspace((unsigned char)*p)) p++;
    return p;
}

static cheetah_dtype_t map_dtype(const char *s) {
    if (strcmp(s, "F16") == 0)  return DTYPE_F16;
    if (strcmp(s, "BF16") == 0) return DTYPE_BF16;
    if (strcmp(s, "Q4_0") == 0 || strcmp(s, "U8") == 0) return DTYPE_Q4_0;
    if (strcmp(s, "I2_S") == 0 || strcmp(s, "I8") == 0) return DTYPE_I2_S;
    return DTYPE_F32;
}

static bool is_hot_tensor_name(const char *name) {
    return strstr(name, "embed") != NULL ||
           strstr(name, "lm_head") != NULL ||
           strstr(name, "norm") != NULL ||
           strstr(name, "router") != NULL ||
           strstr(name, "gate") != NULL;
}

int cheetah_safetensors_open(const char *path, cheetah_safetensors_t *st) {
    memset(st, 0, sizeof(*st));
    st->fd = -1;

    int fd = open(path, O_RDONLY | O_BINARY);
    if (fd < 0) return -1;

    struct stat sb;
    if (fstat(fd, &sb) != 0 || sb.st_size < 16) {
        close(fd);
        return -1;
    }

    size_t file_sz = (size_t)sb.st_size;
    uint8_t *base = (uint8_t *)cheetah_mmap_readonly(fd, file_sz);
    if (!base) {
        close(fd);
        return -1;
    }

    uint64_t hdr_len = 0;
    for (int i = 0; i < 8; i++) {
        hdr_len |= ((uint64_t)base[i]) << (i * 8);
    }
    if (hdr_len == 0 || 8u + hdr_len > file_sz || hdr_len > (64u * 1024u * 1024u)) {
        cheetah_munmap_readonly(base, file_sz);
        close(fd);
        return -1;
    }

    st->fd = fd;
    st->map_base = base;
    st->map_size = file_sz;
    st->header_size = (size_t)hdr_len;
    st->data_base = base + 8 + (size_t)hdr_len;
    size_t data_cap = file_sz - 8 - (size_t)hdr_len;

    const char *p = (const char *)(base + 8);
    const char *end = p + (size_t)hdr_len;
    p = skip_ws(p, end);
    if (p >= end || *p != '{') {
        cheetah_safetensors_close(st);
        return -1;
    }
    p++;

    while (p < end && st->tensor_count < CHEETAH_MAX_TENSORS) {
        p = skip_ws(p, end);
        if (p >= end || *p == '}') break;
        if (*p == ',') { p++; continue; }

        char key[128];
        p = parse_json_str(p, end, key, sizeof(key));
        if (!p) break;
        p = skip_ws(p, end);
        if (p >= end || *p != ':') break;
        p++;
        p = skip_ws(p, end);

        if (strcmp(key, "__metadata__") == 0) {
            p = skip_json_value(p, end);
            if (!p) break;
            continue;
        }

        if (p >= end || *p != '{') break;
        p++;

        cheetah_tensor_info_t info;
        memset(&info, 0, sizeof(info));
        snprintf(info.name, sizeof(info.name), "%s", key);
        info.pinned_hot = is_hot_tensor_name(key);
        size_t off_start = 0, off_end = 0;

        while (p < end && *p != '}') {
            p = skip_ws(p, end);
            if (*p == ',') { p++; continue; }
            if (*p == '}') break;
            char subk[64];
            p = parse_json_str(p, end, subk, sizeof(subk));
            if (!p) break;
            p = skip_ws(p, end);
            if (p >= end || *p != ':') break;
            p++;
            p = skip_ws(p, end);

            if (strcmp(subk, "dtype") == 0) {
                char dt[32];
                p = parse_json_str(p, end, dt, sizeof(dt));
                if (!p) break;
                info.dtype = map_dtype(dt);
            } else if (strcmp(subk, "shape") == 0 && p < end && *p == '[') {
                p++;
                while (p < end && *p != ']') {
                    p = skip_ws(p, end);
                    if (*p == ',') { p++; continue; }
                    if (*p == ']') break;
                    char *next = NULL;
                    unsigned long dim = strtoul(p, &next, 10);
                    if (next == p) break;
                    if (info.ndim < 4) info.shape[info.ndim++] = (size_t)dim;
                    p = next;
                }
                if (p < end && *p == ']') p++;
            } else if (strcmp(subk, "data_offsets") == 0 && p < end && *p == '[') {
                p++;
                char *next = NULL;
                off_start = (size_t)strtoull(p, &next, 10);
                p = skip_ws(next, end);
                if (p < end && *p == ',') p++;
                off_end = (size_t)strtoull(p, &next, 10);
                p = skip_ws(next, end);
                if (p < end && *p == ']') p++;
            } else {
                p = skip_json_value(p, end);
                if (!p) break;
            }
        }
        if (p < end && *p == '}') p++;

        if (off_end >= off_start && off_end <= data_cap) {
            info.data_offset = off_start;
            info.byte_len = off_end - off_start;
            st->tensors[st->tensor_count++] = info;
            /* Pin hot embeddings / routers in page cache upfront */
#ifndef _WIN32
            if (info.pinned_hot && info.byte_len > 0) {
                long ps = cheetah_page_size();
                uintptr_t raw = (uintptr_t)(st->data_base + info.data_offset);
                uintptr_t aligned = raw & ~((uintptr_t)ps - 1u);
                (void)madvise((void *)aligned, info.byte_len + (size_t)(raw - aligned), MADV_WILLNEED);
            }
#endif
        }
    }

    return 0;
}

void cheetah_safetensors_close(cheetah_safetensors_t *st) {
    if (st->map_base && st->map_size > 0) {
        cheetah_munmap_readonly(st->map_base, st->map_size);
    }
    if (st->fd >= 0) {
        close(st->fd);
    }
    memset(st, 0, sizeof(*st));
    st->fd = -1;
}

const cheetah_tensor_info_t *cheetah_safetensors_find(const cheetah_safetensors_t *st, const char *name) {
    for (size_t i = 0; i < st->tensor_count; i++) {
        if (strcmp(st->tensors[i].name, name) == 0) {
            return &st->tensors[i];
        }
    }
    return NULL;
}

const void *cheetah_safetensors_ptr(const cheetah_safetensors_t *st, const cheetah_tensor_info_t *t) {
    if (!st || !t || !st->data_base) return NULL;
    return (const void *)(st->data_base + t->data_offset);
}
