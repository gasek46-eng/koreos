#define _DEFAULT_SOURCE
#include "cheetah.h"
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define HT_EMPTY UINT32_MAX
#define PAIR_EMPTY UINT64_MAX

static char *dup_cstr(const char *s, size_t len) {
    char *p = (char *)malloc(len + 1);
    if (!p) return NULL;
    memcpy(p, s, len);
    p[len] = '\0';
    return p;
}

static uint64_t fnv1a_str(const char *s) {
    uint64_t h = 1469598103934665603ULL;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        h ^= (uint64_t)(*p);
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t hash_u64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

static size_t encode_utf8_cp(uint32_t cp, char out[5]) {
    if (cp <= 0x7Fu) {
        out[0] = (char)cp;
        out[1] = '\0';
        return 1;
    } else if (cp <= 0x7FFu) {
        out[0] = (char)(0xC0u | (cp >> 6));
        out[1] = (char)(0x80u | (cp & 0x3Fu));
        out[2] = '\0';
        return 2;
    } else if (cp <= 0xFFFFu) {
        out[0] = (char)(0xE0u | (cp >> 12));
        out[1] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        out[2] = (char)(0x80u | (cp & 0x3Fu));
        out[3] = '\0';
        return 3;
    } else {
        out[0] = (char)(0xF0u | (cp >> 18));
        out[1] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
        out[2] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        out[3] = (char)(0x80u | (cp & 0x3Fu));
        out[4] = '\0';
        return 4;
    }
}

static const unsigned char *decode_utf8_cp(const unsigned char *p, uint32_t *out_cp) {
    unsigned char c0 = *p;
    if (c0 < 0x80u) {
        *out_cp = c0;
        return p + 1;
    } else if ((c0 & 0xE0u) == 0xC0u && (p[1] & 0xC0u) == 0x80u) {
        *out_cp = ((uint32_t)(c0 & 0x1Fu) << 6) | (uint32_t)(p[1] & 0x3Fu);
        return p + 2;
    } else if ((c0 & 0xF0u) == 0xE0u && (p[1] & 0xC0u) == 0x80u && (p[2] & 0xC0u) == 0x80u) {
        *out_cp = ((uint32_t)(c0 & 0x0Fu) << 12) | ((uint32_t)(p[1] & 0x3Fu) << 6) | (uint32_t)(p[2] & 0x3Fu);
        return p + 3;
    } else if ((c0 & 0xF8u) == 0xF0u && (p[1] & 0xC0u) == 0x80u && (p[2] & 0xC0u) == 0x80u && (p[3] & 0xC0u) == 0x80u) {
        *out_cp = ((uint32_t)(c0 & 0x07u) << 18) | ((uint32_t)(p[1] & 0x3Fu) << 12) |
                  ((uint32_t)(p[2] & 0x3Fu) << 6) | (uint32_t)(p[3] & 0x3Fu);
        return p + 4;
    }
    *out_cp = c0;
    return p + 1;
}

static void init_gpt2_byte_unicode_tables(cheetah_bpe_t *bpe) {
    for (int i = 0; i < 512; i++) bpe->cp_to_byte[i] = -1;
    uint16_t extra = 256;
    for (int b = 0; b < 256; b++) {
        bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        uint16_t cp = direct ? (uint16_t)b : extra++;
        bpe->byte_to_cp[b] = cp;
        if (cp < 512) bpe->cp_to_byte[cp] = (int16_t)b;
        bpe->byte_tok_ids[b] = (uint32_t)b;
    }
}

static int ensure_vocab_cap(cheetah_bpe_t *bpe, size_t min_cap) {
    if (min_cap <= bpe->vocab_cap) return 0;
    size_t ncap = bpe->vocab_cap ? bpe->vocab_cap : 1024;
    while (ncap < min_cap) ncap *= 2;
    char **ntoks = (char **)realloc(bpe->tokens, ncap * sizeof(char *));
    if (!ntoks) return -1;
    memset(ntoks + bpe->vocab_cap, 0, (ncap - bpe->vocab_cap) * sizeof(char *));
    bpe->tokens = ntoks;
    bpe->vocab_cap = ncap;

    /* Resize string hash table to >= 2 * ncap power of two */
    size_t ht_cap = 2048;
    while (ht_cap < ncap * 2) ht_cap *= 2;
    if (ht_cap > bpe->str_ht_cap) {
        uint32_t *nht = (uint32_t *)malloc(ht_cap * sizeof(uint32_t));
        if (!nht) return -1;
        for (size_t i = 0; i < ht_cap; i++) nht[i] = HT_EMPTY;
        for (size_t id = 0; id < bpe->vocab_size; id++) {
            if (bpe->tokens[id]) {
                size_t mask = ht_cap - 1;
                size_t slot = (size_t)fnv1a_str(bpe->tokens[id]) & mask;
                while (nht[slot] != HT_EMPTY) slot = (slot + 1) & mask;
                nht[slot] = (uint32_t)id;
            }
        }
        free(bpe->str_ht_ids);
        bpe->str_ht_ids = nht;
        bpe->str_ht_cap = ht_cap;
    }
    return 0;
}

static int ensure_pair_ht_cap(cheetah_bpe_t *bpe, size_t want_merges) {
    size_t req_cap = 2048;
    while (req_cap < want_merges * 2) req_cap *= 2;
    if (req_cap <= bpe->pair_ht_cap) return 0;

    uint64_t *nkeys = (uint64_t *)malloc(req_cap * sizeof(uint64_t));
    uint32_t *nranks = (uint32_t *)malloc(req_cap * sizeof(uint32_t));
    uint32_t *nouts = (uint32_t *)malloc(req_cap * sizeof(uint32_t));
    if (!nkeys || !nranks || !nouts) {
        free(nkeys); free(nranks); free(nouts);
        return -1;
    }
    for (size_t i = 0; i < req_cap; i++) nkeys[i] = PAIR_EMPTY;

    if (bpe->pair_ht_keys) {
        size_t mask = req_cap - 1;
        for (size_t i = 0; i < bpe->pair_ht_cap; i++) {
            if (bpe->pair_ht_keys[i] != PAIR_EMPTY) {
                uint64_t k = bpe->pair_ht_keys[i];
                size_t slot = (size_t)hash_u64(k) & mask;
                while (nkeys[slot] != PAIR_EMPTY) slot = (slot + 1) & mask;
                nkeys[slot] = k;
                nranks[slot] = bpe->pair_ht_ranks[i];
                nouts[slot] = bpe->pair_ht_outs[i];
            }
        }
    }
    free(bpe->pair_ht_keys);
    free(bpe->pair_ht_ranks);
    free(bpe->pair_ht_outs);
    bpe->pair_ht_keys = nkeys;
    bpe->pair_ht_ranks = nranks;
    bpe->pair_ht_outs = nouts;
    bpe->pair_ht_cap = req_cap;
    return 0;
}

static void bpe_set_token(cheetah_bpe_t *bpe, uint32_t id, const char *str, size_t len) {
    if (ensure_vocab_cap(bpe, (size_t)id + 1) != 0) return;
    free(bpe->tokens[id]);
    bpe->tokens[id] = dup_cstr(str, len);
    if ((size_t)id + 1 > bpe->vocab_size) bpe->vocab_size = (size_t)id + 1;
    if (bpe->tokens[id] && bpe->str_ht_cap > 0) {
        size_t mask = bpe->str_ht_cap - 1;
        size_t slot = (size_t)fnv1a_str(bpe->tokens[id]) & mask;
        while (bpe->str_ht_ids[slot] != HT_EMPTY) {
            if (strcmp(bpe->tokens[bpe->str_ht_ids[slot]], bpe->tokens[id]) == 0) {
                bpe->str_ht_ids[slot] = id;
                return;
            }
            slot = (slot + 1) & mask;
        }
        bpe->str_ht_ids[slot] = id;
    }
}

static int bpe_lookup_token(const cheetah_bpe_t *bpe, const char *s) {
    if (!bpe || !s || bpe->str_ht_cap == 0) return -1;
    size_t mask = bpe->str_ht_cap - 1;
    size_t slot = (size_t)fnv1a_str(s) & mask;
    while (bpe->str_ht_ids[slot] != HT_EMPTY) {
        uint32_t id = bpe->str_ht_ids[slot];
        if (id < bpe->vocab_size && bpe->tokens[id] && strcmp(bpe->tokens[id], s) == 0) {
            return (int)id;
        }
        slot = (slot + 1) & mask;
    }
    return -1;
}

static void bpe_insert_pair(cheetah_bpe_t *bpe, uint32_t left, uint32_t right, uint32_t rank, uint32_t out_id) {
    if (ensure_pair_ht_cap(bpe, bpe->merge_count + 1) != 0) return;
    uint64_t key = ((uint64_t)left << 32) | (uint64_t)right;
    size_t mask = bpe->pair_ht_cap - 1;
    size_t slot = (size_t)hash_u64(key) & mask;
    while (bpe->pair_ht_keys[slot] != PAIR_EMPTY) {
        if (bpe->pair_ht_keys[slot] == key) return;
        slot = (slot + 1) & mask;
    }
    bpe->pair_ht_keys[slot] = key;
    bpe->pair_ht_ranks[slot] = rank;
    bpe->pair_ht_outs[slot] = out_id;
    bpe->merge_count++;
}

static bool bpe_lookup_pair(const cheetah_bpe_t *bpe, uint32_t left, uint32_t right,
                            uint32_t *out_rank, uint32_t *out_id) {
    if (!bpe || bpe->pair_ht_cap == 0) return false;
    uint64_t key = ((uint64_t)left << 32) | (uint64_t)right;
    size_t mask = bpe->pair_ht_cap - 1;
    size_t slot = (size_t)hash_u64(key) & mask;
    while (bpe->pair_ht_keys[slot] != PAIR_EMPTY) {
        if (bpe->pair_ht_keys[slot] == key) {
            *out_rank = bpe->pair_ht_ranks[slot];
            *out_id = bpe->pair_ht_outs[slot];
            return true;
        }
        slot = (slot + 1) & mask;
    }
    return false;
}

void cheetah_bpe_free(cheetah_bpe_t *bpe) {
    if (!bpe) return;
    if (bpe->tokens) {
        for (size_t i = 0; i < bpe->vocab_size; i++) {
            free(bpe->tokens[i]);
        }
        free(bpe->tokens);
    }
    free(bpe->str_ht_ids);
    free(bpe->pair_ht_keys);
    free(bpe->pair_ht_ranks);
    free(bpe->pair_ht_outs);
    memset(bpe, 0, sizeof(*bpe));
}

void cheetah_bpe_init_byte_fallback(cheetah_bpe_t *bpe) {
    memset(bpe, 0, sizeof(*bpe));
    init_gpt2_byte_unicode_tables(bpe);
    ensure_vocab_cap(bpe, 512);
    ensure_pair_ht_cap(bpe, 512);

    for (int b = 0; b < 256; b++) {
        char buf[2] = {(char)b, '\0'};
        bpe_set_token(bpe, (uint32_t)b, buf, 1);
    }
    bpe_set_token(bpe, 256, "<|bos|>", 7);
    bpe_set_token(bpe, 257, "<|eos|>", 7);
    bpe_set_token(bpe, 258, "<|im_start|>", 12);
    bpe_set_token(bpe, 259, "<|im_end|>", 10);
    bpe_set_token(bpe, 260, "<think>", 7);
    bpe_set_token(bpe, 261, "</think>", 8);
    bpe->bos_id = 256;
    bpe->eos_id = 257;
    bpe->im_start_id = 258;
    bpe->im_end_id = 259;
    bpe->think_start_id = 260;
    bpe->think_end_id = 261;
    bpe->hf_byte_level = false;
}

int cheetah_bpe_add_merge(cheetah_bpe_t *bpe, uint32_t left, uint32_t right, const char *merged_str) {
    if (!bpe || !merged_str) return -1;
    int existing = bpe_lookup_token(bpe, merged_str);
    uint32_t out_id = (existing >= 0) ? (uint32_t)existing : (uint32_t)bpe->vocab_size;
    if (existing < 0) {
        bpe_set_token(bpe, out_id, merged_str, strlen(merged_str));
    }
    bpe_insert_pair(bpe, left, right, (uint32_t)bpe->merge_count, out_id);
    return (int)out_id;
}

static uint32_t parse_hex4(const char *p) {
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) {
        char c = p[i];
        v <<= 4;
        if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
        else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
    }
    return v;
}

/* Parse JSON string with full \uXXXX UTF-8 decoding */
static const char *read_json_str(const char *p, char *out, size_t cap, size_t *out_len) {
    while (*p && isspace((unsigned char)*p)) p++;
    if (*p != '"') return NULL;
    p++;
    size_t j = 0;
    while (*p && *p != '"') {
        if (*p == '\\' && p[1]) {
            p++;
            char esc = *p++;
            if (esc == 'n') { if (j + 1 < cap) out[j++] = '\n'; }
            else if (esc == 'r') { if (j + 1 < cap) out[j++] = '\r'; }
            else if (esc == 't') { if (j + 1 < cap) out[j++] = '\t'; }
            else if (esc == 'b') { if (j + 1 < cap) out[j++] = '\b'; }
            else if (esc == 'f') { if (j + 1 < cap) out[j++] = '\f'; }
            else if (esc == 'u' && isxdigit((unsigned char)p[0]) && isxdigit((unsigned char)p[1]) &&
                     isxdigit((unsigned char)p[2]) && isxdigit((unsigned char)p[3])) {
                uint32_t cp = parse_hex4(p);
                p += 4;
                char u8[5];
                size_t ul = encode_utf8_cp(cp, u8);
                if (j + ul < cap) {
                    memcpy(out + j, u8, ul);
                    j += ul;
                }
            } else {
                if (j + 1 < cap) out[j++] = esc;
            }
        } else {
            if (j + 1 < cap) out[j++] = *p;
            p++;
        }
    }
    if (*p != '"') return NULL;
    out[j] = '\0';
    if (out_len) *out_len = j;
    return p + 1;
}

/* Full 152K+ HuggingFace tokenizer.json loader (vocab + added_tokens + string/array merges) */
int cheetah_bpe_load_json(cheetah_bpe_t *bpe, const char *json_path) {
    if (!json_path || !json_path[0]) {
        cheetah_bpe_init_byte_fallback(bpe);
        return 0;
    }
    /* Only tokens actually present in this model's vocab may be treated as
     * special; otherwise literal "<think>" would map to a random fallback id. */
    bpe->think_start_id = UINT32_MAX;
    bpe->think_end_id = UINT32_MAX;

    FILE *fp = fopen(json_path, "rb");
    if (!fp) return -1;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz <= 0 || sz > 64 * 1024 * 1024) { fclose(fp); return -1; }

    char *buf = (char *)malloc((size_t)sz + 1);
    if (!buf) { fclose(fp); return -1; }
    size_t rd = fread(buf, 1, (size_t)sz, fp);
    fclose(fp);
    buf[rd] = '\0';

    cheetah_bpe_free(bpe);
    init_gpt2_byte_unicode_tables(bpe);
    ensure_vocab_cap(bpe, 160000);
    ensure_pair_ht_cap(bpe, 160000);

    bool loaded_vocab = false;

    /* 1. Parse "vocab": { "tok": id, ... } inside "model" */
    const char *model_sec = strstr(buf, "\"model\"");
    const char *vp = strstr(model_sec ? model_sec : buf, "\"vocab\"");
    if (vp) {
        vp = strchr(vp + 7, '{');
        if (vp) {
            vp++;
            char tok[512];
            size_t tlen = 0;
            while (*vp) {
                while (*vp && (isspace((unsigned char)*vp) || *vp == ',')) vp++;
                if (*vp == '}' || !*vp) break;
                vp = read_json_str(vp, tok, sizeof(tok), &tlen);
                if (!vp) break;
                while (*vp && (isspace((unsigned char)*vp) || *vp == ':')) vp++;
                char *endp = NULL;
                unsigned long id = strtoul(vp, &endp, 10);
                if (endp == vp) break;
                vp = endp;
                bpe_set_token(bpe, (uint32_t)id, tok, tlen);
                loaded_vocab = true;
            }
        }
    }

    if (!loaded_vocab) {
        /* Fallback when JSON only specifies merges on top of byte vocabulary */
        cheetah_bpe_free(bpe);
        cheetah_bpe_init_byte_fallback(bpe);
    } else {
        bpe->hf_byte_level = true;
    }

    /* 2. Parse "added_tokens": [ {"id": 151644, "content": "<|im_start|>", ...}, ... ] */
    const char *ap = strstr(buf, "\"added_tokens\"");
    if (ap) {
        ap = strchr(ap, '[');
        if (ap) {
            ap++;
            while (*ap && *ap != ']') {
                const char *obj = strchr(ap, '{');
                const char *arr_end = strchr(ap, ']');
                if (!obj || (arr_end && obj > arr_end)) break;
                const char *obj_end = strchr(obj, '}');
                if (!obj_end) break;

                long found_id = -1;
                char content[256] = {0};
                size_t clen = 0;

                const char *idp = strstr(obj, "\"id\"");
                if (idp && idp < obj_end) {
                    idp += 4;
                    while (idp < obj_end && (isspace((unsigned char)*idp) || *idp == ':')) idp++;
                    found_id = strtol(idp, NULL, 10);
                }
                const char *cp_ptr = strstr(obj, "\"content\"");
                if (cp_ptr && cp_ptr < obj_end) {
                    cp_ptr += 9;
                    while (cp_ptr < obj_end && (isspace((unsigned char)*cp_ptr) || *cp_ptr == ':')) cp_ptr++;
                    read_json_str(cp_ptr, content, sizeof(content), &clen);
                }
                if (found_id >= 0 && clen > 0) {
                    bpe_set_token(bpe, (uint32_t)found_id, content, clen);
                }
                ap = obj_end + 1;
            }
        }
    }

    /* Bind GPT-2 single-byte token IDs & special token IDs */
    if (bpe->hf_byte_level) {
        for (int b = 0; b < 256; b++) {
            char u8[5];
            encode_utf8_cp(bpe->byte_to_cp[b], u8);
            int tid = bpe_lookup_token(bpe, u8);
            if (tid >= 0) bpe->byte_tok_ids[b] = (uint32_t)tid;
        }
    }
    int id_eot = bpe_lookup_token(bpe, "<|endoftext|>");
    int id_ims = bpe_lookup_token(bpe, "<|im_start|>");
    int id_ime = bpe_lookup_token(bpe, "<|im_end|>");
    int id_ths = bpe_lookup_token(bpe, "<think>");
    int id_the = bpe_lookup_token(bpe, "</think>");
    bpe->im_start_id = UINT32_MAX;
    bpe->im_end_id = UINT32_MAX;
    bpe->think_start_id = UINT32_MAX;
    bpe->think_end_id = UINT32_MAX;
    if (id_eot >= 0) { bpe->eos_id = (uint32_t)id_eot; bpe->bos_id = (uint32_t)id_eot; }
    if (id_ims >= 0) bpe->im_start_id = (uint32_t)id_ims;
    if (id_ime >= 0) bpe->im_end_id = (uint32_t)id_ime;
    if (id_ths >= 0) bpe->think_start_id = (uint32_t)id_ths;
    if (id_the >= 0) bpe->think_end_id = (uint32_t)id_the;

    /* 3. Parse "merges": supports BOTH ["a b", ...] AND Qwen3 [["a", "b"], ...] */
    const char *mp = strstr(model_sec ? model_sec : buf, "\"merges\"");
    if (mp) {
        mp = strchr(mp + 8, '[');
        if (mp) {
            mp++;
            char lhs[256], rhs[256], joined[512];
            while (*mp) {
                while (*mp && (isspace((unsigned char)*mp) || *mp == ',')) mp++;
                if (*mp == ']' || !*mp) break;

                if (*mp == '[') {
                    /* Array pair format: ["lhs", "rhs"] */
                    mp++;
                    mp = read_json_str(mp, lhs, sizeof(lhs), NULL);
                    if (!mp) break;
                    while (*mp && (isspace((unsigned char)*mp) || *mp == ',')) mp++;
                    mp = read_json_str(mp, rhs, sizeof(rhs), NULL);
                    if (!mp) break;
                    while (*mp && *mp != ']') mp++;
                    if (*mp == ']') mp++;
                } else if (*mp == '"') {
                    /* Space-separated format: "lhs rhs" */
                    mp = read_json_str(mp, joined, sizeof(joined), NULL);
                    if (!mp) break;
                    char *sp = strchr(joined, ' ');
                    if (!sp) continue;
                    *sp = '\0';
                    snprintf(lhs, sizeof(lhs), "%s", joined);
                    snprintf(rhs, sizeof(rhs), "%s", sp + 1);
                } else {
                    break;
                }

                int lid = bpe_lookup_token(bpe, lhs);
                int rid = bpe_lookup_token(bpe, rhs);
                if (lid >= 0 && rid >= 0) {
                    snprintf(joined, sizeof(joined), "%s%s", lhs, rhs);
                    cheetah_bpe_add_merge(bpe, (uint32_t)lid, (uint32_t)rid, joined);
                }
            }
        }
    }

    free(buf);
    return 0;
}

/* --- GPT-2/Qwen pre-tokenization: (?i:'s|'t|'re|'ve|'m|'ll|'d) |
 * [^\r\n\p{L}\p{N}]?\p{L}+ | \p{N} | ?[^\s\p{L}\p{N}]+[\r\n]* |
 * \s*[\r\n]+ | \s+(?!\S) | \s+  (Qwen tokenizer.json pre_tokenizer) --- */
static size_t u8_one(const unsigned char *s, size_t n, size_t i, uint32_t *cp) {
    if (i >= n) return 0;
    unsigned char b = s[i];
    if (b < 0x80) { *cp = b; return 1; }
    int extra = (b >= 0xF0) ? 3 : (b >= 0xE0) ? 2 : (b >= 0xC0) ? 1 : 0;
    if (extra == 0 || i + (size_t)extra >= n) { *cp = b; return 1; }
    uint32_t v = (uint32_t)(b & (0x7Fu >> extra));
    for (int k = 1; k <= extra; k++) {
        if ((s[i + (size_t)k] & 0xC0u) != 0x80u) { *cp = b; return 1; }
        v = (v << 6) | (uint32_t)(s[i + (size_t)k] & 0x3Fu);
    }
    *cp = v;
    return (size_t)(1 + extra);
}

static bool cp_is_space(uint32_t c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v' ||
           c == 0xA0u || (c >= 0x2000u && c <= 0x200Au) || c == 0x2028u || c == 0x2029u ||
           c == 0x202Fu || c == 0x205Fu || c == 0x3000u;
}

static bool cp_is_digit(uint32_t c) {
    return (c >= '0' && c <= '9') || (c >= 0x660u && c <= 0x669u) ||
           (c >= 0x6F0u && c <= 0x6F9u) || (c >= 0x966u && c <= 0x96Fu) ||
           (c >= 0xFF10u && c <= 0xFF19u);
}

/* Non-ASCII punctuation/symbol ranges; everything else non-ASCII counts as a letter. */
static bool cp_is_punct(uint32_t c) {
    if (cp_is_space(c) || cp_is_digit(c)) return false;
    if (c < 0x80) return !isalpha((int)c);
    return (c >= 0xA1u && c <= 0xBFu) || (c >= 0x2000u && c <= 0x206Fu) ||
           (c >= 0x2190u && c <= 0x2BFFu) || (c >= 0x2E00u && c <= 0x2E7Fu) ||
           (c >= 0x3000u && c <= 0x303Fu) || (c >= 0xFE00u && c <= 0xFE6Fu) ||
           (c >= 0xFF00u && c <= 0xFF65u) || (c >= 0x1F000u && c <= 0x1FAFFu);
}

static bool cp_is_letter(uint32_t c) {
    return !cp_is_space(c) && !cp_is_digit(c) && !cp_is_punct(c);
}

static bool ascii_ci_eq(const unsigned char *p, const char *lit, size_t n) {
    for (size_t i = 0; i < n; i++) {
        unsigned char a = p[i];
        if (a >= 'A' && a <= 'Z') a = (unsigned char)(a - 'A' + 'a');
        if (a != (unsigned char)lit[i]) return false;
    }
    return true;
}

static size_t contraction_len(const unsigned char *s, size_t n, size_t i) {
    static const char *sfx[] = {"s", "t", "re", "ve", "m", "ll", "d"};
    if (i >= n || s[i] != '\'') return 0;
    for (size_t k = 0; k < sizeof(sfx) / sizeof(sfx[0]); k++) {
        size_t l = strlen(sfx[k]);
        if (i + 1 + l <= n && ascii_ci_eq(s + i + 1, sfx[k], l)) return 1 + l;
    }
    return 0;
}

/* GPT-2 byte-level mapping + BPE merges for one pre-token chunk (<=512 bytes per pass). */
static size_t bpe_push_chunk(const cheetah_bpe_t *bpe, const unsigned char *seg, size_t len,
                             uint32_t *out_ids, size_t max_ids) {
    uint32_t work[512];
    size_t total = 0;
    for (size_t off = 0; off < len && total < max_ids; ) {
        size_t part = len - off;
        if (part > 512) part = 512;
        size_t wn = 0;
        for (size_t i = 0; i < part; i++) {
            unsigned char b = seg[off + i];
            work[wn++] = bpe->hf_byte_level ? bpe->byte_tok_ids[b] : (uint32_t)b;
        }
        if (bpe->merge_count > 0 && wn >= 2) {
            while (wn >= 2) {
                uint32_t best_rank = UINT32_MAX, best_out = 0;
                size_t best_idx = 0;
                for (size_t i = 0; i + 1 < wn; i++) {
                    uint32_t rnk = 0, oid = 0;
                    if (bpe_lookup_pair(bpe, work[i], work[i + 1], &rnk, &oid) && rnk < best_rank) {
                        best_rank = rnk;
                        best_out = oid;
                        best_idx = i;
                    }
                }
                if (best_rank == UINT32_MAX) break;
                work[best_idx] = best_out;
                memmove(&work[best_idx + 1], &work[best_idx + 2],
                        (wn - best_idx - 2) * sizeof(uint32_t));
                wn--;
            }
        }
        for (size_t i = 0; i < wn && total < max_ids; i++) out_ids[total++] = work[i];
        off += part;
    }
    return total;
}

/* Encode raw UTF-8 segment using GPT-2/Qwen pre-tokenization + BPE merges */
static size_t encode_bpe_segment(const cheetah_bpe_t *bpe, const unsigned char *seg, size_t seg_len,
                                 uint32_t *out_ids, size_t max_ids) {
    if (seg_len == 0 || max_ids == 0) return 0;
    size_t total = 0, pos = 0;

    while (pos < seg_len && total < max_ids) {
        size_t start = pos;
        uint32_t cp = 0;
        size_t step = u8_one(seg, seg_len, pos, &cp);
        if (step == 0) break;
        uint32_t ncp = 0;
        size_t nstep = u8_one(seg, seg_len, pos + step, &ncp);
        bool next_letter = (nstep > 0 && cp_is_letter(ncp));

        size_t cl = contraction_len(seg, seg_len, pos);
        if (cl > 0) {
            pos += cl;
        } else if (cp_is_letter(cp)) {
            pos += step;
            while (pos < seg_len) {
                uint32_t c2 = 0;
                size_t s2 = u8_one(seg, seg_len, pos, &c2);
                if (s2 == 0 || !cp_is_letter(c2)) break;
                pos += s2;
            }
        } else if (cp != '\r' && cp != '\n' && !cp_is_digit(cp) && next_letter) {
            pos += step; /* whitespace/punct + following letters */
            while (pos < seg_len) {
                uint32_t c2 = 0;
                size_t s2 = u8_one(seg, seg_len, pos, &c2);
                if (s2 == 0 || !cp_is_letter(c2)) break;
                pos += s2;
            }
        } else if (cp_is_digit(cp)) {
            pos += step; /* \p{N}: one digit per pre-token */
        } else if (cp_is_space(cp) && cp != '\r' && cp != '\n' && cp_is_punct(ncp)) {
            pos += step; /* ?[^\s\p{L}\p{N}]+[\r\n]*: space + punctuation */
            while (pos < seg_len) {
                uint32_t c2 = 0;
                size_t s2 = u8_one(seg, seg_len, pos, &c2);
                if (s2 == 0 || !cp_is_punct(c2)) break;
                pos += s2;
            }
            while (pos < seg_len) {
                uint32_t c2 = 0;
                size_t s2 = u8_one(seg, seg_len, pos, &c2);
                if (s2 == 0 || (c2 != '\r' && c2 != '\n')) break;
                pos += s2;
            }
        } else if (cp_is_space(cp)) {
            size_t run_end = pos, last_nl = pos;
            bool has_nl = false;
            while (run_end < seg_len) {
                uint32_t c2 = 0;
                size_t s2 = u8_one(seg, seg_len, run_end, &c2);
                if (s2 == 0 || !cp_is_space(c2)) break;
                run_end += s2;
                if (c2 == '\n' || c2 == '\r') { has_nl = true; last_nl = run_end; }
            }
            if (has_nl) {
                pos = last_nl; /* \s*[\r\n]+ */
            } else if (run_end < seg_len && run_end - pos > step) {
                pos = run_end - step; /* \s+(?!\S) backtracking: keep one space */
            } else {
                pos = run_end;
            }
        } else {
            pos += step; /* ?[^\s\p{L}\p{N}]+[\r\n]* */
            while (pos < seg_len) {
                uint32_t c2 = 0;
                size_t s2 = u8_one(seg, seg_len, pos, &c2);
                if (s2 == 0 || !cp_is_punct(c2)) break;
                pos += s2;
            }
            while (pos < seg_len) {
                uint32_t c2 = 0;
                size_t s2 = u8_one(seg, seg_len, pos, &c2);
                if (s2 == 0 || (c2 != '\r' && c2 != '\n')) break;
                pos += s2;
            }
        }
        total += bpe_push_chunk(bpe, seg + start, pos - start, out_ids + total, max_ids - total);
    }
    return total;
}

size_t cheetah_bpe_encode(const cheetah_bpe_t *bpe, const char *text, uint32_t *out_ids, size_t max_ids) {
    if (!bpe || !text || !out_ids || max_ids == 0) return 0;

    const struct {
        const char *lit;
        size_t len;
        uint32_t id;
    } specials[] = {
        {"<|im_start|>", 12, bpe->im_start_id},
        {"<|im_end|>",   10, bpe->im_end_id},
        {"<|endoftext|>",13, bpe->eos_id},
        {"<think>",       7, bpe->think_start_id},
        {"</think>",      8, bpe->think_end_id},
    };

    size_t n = 0;
    const char *p = text;
    const char *seg_start = p;

    while (*p && n < max_ids) {
        int matched = -1;
        if (*p == '<') {
            for (int s = 0; s < 5; s++) {
                if (specials[s].id != UINT32_MAX && strncmp(p, specials[s].lit, specials[s].len) == 0) {
                    matched = s;
                    break;
                }
            }
        }
        if (matched >= 0) {
            if (p > seg_start) {
                n += encode_bpe_segment(bpe, (const unsigned char *)seg_start, (size_t)(p - seg_start),
                                        out_ids + n, max_ids - n);
            }
            if (n < max_ids) out_ids[n++] = specials[matched].id;
            p += specials[matched].len;
            seg_start = p;
        } else {
            p++;
        }
    }
    if (p > seg_start && n < max_ids) {
        n += encode_bpe_segment(bpe, (const unsigned char *)seg_start, (size_t)(p - seg_start),
                                out_ids + n, max_ids - n);
    }
    return n;
}

size_t cheetah_bpe_decode(const cheetah_bpe_t *bpe, const uint32_t *ids, size_t n_ids,
                          char *out_text, size_t out_cap) {
    if (!bpe || !ids || !out_text || out_cap == 0) return 0;
    size_t pos = 0;
    out_text[0] = '\0';

    for (size_t i = 0; i < n_ids; i++) {
        uint32_t id = ids[i];
        if (id == bpe->bos_id || id == bpe->eos_id || id == bpe->im_end_id) continue;
        if (id >= bpe->vocab_size || !bpe->tokens[id]) continue;

        const char *tok = bpe->tokens[id];
        if (!bpe->hf_byte_level || id == bpe->im_start_id || id == bpe->think_start_id || id == bpe->think_end_id) {
            size_t tlen = strlen(tok);
            if (id < 256 && tlen == 0 && id == 0) continue;
            if (pos + tlen + 1 >= out_cap) break;
            memcpy(out_text + pos, tok, tlen);
            pos += tlen;
        } else {
            /* Decode GPT-2 Unicode codepoints back to exact raw UTF-8 bytes */
            const unsigned char *up = (const unsigned char *)tok;
            while (*up && pos + 5 < out_cap) {
                uint32_t cp = 0;
                up = decode_utf8_cp(up, &cp);
                if (cp < 512 && bpe->cp_to_byte[cp] >= 0) {
                    out_text[pos++] = (char)(uint8_t)bpe->cp_to_byte[cp];
                } else {
                    char u8[5];
                    size_t ul = encode_utf8_cp(cp, u8);
                    if (pos + ul + 1 >= out_cap) break;
                    memcpy(out_text + pos, u8, ul);
                    pos += ul;
                }
            }
        }
    }
    out_text[pos] = '\0';
    return pos;
}
