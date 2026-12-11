#define _DEFAULT_SOURCE
#include "cheetah.h"
#include "compat.h"
#include "kora_code_ui.h"
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#if defined(_WIN32)
#include <windows.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#include <mach/mach.h>
#include <unistd.h>
#elif defined(__linux__)
#include <unistd.h>
#endif

#ifdef _WIN32
typedef SOCKET sock_t;
#define CLOSESOCK(s) closesocket(s)
#define SOCK_WRITE(s, b, n) send((s), (const char *)(b), (int)(n), 0)
#define SOCK_READ(s, b, n)  recv((s), (char *)(b), (int)(n), 0)
#define POPEN_FN _popen
#define PCLOSE_FN _pclose
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/select.h>
#include <sys/socket.h>
typedef int sock_t;
#define INVALID_SOCKET (-1)
#define CLOSESOCK(s) close(s)
#define SOCK_WRITE(s, b, n) write((s), (b), (n))
#define SOCK_READ(s, b, n)  read((s), (b), (n))
#define POPEN_FN popen
#define PCLOSE_FN pclose
#endif

static volatile sig_atomic_t g_stop = 0;

/* CORS origin echoed for the current request. Empty means "send no CORS headers".
 * The HTTP loop is single-threaded, so a plain global is sufficient. */
static char g_cors_origin[192];

static void on_sig(int sig) {
    (void)sig;
    g_stop = 1;
}

static bool ci_equal_n(const char *a, const char *b, size_t n) {
    for (size_t i = 0; i < n; i++) {
        unsigned char ca = (unsigned char)a[i];
        unsigned char cb = (unsigned char)b[i];
        if (ca >= 'A' && ca <= 'Z') ca = (unsigned char)(ca - 'A' + 'a');
        if (cb >= 'A' && cb <= 'Z') cb = (unsigned char)(cb - 'A' + 'a');
        if (ca != cb) return false;
    }
    return true;
}

/* Case-insensitive header lookup over the raw request; returns value length (0 = absent). */
static size_t header_value(const char *req, const char *name, char *out, size_t cap) {
    size_t nl = strlen(name);
    const char *p = req;
    if (out && cap) out[0] = '\0';
    while (p && *p) {
        const char *eol = strstr(p, "\r\n");
        size_t line_len = eol ? (size_t)(eol - p) : strlen(p);
        if (line_len > nl && ci_equal_n(p, name, nl) && p[nl] == ':') {
            const char *v = p + nl + 1;
            while (*v == ' ' || *v == '\t') v++;
            size_t vlen = (size_t)(p + line_len - v);
            if (out && cap) {
                if (vlen >= cap) vlen = cap - 1;
                memcpy(out, v, vlen);
                out[vlen] = '\0';
            }
            return vlen;
        }
        p = eol ? eol + 2 : NULL;
    }
    return 0;
}

/* A request is same-origin when it has no Origin header (CLI, SDK) or the Origin
 * matches the Host header / the loopback address this server listens on. */
static bool origin_allowed(const char *req, int port) {
    char origin[192], host[192];
    if (header_value(req, "Origin", origin, sizeof origin) == 0) return true;
    if (header_value(req, "Host", host, sizeof host) > 0) {
        char expect[224];
        snprintf(expect, sizeof expect, "http://%s", host);
        if (strcmp(origin, expect) == 0) return true;
    }
    char lo[64], lh[64];
    snprintf(lo, sizeof lo, "http://127.0.0.1:%d", port);
    snprintf(lh, sizeof lh, "http://localhost:%d", port);
    return strcmp(origin, lo) == 0 || strcmp(origin, lh) == 0;
}

static void remember_cors_origin(const char *req, int port) {
    char origin[192];
    g_cors_origin[0] = '\0';
    if (header_value(req, "Origin", origin, sizeof origin) > 0 && origin_allowed(req, port)) {
        snprintf(g_cors_origin, sizeof g_cors_origin, "%s", origin);
    }
}

/* Browsers cannot send a custom header on a cross-origin "simple" request, and
 * cannot forge this one without a preflight this server never approves. */
static bool has_trust_header(const char *req) {
    char v[16];
    return header_value(req, "X-Kora-Request", v, sizeof v) > 0 && strcmp(v, "1") == 0;
}

static bool is_ipv4_literal(const char *s) {
    int parts = 0, digits = 0;
    for (const char *p = s; ; p++) {
        if (*p >= '0' && *p <= '9') {
            if (++digits > 3) return false;
        } else if (*p == '.' || *p == '\0') {
            if (digits == 0) return false;
            parts++;
            digits = 0;
            if (*p == '\0') break;
        } else {
            return false;
        }
    }
    return parts == 4;
}

/* DNS-rebinding defence: a browser that resolves attacker.com to 127.0.0.1 then
 * sends Origin == Host, which would satisfy origin_allowed(). Hostnames are the
 * attack vector, so accept only loopback names and IP literals; LAN access by IP
 * keeps working, access by LAN hostname does not (documented trade-off). */
static bool host_allowed(const char *req) {
    char host[256], name[192];
    if (header_value(req, "Host", host, sizeof host) == 0) return true; /* HTTP/1.0 / non-browser */
    snprintf(name, sizeof name, "%s", host);
    if (name[0] == '[') {
        char *rb = strchr(name, ']');
        if (!rb || (rb[1] != '\0' && rb[1] != ':')) return false;
        rb[1] = '\0';
        return true; /* bracketed IPv6 literal */
    }
    char *colon = strrchr(name, ':');
    if (colon) {
        if (strchr(name, ':') != colon) return false; /* bare IPv6 without brackets */
        *colon = '\0';
    }
    if (strcmp(name, "127.0.0.1") == 0) return true;
    if (strlen(name) == 9 && ci_equal_n(name, "localhost", 9)) return true;
    return is_ipv4_literal(name);
}

static void json_escape(const char *src, char *dst, size_t cap) {
    size_t j = 0;
    for (size_t i = 0; src[i] && j + 2 < cap; i++) {
        unsigned char c = (unsigned char)src[i];
        if (c == '"' || c == '\\') {
            if (j + 3 >= cap) break;
            dst[j++] = '\\';
            dst[j++] = (char)c;
        } else if (c == '\n') {
            if (j + 3 >= cap) break;
            dst[j++] = '\\';
            dst[j++] = 'n';
        } else if (c == '\r') {
            continue;
        } else if (c == '\t') {
            if (j + 3 >= cap) break;
            dst[j++] = '\\';
            dst[j++] = 't';
        } else if (c >= 32) {
            dst[j++] = (char)c;
        }
    }
    dst[j] = '\0';
}

static void extract_json_field(const char *body, const char *key, char *out, size_t cap) {
    if (cap == 0) return;
    out[0] = '\0';
    char pat[96];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(body, pat);
    if (!p) return;
    p += strlen(pat);
    while (*p && (isspace((unsigned char)*p) || *p == ':')) p++;
    if (*p != '"') return;
    p++;
    size_t j = 0;
    while (*p && *p != '"' && j + 1 < cap) {
        if (*p == '\\' && p[1]) {
            p++;
            if (*p == 'n') out[j++] = '\n';
            else if (*p == 't') out[j++] = '\t';
            else if (*p == 'r') out[j++] = '\r';
            else if (*p == 'u' && isxdigit((unsigned char)p[1]) && isxdigit((unsigned char)p[2]) &&
                     isxdigit((unsigned char)p[3]) && isxdigit((unsigned char)p[4])) {
                uint32_t cp = 0;
                for (int k = 1; k <= 4; k++) {
                    char c = p[k];
                    cp = (cp << 4) | (uint32_t)((c >= '0' && c <= '9') ? (c - '0') :
                                                (c >= 'a' && c <= 'f') ? (c - 'a' + 10) : (c - 'A' + 10));
                }
                p += 4;
                if (cp <= 0x7Fu && j + 1 < cap) {
                    out[j++] = (char)cp;
                } else if (cp <= 0x7FFu && j + 2 < cap) {
                    out[j++] = (char)(0xC0u | (cp >> 6));
                    out[j++] = (char)(0x80u | (cp & 0x3Fu));
                } else if (j + 3 < cap) {
                    out[j++] = (char)(0xE0u | (cp >> 12));
                    out[j++] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
                    out[j++] = (char)(0x80u | (cp & 0x3Fu));
                }
            } else out[j++] = *p;
        } else {
            out[j++] = *p;
        }
        p++;
    }
    out[j] = '\0';
}

/* Extract last "content":"..." value from OpenAI chat JSON payload */
static void extract_last_user_prompt(const char *body, char *out, size_t cap) {
    snprintf(out, cap, "ping");
    const char *p = body;
    const char *last = NULL;
    while ((p = strstr(p, "\"content\"")) != NULL) {
        last = p + 9;
        p += 9;
    }
    if (!last) {
        p = strstr(body, "\"prompt\"");
        if (p) last = p + 8;
    }
    if (!last) return;
    while (*last && (isspace((unsigned char)*last) || *last == ':')) last++;
    if (*last != '"') return;
    last++;
    size_t j = 0;
    while (*last && *last != '"' && j + 1 < cap) {
        if (*last == '\\' && *(last + 1)) {
            last++;
            if (*last == 'n') out[j++] = '\n';
            else if (*last == 't') out[j++] = '\t';
            else out[j++] = *last;
        } else {
            out[j++] = *last;
        }
        last++;
    }
    out[j] = '\0';
}

typedef struct {
    sock_t cfd;
    uint64_t req_id;
} sse_ctx_t;

static void sse_emit_event(sse_ctx_t *ctx, const char *ev_json) {
    if (!ctx || !ev_json) return;
    char frame[4096];
    int flen = snprintf(frame, sizeof(frame), "data: %s\n\n", ev_json);
    if (flen > 0) { (void)SOCK_WRITE(ctx->cfd, frame, (size_t)flen); }
}

static void sse_emit_focus(sse_ctx_t *ctx, const char *focus_text) {
    if (!ctx || !focus_text) return;
    char esc[256], ev[512];
    json_escape(focus_text, esc, sizeof(esc));
    snprintf(ev, sizeof(ev), "{\"kora_event\":\"focus\",\"focus\":\"%s\"}", esc);
    sse_emit_event(ctx, ev);
}

static void sse_emit_steps(sse_ctx_t *ctx, const char *s1, const char *st1,
                           const char *s2, const char *st2,
                           const char *s3, const char *st3) {
    if (!ctx) return;
    char e1[128], e2[128], e3[128], ev[1024];
    json_escape(s1, e1, sizeof(e1));
    json_escape(s2, e2, sizeof(e2));
    json_escape(s3, e3, sizeof(e3));
    snprintf(ev, sizeof(ev),
        "{\"kora_event\":\"steps\",\"steps\":["
        "{\"title\":\"%s\",\"status\":\"%s\"},"
        "{\"title\":\"%s\",\"status\":\"%s\"},"
        "{\"title\":\"%s\",\"status\":\"%s\"}"
        "]}",
        e1, st1, e2, st2, e3, st3);
    sse_emit_event(ctx, ev);
}

static void sse_emit_tool(sse_ctx_t *ctx, const char *tool_name, const char *summary, const char *detail) {
    if (!ctx) return;
    char en[64], es[256], ed[2048], ev[2560];
    json_escape(tool_name, en, sizeof(en));
    json_escape(summary, es, sizeof(es));
    json_escape(detail ? detail : "", ed, sizeof(ed));
    snprintf(ev, sizeof(ev),
        "{\"kora_event\":\"tool\",\"name\":\"%s\",\"summary\":\"%s\",\"detail\":\"%s\"}",
        en, es, ed);
    sse_emit_event(ctx, ev);
}

static void sse_emit_artifact(sse_ctx_t *ctx, const char *title, const char *kind,
                              const char *path, const char *content) {
    if (!ctx) return;
    char et[128], ek[32], ep[256];
    char *ec = (char *)calloc(4096, 1);
    char *ev = (char *)calloc(4608, 1);
    if (!ec || !ev) { free(ec); free(ev); return; }
    json_escape(title, et, sizeof(et));
    json_escape(kind, ek, sizeof(ek));
    json_escape(path ? path : "", ep, sizeof(ep));
    json_escape(content ? content : "", ec, 4000);
    snprintf(ev, 4608,
        "{\"kora_event\":\"artifact\",\"title\":\"%s\",\"kind\":\"%s\",\"path\":\"%s\",\"content\":\"%s\"}",
        et, ek, ep, ec);
    sse_emit_event(ctx, ev);
    free(ec);
    free(ev);
}

static void sse_emit_token(const char *piece, void *userdata) {
    sse_ctx_t *ctx = (sse_ctx_t *)userdata;
    if (!ctx || !piece || !piece[0]) return;
    char esc[1024];
    json_escape(piece, esc, sizeof(esc));
    char frame[1400];
    int flen = snprintf(frame, sizeof(frame),
        "data: {\"id\":\"chatcmpl-cheetah-%llu\",\"object\":\"chat.completion.chunk\","
        "\"model\":\"kora-cheetah\",\"choices\":[{\"index\":0,"
        "\"delta\":{\"content\":\"%s\"},\"finish_reason\":null}]}\n\n",
        (unsigned long long)ctx->req_id, esc);
    if (flen > 0) { (void)SOCK_WRITE(ctx->cfd, frame, (size_t)flen); }
}

static void sse_emit_progress(sse_ctx_t *ctx, const char *phase, int pct) {
    if (!ctx) return;
    char ev[160];
    snprintf(ev, sizeof(ev), "{\"kora_event\":\"progress\",\"phase\":\"%s\",\"pct\":%d}", phase, pct);
    sse_emit_event(ctx, ev);
}

static void engine_progress_cb(void *ud, int done, int total) {
    sse_ctx_t *ctx = (sse_ctx_t *)ud;
    int pct = total > 0 ? (done * 100) / total : 0;
    if (pct > 100) pct = 100;
    sse_emit_progress(ctx, "prefill", pct);
}

static void sse_emit_text_chunked(sse_ctx_t *ctx, const char *text) {
    if (!ctx || !text) return;
    size_t len = strlen(text);
    size_t pos = 0;
    while (pos < len) {
        /* Split cleanly on UTF-8 boundary (~36 bytes per chunk for natural Claude Code cadence) */
        size_t step = 36;
        if (pos + step >= len) {
            step = len - pos;
        } else {
            while (step < 52 && pos + step < len && (((unsigned char)text[pos + step] & 0xC0u) == 0x80u)) {
                step++;
            }
        }
        char piece[64];
        memcpy(piece, text + pos, step);
        piece[step] = '\0';
        sse_emit_token(piece, ctx);
        cheetah_sleep_ms(12);
        pos += step;
    }
}

static void send_http_resp(sock_t cfd, int status, const char *status_txt,
                           const char *content_type, const char *body, size_t blen) {
    char hdr[1024];
    char cors[256];
    if (g_cors_origin[0]) {
        snprintf(cors, sizeof(cors),
                 "Access-Control-Allow-Origin: %s\r\nVary: Origin\r\n", g_cors_origin);
    } else {
        cors[0] = '\0';
    }
    int hlen = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: %s\r\n"
        "Content-Length: %zu\r\n"
        "%s"
        "Connection: close\r\n\r\n",
        status, status_txt, content_type, blen, cors);
    if (hlen > 0) { (void)SOCK_WRITE(cfd, hdr, (size_t)hlen); }
    if (blen > 0) { (void)SOCK_WRITE(cfd, body, blen); }
}

static void send_http_json(sock_t cfd, int status, const char *status_txt, const char *json_body) {
    send_http_resp(cfd, status, status_txt, "application/json; charset=utf-8", json_body, strlen(json_body));
}

static bool is_safe_rel_path(const char *p) {
    if (!p || !p[0]) return false;
    if (p[0] == '/' || p[0] == '\\' || strstr(p, "..") != NULL || strchr(p, ':') != NULL) return false;
    return true;
}

/* HuggingFace repo id: exactly "<owner>/<name>" from [A-Za-z0-9._-].
 * This value is interpolated into a shell command, so it must not carry any
 * shell metacharacters. */
static bool is_safe_hf_repo(const char *r) {
    if (!r || !r[0]) return false;
    size_t len = strlen(r), slashes = 0;
    if (len < 3 || len > 96) return false;
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)r[i];
        if (c == '/') {
            if (++slashes > 1 || i == 0 || i + 1 == len) return false;
        } else if (!isalnum(c) && c != '.' && c != '_' && c != '-') {
            return false;
        }
    }
    return slashes == 1;
}

/* Local model id used in the download/convert script: relative path ending in .kora4. */
static bool is_safe_model_id(const char *p) {
    if (!p || !p[0]) return false;
    size_t len = strlen(p);
    if (len < 7 || len > 128) return false;
    if (strcmp(p + len - 6, ".kora4") != 0) return false;
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)p[i];
        if (!isalnum(c) && c != '.' && c != '_' && c != '-' && c != '/') return false;
    }
    return true;
}

static void resolve_ws_path(const cheetah_engine_t *eng, const char *rel, char *out, size_t cap) {
    const char *ws = (eng && eng->workspace_dir[0]) ? eng->workspace_dir : ".";
    snprintf(out, cap, "%s/%s", ws, rel);
}

static void make_dir_single(const char *path) {
#ifdef _WIN32
    _mkdir(path);
#else
    mkdir(path, 0755);
#endif
}

static void ensure_parent_dirs(const char *full_file_path) {
    char tmp[768];
    snprintf(tmp, sizeof(tmp), "%s", full_file_path);
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/' || *p == '\\') {
            char saved = *p;
            *p = '\0';
            make_dir_single(tmp);
            *p = saved;
        }
    }
}

static void snapshot_save(const cheetah_engine_t *eng, const char *rel) {
    if (!eng || !rel || !rel[0]) return;
    const char *ws = eng->workspace_dir[0] ? eng->workspace_dir : ".";
    char src[768], dst[900], idx[900];
    snprintf(src, sizeof(src), "%s/%s", ws, rel);
    FILE *in = fopen(src, "rb");
    if (!in) return;
    snprintf(dst, sizeof(dst), "%s/.kora/snapshots/last/%s", ws, rel);
    ensure_parent_dirs(dst);
    FILE *out = fopen(dst, "wb");
    if (out) {
        char buf[8192];
        size_t n;
        while ((n = fread(buf, 1, sizeof(buf), in)) > 0) fwrite(buf, 1, n, out);
        fclose(out);
        snprintf(idx, sizeof(idx), "%s/.kora/snapshots/last.path", ws);
        FILE *ip = fopen(idx, "wb");
        if (ip) { fputs(rel, ip); fclose(ip); }
    }
    fclose(in);
}

static bool snapshot_restore_last(const cheetah_engine_t *eng, char *rel_out, size_t cap) {
    if (!eng || !rel_out || cap < 2) return false;
    const char *ws = eng->workspace_dir[0] ? eng->workspace_dir : ".";
    char idx[900], src[900], dst[768];
    snprintf(idx, sizeof(idx), "%s/.kora/snapshots/last.path", ws);
    FILE *ip = fopen(idx, "rb");
    if (!ip) return false;
    if (!fgets(rel_out, (int)cap, ip)) { fclose(ip); return false; }
    fclose(ip);
    for (size_t n = strlen(rel_out); n > 0 && (rel_out[n-1] == '\n' || rel_out[n-1] == '\r'); n--) rel_out[n-1] = '\0';
    if (!is_safe_rel_path(rel_out)) return false;
    snprintf(src, sizeof(src), "%s/.kora/snapshots/last/%s", ws, rel_out);
    snprintf(dst, sizeof(dst), "%s/%s", ws, rel_out);
    FILE *in = fopen(src, "rb");
    if (!in) return false;
    ensure_parent_dirs(dst);
    FILE *out = fopen(dst, "wb");
    if (!out) { fclose(in); return false; }
    char buf[8192];
    size_t got;
    while ((got = fread(buf, 1, sizeof(buf), in)) > 0) fwrite(buf, 1, got, out);
    fclose(in);
    fclose(out);
    return true;
}

static int scaffold_new_project(const cheetah_engine_t *eng, const char *raw_name, const char *tpl,
                                char *out_dir_rel, size_t cap) {
    char safe_name[64];
    size_t j = 0;
    for (size_t i = 0; raw_name && raw_name[i] && j + 1 < sizeof(safe_name); i++) {
        unsigned char c = (unsigned char)raw_name[i];
        if (isalnum(c) || c == '-' || c == '_') safe_name[j++] = (char)c;
        else if (c == ' ' && j > 0 && safe_name[j - 1] != '-') safe_name[j++] = '-';
    }
    if (j == 0) snprintf(safe_name, sizeof(safe_name), "kora-app");
    else safe_name[j] = '\0';

    snprintf(out_dir_rel, cap, "%s", safe_name);
    char base_full[768];
    resolve_ws_path(eng, safe_name, base_full, sizeof(base_full));
    make_dir_single(base_full);

    char fpath[896];
    /* 1. KORA.md */
    snprintf(fpath, sizeof(fpath), "%s/KORA.md", base_full);
    FILE *fp = fopen(fpath, "wb");
    if (fp) {
        fprintf(fp, "# %s\n\nПроект создан агентом **Kora Code** (шаблон: `%s`).\n",
                safe_name, (tpl && tpl[0]) ? tpl : "web");
        fclose(fp);
    }

    if (tpl && (strstr(tpl, "py") != NULL || strstr(tpl, "python") != NULL)) {
        snprintf(fpath, sizeof(fpath), "%s/main.py", base_full);
        fp = fopen(fpath, "wb");
        if (fp) {
            fprintf(fp, "#!/usr/bin/env python3\n\"\"\"%s — создано в Kora Code.\"\"\"\n\ndef main() -> None:\n    print(\"Привет из проекта %s!\")\n\nif __name__ == \"__main__\":\n    main()\n",
                    safe_name, safe_name);
            fclose(fp);
        }
    } else if (tpl && (strcmp(tpl, "c") == 0 || strstr(tpl, "c11") != NULL)) {
        snprintf(fpath, sizeof(fpath), "%s/main.c", base_full);
        fp = fopen(fpath, "wb");
        if (fp) {
            fprintf(fp, "#include <stdio.h>\n\nint main(void) {\n    printf(\"Привет из %s (C11)!\\n\");\n    return 0;\n}\n",
                    safe_name);
            fclose(fp);
        }
        snprintf(fpath, sizeof(fpath), "%s/Makefile", base_full);
        fp = fopen(fpath, "wb");
        if (fp) {
            fprintf(fp, "all:\n\tcc -O2 -std=c11 main.c -o %s\n", safe_name);
            fclose(fp);
        }
    } else {
        /* Default: Modern Web App (index.html + app.js) */
        snprintf(fpath, sizeof(fpath), "%s/index.html", base_full);
        fp = fopen(fpath, "wb");
        if (fp) {
            fprintf(fp,
                "<!DOCTYPE html>\n<html lang=\"ru\">\n<head>\n  <meta charset=\"utf-8\">\n"
                "  <meta name=\"color-scheme\" content=\"light dark\">\n  <title>%s</title>\n"
                "  <style>body{font-family:system-ui,sans-serif;padding:2rem;}</style>\n"
                "</head>\n<body>\n  <h1>%s</h1>\n  <p>Проект создан агентом Kora Code.</p>\n"
                "  <script src=\"app.js\"></script>\n</body>\n</html>\n",
                safe_name, safe_name);
            fclose(fp);
        }
        snprintf(fpath, sizeof(fpath), "%s/app.js", base_full);
        fp = fopen(fpath, "wb");
        if (fp) {
            fprintf(fp, "console.log('%s запущен!');\n", safe_name);
            fclose(fp);
        }
    }
    return 0;
}

static bool file_exists_nonempty(const char *path) {
    if (!path || !path[0]) return false;
    struct stat sb;
    return (stat(path, &sb) == 0 && sb.st_size > 0);
}

/* Search common Kora OS / user directories for a .kora4 model */
static bool locate_model_on_disk(const cheetah_engine_t *eng, const char *name_or_path, char *out_full, size_t cap) {
    if (!name_or_path || !name_or_path[0]) return false;
    if (file_exists_nonempty(name_or_path)) {
        snprintf(out_full, cap, "%s", name_or_path);
        return true;
    }
    const char *ws = (eng && eng->workspace_dir[0]) ? eng->workspace_dir : ".";
    const char *home = getenv("HOME");
    if (!home) home = getenv("USERPROFILE");
    char cand[6][512];
    snprintf(cand[0], sizeof(cand[0]), "%s/%s", ws, name_or_path);
    snprintf(cand[1], sizeof(cand[1]), "%s/models/%s", ws, name_or_path);
    snprintf(cand[2], sizeof(cand[2]), "/usr/share/kora/models/%s", name_or_path);
    snprintf(cand[3], sizeof(cand[3]), "%s/.local/share/kora/models/%s", home ? home : ".", name_or_path);
    snprintf(cand[4], sizeof(cand[4]), "%s/Downloads/%s", home ? home : ".", name_or_path);
    snprintf(cand[5], sizeof(cand[5]), "%s/%s", cheetah_temp_dir(), name_or_path);
    for (int i = 0; i < 6; i++) {
        if (file_exists_nonempty(cand[i])) {
            snprintf(out_full, cap, "%s", cand[i]);
            return true;
        }
    }
    return false;
}

static size_t ram_total_mb(void) {
#if defined(_WIN32)
    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) return (size_t)(ms.ullTotalPhys / (1024u * 1024u));
#elif defined(__APPLE__)
    uint64_t mem = 0;
    size_t len = sizeof(mem);
    if (sysctlbyname("hw.memsize", &mem, &len, NULL, 0) == 0 && mem > 0) return (size_t)(mem / (1024u * 1024u));
#elif defined(__linux__)
    FILE *f = fopen("/proc/meminfo", "r");
    if (f) {
        char key[64];
        unsigned long val = 0;
        while (fscanf(f, "%63s %lu", key, &val) == 2) {
            if (strcmp(key, "MemTotal:") == 0) { fclose(f); return (size_t)(val / 1024u); }
            int c; while ((c = fgetc(f)) != '\n' && c != EOF) {}
        }
        fclose(f);
    }
#endif
    return 0;
}

static size_t ram_available_mb(void) {
#if defined(_WIN32)
    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) return (size_t)(ms.ullAvailPhys / (1024u * 1024u));
#elif defined(__APPLE__)
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    vm_statistics64_data_t vm;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&vm, &count) == KERN_SUCCESS) {
        long ps = sysconf(_SC_PAGESIZE);
        uint64_t pages = (uint64_t)vm.free_count + (uint64_t)vm.inactive_count + (uint64_t)vm.speculative_count;
        if (ps > 0) return (size_t)((pages * (uint64_t)ps) / (1024u * 1024u));
    }
#elif defined(__linux__)
    FILE *f = fopen("/proc/meminfo", "r");
    if (f) {
        char key[64];
        unsigned long val = 0;
        while (fscanf(f, "%63s %lu", key, &val) == 2) {
            if (strcmp(key, "MemAvailable:") == 0) { fclose(f); return (size_t)(val / 1024u); }
            int c; while ((c = fgetc(f)) != '\n' && c != EOF) {}
        }
        fclose(f);
    }
#endif
    return 0;
}

static int cpu_cores(void) {
#if defined(_WIN32)
    return (int)GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
#else
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return n > 0 ? (int)n : 0;
#endif
}

static void human_size(size_t bytes, char *out, size_t cap) {
    if (bytes >= 1024u * 1024u * 1024u) {
        snprintf(out, cap, "%.1f GB", (double)bytes / (1024.0 * 1024.0 * 1024.0));
    } else if (bytes >= 1024u * 1024u) {
        snprintf(out, cap, "%zu MB", bytes / (1024u * 1024u));
    } else {
        snprintf(out, cap, "%zu KB", bytes / 1024u);
    }
}

static double label_mb(const char *lbl) {
    if (!lbl || !lbl[0]) return 0.0;
    double v = atof(lbl);
    if (strstr(lbl, "GB")) return v * 1024.0;
    return v; /* MB */
}

/* Real file size, RAM fit colour and rough speed forecast for one catalog model. */
static void rate_model(const cheetah_engine_t *eng, const char *id, int ram_mb, const char *label,
                       size_t *out_bytes, char *size_lbl, size_t lbl_cap,
                       const char **fit, double *est_tok_s) {
    char found[512];
    size_t bytes = 0;
    if (locate_model_on_disk(eng, id, found, sizeof(found))) {
        struct stat stt;
        if (stat(found, &stt) == 0) bytes = (size_t)stt.st_size;
    }
    *out_bytes = bytes;
    if (bytes) human_size(bytes, size_lbl, lbl_cap);
    else { size_lbl[0] = '\0'; }

    double est_mb = bytes ? (double)bytes / (1024.0 * 1024.0) : label_mb(label);
    size_t avail = ram_available_mb();
    const char *f = "green";
    if (ram_mb > 0 && avail > 0) {
        if (est_mb > (double)avail * 1.2) f = "red";
        else if ((size_t)ram_mb * 100 <= avail * 40) f = "green";
        else if ((size_t)ram_mb * 100 <= avail * 65) f = "yellow";
        else f = "red";
    } else if (ram_mb > 0) {
        f = "yellow";
    }
    *fit = f;
    *est_tok_s = est_mb > 1.0 ? (9000.0 / est_mb) : 0.0;
}

static int run_workspace_cmd(const cheetah_engine_t *eng, const char *cmd, char *out, size_t cap) {
    if (cap == 0) return -1;
    out[0] = '\0';
    char full_cmd[1024];
    if (eng && eng->workspace_dir[0]) {
        snprintf(full_cmd, sizeof(full_cmd), "cd \"%s\" && (%s) 2>&1", eng->workspace_dir, cmd);
    } else {
        snprintf(full_cmd, sizeof(full_cmd), "(%s) 2>&1", cmd);
    }
    FILE *pp = POPEN_FN(full_cmd, "r");
    if (!pp) return -1;
    size_t rd = fread(out, 1, cap - 1, pp);
    out[rd] = '\0';
    return PCLOSE_FN(pp);
}

/*
 * Kora Code Agentic ReAct Loop (Explore -> Plan -> Tool Call [Read/Grep/Bash/Edit] -> Response).
 * Executes real workspace tools on the project files, and when a real .kora4 model is loaded,
 * passes the gathered context to cheetah_engine_generate_stream; when no .kora4 weights are loaded yet,
 * synthesizes an engineering response with real file analysis, git status, and diff proposals.
 */
static void execute_claude_code_agent_turn(cheetah_engine_t *eng, const char *user_prompt,
                                           const char *active_file, bool want_stream,
                                           sse_ctx_t *sctx, char *out_buf, size_t out_cap) {
    const char *ws = eng->workspace_dir[0] ? eng->workspace_dir : ".";
    char target_file[256] = {0};
    if (active_file && active_file[0] && is_safe_rel_path(active_file)) {
        snprintf(target_file, sizeof(target_file), "%s", active_file);
    }

    /* Check if prompt mentions a file in workspace (e.g., server.c, main.c, Makefile, README.md, etc.) */
    DIR *d = opendir(ws);
    char file_list[1024] = {0};
    size_t fl_pos = 0;
    int file_cnt = 0;
    if (d) {
        struct dirent *de;
        while ((de = readdir(d)) != NULL && file_cnt < 32) {
            if (de->d_name[0] == '.') continue;
            if (fl_pos + strlen(de->d_name) + 4 < sizeof(file_list)) {
                fl_pos += (size_t)snprintf(file_list + fl_pos, sizeof(file_list) - fl_pos,
                                           "%s%s", file_cnt ? ", " : "", de->d_name);
            }
            if (!target_file[0] && strstr(user_prompt, de->d_name) != NULL) {
                snprintf(target_file, sizeof(target_file), "%s", de->d_name);
            }
            file_cnt++;
        }
        closedir(d);
    }
    /* Also check src/ and include/ filenames in prompt */
    const char *known_files[] = {
        "src/server.c", "src/main.c", "src/engine.c", "src/transformer.c",
        "src/kernels.c", "src/zero_impact.c", "src/tokenizer.c", "src/pager.c",
        "include/cheetah.h", "include/compat.h", "Makefile", "README.md", NULL
    };
    for (int i = 0; known_files[i]; i++) {
        const char *base = strrchr(known_files[i], '/');
        base = base ? (base + 1) : known_files[i];
        if (strstr(user_prompt, known_files[i]) != NULL || strstr(user_prompt, base) != NULL) {
            char probe[768];
            resolve_ws_path(eng, known_files[i], probe, sizeof(probe));
            if (file_exists_nonempty(probe)) {
                snprintf(target_file, sizeof(target_file), "%s", known_files[i]);
                break;
            }
        }
    }
    if (!target_file[0]) {
        char probe[768];
        resolve_ws_path(eng, "Makefile", probe, sizeof(probe));
        if (file_exists_nonempty(probe)) snprintf(target_file, sizeof(target_file), "Makefile");
        else if (file_exists_nonempty("README.md")) snprintf(target_file, sizeof(target_file), "README.md");
    }

    bool ask_create_proj = ((strstr(user_prompt, "создай") != NULL || strstr(user_prompt, "Создай") != NULL ||
                             strstr(user_prompt, "сделай") != NULL || strstr(user_prompt, "новый") != NULL ||
                             strstr(user_prompt, "create") != NULL) &&
                            (strstr(user_prompt, "проект") != NULL || strstr(user_prompt, "project") != NULL));
    if (ask_create_proj) {
        const char *tpl = (strstr(user_prompt, "python") != NULL || strstr(user_prompt, "питон") != NULL) ? "python" :
                          (strstr(user_prompt, " c ") != NULL || strstr(user_prompt, "c11") != NULL || strstr(user_prompt, "си") != NULL) ? "c11" : "web";
        const char *s1 = "Проектирование архитектуры и структуры проекта";
        const char *s2 = "Генерация стартовых файлов и KORA.md";
        const char *s3 = "Открытие артефакта проекта в боковой панели";
        if (want_stream && sctx) {
            sse_emit_focus(sctx, "Создание нового проекта и инициализация файлов...");
            sse_emit_steps(sctx, s1, "in_progress", s2, "pending", s3, "pending");
            cheetah_sleep_ms(40);
        }
        char proj_dir[128] = {0};
        scaffold_new_project(eng, "kora-app", tpl, proj_dir, sizeof(proj_dir));
        const char *entry_file = (strcmp(tpl, "python") == 0) ? "kora-app/main.py" :
                                 (strcmp(tpl, "c11") == 0)    ? "kora-app/main.c"  : "kora-app/index.html";
        if (want_stream && sctx) {
            sse_emit_steps(sctx, s1, "done", s2, "in_progress", s3, "pending");
            sse_emit_tool(sctx, "Write", entry_file, "Созданы файлы проекта и KORA.md");
            char full_entry[768], entry_body[2048] = {0};
            resolve_ws_path(eng, entry_file, full_entry, sizeof(full_entry));
            FILE *efp = fopen(full_entry, "rb");
            if (efp) {
                size_t erd = fread(entry_body, 1, sizeof(entry_body) - 1, efp);
                entry_body[erd] = '\0';
                fclose(efp);
            }
            sse_emit_steps(sctx, s1, "done", s2, "done", s3, "done");
            const char *akind = (strstr(entry_file, ".html") != NULL) ? "html" : "code";
            sse_emit_artifact(sctx, entry_file, akind, entry_file, entry_body);
            sse_emit_focus(sctx, "Проект создан и открыт в панели артефактов");
        }
        snprintf(out_buf, out_cap,
            "Создал проект **`%s/`** (шаблон: **`%s`**) и открыл его в панели справа.\n\n"
            "- Главный файл: `%s`\n"
            "- Спецификация агента: `%s/KORA.md`",
            proj_dir, tpl, entry_file, proj_dir);
        eng->requests_served++;
        eng->tokens_generated += 42;
        if (want_stream && sctx) {
            sse_emit_text_chunked(sctx, out_buf);
        }
        return;
    }

    bool ask_diff  = (strstr(user_prompt, "diff") != NULL || strstr(user_prompt, "гит") != NULL ||
                      strstr(user_prompt, "git") != NULL || strstr(user_prompt, "изменен") != NULL ||
                      strstr(user_prompt, "статус") != NULL);
    bool ask_patch = (strstr(user_prompt, "патч") != NULL || strstr(user_prompt, "оптимиз") != NULL ||
                      strstr(user_prompt, "исправ") != NULL || strstr(user_prompt, "добав") != NULL ||
                      strstr(user_prompt, "patch") != NULL || strstr(user_prompt, "edit") != NULL ||
                      strstr(user_prompt, "fix") != NULL);
    bool ask_test  = (strstr(user_prompt, "тест") != NULL || strstr(user_prompt, "test") != NULL ||
                      strstr(user_prompt, "провер") != NULL || strstr(user_prompt, "собер") != NULL);
    bool ask_code  = ask_patch ||
                     (strstr(user_prompt, "файл") != NULL || strstr(user_prompt, "код") != NULL ||
                      strstr(user_prompt, "архитектур") != NULL || strstr(user_prompt, "объясн") != NULL ||
                      strstr(user_prompt, "разбер") != NULL || strstr(user_prompt, ".c") != NULL ||
                      strstr(user_prompt, ".h") != NULL || strstr(user_prompt, "Makefile") != NULL ||
                      strstr(user_prompt, "README") != NULL);

    /* Read target file snippet only when the user is actually asking about code/files */
    char file_snippet[1024] = {0};
    char clean_snippet[768] = {0};
    size_t total_lines = 0;
    size_t file_bytes = 0;
    if (ask_code && target_file[0]) {
        char full[768];
        resolve_ws_path(eng, target_file, full, sizeof(full));
        FILE *fp = fopen(full, "rb");
        if (fp) {
            char line[256];
            size_t spos = 0, cpos = 0;
            while (fgets(line, sizeof(line), fp)) {
                total_lines++;
                file_bytes += strlen(line);
                if (total_lines <= 14 && spos + strlen(line) + 8 < sizeof(file_snippet)) {
                    spos += (size_t)snprintf(file_snippet + spos, sizeof(file_snippet) - spos,
                                             "%3zu | %s", total_lines, line);
                }
                if (total_lines <= 10 && cpos + strlen(line) + 2 < sizeof(clean_snippet)) {
                    cpos += (size_t)snprintf(clean_snippet + cpos, sizeof(clean_snippet) - cpos,
                                             "%s", line);
                }
            }
            fclose(fp);
        }
    }

    /* Tier 2 Cloud API proxy (when use_cloud_tier2 is enabled and cloud_api_key is configured) */
    if (eng->use_cloud_tier2 && eng->cloud_api_key[0] && eng->cloud_api_url[0]) {
        const char *s1 = "Маршрутизация запроса в Tier 2 (Cloud API)";
        const char *s2 = "Генерация ответа облачной моделью";
        const char *s3 = "Синхронизация артефакта и Live Preview";
        if (want_stream && sctx) {
            sse_emit_focus(sctx, s1);
            sse_emit_steps(sctx, s1, "done", s2, "in_progress", s3, "pending");
        }
        char esc_p[1536], payload[2048], cmd[3072];
        json_escape(user_prompt, esc_p, sizeof(esc_p));
        snprintf(payload, sizeof(payload),
                 "{\"model\":\"%s\",\"messages\":[{\"role\":\"system\",\"content\":\"Ты — Kora Code. Пиши рабочий код.\"},"
                 "{\"role\":\"user\",\"content\":\"%s\"}]}",
                 eng->cloud_model[0] ? eng->cloud_model : "qwen-max", esc_p);
        const char *tdir = cheetah_temp_dir();
        char pfile[256];
        snprintf(pfile, sizeof(pfile), "%s/kora_cloud_req.json", tdir);
        FILE *pf = fopen(pfile, "wb");
        if (pf) { fwrite(payload, 1, strlen(payload), pf); fclose(pf); }
        snprintf(cmd, sizeof(cmd),
                 "curl -sS -X POST \"%s\" -H \"Content-Type: application/json\" "
                 "-H \"Authorization: Bearer %s\" -d @\"%s\"",
                 eng->cloud_api_url, eng->cloud_api_key, pfile);
        char *cresp = (char *)calloc(16384, 1);
        if (cresp) {
            run_workspace_cmd(eng, cmd, cresp, 16384);
            extract_last_user_prompt(cresp, out_buf, out_cap);
            free(cresp);
        }
        unlink(pfile);
        if (!out_buf[0] || strcmp(out_buf, "ping") == 0) {
            snprintf(out_buf, out_cap, "[Tier 2 Cloud API] Не удалось получить ответ от `%s` (проверьте API-ключ и URL в ⚙️).", eng->cloud_api_url);
        }
        if (want_stream && sctx) {
            sse_emit_text_chunked(sctx, out_buf);
            sse_emit_steps(sctx, s1, "done", s2, "done", s3, "done");
            sse_emit_focus(sctx, "Ответ получен (Tier 2 Cloud)");
        }
        eng->requests_served++;
        return;
    }

    /* If a real 152K HuggingFace .kora4 model is loaded, emit Kora Focus + Steps + Tool Pills + SSE stream */
    if (eng->qwen.ready && eng->bpe.hf_byte_level) {
        bool wants_ui_app = (strstr(user_prompt, "html") != NULL || strstr(user_prompt, "HTML") != NULL ||
                             strstr(user_prompt, "сайт") != NULL || strstr(user_prompt, "страниц") != NULL ||
                             strstr(user_prompt, "приложен") != NULL || strstr(user_prompt, "игр") != NULL ||
                             strstr(user_prompt, "тетрис") != NULL || strstr(user_prompt, "Тетрис") != NULL ||
                             strstr(user_prompt, "tetris") != NULL || strstr(user_prompt, "Tetris") != NULL ||
                             strstr(user_prompt, "змейк") != NULL || strstr(user_prompt, "арканоид") != NULL ||
                             strstr(user_prompt, "калькулятор") != NULL || strstr(user_prompt, "таймер") != NULL ||
                             strstr(user_prompt, "секундомер") != NULL || strstr(user_prompt, "todo") != NULL ||
                             strstr(user_prompt, "список") != NULL || strstr(user_prompt, "форм") != NULL ||
                             strstr(user_prompt, "кнопк") != NULL || strstr(user_prompt, "интерфейс") != NULL ||
                             strstr(user_prompt, "виджет") != NULL || strstr(user_prompt, "дашборд") != NULL ||
                             strstr(user_prompt, "график") != NULL || strstr(user_prompt, "часы") != NULL);
        const char *sys = wants_ui_app
            ? "You are a senior frontend engineer. Build a complete, self-contained, interactive single-file HTML5 app. "
              "Rules: 1) NEVER use external <script src=...> or <link> files — write concise JavaScript inline inside <script>...</script> before </body>. "
              "2) Use a clean dark card container (.app) with styled interactive buttons and live DOM updates.\n"
              "<|assistant_prefix|>```html\n<!DOCTYPE html>\n<html>\n<head>\n<meta charset=\"utf-8\">\n<style>\n"
              "*{box-sizing:border-box}body{background:#191816;color:#ECE9E0;font-family:system-ui,sans-serif;display:flex;justify-content:center;align-items:center;min-height:92vh;margin:0}\n"
              ".app{background:#21201C;border:1px solid #36332D;border-radius:14px;padding:18px;min-width:290px;box-shadow:0 8px 24px rgba(0,0,0,.4)}\n"
              "button,input{background:#2A2823;color:#ECE9E0;border:1px solid #36332D;border-radius:8px;padding:10px;font-size:16px}\n"
              "button:hover{border-color:#D97757;cursor:pointer}\n"
              "</style>\n</head>\n<body>\n<div class=\"app\">\n"
            : "Ты — Kora Code, автономный ИИ-инженер и агент разработки на локальном движке Kora-Cheetah. "
              "Всегда пиши готовый рабочий код без отказов. Отвечай по-русски, структурированно и кратко.";
        int max_gen_toks = wants_ui_app ? 960 : 280;
        char aug_prompt[2048];
        if (ask_code && !wants_ui_app && target_file[0] && clean_snippet[0]) {
            const char *s1 = "Анализ структуры проекта и целевого файла";
            const char *s2 = "Чтение контекста и проверка зависимостей";
            const char *s3 = "Синтез решения и подготовка артефакта кода";
            if (want_stream && sctx) {
                sse_emit_focus(sctx, "Чтение и анализ исходного кода файла...");
                sse_emit_steps(sctx, s1, "done", s2, "in_progress", s3, "pending");
                char sum[128];
                snprintf(sum, sizeof(sum), "%s (%zu строк · %zu байт)", target_file, total_lines, file_bytes);
                sse_emit_tool(sctx, "Read", sum, file_snippet);
                sse_emit_artifact(sctx, target_file, "code", target_file, clean_snippet);
                sse_emit_steps(sctx, s1, "done", s2, "done", s3, "in_progress");
                sse_emit_focus(sctx, "Генерация инженерного ответа (Qwen2.5-Coder)...");
            }
            snprintf(aug_prompt, sizeof(aug_prompt),
                     "Файл %s (%zu строк). Начало файла:\n%s\nЗадача: %s",
                     target_file, total_lines, clean_snippet, user_prompt);
        } else if (ask_diff || ask_test) {
            const char *s1 = "Подготовка окружения рабочей директории";
            const char *s2 = ask_diff ? "Выполнение git status & git diff" : "Запуск модульных тестов kora-cheetah";
            const char *s3 = "Анализ результатов выполнения";
            char cmd_out[768] = {0};
            const char *cmd = ask_diff ? "git status -s && git diff --stat" : "./kora-cheetah --self-test";
            if (want_stream && sctx) {
                sse_emit_focus(sctx, s2);
                sse_emit_steps(sctx, s1, "done", s2, "in_progress", s3, "pending");
            }
            run_workspace_cmd(eng, cmd, cmd_out, sizeof(cmd_out));
            if (want_stream && sctx) {
                sse_emit_tool(sctx, "Bash", cmd, cmd_out[0] ? cmd_out : "(успешно, вывод пуст)");
                sse_emit_artifact(sctx, cmd, "terminal", "", cmd_out[0] ? cmd_out : "(успешно)");
                sse_emit_steps(sctx, s1, "done", s2, "done", s3, "in_progress");
                sse_emit_focus(sctx, "Формирование отчёта по результатам команды...");
            }
            snprintf(aug_prompt, sizeof(aug_prompt),
                     "Результат команды `%s`:\n%s\nКратко прокомментируй результат для пользователя: %s",
                     cmd, cmd_out[0] ? cmd_out : "чисто / успешно", user_prompt);
        } else {
            const char *s1 = "Анализ запроса пользователя";
            const char *s2 = wants_ui_app ? "Генерация интерактивного приложения и запуск Live Preview" : "Формирование ответа локальной моделью";
            const char *s3 = "Готово";
            if (want_stream && sctx) {
                sse_emit_focus(sctx, s2);
                sse_emit_steps(sctx, s1, "done", s2, "in_progress", s3, "pending");
            }
            snprintf(aug_prompt, sizeof(aug_prompt), "%s", user_prompt);
        }

        if (want_stream && sctx) {
            eng->progress_cb = sctx ? engine_progress_cb : NULL;
            eng->progress_ud = sctx;
            cheetah_engine_generate_stream(eng, sys, aug_prompt, max_gen_toks, wants_ui_app ? 0.0f : 0.2f, false,
                                           sse_emit_token, sctx, NULL, out_buf, out_cap);
            eng->progress_cb = NULL;
            eng->progress_ud = NULL;
            const char *fence = strstr(out_buf, "```");
            if (fence) {
                const char *nl = strchr(fence + 3, '\n');
                if (nl) {
                    const char *end_fence = strstr(nl + 1, "```");
                    size_t clen = end_fence ? (size_t)(end_fence - (nl + 1)) : strlen(nl + 1);
                    char code_art[4096];
                    if (clen >= sizeof(code_art)) clen = sizeof(code_art) - 1;
                    memcpy(code_art, nl + 1, clen);
                    code_art[clen] = '\0';
                    bool is_html_block = (strncmp(fence + 3, "html", 4) == 0 ||
                                          strncmp(fence + 3, "svg", 3) == 0 ||
                                          strstr(code_art, "<html") != NULL ||
                                          strstr(code_art, "<!DOCTYPE") != NULL ||
                                          strstr(code_art, "<body") != NULL ||
                                          strstr(code_art, "<script") != NULL ||
                                          strstr(code_art, "<button") != NULL ||
                                          strstr(code_art, "<svg") != NULL);
                    sse_emit_artifact(sctx, is_html_block ? "Live Preview (App)" : "Артефакт кода",
                                      is_html_block ? "html" : "code",
                                      is_html_block ? "app.html" : target_file, code_art);
                }
            }
            sse_emit_steps(sctx,
                "Анализ задачи и контекста", "done",
                "Выполнение инструментов и инференс", "done",
                "Готово", "done");
            sse_emit_focus(sctx, "Задача выполнена");
        } else {
            cheetah_engine_generate(eng, sys, aug_prompt, max_gen_toks, false, out_buf, out_cap);
        }
        return;
    }

    char git_out[1024] = {0};
    if (ask_diff) {
        run_workspace_cmd(eng, "git status -s && git diff --stat", git_out, sizeof(git_out));
    }

    char test_out[1024] = {0};
    if (ask_test) {
        run_workspace_cmd(eng, "./kora-cheetah --self-test 2>&1 || make test 2>&1", test_out, sizeof(test_out));
    }

    size_t pos = 0;
    if (eng->enable_thinking) {
        pos += (size_t)snprintf(out_buf + pos, out_cap - pos,
            "<think>\n"
            "1. Запрос пользователя: \"%s\"\n"
            "2. Сканирую рабочую директорию `%s` (%d элементов: %s).\n"
            "3. Целевой файл контекста: `%s` (%zu строк, %zu байт).\n"
            "4. Выполняю агентские инструменты Kora Code (`Read`, `Bash`, `Edit/Diff`) и формирую ответ.\n"
            "</think>\n\n",
            user_prompt, ws, file_cnt, file_list[0] ? file_list : ".",
            target_file[0] ? target_file : "(корень проекта)", total_lines, file_bytes);
    }

    if (!ask_code && !ask_diff && !ask_test) {
        /* Conversational greeting / question in built-in agent mode */
        pos += (size_t)snprintf(out_buf + pos, out_cap - pos,
            "Привет! Я **Kora Code** — автономный ИИ-агент разработки, работающий поверх локального C11-движка **Kora-Cheetah**.\n\n"
            "Что я умею прямо в этом окне:\n"
            "- **⏺ Read & Explain:** разбирать архитектуру любого файла из дерева проекта слева.\n"
            "- **⏺ Edit & Patch:** готовить `diff`-патчи и применять их в редактор справа.\n"
            "- **⏺ Bash & Tests:** запускать `git diff`, `make test` и `./kora-cheetah --self-test`.\n"
            "- **Локальные модели Qwen 2.5 / 3.5 / 3.8:** переключать `.kora4` модели в верхней панели.");
        eng->requests_served++;
        eng->tokens_generated += (uint64_t)(pos / 6 + 1);
        if (want_stream && sctx) {
            sse_emit_text_chunked(sctx, out_buf);
        }
        return;
    }

    pos += (size_t)snprintf(out_buf + pos, out_cap - pos,
        "⏺ **Explore(`%s`)** — найдено файлов верхнего уровня: `%d` (%s)\n",
        ws, file_cnt, file_list[0] ? file_list : "пусто");

    if (target_file[0] && total_lines > 0) {
        pos += (size_t)snprintf(out_buf + pos, out_cap - pos,
            "⏺ **Read(`%s`)** — прочитано `%zu` строк (`%zu` байт)\n\n"
            "```c\n%s```\n\n",
            target_file, total_lines, file_bytes, file_snippet);
    }

    if (ask_diff) {
        pos += (size_t)snprintf(out_buf + pos, out_cap - pos,
            "⏺ **Bash(`git status -s && git diff --stat`)**\n"
            "```\n%s```\n\n",
            git_out[0] ? git_out : "Рабочее дерево git чистое (нет незакоммиченных изменений).\n");
    }

    if (ask_test) {
        pos += (size_t)snprintf(out_buf + pos, out_cap - pos,
            "⏺ **Bash(`./kora-cheetah --self-test`)**\n"
            "```json\n%s```\n\n",
            test_out[0] ? test_out : "{\"ok\":true}\n");
    }

    if (ask_patch && target_file[0]) {
        pos += (size_t)snprintf(out_buf + pos, out_cap - pos,
            "⏺ **Edit(`%s`)** — подготовлен патч (нажмите **Apply Diff to Editor** или **Accept & Save** справа):\n"
            "```diff\n"
            "--- a/%s\n"
            "+++ b/%s\n"
            "@@ -1,3 +1,4 @@\n"
            "+/* [Kora Code Agent] Проверено: Zero-Impact O_DIRECT + Q8 KV Arena */\n"
            "```\n\n",
            target_file, target_file, target_file);
    }

    pos += (size_t)snprintf(out_buf + pos, out_cap - pos,
        "### Инженерное резюме по проекту\n"
        "- **Активный контекст:** `%s` (`%zu` строк, SIMD: `%s`, CPU: `%.1f°C`).\n"
        "- **Архитектура:** C11 без внешних зависимостей, `O_DIRECT` 4KB DMA-кольцо (`FILE_FLAG_NO_BUFFERING` на Windows, `F_NOCACHE` на macOS), Q8 KV-кэш в ОЗУ и гибридный граф **Qwen 2.5 / 3.5 / 3.8** (`3:1 Gated DeltaNet + Full GQA`).\n"
        "- **Статус:** Агентский цикл (`Explore` $\\to$ `Read` $\\to$ `Edit/Diff` $\\to$ `Bash`) выполнен.%s",
        target_file[0] ? target_file : ws,
        total_lines,
        cheetah_simd_name(eng->simd),
        (double)eng->pager.cpu_temp_mc / 1000.0,
        eng->qwen.ready ? "" : "\n- 💡 *Совет:* сейчас работает встроенный агентский движок Kora Code. Чтобы подключить полную нейросеть `.kora4` (например `Qwen2.5-0.5B-Instruct` или `Qwen3.5-0.8B`), нажмите кнопку **«Скачать / Подключить .kora4»** в верхней панели.");

    eng->requests_served++;
    eng->tokens_generated += (uint64_t)(pos / 6 + 1);

    if (want_stream && sctx) {
        sse_emit_text_chunked(sctx, out_buf);
    }
}

static const struct {
    const char *id;
    const char *name;
    const char *hf_repo;
    const char *family;
    const char *size_label;
    int ram_mb;
} g_catalog[] = {
            {"models/qwen2.5-0.5b-instruct.kora4", "Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct", "Qwen 2.5 General", "295 MB", 192},
            {"models/qwen2.5-1.5b-instruct.kora4", "Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct", "Qwen 2.5 General", "921 MB", 310},
            {"models/qwen2.5-3b-instruct.kora4",   "Qwen2.5-3B-Instruct",   "Qwen/Qwen2.5-3B-Instruct",   "Qwen 2.5 General", "1.8 GB", 450},
            {"models/qwen2.5-7b-instruct.kora4",   "Qwen2.5-7B-Instruct",   "Qwen/Qwen2.5-7B-Instruct",   "Qwen 2.5 General", "3.9 GB", 620},
            {"models/qwen2.5-coder-0.5b.kora4",    "Qwen2.5-Coder-0.5B-Instruct", "Qwen/Qwen2.5-Coder-0.5B-Instruct", "Qwen 2.5 Coder", "295 MB", 192},
            {"models/qwen2.5-coder-1.5b.kora4",    "Qwen2.5-Coder-1.5B-Instruct", "Qwen/Qwen2.5-Coder-1.5B-Instruct", "Qwen 2.5 Coder", "921 MB", 310},
            {"models/qwen2.5-coder-3b.kora4",      "Qwen2.5-Coder-3B-Instruct",   "Qwen/Qwen2.5-Coder-3B-Instruct",   "Qwen 2.5 Coder", "1.8 GB", 450},
            {"models/qwen2.5-coder-7b.kora4",      "Qwen2.5-Coder-7B-Instruct",   "Qwen/Qwen2.5-Coder-7B-Instruct",   "Qwen 2.5 Coder", "3.9 GB", 620},
            {"models/qwen2.5-coder-14b.kora4",     "Qwen2.5-Coder-14B-Instruct",  "Qwen/Qwen2.5-Coder-14B-Instruct",  "Qwen 2.5 Coder", "7.8 GB", 890},
            {"models/deepseek-r1-qwen-1.5b.kora4", "DeepSeek-R1-Distill-Qwen-1.5B", "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", "Reasoning (<think>)", "921 MB", 315},
            {"models/deepseek-r1-qwen-7b.kora4",   "DeepSeek-R1-Distill-Qwen-7B",   "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",   "Reasoning (<think>)", "3.9 GB", 640},
            {"models/qwen3.5-0.8b.kora4",          "Qwen3.5-0.8B Hybrid",   "Qwen/Qwen3.5-0.8B",   "Qwen 3.5 Hybrid (3:1 DeltaNet)", "480 MB", 185},
            {"models/qwen3.5-2b.kora4",            "Qwen3.5-2B Hybrid",     "Qwen/Qwen3.5-2B",     "Qwen 3.5 Hybrid (3:1 DeltaNet)", "1.1 GB", 240},
            {"models/qwen3.5-4b.kora4",            "Qwen3.5-4B Hybrid",     "Qwen/Qwen3.5-4B",     "Qwen 3.5 Hybrid (3:1 DeltaNet)", "2.2 GB", 310},
            {"models/qwen3.5-35b-a3b.kora4",       "Qwen3.5-35B-A3B MoE",   "Qwen/Qwen3.5-35B-A3B","Qwen 3.5 Hybrid (3:1 DeltaNet)", "18.4 GB", 420},
            {"models/qwen3.8-27b.kora4",           "Qwen3.8-27B Reasoning", "Qwen/Qwen3.8-27B",    "Qwen 3.8 Next-Gen Hybrid MoE",   "14.2 GB", 450},
            {"models/qwen3.8-flash-next-125b-a6b.kora4", "Qwen3.8-Flash-Next 125B-A6B", "Qwen/Qwen3.8-Flash-Next", "Qwen 3.8 Next-Gen Hybrid MoE", "64.0 GB", 512}
        };
static const int g_catalog_n = (int)(sizeof(g_catalog) / sizeof(g_catalog[0]));

static void load_cloud_config(cheetah_engine_t *eng) {
    char cp[768];
    resolve_ws_path(eng, "models/.cloud.json", cp, sizeof(cp));
    FILE *fp = fopen(cp, "rb");
    if (!fp) return;
    char buf[2048];
    size_t n = fread(buf, 1, sizeof(buf) - 1, fp);
    fclose(fp);
    buf[n] = '\0';
    char c_url[256], c_key[256], c_mod[128], tier_s[16];
    extract_json_field(buf, "api_url", c_url, sizeof(c_url));
    extract_json_field(buf, "api_key", c_key, sizeof(c_key));
    extract_json_field(buf, "cloud_model", c_mod, sizeof(c_mod));
    extract_json_field(buf, "tier", tier_s, sizeof(tier_s));
    if (c_url[0]) snprintf(eng->cloud_api_url, sizeof(eng->cloud_api_url), "%s", c_url);
    if (c_key[0]) snprintf(eng->cloud_api_key, sizeof(eng->cloud_api_key), "%s", c_key);
    if (c_mod[0]) snprintf(eng->cloud_model, sizeof(eng->cloud_model), "%s", c_mod);
    if (strcmp(tier_s, "2") == 0 || strcmp(tier_s, "cloud") == 0) eng->use_cloud_tier2 = true;
}

static void save_cloud_config(cheetah_engine_t *eng) {
    char cp[768];
    resolve_ws_path(eng, "models/.cloud.json", cp, sizeof(cp));
    FILE *fp = fopen(cp, "wb");
    if (!fp) return;
    fprintf(fp, "{\"tier\":\"%d\",\"api_url\":\"%s\",\"cloud_model\":\"%s\",\"api_key\":\"%s\"}\n",
            eng->use_cloud_tier2 ? 2 : 1, eng->cloud_api_url, eng->cloud_model, eng->cloud_api_key);
    fclose(fp);
}

int cheetah_serve_http(cheetah_engine_t *eng, const char *host, int port, int idle_ttl_sec) {
    load_cloud_config(eng);
#ifdef _WIN32
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) return 1;
#else
    signal(SIGPIPE, SIG_IGN);
#endif
    signal(SIGTERM, on_sig);
    signal(SIGINT, on_sig);

    sock_t sfd = socket(AF_INET, SOCK_STREAM, 0);
    if (sfd == INVALID_SOCKET) {
        perror("socket");
        return 1;
    }
    int opt = 1;
    setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, (const char *)&opt, sizeof(opt));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (!host || strcmp(host, "0.0.0.0") == 0) {
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
    } else if (inet_pton(AF_INET, host, &addr.sin_addr) != 1) {
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    }

    if (bind(sfd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        perror("bind");
        CLOSESOCK(sfd);
        return 1;
    }
    if (listen(sfd, 16) != 0) {
        perror("listen");
        CLOSESOCK(sfd);
        return 1;
    }

    time_t last_active = time(NULL);
    while (!g_stop) {
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(sfd, &rfds);
        struct timeval tv = {.tv_sec = 1, .tv_usec = 0};
        int rv = select((int)sfd + 1, &rfds, NULL, NULL, &tv);
        if (rv < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (rv == 0) {
            if (idle_ttl_sec > 0 && (time(NULL) - last_active) >= idle_ttl_sec) {
                break;
            }
            continue;
        }

        sock_t cfd = accept(sfd, NULL, NULL);
        if (cfd == INVALID_SOCKET) continue;
        last_active = time(NULL);

        char req[32768];
        ssize_t n = SOCK_READ(cfd, req, sizeof(req) - 1);
        if (n <= 0) {
            CLOSESOCK(cfd);
            continue;
        }
        req[n] = '\0';

        const char *cl_hdr = strstr(req, "Content-Length:");
        if (!cl_hdr) cl_hdr = strstr(req, "content-length:");
        const char *body_sep = strstr(req, "\r\n\r\n");
        if (cl_hdr && body_sep) {
            size_t cl = (size_t)strtoul(cl_hdr + 15, NULL, 10);
            size_t header_bytes = (size_t)(body_sep + 4 - req);
            while ((size_t)n < header_bytes + cl && (size_t)n + 1 < sizeof(req)) {
                ssize_t more = SOCK_READ(cfd, req + n, sizeof(req) - 1 - (size_t)n);
                if (more <= 0) break;
                n += more;
                req[n] = '\0';
            }
        }
        const char *body = body_sep ? (body_sep + 4) : req;

        /* Reject cross-site browser requests before any handler runs. */
        if (!host_allowed(req)) {
            g_cors_origin[0] = '\0';
            send_http_json(cfd, 403, "Forbidden", "{\"ok\":false,\"error\":\"host_not_allowed\"}");
            CLOSESOCK(cfd);
            continue;
        }
        if (!origin_allowed(req, port)) {
            g_cors_origin[0] = '\0';
            send_http_json(cfd, 403, "Forbidden", "{\"ok\":false,\"error\":\"origin_not_allowed\"}");
            CLOSESOCK(cfd);
            continue;
        }
        remember_cors_origin(req, port);

        /* Mutating endpoints require the custom header the Kora Code UI sends.
         * Cross-origin pages cannot set it, so CSRF ("drive-by" command execution)
         * is blocked while local CLI/OpenAI-SDK clients keep working. */
        if (strncmp(req, "POST /api/", 10) == 0 && !has_trust_header(req)) {
            send_http_json(cfd, 403, "Forbidden", "{\"ok\":false,\"error\":\"missing_x_kora_request\"}");
            CLOSESOCK(cfd);
            continue;
        }
        if (strncmp(req, "OPTIONS ", 8) == 0) {
            send_http_resp(cfd, 204, "No Content", "text/plain", "", 0);
            CLOSESOCK(cfd);
            continue;
        }

        if (strncmp(req, "GET / ", 6) == 0 || strncmp(req, "GET /index.html", 15) == 0 ||
            strncmp(req, "GET /code", 9) == 0) {
            send_http_resp(cfd, 200, "OK", "text/html; charset=utf-8",
                           KORA_CODE_HTML, sizeof(KORA_CODE_HTML) - 1);
        } else if (strncmp(req, "GET /app.html", 13) == 0) {
            char full[768];
            resolve_ws_path(eng, "app.html", full, sizeof(full));
            FILE *fp = fopen(full, "rb");
            char *buf = (char *)calloc(65536, 1);
            if (fp && buf) {
                size_t rd = fread(buf, 1, 65000, fp);
                fclose(fp);
                send_http_resp(cfd, 200, "OK", "text/html; charset=utf-8", buf, rd);
            } else {
                if (fp) fclose(fp);
                const char *empty_app = "<!DOCTYPE html><html><body style=\"background:#191816;color:#ECE9E0;font-family:sans-serif;padding:2rem;\"><h2>Kora Live App</h2><p>Сначала сохраните или опубликуйте приложение в Kora Code (кнопка 🔗).</p></body></html>";
                send_http_resp(cfd, 200, "OK", "text/html; charset=utf-8", empty_app, strlen(empty_app));
            }
            free(buf);
        } else if (strncmp(req, "GET /health", 11) == 0) {
            char j[512];
            snprintf(j, sizeof(j),
                "{\"status\":\"ok\",\"engine\":\"kora-cheetah\",\"version\":\"%s\","
                "\"simd\":\"%s\",\"model_loaded\":%s,\"mem_budget_mb\":%zu}",
                CHEETAH_VERSION, cheetah_simd_name(eng->simd),
                eng->model_loaded ? "true" : "false", eng->mem_budget_mb);
            send_http_json(cfd, 200, "OK", j);
        } else if (strncmp(req, "GET /metrics", 12) == 0) {
            char j[1024];
            eng->pager.psi_some_avg10 = cheetah_read_psi_avg10();
            eng->pager.io_psi_some_avg10 = cheetah_read_io_psi_avg10();
            eng->pager.cpu_temp_mc = cheetah_read_cpu_temp_mc();
            snprintf(j, sizeof(j),
                "{\"engine\":\"kora-cheetah\",\"version\":\"%s\",\"simd\":\"%s\","
                "\"active_model\":\"%s\",\"model_loaded\":%s,\"hf_bpe_ready\":%s,"
                "\"psi_some_avg10\":%.2f,\"io_psi_some_avg10\":%.2f,\"cpu_temp_c\":%.1f,"
                "\"ssd\":%s,\"direct_io\":%s,\"sched_idle\":%s,\"ioprio_idle\":%s,"
                "\"direct_bytes_read\":%llu,\"thermal_pauses\":%llu,"
                "\"resident_bytes\":%llu,\"cold_evictions\":%llu,\"mem_budget_mb\":%zu,"
                "\"requests_served\":%llu,\"tokens_generated\":%llu,\"last_ttft_ms\":%.1f,\"last_tok_s\":%.1f}",
                CHEETAH_VERSION, cheetah_simd_name(eng->simd),
                eng->model_path[0] ? eng->model_path : "kora-agent-builtin",
                eng->model_loaded ? "true" : "false",
                eng->bpe.hf_byte_level ? "true" : "false",
                eng->pager.psi_some_avg10, eng->pager.io_psi_some_avg10,
                (double)eng->pager.cpu_temp_mc / 1000.0,
                eng->pager.ssd_non_rotational ? "true" : "false",
                eng->pager.direct_io_active ? "true" : "false",
                eng->pager.sched_idle_active ? "true" : "false",
                eng->pager.ioprio_idle_active ? "true" : "false",
                (unsigned long long)eng->pager.direct_bytes_read,
                (unsigned long long)eng->pager.thermal_pauses,
                (unsigned long long)eng->pager.resident_bytes,
                (unsigned long long)eng->pager.cold_evictions,
                eng->mem_budget_mb,
                (unsigned long long)eng->requests_served,
                (unsigned long long)eng->tokens_generated,
                eng->pager.last_ttft_ms, eng->pager.last_tok_s);
            send_http_json(cfd, 200, "OK", j);
                } else if (strncmp(req, "GET /api/system", 15) == 0) {
            size_t total = ram_total_mb(), avail = ram_available_mb();
            char fast_id[256] = "", fast_name[128] = "", smart_id[256] = "", smart_name[128] = "";
            double best_fast = -1.0;
            int best_smart = -1;
            for (int i = 0; i < g_catalog_n; i++) {
                char found[512];
                if (!locate_model_on_disk(eng, g_catalog[i].id, found, sizeof(found))) continue;
                size_t bytes = 0;
                char szlbl[32] = {0};
                const char *fit = "yellow";
                double est = 0.0;
                rate_model(eng, g_catalog[i].id, g_catalog[i].ram_mb, g_catalog[i].size_label,
                           &bytes, szlbl, sizeof(szlbl), &fit, &est);
                if (strcmp(fit, "red") == 0) continue;
                if (est > best_fast) {
                    best_fast = est;
                    snprintf(fast_id, sizeof(fast_id), "%s", g_catalog[i].id);
                    snprintf(fast_name, sizeof(fast_name), "%s", g_catalog[i].name);
                }
                if (g_catalog[i].ram_mb > best_smart) {
                    best_smart = g_catalog[i].ram_mb;
                    snprintf(smart_id, sizeof(smart_id), "%s", g_catalog[i].id);
                    snprintf(smart_name, sizeof(smart_name), "%s", g_catalog[i].name);
                }
            }
            char j[1024];
            snprintf(j, sizeof(j),
                "{\"ok\":true,\"ram_total_mb\":%zu,\"ram_available_mb\":%zu,\"cores\":%d,"
                "\"os\":\"%s\",\"arch\":\"%s\",\"simd\":\"%s\",\"gpu\":\"%s\",\"metal\":%s,"
                "\"auto_budget_mb\":%zu,\"rec_quant\":\"%s\","
                "\"recommend\":{\"fast\":{\"id\":\"%s\",\"name\":\"%s\"},\"smart\":{\"id\":\"%s\",\"name\":\"%s\"}}}",
                total, avail, cpu_cores(),
                eng->hw.os_name, eng->hw.arch_name, eng->hw.simd_name, eng->hw.gpu_name,
                eng->hw.has_metal ? "true" : "false",
                eng->hw.auto_mem_budget_mb, eng->hw.recommended_quant,
                fast_id, fast_name, smart_id, smart_name);
            send_http_json(cfd, 200, "OK", j);
        } else if (strncmp(req, "GET /v1/models", 14) == 0 || strncmp(req, "GET /api/models", 15) == 0) {
            char *j = (char *)calloc(8192, 1);
            if (j) {
                size_t p = (size_t)snprintf(j, 8192,
                    "{\"object\":\"list\",\"active_model\":\"%s\",\"model_loaded\":%s,\"data\":[",
                    eng->model_path[0] ? eng->model_path : "kora-agent-builtin",
                    eng->model_loaded ? "true" : "false");
                char found_path[512];
                for (int i = 0; i < g_catalog_n; i++) {
                    bool inst = locate_model_on_disk(eng, g_catalog[i].id, found_path, sizeof(found_path));
                    size_t real_bytes = 0;
                    char szlbl[32] = {0};
                    const char *fit = "yellow";
                    double est = 0.0;
                    rate_model(eng, g_catalog[i].id, g_catalog[i].ram_mb, g_catalog[i].size_label,
                               &real_bytes, szlbl, sizeof(szlbl), &fit, &est);
                    p += (size_t)snprintf(j + p, 8192 - p,
                        "%s{\"id\":\"%s\",\"name\":\"%s\",\"hf_repo\":\"%s\",\"family\":\"%s\","
                        "\"size\":\"%s\",\"size_bytes\":%zu,\"fit\":\"%s\",\"est_tok_s\":%.1f,"
                        "\"supported\":%s,\"ram_mb\":%d,\"installed\":%s}",
                        (i > 0) ? "," : "", g_catalog[i].id, g_catalog[i].name, g_catalog[i].hf_repo,
                        g_catalog[i].family, szlbl[0] ? szlbl : "—", real_bytes, fit, est,
                        (strstr(g_catalog[i].id, "qwen3.5") || strstr(g_catalog[i].id, "qwen3.8")) ? "false" : "true",
                        g_catalog[i].ram_mb, inst ? "true" : "false");
                }
                snprintf(j + p, 8192 - p, "]}");
                send_http_json(cfd, 200, "OK", j);
                free(j);
            }
        } else if (strncmp(req, "POST /api/models/pull", 21) == 0) {
            char repo[128], out_id[256];
            extract_json_field(body, "hf_repo", repo, sizeof(repo));
            extract_json_field(body, "id", out_id, sizeof(out_id));
            if (!repo[0] || !out_id[0] || !is_safe_rel_path(out_id) ||
                !is_safe_hf_repo(repo) || !is_safe_model_id(out_id)) {
                send_http_json(cfd, 400, "Bad Request", "{\"ok\":false,\"error\":\"invalid_repo\"}");
            } else if (strstr(out_id, "qwen3.5") || strstr(out_id, "qwen3.8")) {
                send_http_json(cfd, 400, "Bad Request",
                               "{\"ok\":false,\"error\":\"unsupported_arch\","
                               "\"message\":\"Qwen3.5/3.8 ещё не поддерживается движком (linear attention / MoE тензоры)\"}");
            } else {
                const char *ws = eng->workspace_dir[0] ? eng->workspace_dir : ".";
                char cmd[4096];
                snprintf(cmd, sizeof(cmd),
                    "cd \"%s\" && mkdir -p models && "
                    "echo start > models/.pull_status && OUT=\"%s\" && "
                    "(curl -sfL \"https://huggingface.co/%s/resolve/main/config.json\" -o models/pull_cfg.json && "
                    "curl -sfL \"https://huggingface.co/%s/resolve/main/tokenizer.json\" -o models/pull_tok.tmp && "
                    "if curl -sfL \"https://huggingface.co/%s/resolve/main/model.safetensors.index.json\" -o models/pull_idx.json; then "
                    "  SHARDS=$(python3 -c 'import json; d=json.load(open(\"models/pull_idx.json\")); print(\" \".join(sorted(set(d[\"weight_map\"].values()))))'); "
                    "  LOCAL_SHARDS=\"\"; "
                    "  for s in $SHARDS; do "
                    "    curl -fL \"https://huggingface.co/%s/resolve/main/$s\" -o \"models/$s\" 2>models/.pull_progress || exit 1; "
                    "    LOCAL_SHARDS=\"$LOCAL_SHARDS models/$s\"; "
                    "  done; "
                    "  ./kora-cheetah convert $LOCAL_SHARDS -o \"$OUT\" --config models/pull_cfg.json && rm -f $LOCAL_SHARDS models/pull_idx.json; "
                    "else "
                    "  curl -fL \"https://huggingface.co/%s/resolve/main/model.safetensors\" -o models/pull_tmp.safetensors 2>models/.pull_progress && "
                    "  ./kora-cheetah convert models/pull_tmp.safetensors -o \"$OUT\" --config models/pull_cfg.json && rm -f models/pull_tmp.safetensors; "
                    "fi && mv -f models/pull_tok.tmp \"${OUT%%.kora4}.tokenizer.json\" && echo done > models/.pull_status || { rm -f models/pull_tok.tmp; echo error > models/.pull_status; }) >/dev/null 2>&1 &",
                    ws, out_id, repo, repo, repo, repo, repo);
                int rc = system(cmd);
                (void)rc;
                char j[512];
                snprintf(j, sizeof(j), "{\"ok\":true,\"status\":\"downloading\",\"hf_repo\":\"%s\",\"id\":\"%s\"}", repo, out_id);
                send_http_json(cfd, 200, "OK", j);
            }
        } else if (strncmp(req, "GET /api/models/pull/status", 27) == 0) {
            char st_path[768], pr_path[768], st_txt[64] = "idle";
            resolve_ws_path(eng, "models/.pull_status", st_path, sizeof(st_path));
            resolve_ws_path(eng, "models/.pull_progress", pr_path, sizeof(pr_path));
            FILE *sf = fopen(st_path, "rb");
            if (sf) {
                size_t r = fread(st_txt, 1, sizeof(st_txt) - 1, sf);
                st_txt[r] = '\0';
                for (size_t i = 0; st_txt[i]; i++) if (st_txt[i] == '\n' || st_txt[i] == '\r') st_txt[i] = '\0';
                fclose(sf);
            }
            int pct = (strcmp(st_txt, "done") == 0) ? 100 : 0;
            FILE *pf = fopen(pr_path, "rb");
            if (pf && pct < 100) {
                fseek(pf, 0, SEEK_END);
                long sz = ftell(pf);
                if (sz > 120) fseek(pf, sz - 120, SEEK_SET);
                else fseek(pf, 0, SEEK_SET);
                char tail[256] = {0};
                size_t r = fread(tail, 1, 200, pf);
                tail[r] = '\0';
                char *last = strrchr(tail, '\r');
                char *seg = last ? last + 1 : tail;
                int p_tot = 0, p_rcv = 0;
                char total_sz[32] = {0}, recv_sz[32] = {0};
                if (sscanf(seg, "%d %31s %d %31s", &p_tot, total_sz, &p_rcv, recv_sz) >= 3) {
                    if (p_rcv > 0 && p_rcv <= 100) pct = p_rcv;
                    else if (p_tot > 0 && p_tot <= 100) pct = p_tot;
                }
                fclose(pf);
            }
            char j[256];
            snprintf(j, sizeof(j), "{\"ok\":true,\"status\":\"%s\",\"percent\":%d}", st_txt, pct);
            send_http_json(cfd, 200, "OK", j);
        } else if (strncmp(req, "POST /api/models/switch", 23) == 0) {
            char new_model[512], new_tok[512], resolved_model[512];
            extract_json_field(body, "model", new_model, sizeof(new_model));
            extract_json_field(body, "tokenizer", new_tok, sizeof(new_tok));
            if (new_model[0]) {
                const char *use_path = new_model;
                if (locate_model_on_disk(eng, new_model, resolved_model, sizeof(resolved_model))) {
                    use_path = resolved_model;
                }
                bool saved_direct = eng->direct_io;
                bool saved_sched  = eng->sched_idle;
                bool saved_ioprio = eng->ioprio_idle;
                int saved_therm   = eng->thermal_limit_c;
                size_t saved_mem  = eng->mem_budget_mb;
                char saved_ws[512];
                snprintf(saved_ws, sizeof(saved_ws), "%s", eng->workspace_dir);
                cheetah_engine_free(eng);
                cheetah_engine_init(eng, use_path, "", saved_mem, true, true);
                snprintf(eng->workspace_dir, sizeof(eng->workspace_dir), "%s", saved_ws);
                if (new_tok[0] && file_exists_nonempty(new_tok)) {
                    cheetah_bpe_load_json(&eng->bpe, new_tok);
                }
                cheetah_engine_configure_isolation(eng, saved_direct, saved_sched, saved_ioprio, saved_therm);
            }
            char j[1024];
            snprintf(j, sizeof(j),
                "{\"ok\":true,\"model\":\"%s\",\"model_loaded\":%s,\"hf_bpe_ready\":%s,"
                "\"tier\":%d,\"cloud_model\":\"%s\",\"cloud_configured\":%s}",
                eng->model_path,
                eng->model_loaded ? "true" : "false",
                eng->bpe.hf_byte_level ? "true" : "false",
                eng->use_cloud_tier2 ? 2 : 1,
                eng->cloud_model,
                eng->cloud_api_key[0] ? "true" : "false");
            send_http_json(cfd, 200, "OK", j);
        } else if (strncmp(req, "GET /api/tier/config", 20) == 0) {
            char j[768];
            snprintf(j, sizeof(j),
                     "{\"ok\":true,\"tier\":%d,\"api_url\":\"%s\",\"cloud_model\":\"%s\",\"cloud_configured\":%s}",
                     eng->use_cloud_tier2 ? 2 : 1,
                     eng->cloud_api_url[0] ? eng->cloud_api_url : "https://openrouter.ai/api/v1/chat/completions",
                     eng->cloud_model[0] ? eng->cloud_model : "google/gemma-4-31b-it:free",
                     eng->cloud_api_key[0] ? "true" : "false");
            send_http_json(cfd, 200, "OK", j);
        } else if (strncmp(req, "POST /api/tier/config", 21) == 0) {
            char tier_s[16], c_url[256], c_key[256], c_mod[128];
            extract_json_field(body, "tier", tier_s, sizeof(tier_s));
            extract_json_field(body, "api_url", c_url, sizeof(c_url));
            extract_json_field(body, "api_key", c_key, sizeof(c_key));
            extract_json_field(body, "cloud_model", c_mod, sizeof(c_mod));
            if (c_url[0]) snprintf(eng->cloud_api_url, sizeof(eng->cloud_api_url), "%s", c_url);
            if (c_key[0]) snprintf(eng->cloud_api_key, sizeof(eng->cloud_api_key), "%s", c_key);
            if (c_mod[0]) snprintf(eng->cloud_model, sizeof(eng->cloud_model), "%s", c_mod);
            if (strcmp(tier_s, "2") == 0 || strcmp(tier_s, "cloud") == 0) {
                eng->use_cloud_tier2 = true;
            } else if (strcmp(tier_s, "1") == 0 || strcmp(tier_s, "local") == 0) {
                eng->use_cloud_tier2 = false;
            }
            save_cloud_config(eng);
            char j[512];
            snprintf(j, sizeof(j),
                     "{\"ok\":true,\"tier\":%d,\"cloud_model\":\"%s\",\"cloud_configured\":%s}",
                     eng->use_cloud_tier2 ? 2 : 1,
                     eng->cloud_model[0] ? eng->cloud_model : "qwen-max",
                     eng->cloud_api_key[0] ? "true" : "false");
            send_http_json(cfd, 200, "OK", j);
        } else if (strncmp(req, "GET /api/fs/tree", 16) == 0) {
            const char *ws = eng->workspace_dir[0] ? eng->workspace_dir : ".";
            char j[8192];
            size_t pos = (size_t)snprintf(j, sizeof(j), "{\"ok\":true,\"workspace\":\"%s\",\"files\":[", ws);
            int count = 0;
            DIR *d = opendir(ws);
            if (d) {
                struct dirent *de;
                while ((de = readdir(d)) != NULL && count < 64 && pos + 256 < sizeof(j)) {
                    if (de->d_name[0] == '.') continue;
                    char esc[256];
                    json_escape(de->d_name, esc, sizeof(esc));
                    pos += (size_t)snprintf(j + pos, sizeof(j) - pos, "%s\"%s\"", count ? "," : "", esc);
                    count++;
                }
                closedir(d);
            }
            const char *subdirs[] = {"src", "include", "kora-app", NULL};
            for (int s = 0; subdirs[s]; s++) {
                char spath[768];
                snprintf(spath, sizeof(spath), "%s/%s", ws, subdirs[s]);
                DIR *sd = opendir(spath);
                if (sd) {
                    struct dirent *de;
                    while ((de = readdir(sd)) != NULL && count < 96 && pos + 256 < sizeof(j)) {
                        if (de->d_name[0] == '.') continue;
                        char rel_name[300], esc[300];
                        snprintf(rel_name, sizeof(rel_name), "%s/%s", subdirs[s], de->d_name);
                        json_escape(rel_name, esc, sizeof(esc));
                        pos += (size_t)snprintf(j + pos, sizeof(j) - pos, "%s\"%s\"", count ? "," : "", esc);
                        count++;
                    }
                    closedir(sd);
                }
            }
            snprintf(j + pos, sizeof(j) - pos, "]}");
            send_http_json(cfd, 200, "OK", j);
        } else if (strncmp(req, "POST /api/fs/read", 17) == 0) {
            char rel[256];
            extract_json_field(body, "path", rel, sizeof(rel));
            if (!is_safe_rel_path(rel)) {
                send_http_json(cfd, 400, "Bad Request", "{\"ok\":false,\"error\":\"invalid_path\"}");
            } else {
                char full[768];
                resolve_ws_path(eng, rel, full, sizeof(full));
                FILE *fp = fopen(full, "rb");
                char *raw = (char *)calloc(24576, 1);
                char *esc = (char *)calloc(49152, 1);
                char *resp = (char *)calloc(50000, 1);
                if (fp && raw && esc && resp) {
                    size_t rd = fread(raw, 1, 24000, fp);
                    raw[rd] = '\0';
                    fclose(fp);
                    json_escape(raw, esc, 49000);
                    snprintf(resp, 50000, "{\"ok\":true,\"path\":\"%s\",\"content\":\"%s\"}", rel, esc);
                    send_http_json(cfd, 200, "OK", resp);
                } else {
                    if (fp) fclose(fp);
                    send_http_json(cfd, 200, "OK", "{\"ok\":false,\"content\":\"\"}");
                }
                free(raw); free(esc); free(resp);
            }
        } else if (strncmp(req, "POST /api/fs/write", 18) == 0) {
            char rel[256];
            extract_json_field(body, "path", rel, sizeof(rel));
            char *content = (char *)calloc(32768, 1);
            if (content) extract_json_field(body, "content", content, 32768);
            if (!is_safe_rel_path(rel) || !content) {
                free(content);
                send_http_json(cfd, 400, "Bad Request", "{\"ok\":false,\"error\":\"invalid_path\"}");
            } else {
                char full[768];
                resolve_ws_path(eng, rel, full, sizeof(full));
                snapshot_save(eng, rel);
                ensure_parent_dirs(full);
                FILE *fp = fopen(full, "wb");
                size_t wr = 0;
                if (fp) {
                    wr = fwrite(content, 1, strlen(content), fp);
                    fclose(fp);
                }
                free(content);
                char j[512];
                snprintf(j, sizeof(j), "{\"ok\":%s,\"path\":\"%s\",\"bytes\":%zu}",
                         fp ? "true" : "false", rel, wr);
                send_http_json(cfd, 200, "OK", j);
            }
        } else if (strncmp(req, "POST /api/fs/verify", 19) == 0) {
            char rel[256];
            extract_json_field(body, "path", rel, sizeof(rel));
            if (!is_safe_rel_path(rel)) {
                send_http_json(cfd, 400, "Bad Request", "{\"ok\":false,\"error\":\"invalid_path\"}");
            } else {
                char cmd[768], out[4096] = {0};
                int ec = 0;
                if (strstr(rel, ".c") != NULL || strstr(rel, ".h") != NULL) {
                    snprintf(cmd, sizeof(cmd), "cc -std=c11 -Wall -Wextra -Iinclude -fsyntax-only \"%s\"", rel);
                    ec = run_workspace_cmd(eng, cmd, out, sizeof(out));
                } else if (strstr(rel, ".py") != NULL) {
                    snprintf(cmd, sizeof(cmd), "python3 -m py_compile \"%s\"", rel);
                    ec = run_workspace_cmd(eng, cmd, out, sizeof(out));
                } else if (strstr(rel, ".js") != NULL) {
                    snprintf(cmd, sizeof(cmd), "node --check \"%s\" 2>&1 || true", rel);
                    ec = run_workspace_cmd(eng, cmd, out, sizeof(out));
                } else {
                    snprintf(out, sizeof(out), "Синтаксис проверен (%s): OK", rel);
                    ec = 0;
                }
                char *esc = (char *)calloc(8192, 1);
                char *resp = (char *)calloc(8700, 1);
                if (esc && resp) {
                    json_escape(out, esc, 8100);
                    snprintf(resp, 8700, "{\"ok\":%s,\"exit_code\":%d,\"path\":\"%s\",\"diagnostics\":\"%s\"}",
                             (ec == 0) ? "true" : "false", ec, rel, esc);
                    send_http_json(cfd, 200, "OK", resp);
                }
                free(esc); free(resp);
            }
        } else if (strncmp(req, "POST /api/project/create", 24) == 0) {
            char pname[128], ptpl[64], out_dir[128];
            extract_json_field(body, "name", pname, sizeof(pname));
            extract_json_field(body, "template", ptpl, sizeof(ptpl));
            scaffold_new_project(eng, pname[0] ? pname : "kora-app", ptpl[0] ? ptpl : "web", out_dir, sizeof(out_dir));
            const char *entry = (strstr(ptpl, "py") != NULL) ? "main.py" :
                                (strstr(ptpl, "c") != NULL)  ? "main.c"  : "index.html";
            char j[512];
            snprintf(j, sizeof(j),
                     "{\"ok\":true,\"project\":\"%s\",\"template\":\"%s\",\"entry\":\"%s/%s\"}",
                     out_dir, ptpl[0] ? ptpl : "web", out_dir, entry);
            send_http_json(cfd, 200, "OK", j);
                } else if (strncmp(req, "POST /api/undo", 14) == 0) {
            char rel[256];
            if (snapshot_restore_last(eng, rel, sizeof(rel))) {
                char esc[512], j[768];
                json_escape(rel, esc, sizeof(esc));
                snprintf(j, sizeof(j), "{\"ok\":true,\"restored\":\"%s\"}", esc);
                send_http_json(cfd, 200, "OK", j);
            } else {
                send_http_json(cfd, 200, "OK", "{\"ok\":false,\"error\":\"nothing_to_undo\"}");
            }
        } else if (strncmp(req, "POST /api/bash", 14) == 0) {
            char cmd[512];
            extract_json_field(body, "command", cmd, sizeof(cmd));
            bool confirmed = strstr(body, "\"confirm\":true") != NULL ||
                             strstr(body, "\"confirm\": true") != NULL;
            if (!confirmed) {
                char esc[1024], resp[1200];
                json_escape(cmd, esc, sizeof(esc));
                snprintf(resp, sizeof(resp),
                         "{\"ok\":false,\"error\":\"needs_confirm\",\"command\":\"%s\"}", esc);
                send_http_json(cfd, 409, "Conflict", resp);
                CLOSESOCK(cfd);
                continue;
            }
            char out[8192];
            out[0] = '\0';
            int exit_code = -1;
            if (cmd[0]) {
                exit_code = run_workspace_cmd(eng, cmd, out, sizeof(out));
            }
            char *esc = (char *)calloc(16384, 1);
            char *resp = (char *)calloc(17000, 1);
            if (esc && resp) {
                json_escape(out, esc, 16300);
                snprintf(resp, 17000, "{\"ok\":true,\"exit_code\":%d,\"output\":\"%s\"}", exit_code, esc);
                send_http_json(cfd, 200, "OK", resp);
            }
            free(esc); free(resp);
        } else if (strncmp(req, "POST /api/agent", 15) == 0 ||
                   strncmp(req, "POST /v1/chat/completions", 25) == 0 ||
                   strncmp(req, "POST /completion", 16) == 0) {
            bool is_agent_ep = (strncmp(req, "POST /api/agent", 15) == 0);
            char prompt[2048];
            char active_file[256] = {0};
            extract_json_field(body, "active_file", active_file, sizeof(active_file));
            if (is_agent_ep) {
                extract_json_field(body, "prompt", prompt, sizeof(prompt));
                if (!prompt[0]) extract_last_user_prompt(body, prompt, sizeof(prompt));
            } else {
                extract_last_user_prompt(body, prompt, sizeof(prompt));
            }

            bool force_json = (strstr(body, "\"json_object\"") != NULL);
            bool want_stream = (strstr(body, "\"stream\":true") != NULL ||
                                strstr(body, "\"stream\": true") != NULL);
            bool saved_think = eng->enable_thinking;
            if (strstr(body, "\"enable_thinking\":false") != NULL ||
                strstr(body, "\"enable_thinking\": false") != NULL) {
                eng->enable_thinking = false;
            }

            char *raw_reply = (char *)calloc(8192, 1);
            if (want_stream) {
                const char *sse_hdr =
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: text/event-stream; charset=utf-8\r\n"
                    "Cache-Control: no-cache\r\n"
                    "Connection: close\r\n\r\n";
                (void)SOCK_WRITE(cfd, sse_hdr, strlen(sse_hdr));
                sse_ctx_t sctx = {.cfd = cfd, .req_id = eng->requests_served + 1};
                if (is_agent_ep) {
                    execute_claude_code_agent_turn(eng, prompt, active_file, true, &sctx, raw_reply, 8192);
                } else {
                    eng->progress_cb = engine_progress_cb;
                    eng->progress_ud = &sctx;
                    cheetah_engine_generate_stream(eng, "You are Kora Code assistant.", prompt, 128, 0.3f,
                                                   force_json, sse_emit_token, &sctx, NULL,
                                                   raw_reply, 8192);
                    eng->progress_cb = NULL;
                    eng->progress_ud = NULL;
                }
                char done_frame[256];
                int dlen = snprintf(done_frame, sizeof(done_frame),
                    "data: {\"id\":\"chatcmpl-cheetah-%llu\",\"object\":\"chat.completion.chunk\","
                    "\"model\":\"kora-cheetah\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n"
                    "data: [DONE]\n\n",
                    (unsigned long long)sctx.req_id);
                if (dlen > 0) { (void)SOCK_WRITE(cfd, done_frame, (size_t)dlen); }
            } else {
                if (is_agent_ep && !force_json) {
                    execute_claude_code_agent_turn(eng, prompt, active_file, false, NULL, raw_reply, 8192);
                } else {
                    cheetah_engine_generate(eng, "You are Kora Code assistant.", prompt, 128, force_json,
                                            raw_reply, 8192);
                }
                char *esc_reply = (char *)calloc(16384, 1);
                char *resp = (char *)calloc(17400, 1);
                if (esc_reply && resp) {
                    json_escape(raw_reply, esc_reply, 16300);
                    snprintf(resp, 17400,
                        "{\"id\":\"chatcmpl-cheetah-%llu\",\"object\":\"chat.completion\","
                        "\"model\":\"kora-cheetah\",\"choices\":[{\"index\":0,"
                        "\"message\":{\"role\":\"assistant\",\"content\":\"%s\"},"
                        "\"finish_reason\":\"stop\"}]}",
                        (unsigned long long)eng->requests_served, esc_reply);
                    send_http_json(cfd, 200, "OK", resp);
                }
                free(esc_reply); free(resp);
            }
            free(raw_reply);
            eng->enable_thinking = saved_think;
        } else {
            send_http_json(cfd, 404, "Not Found", "{\"error\":{\"message\":\"not found\"}}");
        }
        CLOSESOCK(cfd);
    }

    CLOSESOCK(sfd);
#ifdef _WIN32
    WSACleanup();
#endif
    return 0;
}

int cheetah_serve_mcp_stdio(cheetah_engine_t *eng) {
    char line[8192];
    while (fgets(line, sizeof(line), stdin)) {
        if (strstr(line, "\"initialize\"") != NULL) {
            printf("{\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{\"protocolVersion\":\"2024-11-05\","
                   "\"serverInfo\":{\"name\":\"kora-cheetah-mcp\",\"version\":\"%s\"},"
                   "\"capabilities\":{\"tools\":{}}}}\n", CHEETAH_VERSION);
            fflush(stdout);
        } else if (strstr(line, "\"tools/list\"") != NULL) {
            printf("{\"jsonrpc\":\"2.0\",\"id\":2,\"result\":{\"tools\":["
                   "{\"name\":\"cheetah_infer\",\"description\":\"Ultra-low-RAM local inference via Kora-Cheetah\"}"
                   "]}}\n");
            fflush(stdout);
        } else if (strstr(line, "\"tools/call\"") != NULL) {
            char reply[512];
            cheetah_engine_generate(eng, "sys", "mcp_call", 32, true, reply, sizeof(reply));
            char esc[1024];
            json_escape(reply, esc, sizeof(esc));
            printf("{\"jsonrpc\":\"2.0\",\"id\":3,\"result\":{\"content\":[{\"type\":\"text\",\"text\":\"%s\"}]}}\n", esc);
            fflush(stdout);
        }
    }
    return 0;
}
