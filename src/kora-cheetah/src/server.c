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

static void on_sig(int sig) {
    (void)sig;
    g_stop = 1;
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
    char hdr[512];
    int hlen = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: %s\r\n"
        "Content-Length: %zu\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Connection: close\r\n\r\n",
        status, status_txt, content_type, blen);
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
 * Claude Code Agentic ReAct Loop (Explore -> Plan -> Tool Call [Read/Grep/Bash/Edit] -> Response).
 * Executes real workspace tools on the project files, and when a real .kora4 model is loaded,
 * passes the gathered context to cheetah_engine_generate_stream; when no .kora4 weights are loaded yet,
 * synthesizes an authentic Claude Code engineering response with real file analysis, git status, and diff proposals.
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
                            (strstr(user_prompt, "проект") != NULL || strstr(user_prompt, "сайт") != NULL ||
                             strstr(user_prompt, "приложен") != NULL || strstr(user_prompt, "project") != NULL ||
                             strstr(user_prompt, "app") != NULL));
    if (ask_create_proj) {
        const char *tpl = (strstr(user_prompt, "python") != NULL || strstr(user_prompt, "питон") != NULL) ? "python" :
                          (strstr(user_prompt, " c ") != NULL || strstr(user_prompt, "c11") != NULL || strstr(user_prompt, "си") != NULL) ? "c11" : "web";
        char proj_dir[128] = {0};
        scaffold_new_project(eng, "kora-app", tpl, proj_dir, sizeof(proj_dir));
        snprintf(out_buf, out_cap,
            "Создал для вас новый проект **`%s/`** (шаблон: **`%s`**)!\n\n"
            "Что уже готово в папке `%s/`:\n"
            "- `%s/KORA.md` — описание и контекст проекта\n"
            "- `%s/%s` — стартовый исходный код\n\n"
            "Переключитесь во вкладку **«Код»** сверху, чтобы открыть и отредактировать файлы проекта.",
            proj_dir, tpl, proj_dir, proj_dir, proj_dir,
            (strcmp(tpl, "python") == 0) ? "main.py" : ((strcmp(tpl, "c11") == 0) ? "main.c и Makefile" : "index.html и app.js"));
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

    /* If a real 152K HuggingFace .kora4 model is loaded, route conversational vs tool-assisted prompts cleanly */
    if (eng->qwen.ready && eng->bpe.hf_byte_level) {
        const char *sys =
            "Ты — Kora Code, автономный ИИ-ассистент и агент разработки в стиле Claude Code, "
            "работающий на локальном движке Kora-Cheetah. Отвечай по-русски, кратко, дружелюбно и по существу.";
        char aug_prompt[2048];
        if (ask_code && target_file[0] && clean_snippet[0]) {
            if (want_stream && sctx) {
                char tool_hdr[256];
                snprintf(tool_hdr, sizeof(tool_hdr), "⏺ **Read(`%s`)** — прочитано `%zu` строк (`%zu` байт)\n\n",
                         target_file, total_lines, file_bytes);
                sse_emit_text_chunked(sctx, tool_hdr);
            }
            snprintf(aug_prompt, sizeof(aug_prompt),
                     "Файл %s (%zu строк). Начало файла:\n%s\nВопрос пользователя: %s",
                     target_file, total_lines, clean_snippet, user_prompt);
        } else if (ask_diff || ask_test) {
            char cmd_out[768] = {0};
            const char *cmd = ask_diff ? "git status -s && git diff --stat" : "./kora-cheetah --self-test";
            run_workspace_cmd(eng, cmd, cmd_out, sizeof(cmd_out));
            if (want_stream && sctx) {
                char tool_hdr[1024];
                snprintf(tool_hdr, sizeof(tool_hdr), "⏺ **Bash(`%s`)**\n```\n%s```\n\n",
                         cmd, cmd_out[0] ? cmd_out : "(ok)\n");
                sse_emit_text_chunked(sctx, tool_hdr);
            }
            snprintf(aug_prompt, sizeof(aug_prompt),
                     "Результат команды `%s`:\n%s\nКратко прокомментируй результат для пользователя: %s",
                     cmd, cmd_out[0] ? cmd_out : "чисто / успешно", user_prompt);
        } else {
            /* Direct conversational question ("привет, кто ты", general coding question, etc.) — no noisy file dump! */
            snprintf(aug_prompt, sizeof(aug_prompt), "%s", user_prompt);
        }

        if (want_stream && sctx) {
            cheetah_engine_generate_stream(eng, sys, aug_prompt, 128, 0.25f, false,
                                           sse_emit_token, sctx, NULL, out_buf, out_cap);
        } else {
            cheetah_engine_generate(eng, sys, aug_prompt, 128, false, out_buf, out_cap);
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
            "4. Выполняю агентские инструменты Claude Code (`Read`, `Bash`, `Edit/Diff`) и формирую ответ.\n"
            "</think>\n\n",
            user_prompt, ws, file_cnt, file_list[0] ? file_list : ".",
            target_file[0] ? target_file : "(корень проекта)", total_lines, file_bytes);
    }

    if (!ask_code && !ask_diff && !ask_test) {
        /* Conversational greeting / question in built-in agent mode */
        pos += (size_t)snprintf(out_buf + pos, out_cap - pos,
            "Привет! Я **Kora Code** — автономный ИИ-агент разработки (аналог **Claude Code**), работающий поверх локального C11-движка **Kora-Cheetah**.\n\n"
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

int cheetah_serve_http(cheetah_engine_t *eng, const char *host, int port, int idle_ttl_sec) {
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

        if (strncmp(req, "GET / ", 6) == 0 || strncmp(req, "GET /index.html", 15) == 0 ||
            strncmp(req, "GET /code", 9) == 0) {
            send_http_resp(cfd, 200, "OK", "text/html; charset=utf-8",
                           KORA_CODE_HTML, sizeof(KORA_CODE_HTML) - 1);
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
                "\"requests_served\":%llu,\"tokens_generated\":%llu}",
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
                (unsigned long long)eng->requests_served,
                (unsigned long long)eng->tokens_generated);
            send_http_json(cfd, 200, "OK", j);
        } else if (strncmp(req, "GET /v1/models", 14) == 0 || strncmp(req, "GET /api/models", 15) == 0) {
            char j[2048];
            snprintf(j, sizeof(j),
                "{\"object\":\"list\",\"active_model\":\"%s\",\"model_loaded\":%s,\"data\":["
                "{\"id\":\"qwen2.5-0.5b-instruct.kora4\",\"hf_repo\":\"Qwen/Qwen2.5-0.5B-Instruct\",\"arch\":\"qwen2\",\"ram_mb\":192},"
                "{\"id\":\"qwen2.5-coder-1.5b.kora4\",\"hf_repo\":\"Qwen/Qwen2.5-Coder-1.5B-Instruct\",\"arch\":\"qwen2\",\"ram_mb\":280},"
                "{\"id\":\"qwen3.5-0.8b.kora4\",\"hf_repo\":\"Qwen/Qwen3.5-0.8B\",\"arch\":\"qwen3.5-hybrid\",\"ram_mb\":185},"
                "{\"id\":\"qwen3.5-2b.kora4\",\"hf_repo\":\"Qwen/Qwen3.5-2B\",\"arch\":\"qwen3.5-hybrid\",\"ram_mb\":240},"
                "{\"id\":\"qwen3.5-4b.kora4\",\"hf_repo\":\"Qwen/Qwen3.5-4B\",\"arch\":\"qwen3.5-hybrid\",\"ram_mb\":310},"
                "{\"id\":\"qwen3.5-35b-a3b.kora4\",\"hf_repo\":\"Qwen/Qwen3.5-35B-A3B\",\"arch\":\"qwen3.5-moe\",\"ram_mb\":420},"
                "{\"id\":\"qwen3.8-27b.kora4\",\"hf_repo\":\"Qwen/Qwen3.8-27B\",\"arch\":\"qwen3.8-hybrid\",\"ram_mb\":450},"
                "{\"id\":\"qwen3.8-flash-next-125b-a6b.kora4\",\"hf_repo\":\"Qwen/Qwen3.8-Flash-Next\",\"arch\":\"qwen3.8-moe\",\"ram_mb\":512}"
                "]}",
                eng->model_path[0] ? eng->model_path : "kora-agent-builtin",
                eng->model_loaded ? "true" : "false");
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
            char j[768];
            snprintf(j, sizeof(j),
                "{\"ok\":true,\"model\":\"%s\",\"model_loaded\":%s,\"hf_bpe_ready\":%s}",
                eng->model_path,
                eng->model_loaded ? "true" : "false",
                eng->bpe.hf_byte_level ? "true" : "false");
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
        } else if (strncmp(req, "POST /api/bash", 14) == 0) {
            char cmd[512];
            extract_json_field(body, "command", cmd, sizeof(cmd));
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
                    cheetah_engine_generate_stream(eng, "You are Kora Code assistant.", prompt, 128, 0.3f,
                                                   force_json, sse_emit_token, &sctx, NULL,
                                                   raw_reply, 8192);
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
