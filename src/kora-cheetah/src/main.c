#define _DEFAULT_SOURCE
#include "cheetah.h"
#include "compat.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef _WIN32
#include <sys/resource.h>
#else
#include <psapi.h>
#endif

static void usage(const char *prog) {
    fprintf(stderr,
        "Kora-Cheetah %s — Zero-Side-Effect Qwen 2.5 / 3.5-3.8 Hybrid C11 Inference Engine & Kora Code Browser IDE\n"
        "Usage:\n"
        "  %s --self-test\n"
        "  %s code [-m MODEL] [--port 8088] [--dir WORKSPACE] [--no-browser]\n"
        "  %s convert <shard1.safetensors> [shard2...] -o <model.kora4> [--config config.json]\n"
        "  %s run -m <model.kora4> [--tokenizer tokenizer.json] -p \"Prompt\" [-n 64] [-t threads] [--temp 0.2]\n"
        "  %s --mcp [-m MODEL]\n"
        "  %s [serve] -m MODEL [--tokenizer tokenizer.json] [--host 127.0.0.1] [--port 8088] [-t threads]\n"
        "     [--mem-budget-mb 160] [--direct-io] [--sched-idle] [--ioprio-idle] [--thermal-limit 78] [--no-think]\n",
        CHEETAH_VERSION, prog, prog, prog, prog, prog, prog);
}

static double now_ms(void) {
    return cheetah_monotonic_ms();
}

static double peak_rss_mb(void) {
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        return (double)pmc.PeakWorkingSetSize / (1024.0 * 1024.0);
    }
    return 0.0;
#else
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) != 0) return 0.0;
#if defined(__APPLE__)
    return (double)ru.ru_maxrss / (1024.0 * 1024.0);
#else
    return (double)ru.ru_maxrss / 1024.0;
#endif
#endif
}

static void launch_browser_url(const char *url) {
    char cmd[512];
#if defined(_WIN32)
    snprintf(cmd, sizeof(cmd), "cmd /c start \"\" \"%s\" >NUL 2>&1", url);
#elif defined(__APPLE__)
    snprintf(cmd, sizeof(cmd), "open \"%s\" >/dev/null 2>&1 &", url);
#else
    snprintf(cmd, sizeof(cmd), "xdg-open \"%s\" >/dev/null 2>&1 &", url);
#endif
    int rc = system(cmd);
    (void)rc;
}

static void stdout_stream_cb(const char *piece, void *userdata) {
    (void)userdata;
    fputs(piece, stdout);
    fflush(stdout);
}

static int cmd_convert(int argc, char **argv) {
    const char *shards[64];
    int n_shards = 0;
    const char *out_path = NULL;
    const char *cfg_json_path = NULL;
    kora4_header_t meta;
    memset(&meta, 0, sizeof(meta));
    meta.n_layers = 28;
    meta.hidden_dim = 2048;
    meta.ffn_dim = 5632;
    meta.n_heads = 16;
    meta.n_kv_heads = 2;
    meta.vocab_size = 151936;
    meta.arch_gen = 38;
    meta.full_attn_interval = 4;
    meta.arch_flags = QWEN_FLAG_QK_NORM | QWEN_FLAG_ZERO_CENTER_NORM | QWEN_FLAG_SHARED_EXPERT | QWEN_FLAG_MTP;
    meta.mtp_heads = 1;
    meta.rms_eps = 1e-6f;
    meta.rope_theta = 1000000.0f;

    for (int i = 2; i < argc; i++) {
        if ((strcmp(argv[i], "-o") == 0 || strcmp(argv[i], "--output") == 0) && i + 1 < argc) {
            out_path = argv[++i];
        } else if (strcmp(argv[i], "--config") == 0 && i + 1 < argc) {
            cfg_json_path = argv[++i];
        } else if (strcmp(argv[i], "--arch") == 0 && i + 1 < argc) {
            const char *ar = argv[++i];
            if (strstr(ar, "2.5") != NULL || strstr(ar, "2") != NULL) {
                meta.arch_gen = 25;
                meta.full_attn_interval = 1;
                meta.arch_flags = 0;
                meta.mtp_heads = 0;
            } else if (strstr(ar, "3.5") != NULL) {
                meta.arch_gen = 35;
                meta.full_attn_interval = 4;
            } else {
                meta.arch_gen = 38;
                meta.full_attn_interval = 4;
            }
        } else if (strcmp(argv[i], "--full-attn-interval") == 0 && i + 1 < argc) {
            meta.full_attn_interval = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--mtp-heads") == 0 && i + 1 < argc) {
            meta.mtp_heads = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--experts") == 0 && i + 1 < argc) {
            meta.n_experts = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--topk") == 0 && i + 1 < argc) {
            meta.top_k_experts = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--layers") == 0 && i + 1 < argc) {
            meta.n_layers = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--hidden") == 0 && i + 1 < argc) {
            meta.hidden_dim = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (n_shards < 64) {
            shards[n_shards++] = argv[i];
        }
    }

    if (n_shards == 0 || !out_path) {
        fprintf(stderr, "Error: convert requires input .safetensors shard(s) and -o <output.kora4>\n");
        return 1;
    }

    char auto_cfg[512];
    if (!cfg_json_path) {
        const char *slash = strrchr(shards[0], '/');
        if (!slash) slash = strrchr(shards[0], '\\');
        if (slash) {
            size_t dlen = (size_t)(slash - shards[0]);
            if (dlen + 16 < sizeof(auto_cfg)) {
                memcpy(auto_cfg, shards[0], dlen);
                snprintf(auto_cfg + dlen, sizeof(auto_cfg) - dlen, "/config.json");
                cfg_json_path = auto_cfg;
            }
        } else {
            cfg_json_path = "config.json";
        }
    }
    bool cfg_loaded = (cfg_json_path && cheetah_parse_hf_config_json(cfg_json_path, &meta) == 0);

    int rc = cheetah_convert_safetensors_to_kora4(shards, n_shards, out_path, &meta);
    if (rc != 0) {
        fprintf(stderr, "{\"ok\":false,\"error\":\"convert_failed\"}\n");
        return 1;
    }
    printf("{\"ok\":true,\"shards\":%d,\"config_json\":%s,\"layers\":%u,\"hidden\":%u,\"vocab\":%u,"
           "\"tie_embed\":%s,\"output\":\"%s\"}\n",
           n_shards, cfg_loaded ? "true" : "false", meta.n_layers, meta.hidden_dim, meta.vocab_size,
           (meta.arch_flags & QWEN_FLAG_TIE_EMBED) ? "true" : "false", out_path);
    return 0;
}

static int cmd_run(int argc, char **argv) {
    const char *model_path = "";
    const char *tok_path = "";
    const char *sys_prompt = "You are a helpful assistant. Reply concisely.";
    const char *prompt = "Привет! Кто ты?";
    int max_tokens = 64;
    int n_threads = 0;
    float temp = 0.0f;
    bool enable_thinking = true;
    bool sched_idle = false;
    bool direct_io = false;

    for (int i = 2; i < argc; i++) {
        const char *a = argv[i];
        if ((strcmp(a, "-m") == 0 || strcmp(a, "--model") == 0) && i + 1 < argc) model_path = argv[++i];
        else if (strcmp(a, "--tokenizer") == 0 && i + 1 < argc) tok_path = argv[++i];
        else if (strcmp(a, "--system") == 0 && i + 1 < argc) sys_prompt = argv[++i];
        else if ((strcmp(a, "-p") == 0 || strcmp(a, "--prompt") == 0) && i + 1 < argc) prompt = argv[++i];
        else if ((strcmp(a, "-n") == 0 || strcmp(a, "--max-tokens") == 0) && i + 1 < argc) max_tokens = atoi(argv[++i]);
        else if ((strcmp(a, "-t") == 0 || strcmp(a, "--threads") == 0) && i + 1 < argc) n_threads = atoi(argv[++i]);
        else if (strcmp(a, "--temp") == 0 && i + 1 < argc) temp = strtof(argv[++i], NULL);
        else if (strcmp(a, "--no-think") == 0) enable_thinking = false;
        else if (strcmp(a, "--sched-idle") == 0) sched_idle = true;
        else if (strcmp(a, "--direct-io") == 0) direct_io = true;
    }
    if (!model_path[0]) {
        fprintf(stderr, "Error: run requires -m <model.kora4>\n");
        return 1;
    }

    cheetah_threadpool_init(n_threads, sched_idle);
    cheetah_engine_t eng;
    cheetah_engine_init(&eng, "", "", 160, true, true);
    eng.direct_io = direct_io;
    if (strstr(model_path, ".kora4") != NULL) {
        snprintf(eng.model_path, sizeof(eng.model_path), "%s", model_path);
        if (cheetah_qwen_open(&eng.qwen, model_path, 4u * 1024u * 1024u, direct_io) == 0) {
            eng.model_loaded = true;
            eng.pager.direct_io_active = eng.qwen.ring.using_o_direct;
        }
    }
    eng.enable_thinking = enable_thinking;
    if (tok_path[0]) {
        cheetah_bpe_load_json(&eng.bpe, tok_path);
    }
    cheetah_engine_configure_isolation(&eng, direct_io, sched_idle, false, 78);

    double t0 = now_ms();
    double ttft_ms = 0.0;
    char full_out[4096];
    int rc = cheetah_engine_generate_stream(&eng, sys_prompt, prompt, max_tokens, temp,
                                            false, stdout_stream_cb, NULL, &ttft_ms,
                                            full_out, sizeof(full_out));
    fputc('\n', stdout);
    double total_ms = now_ms() - t0;
    double gen_ms = (total_ms > ttft_ms) ? (total_ms - ttft_ms) : total_ms;
    double tok_s = (gen_ms > 0.0 && eng.tokens_generated > 0)
                       ? ((double)eng.tokens_generated * 1000.0 / gen_ms)
                       : 0.0;

    fprintf(stderr,
        "[kora-cheetah %s] simd=%s | threads=%d | tokens=%llu | TTFT=%.1f ms | decode=%.2f tok/s | peak_RSS=%.1f MB\n",
        CHEETAH_VERSION, cheetah_simd_name(eng.simd), cheetah_threadpool_num_threads(),
        (unsigned long long)eng.tokens_generated, ttft_ms, tok_s, peak_rss_mb());

    cheetah_engine_free(&eng);
    cheetah_threadpool_shutdown();
    return rc;
}

int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "convert") == 0) {
        return cmd_convert(argc, argv);
    }
    if (argc >= 2 && strcmp(argv[1], "run") == 0) {
        return cmd_run(argc, argv);
    }

    const char *model_path = "";
    const char *kv_cache_path = "";
    const char *tokenizer_path = "";
    const char *workspace_dir = ".";
    const char *host = "127.0.0.1";
    int port = 8088;
    int n_threads = 0;
    size_t mem_budget_mb = 160;
    int idle_ttl = 0;
    bool kv_q8 = true;
    bool psi_guard = true;
    bool direct_io = true;
    bool sched_idle = false;
    bool ioprio_idle = false;
    bool enable_thinking = true;
    int thermal_limit_c = 78;
    bool mcp_mode = false;
    bool code_mode = false;
    bool open_browser = true;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (strcmp(a, "--self-test") == 0) {
            return cheetah_run_self_test();
        } else if (strcmp(a, "--version") == 0 || strcmp(a, "-v") == 0) {
            printf("kora-cheetah %s (simd=%s)\n", CHEETAH_VERSION, cheetah_simd_name(cheetah_detect_simd()));
            return 0;
        } else if (strcmp(a, "--help") == 0 || strcmp(a, "-h") == 0) {
            usage(argv[0]);
            return 0;
        } else if (strcmp(a, "serve") == 0) {
            continue;
        } else if (strcmp(a, "code") == 0) {
            code_mode = true;
        } else if (strcmp(a, "--no-browser") == 0) {
            open_browser = false;
        } else if ((strcmp(a, "--dir") == 0 || strcmp(a, "--workspace") == 0) && i + 1 < argc) {
            workspace_dir = argv[++i];
        } else if (strcmp(a, "--mcp") == 0) {
            mcp_mode = true;
        } else if ((strcmp(a, "-m") == 0 || strcmp(a, "--model") == 0) && i + 1 < argc) {
            model_path = argv[++i];
        } else if (strcmp(a, "--tokenizer") == 0 && i + 1 < argc) {
            tokenizer_path = argv[++i];
        } else if (strcmp(a, "--kv-cache-file") == 0 && i + 1 < argc) {
            kv_cache_path = argv[++i];
        } else if (strcmp(a, "--host") == 0 && i + 1 < argc) {
            host = argv[++i];
        } else if (strcmp(a, "--port") == 0 && i + 1 < argc) {
            port = atoi(argv[++i]);
        } else if (strcmp(a, "--mem-budget-mb") == 0 && i + 1 < argc) {
            mem_budget_mb = (size_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(a, "--idle-ttl") == 0 && i + 1 < argc) {
            idle_ttl = atoi(argv[++i]);
        } else if (strcmp(a, "--thermal-limit") == 0 && i + 1 < argc) {
            thermal_limit_c = atoi(argv[++i]);
        } else if ((strcmp(a, "-t") == 0 || strcmp(a, "--threads") == 0) && i + 1 < argc) {
            n_threads = atoi(argv[++i]);
        } else if (strcmp(a, "-c") == 0 && i + 1 < argc) {
            i++;
        } else if (strcmp(a, "--direct-io") == 0) {
            direct_io = true;
        } else if (strcmp(a, "--sched-idle") == 0) {
            sched_idle = true;
        } else if (strcmp(a, "--ioprio-idle") == 0) {
            ioprio_idle = true;
        } else if (strcmp(a, "--no-think") == 0) {
            enable_thinking = false;
        } else if (strcmp(a, "--thinking") == 0) {
            enable_thinking = true;
        } else if (strcmp(a, "--kv-q8") == 0) {
            kv_q8 = true;
        } else if (strcmp(a, "--psi-guard") == 0) {
            psi_guard = true;
        }
    }

    cheetah_threadpool_init(n_threads, sched_idle);
    cheetah_engine_t eng;
    cheetah_engine_init(&eng, model_path, kv_cache_path, mem_budget_mb, kv_q8, psi_guard);
    snprintf(eng.workspace_dir, sizeof(eng.workspace_dir), "%s", workspace_dir);
    eng.enable_thinking = enable_thinking;
    if (tokenizer_path[0]) {
        cheetah_bpe_load_json(&eng.bpe, tokenizer_path);
    }
    cheetah_engine_configure_isolation(&eng, direct_io, sched_idle, ioprio_idle, thermal_limit_c);

    if (code_mode) {
        char url[128];
        snprintf(url, sizeof(url), "http://%s:%d", host, port);
        fprintf(stderr, "[Kora Code %s] Agentic Browser IDE running at %s (workspace=%s)\n",
                CHEETAH_VERSION, url, eng.workspace_dir);
        if (open_browser) {
            launch_browser_url(url);
        }
    }

    int rc = mcp_mode ? cheetah_serve_mcp_stdio(&eng) : cheetah_serve_http(&eng, host, port, idle_ttl);
    cheetah_engine_free(&eng);
    cheetah_threadpool_shutdown();
    return rc;
}
