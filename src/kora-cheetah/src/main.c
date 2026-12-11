#define _DEFAULT_SOURCE
#include "cheetah.h"
#include "compat.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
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
        "  %s repack <in.kora4> <out.kora4>   (Q4_0 f32-scale -> f16-scale, ~10%% smaller)\n"
        "  %s eval -m <model.kora4> [--tokenizer tok] [--text \"...\"]   (NLL/ppl probe)\n"
        "  %s profile -m <model.kora4> -o map.txt --target-mb N          (activation profile + map)\n"
        "  %s mix <in.kora4> <out.kora4> <map.txt>                        (Q4 -> Q3 by precision map)\n"
        "  %s run -m <model.kora4> [--tokenizer tokenizer.json] -p \"Prompt\" [-n 64] [-t threads] [--temp 0.2]\n"
        "     (tokenizer.json is auto-detected next to the model; --tokenizer overrides)\n"
        "  %s --mcp [-m MODEL]\n"
        "  %s [serve] -m MODEL [--tokenizer tokenizer.json] [--host 127.0.0.1] [--port 8088] [-t threads]\n"
        "     [--mem-budget-mb 160] [--direct-io] [--sched-idle] [--ioprio-idle] [--thermal-limit 78] [--no-think]\n",
        CHEETAH_VERSION, prog, prog, prog, prog, prog, prog, prog, prog, prog, prog);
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



typedef struct { char name[96]; size_t bytes; double energy; double save; } kora_cand_t;

static int cand_cmp(const void *a, const void *b) {
    const kora_cand_t *x = (const kora_cand_t *)a, *y = (const kora_cand_t *)b;
    double rx = x->energy / (double)(x->bytes ? x->bytes : 1);
    double ry = y->energy / (double)(y->bytes ? y->bytes : 1);
    return (rx > ry) - (rx < ry);
}

static int cmd_profile(int argc, char **argv) {
    const char *model = "", *out_map = "precision_map.txt";
    double target_mb = 0;
    for (int i = 2; i < argc; i++) {
        if ((!strcmp(argv[i], "-m") || !strcmp(argv[i], "--model")) && i + 1 < argc) model = argv[++i];
        else if ((!strcmp(argv[i], "-o") || !strcmp(argv[i], "--out")) && i + 1 < argc) out_map = argv[++i];
        else if (!strcmp(argv[i], "--target-mb") && i + 1 < argc) target_mb = strtod(argv[++i], NULL);
    }
    if (!model[0] || target_mb <= 0.0) {
        fprintf(stderr, "Usage: %s profile -m <model.kora4> -o <map.txt> --target-mb <N> [--tokenizer tok]\n", argv[0]);
        return 1;
    }
    cheetah_threadpool_init(0, false);
    cheetah_engine_t eng;
    cheetah_engine_init(&eng, "", "", 4096, true, true);
    if (cheetah_qwen_open(&eng.qwen, model, 4u * 1024u * 1024u, false) != 0) {
        fprintf(stderr, "Error: cannot open %s\n", model); return 1;
    }
    if (cheetah_autoload_tokenizer(&eng, model) != 0) { fprintf(stderr, "Error: tokenizer not found\n"); return 1; }
    static const char *texts[] = {
        "Привет! Расскажи, как работает компьютер и что такое оперативная память.",
        "Напиши функцию на Python для сортировки списка и объясни её сложность.",
        "Explain how a transformer attention layer works in simple terms.",
        "Что такое файловая система и зачем нужен диск?",
        "Write a short C program that prints hello world.",
        "{\"task\": \"json\", \"value\": 42, \"ok\": true}"
    };
    size_t V = eng.qwen.cfg.vocab_size;
    float *lg = (float *)calloc(V, sizeof(float));
    if (!lg) return 1;
    cheetah_profile_begin();
    for (size_t k = 0; k < sizeof(texts) / sizeof(texts[0]); k++) {
        uint32_t ids[256];
        size_t n = cheetah_bpe_encode(&eng.bpe, texts[k], ids, 256);
        cheetah_qwen_reset_state(&eng.qwen);
        for (size_t i = 0; i + 1 < n && i < 96; i++) {
            if (cheetah_qwen_forward_token(&eng.qwen, ids[i], (int)i, NULL, 0, lg, NULL, &eng.pager) != 0) break;
        }
    }
    free(lg);
    cheetah_profile_end();
    size_t n_ent = (size_t)eng.qwen.cfg.tensor_count;
    kora_cand_t *cand = (kora_cand_t *)calloc(n_ent ? n_ent : 1, sizeof(*cand));
    double total = 0.0, q4_total = 0.0;
    int nc = 0;
    for (size_t i = 0; i < n_ent; i++) {
        const kora4_tensor_entry_t *e = &eng.qwen.entries[i];
        total += (double)e->byte_len;
        double save = 0.0;
        if (e->dtype == DTYPE_Q4_0) save = (double)e->byte_len * 0.30;
        else if (e->dtype == DTYPE_Q4_0_F16) save = (double)e->byte_len * 0.222;
        if (save <= 1.0) continue;
        double en = cheetah_profile_energy(e->name);
        if (en <= 0.0) continue;
        snprintf(cand[nc].name, sizeof(cand[nc].name), "%s", e->name);
        cand[nc].bytes = (size_t)e->byte_len;
        cand[nc].energy = en;
        cand[nc].save = save;
        q4_total += save;
        nc++;
    }
    qsort(cand, (size_t)nc, sizeof(*cand), cand_cmp);
    double need = total - target_mb * 1024.0 * 1024.0;
    if (need <= 0.0) { fprintf(stderr, "Model already smaller than target\n"); return 0; }
    if (need > q4_total) need = q4_total;
    FILE *mf = fopen(out_map, "w");
    if (!mf) { perror("map"); return 1; }
    double saved = 0.0;
    int chosen = 0;
    for (int i = 0; i < nc && saved < need; i++) {
        fprintf(mf, "%s\n", cand[i].name);
        saved += cand[i].save;
        chosen++;
    }
    fclose(mf);
    printf("{\"ok\":true,\"model\":\"%s\",\"total_mb\":%.1f,\"target_mb\":%.1f,\"tensors\":%d,"
           "\"chosen\":%d,\"est_saved_mb\":%.1f,\"map\":\"%s\"}\n",
           model, total / 1048576.0, target_mb, nc, chosen, saved / 1048576.0, out_map);
    free(cand);
    cheetah_qwen_close(&eng.qwen);
    cheetah_threadpool_shutdown();
    return 0;
}

static int cmd_eval(int argc, char **argv) {
    const char *model = "", *tok = "", *text = "Привет, мир! Как дела?";
    for (int i = 2; i < argc; i++) {
        if ((!strcmp(argv[i], "-m") || !strcmp(argv[i], "--model")) && i + 1 < argc) model = argv[++i];
        else if (!strcmp(argv[i], "--tokenizer") && i + 1 < argc) tok = argv[++i];
        else if (!strcmp(argv[i], "--text") && i + 1 < argc) text = argv[++i];
    }
    if (!model[0]) { fprintf(stderr, "Usage: %s eval -m <model.kora4> [--tokenizer tok] [--text \"...\"]\n", argv[0]); return 1; }
    cheetah_threadpool_init(0, false);
    cheetah_engine_t eng;
    cheetah_engine_init(&eng, "", "", 160, true, true);
    if (cheetah_qwen_open(&eng.qwen, model, 4u * 1024u * 1024u, false) != 0) {
        fprintf(stderr, "Error: cannot open %s\n", model);
        return 1;
    }
    if (tok[0]) { if (cheetah_bpe_load_json(&eng.bpe, tok) != 0) return 1; }
    else if (cheetah_autoload_tokenizer(&eng, model) != 0) { fprintf(stderr, "Error: tokenizer not found\n"); return 1; }
    uint32_t ids[512];
    size_t n = cheetah_bpe_encode(&eng.bpe, text, ids, 512);
    if (n < 4) { fprintf(stderr, "Error: text too short\n"); return 1; }
    size_t V = eng.qwen.cfg.vocab_size;
    float *logits = (float *)calloc(V, sizeof(float));
    if (!logits) return 1;
    cheetah_qwen_reset_state(&eng.qwen);
    double nll = 0.0;
    size_t cnt = 0;
    for (size_t i = 0; i + 1 < n; i++) {
        if (cheetah_qwen_forward_token(&eng.qwen, ids[i], (int)i, NULL, 0, logits, NULL, &eng.pager) != 0) break;
        float mx = logits[0];
        for (size_t v = 1; v < V; v++) if (logits[v] > mx) mx = logits[v];
        double sum = 0.0;
        for (size_t v = 0; v < V; v++) sum += exp((double)logits[v] - mx);
        if (i == 0) {
            size_t best = 0;
            for (size_t v = 1; v < V; v++) if (logits[v] > logits[best]) best = v;
            fprintf(stderr, "[eval] first-top=%zu logit=%.6f target=%u target_logit=%.6f\n",
                    best, logits[best], ids[i+1], logits[ids[i+1]]);
        }
        double _nll = -((double)logits[ids[i + 1]] - mx - log(sum));
        if (getenv("KORA_EVAL_DEBUG")) fprintf(stderr, "%zu id=%u nll=%.4f\n", i, ids[i+1], _nll);
        nll += _nll;
        cnt++;
    }
    if (cnt == 0) { fprintf(stderr, "Error: no tokens scored\n"); return 1; }
    printf("{\"tokens\":%zu,\"nll\":%.5f,\"ppl\":%.5f}\n", cnt, nll / (double)cnt, exp(nll / (double)cnt));
    free(logits);
    cheetah_qwen_close(&eng.qwen);
    cheetah_threadpool_shutdown();
    return 0;
}

static int cmd_convert(int argc, char **argv) {
    const char *shards[64];
    int n_shards = 0;
    const char *out_path = NULL;
    const char *cfg_json_path = NULL;
    kora4_header_t meta;
    memset(&meta, 0, sizeof(meta));
    /* Safe fallback: plain Qwen2.5 dense. These values only matter when no
     * config.json is available, and conversion without a config is rejected. */
    meta.n_layers = 28;
    meta.hidden_dim = 3584;
    meta.ffn_dim = 18944;
    meta.n_heads = 28;
    meta.n_kv_heads = 4;
    meta.vocab_size = 151936;
    meta.arch_gen = 25;
    meta.full_attn_interval = 1;
    meta.arch_flags = 0;
    meta.mtp_heads = 0;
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
    if (!cfg_loaded) {
        fprintf(stderr,
                "Error: config.json not found (%s). Download it next to the weights or pass --config <config.json>.\n"
                "Shapes and architecture are never guessed silently.\n",
                cfg_json_path ? cfg_json_path : "");
        return 1;
    }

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
    const char *draft_path = "";
    bool sched_idle = false;
    bool direct_io = false;
    size_t mem_budget_mb = 0;

    for (int i = 2; i < argc; i++) {
        const char *a = argv[i];
        if ((strcmp(a, "-m") == 0 || strcmp(a, "--model") == 0) && i + 1 < argc) model_path = argv[++i];
        else if (strcmp(a, "--draft") == 0 && i + 1 < argc) draft_path = argv[++i];
        else if (strcmp(a, "--tokenizer") == 0 && i + 1 < argc) tok_path = argv[++i];
        else if (strcmp(a, "--system") == 0 && i + 1 < argc) sys_prompt = argv[++i];
        else if ((strcmp(a, "-p") == 0 || strcmp(a, "--prompt") == 0) && i + 1 < argc) prompt = argv[++i];
        else if ((strcmp(a, "-n") == 0 || strcmp(a, "--max-tokens") == 0) && i + 1 < argc) max_tokens = atoi(argv[++i]);
        else if ((strcmp(a, "-t") == 0 || strcmp(a, "--threads") == 0) && i + 1 < argc) n_threads = atoi(argv[++i]);
        else if (strcmp(a, "--temp") == 0 && i + 1 < argc) temp = strtof(argv[++i], NULL);
        else if (strcmp(a, "--no-think") == 0) enable_thinking = false;
        else if (strcmp(a, "--sched-idle") == 0) sched_idle = true;
        else if (strcmp(a, "--direct-io") == 0) direct_io = true;
        else if (strcmp(a, "--mem-budget-mb") == 0 && i + 1 < argc) mem_budget_mb = (size_t)strtoul(argv[++i], NULL, 10);
    }
    if (!model_path[0]) {
        fprintf(stderr, "Error: run requires -m <model.kora4>\n");
        return 1;
    }

    cheetah_threadpool_init(n_threads, sched_idle);
    cheetah_engine_t eng;
    cheetah_engine_init(&eng, "", "", mem_budget_mb, true, true);
    eng.direct_io = direct_io;
    if (draft_path[0] && strstr(draft_path, ".kora4") != NULL) {
        if (cheetah_qwen_open(&eng.draft_qwen, draft_path, 2u * 1024u * 1024u, false) == 0) {
            eng.draft_loaded = true;
        }
    }
    if (strstr(model_path, ".kora4") != NULL) {
        snprintf(eng.model_path, sizeof(eng.model_path), "%s", model_path);
        if (cheetah_qwen_open(&eng.qwen, model_path, 4u * 1024u * 1024u, direct_io) == 0) {
            eng.model_loaded = true;
            eng.pager.direct_io_active = eng.qwen.ring.using_o_direct;
        }
    }
    eng.enable_thinking = enable_thinking;
    if (tok_path[0]) {
        if (cheetah_bpe_load_json(&eng.bpe, tok_path) != 0) {
            fprintf(stderr, "Error: cannot load tokenizer '%s'\n", tok_path);
            return 1;
        }
    } else if (cheetah_autoload_tokenizer(&eng, model_path) != 0) {
        fprintf(stderr, "Error: tokenizer.json not found next to '%s'.\n"
                        "Pass --tokenizer <tokenizer.json> (download it from the model repo).\n", model_path);
        return 1;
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

static int cmd_compress(int argc, char **argv) {
    const char *in_path = NULL;
    const char *out_path = NULL;
    const char *tok_path = NULL;
    for (int i = 2; i < argc; i++) {
        if ((strcmp(argv[i], "-o") == 0 || strcmp(argv[i], "--output") == 0) && i + 1 < argc) {
            out_path = argv[++i];
        } else if (strcmp(argv[i], "--imatrix") == 0 && i + 1 < argc) {
            tok_path = argv[++i];
        } else if (!in_path) {
            in_path = argv[i];
        }
    }
    if (!in_path || !out_path) {
        fprintf(stderr, "Usage: %s compress <in.kora4> -o <out-smart.kora4> [--imatrix tokenizer.json]\n", argv[0]);
        return 1;
    }
    double t0 = now_ms();
    int rc = cheetah_compress_kora4_imatrix(in_path, out_path, tok_path);
    if (rc != 0) {
        fprintf(stderr, "{\"ok\":false,\"error\":\"compress_failed\"}\n");
        return 1;
    }
    printf("{\"ok\":true,\"input\":\"%s\",\"output\":\"%s\",\"ms\":%.1f}\n",
           in_path, out_path, now_ms() - t0);
    return 0;
}

static int cmd_bench(int argc, char **argv) {
    const char *model_path = "";
    const char *tok_path = "";
    const char *out_path = "models/.hw_profile.json";
    int n_threads = 0;
    int max_tokens = 24;
    for (int i = 2; i < argc; i++) {
        const char *a = argv[i];
        if ((strcmp(a, "-m") == 0 || strcmp(a, "--model") == 0) && i + 1 < argc) model_path = argv[++i];
        else if (strcmp(a, "--tokenizer") == 0 && i + 1 < argc) tok_path = argv[++i];
        else if ((strcmp(a, "-o") == 0 || strcmp(a, "--output") == 0) && i + 1 < argc) out_path = argv[++i];
        else if ((strcmp(a, "-t") == 0 || strcmp(a, "--threads") == 0) && i + 1 < argc) n_threads = atoi(argv[++i]);
        else if (strcmp(a, "--tokens") == 0 && i + 1 < argc) max_tokens = atoi(argv[++i]);
    }
    cheetah_hw_profile_t hw;
    cheetah_hw_probe(&hw, true);
    if (n_threads <= 0) n_threads = hw.recommended_threads > 0 ? hw.recommended_threads : 4;

    double decode_tok_s = 0.0, ttft_ms = 0.0, rss_mb = 0.0;
    uint64_t toks_gen = 0;
    if (model_path[0]) {
        cheetah_threadpool_init(n_threads, false);
        cheetah_engine_t eng;
        cheetah_engine_init(&eng, "", "", 0, true, true);
        if (strstr(model_path, ".kora4") != NULL) {
            snprintf(eng.model_path, sizeof(eng.model_path), "%s", model_path);
            if (cheetah_qwen_open(&eng.qwen, model_path, 4u * 1024u * 1024u, hw.recommend_direct_io) == 0) {
                eng.model_loaded = true;
            }
        }
        if (tok_path[0]) cheetah_bpe_load_json(&eng.bpe, tok_path);
        else cheetah_autoload_tokenizer(&eng, model_path);
        eng.enable_thinking = false;
        double t0 = now_ms();
        char out[2048];
        cheetah_engine_generate_stream(&eng, "Reply concisely.", "Write a 1-line C hello world.",
                                       max_tokens, 0.0f, false, NULL, NULL, &ttft_ms, out, sizeof(out));
        double total_ms = now_ms() - t0;
        double gen_ms = (total_ms > ttft_ms) ? (total_ms - ttft_ms) : total_ms;
        toks_gen = eng.tokens_generated;
        decode_tok_s = (gen_ms > 0.0 && toks_gen > 0) ? ((double)toks_gen * 1000.0 / gen_ms) : 0.0;
        rss_mb = peak_rss_mb();
        cheetah_engine_free(&eng);
        cheetah_threadpool_shutdown();
    }

    FILE *fp = fopen(out_path, "w");
    if (fp) {
        fprintf(fp,
            "{\n"
            "  \"os\": \"%s\",\n"
            "  \"arch\": \"%s\",\n"
            "  \"simd\": \"%s\",\n"
            "  \"gpu\": \"%s\",\n"
            "  \"has_metal\": %s,\n"
            "  \"cpu_cores\": %d,\n"
            "  \"recommended_threads\": %d,\n"
            "  \"ram_total_mb\": %zu,\n"
            "  \"ram_avail_mb\": %zu,\n"
            "  \"auto_mem_budget_mb\": %zu,\n"
            "  \"mem_bw_gbps\": %.2f,\n"
            "  \"recommend_direct_io\": %s,\n"
            "  \"recommended_quant\": \"%s\",\n"
            "  \"bench_model\": \"%s\",\n"
            "  \"bench_tokens\": %llu,\n"
            "  \"bench_ttft_ms\": %.1f,\n"
            "  \"bench_decode_tok_s\": %.2f,\n"
            "  \"bench_peak_rss_mb\": %.1f\n"
            "}\n",
            hw.os_name, hw.arch_name, hw.simd_name, hw.gpu_name, hw.has_metal ? "true" : "false",
            hw.cpu_cores, n_threads, hw.total_ram_mb, hw.avail_ram_mb, hw.auto_mem_budget_mb,
            hw.mem_bw_gb_s, hw.recommend_direct_io ? "true" : "false", hw.recommended_quant,
            model_path, (unsigned long long)toks_gen, ttft_ms, decode_tok_s, rss_mb);
        fclose(fp);
    }
    printf("{\"ok\":true,\"os\":\"%s\",\"arch\":\"%s\",\"simd\":\"%s\",\"gpu\":\"%s\","
           "\"ram_total_mb\":%zu,\"ram_avail_mb\":%zu,\"auto_budget_mb\":%zu,"
           "\"threads\":%d,\"mem_bw_gbps\":%.2f,\"rec_quant\":\"%s\","
           "\"decode_tok_s\":%.2f,\"ttft_ms\":%.1f,\"profile\":\"%s\"}\n",
           hw.os_name, hw.arch_name, hw.simd_name, hw.gpu_name,
           hw.total_ram_mb, hw.avail_ram_mb, hw.auto_mem_budget_mb,
           n_threads, hw.mem_bw_gb_s, hw.recommended_quant,
           decode_tok_s, ttft_ms, out_path);
    return 0;
}

int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "bench") == 0) {
        return cmd_bench(argc, argv);
    }
    if (argc >= 2 && strcmp(argv[1], "eval") == 0) {
        return cmd_eval(argc, argv);
    }
    if (argc >= 2 && strcmp(argv[1], "profile") == 0) {
        return cmd_profile(argc, argv);
    }
    if (argc >= 2 && strcmp(argv[1], "mix") == 0) {
        if (argc < 5) { fprintf(stderr, "Usage: %s mix <in.kora4> <out.kora4> <map.txt>\n", argv[0]); return 1; }
        int rc = cheetah_quantize_map(argv[2], argv[3], argv[4]);
        printf(rc == 0 ? "{\"ok\":true}\n" : "{\"ok\":false}\n");
        return rc == 0 ? 0 : 1;
    }
    if (argc >= 2 && strcmp(argv[1], "repack") == 0) {
        if (argc < 4) {
            fprintf(stderr, "Usage: %s repack <in.kora4> <out.kora4>\n", argv[0]);
            return 1;
        }
        int rc = cheetah_repack_q4_f16(argv[2], argv[3]);
        printf(rc == 0 ? "{\"ok\":true,\"out\":\"%s\"}\n" : "{\"ok\":false}\n", argv[3]);
        return rc == 0 ? 0 : 1;
    }
    if (argc >= 2 && strcmp(argv[1], "convert") == 0) {
        return cmd_convert(argc, argv);
    }
    if (argc >= 2 && strcmp(argv[1], "compress") == 0) {
        return cmd_compress(argc, argv);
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
    size_t mem_budget_mb = 0;
    int idle_ttl = 0;
    bool kv_q8 = true;
    bool psi_guard = true;
    bool direct_io = false;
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
        if (cheetah_bpe_load_json(&eng.bpe, tokenizer_path) != 0) {
            fprintf(stderr, "Error: cannot load tokenizer '%s'\n", tokenizer_path);
            return 1;
        }
    }
    if (eng.model_loaded && eng.bpe.vocab_size <= 1000) {
        fprintf(stderr, "Error: model loaded but no tokenizer.json was found near '%s'.\n"
                        "Pass --tokenizer <tokenizer.json> or put tokenizer.json next to the model.\n",
                        model_path);
        return 1;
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
