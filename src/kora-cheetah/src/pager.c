#define _DEFAULT_SOURCE
#include "cheetah.h"
#include "compat.h"
#include <errno.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__linux__)
#include <sys/syscall.h>
#ifndef MADV_COLD
#define MADV_COLD 20
#endif
#ifndef SYS_cachestat
#define SYS_cachestat 451
#endif

struct kora_cachestat_range {
    uint64_t off;
    uint64_t len;
};

struct kora_cachestat {
    uint64_t nr_cache;
    uint64_t nr_dirty;
    uint64_t nr_writeback;
    uint64_t nr_evicted;
    uint64_t nr_recently_evicted;
};
#endif

double cheetah_read_psi_avg10(void) {
#if defined(__linux__)
    FILE *fp = fopen("/proc/pressure/memory", "r");
    if (!fp) return 0.0;
    char line[256];
    double avg10 = 0.0;
    while (fgets(line, sizeof(line), fp)) {
        if (strncmp(line, "some ", 5) == 0) {
            const char *p = strstr(line, "avg10=");
            if (p) {
                avg10 = strtod(p + 6, NULL);
            }
            break;
        }
    }
    fclose(fp);
    return avg10;
#else
    return 0.0;
#endif
}

double cheetah_read_io_psi_avg10(void) {
#if defined(__linux__)
    FILE *fp = fopen("/proc/pressure/io", "r");
    if (!fp) return 0.0;
    char line[256];
    double avg10 = 0.0;
    while (fgets(line, sizeof(line), fp)) {
        if (strncmp(line, "some ", 5) == 0) {
            const char *p = strstr(line, "avg10=");
            if (p) avg10 = strtod(p + 6, NULL);
            break;
        }
    }
    fclose(fp);
    return avg10;
#else
    return 0.0;
#endif
}

bool cheetah_detect_ssd(const char *path) {
    (void)path;
#if defined(__linux__)
    const char *devs[] = {"nvme0n1", "sda", "vda", "mmcblk0", NULL};
    for (int i = 0; devs[i]; i++) {
        char sys_path[128];
        snprintf(sys_path, sizeof(sys_path), "/sys/block/%s/queue/rotational", devs[i]);
        FILE *fp = fopen(sys_path, "r");
        if (fp) {
            int rot = 1;
            if (fscanf(fp, "%d", &rot) == 1) {
                fclose(fp);
                return (rot == 0);
            }
            fclose(fp);
        }
    }
    return true;
#else
    return true;
#endif
}

bool cheetah_probe_cachestat(int fd, size_t offset, size_t len,
                             size_t *out_resident_pages, size_t *out_evicted_pages) {
    if (out_resident_pages) *out_resident_pages = 0;
    if (out_evicted_pages) *out_evicted_pages = 0;
    if (fd < 0 || len == 0) return false;

#if defined(__linux__)
    struct kora_cachestat_range r = {.off = (uint64_t)offset, .len = (uint64_t)len};
    struct kora_cachestat cs;
    memset(&cs, 0, sizeof(cs));
    long rc = syscall(SYS_cachestat, fd, &r, &cs, 0u);
    if (rc == 0) {
        if (out_resident_pages) *out_resident_pages = (size_t)cs.nr_cache;
        if (out_evicted_pages) *out_evicted_pages = (size_t)cs.nr_evicted;
        return true;
    }
#else
    (void)offset;
#endif
    return false;
}

typedef struct {
    void *addr;
    size_t len;
} prefetch_job_t;

static void *prefetch_worker(void *arg) {
    prefetch_job_t *job = (prefetch_job_t *)arg;
#ifndef _WIN32
    long page_sz = cheetah_page_size();
    uintptr_t raw = (uintptr_t)job->addr;
    uintptr_t aligned = raw & ~((uintptr_t)page_sz - 1u);
    size_t aligned_len = job->len + (size_t)(raw - aligned);
    if (aligned_len > 0) {
        (void)madvise((void *)aligned, aligned_len, MADV_WILLNEED);
    }
#endif
    free(job);
    return NULL;
}

void cheetah_pager_prefetch_async(int fd, void *addr, size_t len, cheetah_pager_stats_t *st) {
    if (!addr || len == 0) return;
    if (st) {
        size_t res_pages = 0, ev_pages = 0;
        if (cheetah_probe_cachestat(fd, 0, len, &res_pages, &ev_pages)) {
            st->cachestat_supported = true;
            st->cachestat_resident_pages = res_pages;
            st->cachestat_evicted_pages = ev_pages;
            long page_sz = cheetah_page_size();
            if (page_sz > 0 && res_pages * (size_t)page_sz >= len) {
                return;
            }
        }
        st->prefetch_calls++;
    }

    prefetch_job_t *job = (prefetch_job_t *)malloc(sizeof(*job));
    if (!job) return;
    job->addr = addr;
    job->len = len;

    pthread_t th;
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
    if (pthread_create(&th, &attr, prefetch_worker, job) != 0) {
#ifndef _WIN32
        long page_sz = cheetah_page_size();
        uintptr_t raw = (uintptr_t)addr;
        uintptr_t aligned = raw & ~((uintptr_t)page_sz - 1u);
        (void)madvise((void *)aligned, len + (size_t)(raw - aligned), MADV_WILLNEED);
#endif
        free(job);
    }
    pthread_attr_destroy(&attr);
}

void cheetah_pager_release_layer(void *addr, size_t len, bool pinned_hot, cheetah_pager_stats_t *st) {
    if (!addr || len == 0 || pinned_hot) return;

    long page_sz = cheetah_page_size();
    uintptr_t raw = (uintptr_t)addr;
    uintptr_t aligned = raw & ~((uintptr_t)page_sz - 1u);
    size_t aligned_len = len + (size_t)(raw - aligned);
    (void)aligned;
    (void)aligned_len;

    double psi = cheetah_read_psi_avg10();
    bool under_pressure = (psi >= 5.0);
    if (st) {
        st->psi_some_avg10 = psi;
        if (st->mem_budget_bytes > 0 && st->resident_bytes > st->mem_budget_bytes) {
            under_pressure = true;
        }
    }

    if (under_pressure) {
#ifndef _WIN32
        (void)madvise((void *)aligned, aligned_len, MADV_DONTNEED);
#endif
        if (st) st->hard_evictions++;
    } else {
#if defined(__linux__)
        if (madvise((void *)aligned, aligned_len, MADV_COLD) != 0) {
            (void)madvise((void *)aligned, aligned_len, MADV_DONTNEED);
        }
#elif !defined(_WIN32)
        (void)madvise((void *)aligned, aligned_len, MADV_FREE);
#endif
        if (st) st->cold_evictions++;
    }
}
