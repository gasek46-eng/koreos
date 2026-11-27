#ifndef KORA_CHEETAH_COMPAT_H
#define KORA_CHEETAH_COMPAT_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <io.h>
#include <direct.h>
#include <fcntl.h>
#include <sys/stat.h>

#ifndef O_BINARY
#define O_BINARY _O_BINARY
#endif

static inline const char *cheetah_temp_dir(void) {
    const char *t = getenv("TEMP");
    if (t && t[0]) return t;
    t = getenv("TMP");
    if (t && t[0]) return t;
    return ".";
}

static inline void *cheetah_aligned_alloc_4k(size_t sz) {
    return _aligned_malloc(sz, 4096u);
}

static inline void cheetah_aligned_free_4k(void *p) {
    _aligned_free(p);
}

static inline long cheetah_num_cores(void) {
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    return (si.dwNumberOfProcessors > 0) ? (long)si.dwNumberOfProcessors : 1;
}

static inline long cheetah_page_size(void) {
    return 4096;
}

static inline void cheetah_sleep_ms(int ms) {
    if (ms > 0) Sleep((DWORD)ms);
}

static inline double cheetah_monotonic_ms(void) {
    LARGE_INTEGER freq, cnt;
    if (QueryPerformanceFrequency(&freq) && QueryPerformanceCounter(&cnt) && freq.QuadPart > 0) {
        return (double)cnt.QuadPart * 1000.0 / (double)freq.QuadPart;
    }
    return (double)GetTickCount64();
}

static inline ssize_t cheetah_pread(int fd, void *buf, size_t count, uint64_t offset) {
    HANDLE h = (HANDLE)_get_osfhandle(fd);
    if (h == INVALID_HANDLE_VALUE) return -1;
    OVERLAPPED ov;
    memset(&ov, 0, sizeof(ov));
    ov.Offset = (DWORD)(offset & 0xFFFFFFFFULL);
    ov.OffsetHigh = (DWORD)(offset >> 32);
    DWORD rd = 0;
    if (!ReadFile(h, buf, (DWORD)count, &rd, &ov)) {
        if (GetLastError() == ERROR_HANDLE_EOF) return 0;
        return -1;
    }
    return (ssize_t)rd;
}

static inline ssize_t cheetah_pwrite(int fd, const void *buf, size_t count, uint64_t offset) {
    HANDLE h = (HANDLE)_get_osfhandle(fd);
    if (h == INVALID_HANDLE_VALUE) return -1;
    OVERLAPPED ov;
    memset(&ov, 0, sizeof(ov));
    ov.Offset = (DWORD)(offset & 0xFFFFFFFFULL);
    ov.OffsetHigh = (DWORD)(offset >> 32);
    DWORD wr = 0;
    if (!WriteFile(h, buf, (DWORD)count, &wr, &ov)) {
        return -1;
    }
    return (ssize_t)wr;
}

static inline void *cheetah_mmap_readonly(int fd, size_t len) {
    if (fd < 0 || len == 0) return NULL;
    HANDLE hFile = (HANDLE)_get_osfhandle(fd);
    if (hFile == INVALID_HANDLE_VALUE) return NULL;
    HANDLE hMap = CreateFileMappingA(hFile, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!hMap) return NULL;
    void *base = MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, len);
    CloseHandle(hMap);
    return base;
}

static inline void cheetah_munmap_readonly(void *addr, size_t len) {
    (void)len;
    if (addr) UnmapViewOfFile(addr);
}

#else /* POSIX: Linux / Kora OS / macOS */
#include <unistd.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>

#ifndef O_BINARY
#define O_BINARY 0
#endif

static inline const char *cheetah_temp_dir(void) {
    const char *t = getenv("TMPDIR");
    return (t && t[0]) ? t : "/tmp";
}

static inline void *cheetah_aligned_alloc_4k(size_t sz) {
    void *p = NULL;
    if (posix_memalign(&p, 4096u, sz) != 0) return NULL;
    return p;
}

static inline void cheetah_aligned_free_4k(void *p) {
    free(p);
}

static inline long cheetah_num_cores(void) {
    long c = sysconf(_SC_NPROCESSORS_ONLN);
    return (c > 0) ? c : 1;
}

static inline long cheetah_page_size(void) {
    long p = sysconf(_SC_PAGESIZE);
    return (p > 0) ? p : 4096;
}

static inline void cheetah_sleep_ms(int ms) {
    if (ms <= 0) return;
    struct timespec ts = {.tv_sec = ms / 1000, .tv_nsec = (long)(ms % 1000) * 1000000L};
    nanosleep(&ts, NULL);
}

static inline double cheetah_monotonic_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static inline ssize_t cheetah_pread(int fd, void *buf, size_t count, uint64_t offset) {
    return pread(fd, buf, count, (off_t)offset);
}

static inline ssize_t cheetah_pwrite(int fd, const void *buf, size_t count, uint64_t offset) {
    return pwrite(fd, buf, count, (off_t)offset);
}

static inline void *cheetah_mmap_readonly(int fd, size_t len) {
    if (fd < 0 || len == 0) return NULL;
    void *p = mmap(NULL, len, PROT_READ, MAP_PRIVATE, fd, 0);
    return (p == MAP_FAILED) ? NULL : p;
}

static inline void cheetah_munmap_readonly(void *addr, size_t len) {
    if (addr && len > 0) munmap(addr, len);
}
#endif /* _WIN32 */

#endif /* KORA_CHEETAH_COMPAT_H */
