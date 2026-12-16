#pragma once

// macOS memory and disk accounting shared by the launcher and shader preparation.
#include <errno.h>
#include <libproc.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/statvfs.h>
#include <unistd.h>

static inline int armgt_footprint(pid_t pid, uint64_t *bytes) {
    struct rusage_info_v0 usage;
    if (proc_pid_rusage(pid, RUSAGE_INFO_V0, (rusage_info_t *)&usage) != 0)
        return errno ? errno : EIO;
    *bytes = usage.ri_phys_footprint;
    return 0;
}

// Account for every compiler service belonging to our user, including services
// shared with other apps. Their PIDs are never returned or signalled.
static inline int armgt_compilers(uint64_t *total, int *other_session) {
    pid_t local[1024], *pids = local;
    int capacity = sizeof(local), error = 0, used;
    *total = 0;
    *other_session = 0;
    for (;;) {
        used = proc_listpids(PROC_UID_ONLY, getuid(), pids, capacity);
        if (used <= 0) { error = errno ? errno : EIO; break; }
        if (used < capacity) break;
        if (pids != local) free(pids);
        if (capacity >= 1024 * 1024) return EOVERFLOW;
        capacity *= 2;
        pids = (pid_t *)malloc(capacity);
        if (!pids) return ENOMEM;
    }
    for (int i = 0; !error && i < used / (int)sizeof(pid_t); ++i) {
        char name[128];
        if (pids[i] <= 0 || proc_name(pids[i], name, sizeof(name)) <= 0) continue;
        if (!strcmp(name, "armgt-game") || !strcmp(name, "armgt-daemon")) *other_session = 1;
        if (strcmp(name, "MTLCompilerService")) continue;
        uint64_t bytes;
        error = armgt_footprint(pids[i], &bytes);
        if (error == ESRCH) { error = 0; continue; }  // Exited between name and footprint.
        if (!error) *total += bytes;
    }
    if (pids != local) free(pids);
    return error;
}

static inline int armgt_startup_free(uint64_t *bytes) {
    struct statvfs stats;
    if (statvfs("/System/Volumes/Data", &stats) != 0) return errno ? errno : EIO;
    *bytes = (uint64_t)stats.f_bavail * stats.f_frsize;
    return 0;
}
