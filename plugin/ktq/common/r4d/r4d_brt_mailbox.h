/* Private Windows rank executable <-> libr4d. Synchronous borrowed snapshot only.
 * No engine, HIP, Win32, shared-memory or SDK types cross this boundary. */
#pragma once

#include <stddef.h>
#include <stdint.h>

#define BRL_BRT_MAILBOX_V1_EXPORT "brl_brt_ppc_check_mailbox_v1"
enum { BRL_BRT_MAILBOX_V1 = 1, BRL_BRT_MAILBOX_RANKS_V1 = 8 };

/* Ordinary values. The C++ accessors let check_mailbox read the POD directly
 * with the same syntax as Hdr. Only the DLL reads the real atomic fields. */
typedef struct BrlBrtU32V1 {
    uint32_t value;
#ifdef __cplusplus
    uint32_t load() const noexcept { return value; }
#endif
} BrlBrtU32V1;
typedef struct BrlBrtI32V1 {
    int32_t value;
#ifdef __cplusplus
    int32_t load() const noexcept { return value; }
#endif
} BrlBrtI32V1;
typedef struct BrlBrtU64V1 {
    uint64_t value;
#ifdef __cplusplus
    uint64_t load() const noexcept { return value; }
#endif
} BrlBrtU64V1;
typedef struct BrlBrtI64V1 {
    int64_t value;
#ifdef __cplusplus
    int64_t load() const noexcept { return value; }
#endif
} BrlBrtI64V1;

typedef struct BrlBrtMailboxV1 {
    uint32_t version, bytes;
    int32_t rank;
    uint32_t name_bytes;  /* excludes NUL */
    int64_t ordinal;
    char name[128];
    struct {
        int32_t world;
        uint32_t reserved;
        uint64_t sig;
        int64_t total;
    } local;
    struct {
        BrlBrtU32V1 magic, version;
        BrlBrtU64V1 sig;
        BrlBrtI64V1 total;
        BrlBrtU32V1 arrive, abort;
        BrlBrtU32V1 pid[BRL_BRT_MAILBOX_RANKS_V1];
        BrlBrtI32V1 dev[BRL_BRT_MAILBOX_RANKS_V1];
        BrlBrtU32V1 nomem[BRL_BRT_MAILBOX_RANKS_V1];
    } joined;
} BrlBrtMailboxV1;

#ifdef __cplusplus
#include <type_traits>
static_assert(std::is_trivial<BrlBrtMailboxV1>::value &&
              std::is_standard_layout<BrlBrtMailboxV1>::value, "private mailbox POD");
static_assert(offsetof(BrlBrtMailboxV1, local) == 152 &&
              offsetof(BrlBrtMailboxV1, joined) == 176 &&
              sizeof(BrlBrtMailboxV1) == 304, "private mailbox v1 layout");
extern "C" {
#endif
/* Zero accepts this instance. No exceptions, pointer retention or reentry. */
typedef int32_t (__cdecl *BrlBrtCheckMailboxV1)(const BrlBrtMailboxV1*);
#ifdef __cplusplus
}
#endif
