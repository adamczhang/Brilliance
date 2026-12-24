/* rows.cpp -- the rows a job's ranks hand each other; see rows.h. Brilliance. */
#include "ppc/rows.h"

#include "ppc/ctl.h"
#include "rad_internal.h"

#include <algorithm>
#include <chrono>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace rad {
namespace ppc {

uint64_t rows_sum(const void* p, int64_t n) {
    constexpr uint64_t kPrime = 0x100000001b3ull;
    const auto* b = static_cast<const unsigned char*>(p);
    uint64_t h[4] = { 0xcbf29ce484222325ull, 0x9e3779b97f4a7c15ull, 0xbf58476d1ce4e5b9ull,
                      0x94d049bb133111ebull };
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        uint64_t w[4];
        std::memcpy(w, b + i, sizeof w);
        for (int k = 0; k < 4; ++k) {
            h[k] = (h[k] ^ w[k]) * kPrime;
            h[k] ^= h[k] >> 32;
        }
    }
    uint64_t s = (uint64_t)n;
    for (uint64_t x : h) s = (s ^ x) * kPrime, s ^= s >> 29;
    for (; i < n; ++i) s = (s ^ b[i]) * kPrime;
    return s;
}

#if defined(_WIN32)

int Rows::map(void* h, int64_t total) {
    map_ = h;
    base_ = (char*)MapViewOfFile((HANDLE)h, FILE_MAP_ALL_ACCESS, 0, 0, (SIZE_T)total);
    if (base_) return RAD_OK;
    RAD_ERR("process-per-card: could not map the rows section (error %lu)", GetLastError());
    close();
    return RAD_E_NOMEM;
}

int Rows::create(Ctl* ctl) {
    close();
    if (!ctl || !ctl->on() || ctl->world() < 2) return RAD_E_INVAL;
    const std::string name = object_name(ctl->job(), "rows");
    const int64_t total = rows_section_bytes(ctl->world());
    HANDLE h = CreateFileMappingA(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE,
                                  (DWORD)((uint64_t)total >> 32), (DWORD)((uint64_t)total & 0xffffffffu),
                                  name.c_str());
    const DWORD err = GetLastError();
    if (!h || err == ERROR_ALREADY_EXISTS) {
        if (h) CloseHandle(h);
        RAD_ERR("process-per-card: could not create the %s rows section %s (error %lu)",
                gib_text(total).c_str(), name.c_str(), err);
        return h ? RAD_E_STATE : RAD_E_NOMEM;
    }
    RAD_TRY(map(h, total));
    ctl_ = ctl;
    rank_ = ctl->rank();
    world_ = ctl->world();
    /* A new pagefile section is zero: every offset starts at 0. */
    head()->generation = ctl->header()->generation;
    head()->world = world_;
    head()->total = total;
    std::atomic_thread_fence(std::memory_order_release);
    head()->magic = kRowsMagic;
    return RAD_OK;
}

int Rows::open(Ctl* ctl) {
    close();
    if (!ctl || !ctl->on() || ctl->rank() < 1) return RAD_E_INVAL;
    const std::string name = object_name(ctl->job(), "rows");
    HANDLE h = OpenFileMappingA(FILE_MAP_ALL_ACCESS, FALSE, name.c_str());
    if (!h) {
        RAD_ERR("process-per-card: rank %d could not open the rows section %s (error %lu)", ctl->rank(),
                name.c_str(), GetLastError());
        return RAD_E_NOTFOUND;
    }
    const int64_t total = rows_section_bytes(ctl->world());
    RAD_TRY(map(h, total));
    ctl_ = ctl;
    rank_ = ctl->rank();
    world_ = ctl->world();
    if (head()->magic != kRowsMagic || head()->generation != ctl->header()->generation ||
        head()->world != world_ || head()->total != total) {
        RAD_ERR("process-per-card: the rows section %s is not this job's", name.c_str());
        close();
        return RAD_E_STATE;
    }
    return RAD_OK;
}

void Rows::close() {
    if (base_) UnmapViewOfFile(base_);
    if (map_) CloseHandle((HANDLE)map_);
    base_ = nullptr;
    map_ = nullptr;
    ctl_ = nullptr;
    rank_ = -1;
    world_ = 0;
    write_ = sent_ = 0;
}

int Rows::put(const void* src, int64_t n, uint64_t* off, uint32_t timeout_ms) {
    if (!base_ || rank_ != 0) return RAD_E_STATE;
    if (!src || !off || n <= 0 || n > kPiece) return RAD_E_INVAL;
    if (must_send()) return RAD_E_STATE;
    constexpr uint64_t size = (uint64_t)kRowsDownBytes;
    const uint64_t pos = write_ % size;
    /* A piece never straddles the end. */
    const uint64_t at = pos + (uint64_t)n > size ? write_ + (size - pos) : write_;
    const uint64_t end = (at + (uint64_t)n + 63) & ~(uint64_t)63;
    const auto t0 = std::chrono::steady_clock::now();
    for (int f = 1; f < world_; ++f) {
        uint64_t spins = 0;
        while (end - head()->seen[f].off.load(std::memory_order_acquire) > size) {
            if (ctl_->aborted()) return RAD_E_CANCELLED;
            if (timeout_ms &&
                std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(timeout_ms)) {
                RAD_ERR("process-per-card: rank %d has not read the rows sent to it in %u ms", f, timeout_ms);
                return RAD_E_FULL;
            }
            if (++spins < 2048) _mm_pause();
            else if (spins < 4096) SwitchToThread();
            else Sleep(1);
        }
    }
    if (ctl_->aborted()) return RAD_E_CANCELLED;
    std::memcpy(down() + at % size, src, (size_t)n);
    write_ = end;
    *off = at;
    return RAD_OK;
}

const uint8_t* Rows::at(uint64_t off, int64_t n) const {
    constexpr uint64_t size = (uint64_t)kRowsDownBytes;
    if (!base_ || rank_ < 1 || n <= 0 || n > kPiece || off % 64 || off % size + (uint64_t)n > size)
        return nullptr;
    /* A piece already posted as read may have been written over. */
    if (off < head()->seen[rank_].off.load(std::memory_order_relaxed)) return nullptr;
    return reinterpret_cast<const uint8_t*>(down() + off % size);
}

void Rows::done(uint64_t off, int64_t n) {
    if (!base_ || rank_ < 1) return;
    head()->seen[rank_].off.store((off + (uint64_t)n + 63) & ~(uint64_t)63, std::memory_order_release);
}

uint8_t* Rows::lane(int f) const {
    if (!base_ || f < 1 || f >= world_) return nullptr;
    return reinterpret_cast<uint8_t*>(base_ + 4096 + kRowsDownBytes + (int64_t)(f - 1) * kRowsUpBytes);
}

void Rows::answer(uint64_t id, int status, const std::string& why) {
    if (!base_ || rank_ < 1) return;
    RowsReply& r = *reply(rank_);
    r.status = status;
    r.len = (int32_t)std::min(why.size(), sizeof r.text);
    std::memcpy(r.text, why.data(), (size_t)r.len);
    r.id.store(id, std::memory_order_release);
}

bool Rows::answered(int f, uint64_t id, int* status, std::string* why) const {
    if (!base_ || f < 1 || f >= world_) return false;
    const RowsReply& r = *reply(f);
    if (r.id.load(std::memory_order_acquire) != id) return false;
    *status = r.status;
    why->assign(r.text, (size_t)std::clamp<int32_t>(r.len, 0, (int32_t)sizeof r.text));
    return true;
}

#else

int  Rows::map(void*, int64_t) { return RAD_E_UNSUPPORTED; }
int  Rows::create(Ctl*) { return RAD_E_UNSUPPORTED; }
int  Rows::open(Ctl*) { return RAD_E_UNSUPPORTED; }
void Rows::close() {}
int  Rows::put(const void*, int64_t, uint64_t*, uint32_t) { return RAD_E_UNSUPPORTED; }
const uint8_t* Rows::at(uint64_t, int64_t) const { return nullptr; }
void Rows::done(uint64_t, int64_t) {}
uint8_t* Rows::lane(int) const { return nullptr; }
void Rows::answer(uint64_t, int, const std::string&) {}
bool Rows::answered(int, uint64_t, int*, std::string*) const { return false; }

#endif

}  /* namespace ppc */
}  /* namespace rad */
