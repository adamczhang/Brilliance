/* Per-pass vision weights. Only whole, replicated BF16 planes from the open
 * container qualify. No file mappings or device addresses survive a pass. */
#pragma once

#include "../rad_core.h"
#include "../format/radfile.h"
#include "rad_encoding.h"
#include <algorithm>

namespace rad {

struct DiskTower {
    struct Slot {
        rad_weight weight;
        int64_t file_offset, offset, bytes;
    };
    std::vector<Slot> slots;
    int64_t payload = 0, pins = 0;

    bool append(rad_weight h, const WeightInfo& w, const RadFilePlane& plane,
                int64_t data_start, int64_t size) {
        if (!h || w.alias_of || w.decl.access != RAD_ACCESS_PER_REQUEST ||
            w.decl.shard != RAD_SHARD_NONE || !weight_file_direct(w, 1) ||
            w.n_sel != 1 || w.stored_dtype != RAD_BF16 || w.align <= 0 ||
            RAD_ALIGN_UNIT % w.align || w.stored_bytes <= 0 ||
            w.sel_rows[0] <= 0 || w.sel_cols[0] <= 0 ||
            w.sel_rows[0] > INT64_MAX / 2 / w.sel_cols[0] ||
            w.sel_rows[0] * w.sel_cols[0] * 2 != w.stored_bytes ||
            data_start <= 0 || size < data_start || plane.offset < uint64_t(data_start) ||
            plane.offset > uint64_t(size) || plane.bytes > uint64_t(size) - plane.offset ||
            plane.bytes != uint64_t(w.stored_bytes)) return false;
        const int64_t at = slots.empty() ? 0 : slots.back().offset + slots.back().bytes;
        if (at > INT64_MAX - RAD_ALIGN_UNIT) return false;
        const int64_t offset = align_up(at, RAD_ALIGN_UNIT);
        if (w.stored_bytes > INT64_MAX - offset - RAD_ALIGN_POOL) return false;
        slots.push_back({h, int64_t(plane.offset), offset, w.stored_bytes});
        payload += w.stored_bytes;
        pins = align_up(offset + w.stored_bytes, RAD_ALIGN_POOL);
        return true;
    }

    int plan(const Program& prog, const RadFile& file, std::vector<rad_weight> weights) {
        *this = {};
        if (weights.empty() || file.header().data_off > uint64_t(file.size())) return RAD_E_FORMAT;
        std::sort(weights.begin(), weights.end());
        for (rad_weight h : weights) {
            if (!h || h >= prog.weights.size() || (!slots.empty() && slots.back().weight == h))
                return RAD_E_STATE;
            const WeightInfo& w = prog.weights[h];
            const auto* entry = file.find(w.source);
            if (!entry || w.n_sel != 1 || w.sel[0] < 0 || w.sel[0] >= w.enc.n_planes ||
                w.sel[0] >= RAD_ENC_MAX_PLANES || !rad_enc_equal(&file.encoding(*entry), &w.enc) ||
                w.enc.plane[w.sel[0]].dtype != RAD_BF16 ||
                !append(h, w, file.plane(*entry, w.sel[0]), int64_t(file.header().data_off), file.size())) {
                RAD_ERR("--vision-tower-placement disk: '%s' needs a complete, direct BF16 plane "
                        "in the local container", w.name.c_str());
                return RAD_E_UNSUPPORTED;
            }
        }
        return RAD_OK;
    }

    template<class Reader>
    int fill(const Reader& file, uint8_t* base, int64_t bytes) const {
        if (!base || slots.empty() || bytes != pins) return RAD_E_STATE;
        for (const Slot& s : slots) {
            if (s.offset < 0 || s.offset > bytes || s.bytes <= 0 || s.bytes > bytes - s.offset)
                return RAD_E_STATE;
            const int rc = file.read_at(base + s.offset, s.bytes, s.file_offset);
            if (rc != RAD_OK) return rc;
        }
        return RAD_OK;
    }
};

/* Construct before EncoderDrain. The step thread owns the residency table
 * between passes. Workers see the addresses only across the dispatch barrier.
 * Mover::init has already published every handle once, including null mapped
 * slots, so withdrawal reuses the change list's storage even on error. */
template<class Publisher>
struct DiskTowerPass {
    const DiskTower& tower;
    Publisher& mover;
    void (*release)(void*, int);
    uint8_t* host = nullptr;
    bool bound = false;

    DiskTowerPass(const DiskTower& t, Publisher& m, void (*free_pin)(void*, int))
        : tower(t), mover(m), release(free_pin) {}
    DiskTowerPass(const DiskTowerPass&) = delete;
    DiskTowerPass& operator=(const DiskTowerPass&) = delete;

    template<class Reader>
    int bind(const Reader& file, uint8_t* device) {
        if (!device || bound || uintptr_t(device) % RAD_ALIGN_UNIT ||
            uint64_t(tower.pins) > UINTPTR_MAX - uintptr_t(device)) return RAD_E_STATE;
        const int rc = tower.fill(file, host, tower.pins);
        if (rc != RAD_OK) return rc;
        bound = true;
        for (const auto& s : tower.slots) mover.publish_mapped(s.weight, device + s.offset);
        return RAD_OK;
    }

    ~DiskTowerPass() {
        if (bound)
            for (const auto& s : tower.slots) mover.publish_mapped(s.weight, nullptr);
        if (host) release(host, RAD_MEM_HOST_MAPPED);
    }
};

}  // namespace rad
