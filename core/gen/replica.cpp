/* replica.cpp -- Brilliance: a generator's staged pass, carried to a rank in another process
 * (replica.h). */
#include "gen/replica.h"

#include "device/device.h"
#include "rad_internal.h"
#include "rad_plugin.h"

#include <cstring>
#include <type_traits>

namespace rad {
namespace gen {
namespace {

/* A pointer on the wire: the area in the top byte, the bytes into it below. 0 is null. */
enum Area : uint64_t { kDevice = 1, kHost = 2, kArrays = 3 };
constexpr int kAreaShift = 56;

/* The generator batches, by the number the record names one with. */
enum Own : int32_t { kOwnNone = 0, kOwnImage, kOwnAudio, kOwnVideo, kOwnShape, kOwnFilter };

/* Call `f(field)` with RadBatch's pointer to the batch of kind `own`. */
template <class F> bool with_own(RadBatch& b, int32_t own, F&& f) {
    switch (own) {
    case kOwnImage:  f(b.gen_b); return true;
    case kOwnAudio:  f(b.agen_b); return true;
    case kOwnVideo:  f(b.vgen_b); return true;
    case kOwnShape:  f(b.sgen_b); return true;
    case kOwnFilter: f(b.filt_b); return true;
    default:         return false;
    }
}
template <class P> using Named = std::remove_const_t<std::remove_pointer_t<std::remove_reference_t<P>>>;
/* The whole struct behind the pointer: a video pass's continuation state lies beside its batch
 * (rad_core.h, VideoGenPass), and rad_video_gen_cont reads it there in every process. */
template <class P> using Pointee =
    std::conditional_t<std::is_same_v<Named<P>, RadVideoGenBatch>, VideoGenPass, Named<P>>;

int64_t words(int64_t bytes) { return (bytes + 7) / 8; }

}  /* namespace */

int pass_record(const RadBatch& src, const IPassDriver::Staged& s, int32_t lora_slot,
                std::vector<uint8_t>* out, std::string* why) {
    RadBatch b = src;
    int32_t own = kOwnNone;
    int n_own = 0;
    for (int32_t k = kOwnImage; k <= kOwnFilter; ++k)
        with_own(b, k, [&](auto& p) { if (p) { own = k; ++n_own; } });
    if (n_own != 1) { *why = "the pass carries no generator batch, or two"; return RAD_E_STATE; }

    std::vector<int64_t> at(s.arrays.size());
    int64_t array_bytes = 0;
    for (size_t i = 0; i < s.arrays.size(); ++i) {
        at[i] = array_bytes;
        array_bytes += words(s.arrays[i].bytes) * 8;
    }
    std::string bad;
    auto encode = [&](auto& p, const char* name) {
        using P = std::remove_reference_t<decltype(p)>;
        const uintptr_t v = (uintptr_t)p;
        if (!v) return;
        uint64_t to = 0;
        /* Inside an area first; then its end, which an empty array at its close names. */
        for (int end = 0; end < 2 && !to; ++end) {
            auto in = [&](const void* base, int64_t n, uint64_t area, int64_t off) {
                const uintptr_t a = (uintptr_t)base;
                if (to || !a || v < a || v - a > (uintptr_t)n || (v - a == (uintptr_t)n) != (end == 1)) return;
                to = area << kAreaShift | (uint64_t)(off + (int64_t)(v - a));
            };
            in(s.dev, s.bytes, kDevice, 0);
            in(s.host, s.bytes, kHost, 0);
            for (size_t i = 0; i < s.arrays.size(); ++i) in(s.arrays[i].p, s.arrays[i].bytes, kArrays, at[i]);
        }
        if (!to && bad.empty()) bad = name;
        p = (P)(uintptr_t)to;
    };

    ppc::SecGenPass h{};
    h.step = b.step;
    h.lora_slot = lora_slot;
    h.own = own;
    h.n_kv = b.kv ? b.n_kv_groups : 0;
    h.slab_bytes = s.bytes;
    h.array_bytes = array_bytes;
    h.n_used = (int32_t)s.used.size();
    h.batch_bytes = (int32_t)sizeof(RadBatch);
    h.kv_bytes = (int32_t)sizeof(RadKVGroupBatch);

    std::vector<RadKVGroupBatch> kv(b.kv, b.kv + h.n_kv);
    for (RadKVGroupBatch& g : kv) {
        if (g.stream) { *why = "a generator's pass streams a KV group"; return RAD_E_UNSUPPORTED; }
        each_pointer(g, encode);
    }
    b.kv = nullptr;
    std::vector<uint8_t> mine;
    with_own(b, own, [&](auto& p) {
        Pointee<decltype(p)> o = *reinterpret_cast<const Pointee<decltype(p)>*>(p);
        each_pointer(o, encode);
        const auto* bytes = reinterpret_cast<const uint8_t*>(&o);
        mine.assign(bytes, bytes + sizeof o);
        p = nullptr;
    });
    h.own_bytes = (int32_t)mine.size();
    each_pointer(b, encode);
    if (!bad.empty()) {
        *why = "'" + bad + "' points outside what the driver staged";
        return RAD_E_UNSUPPORTED;
    }

    out->clear();
    auto put = [&](const void* p, int64_t n) {
        const auto* c = static_cast<const uint8_t*>(p);
        if (n > 0) out->insert(out->end(), c, c + n);
        out->resize((size_t)(words((int64_t)out->size()) * 8), 0);
    };
    put(&h, sizeof h);
    for (const StagedRange& u : s.used) {
        const ppc::SecGenRange r{ u.off, u.bytes };
        put(&r, sizeof r);
    }
    put(&b, sizeof b);
    put(mine.data(), (int64_t)mine.size());
    put(kv.data(), (int64_t)(kv.size() * sizeof(RadKVGroupBatch)));
    for (const StagedArray& a : s.arrays) put(a.p, a.bytes);
    return RAD_OK;
}

int Replica::init(int64_t bytes, int device, RadStream stream) {
    fini();
    device_ = device;
    stream_ = stream;
    if (bytes <= 0) return RAD_E_INVAL;
    RAD_TRY(rad_dev_set(device));
    host_ = static_cast<char*>(rad_dev_alloc(bytes, RAD_MEM_HOST_PINNED));
    dev_ = host_ ? static_cast<char*>(rad_dev_alloc(bytes, RAD_MEM_DEVICE)) : nullptr;
    if (!dev_) {
        RAD_ERR("generator replica: no %s memory for the pass staging (%lld bytes)",
                host_ ? "card" : "pinned host", (long long)bytes);
        fini();
        return RAD_E_NOMEM;
    }
    std::memset(host_, 0, (size_t)bytes);
    bytes_ = bytes;
    return RAD_OK;
}

void Replica::fini() {
    if (dev_ || host_) (void)rad_dev_set(device_);
    if (dev_) rad_dev_free(dev_, RAD_MEM_DEVICE);
    if (host_) rad_dev_free(host_, RAD_MEM_HOST_PINNED);
    dev_ = host_ = nullptr;
    bytes_ = 0;
}

int Replica::done() { return rad_stream_sync(stream_); }

const RadBatch* Replica::apply(const uint8_t* rec, int64_t n, std::string* why) {
    auto fail = [&](const std::string& w) -> const RadBatch* { *why = w; return nullptr; };
    ppc::SecGenPass h{};
    if (n < (int64_t)sizeof h) return fail("a GENPASS section shorter than its header");
    std::memcpy(&h, rec, sizeof h);
    if (h.batch_bytes != (int32_t)sizeof(RadBatch) || h.kv_bytes != (int32_t)sizeof(RadKVGroupBatch))
        return fail("the leader's batch layout differs from this build's");
    if (h.slab_bytes != bytes_)
        return fail("the leader's staging is " + std::to_string(h.slab_bytes) + " bytes, this rank's " +
                    std::to_string(bytes_));
    RadBatch b{};
    int64_t own_bytes = -1;
    with_own(b, h.own, [&](auto& p) { own_bytes = (int64_t)sizeof(Pointee<decltype(p)>); });
    if (own_bytes != h.own_bytes) return fail("the leader's generator batch differs from this build's");
    if (h.n_kv < 0 || h.n_kv > 4096 || h.n_used < 0 || h.n_used > 4096 || h.array_bytes < 0 ||
        h.array_bytes > n)
        return fail("a GENPASS section with impossible counts");
    const int64_t want = 8 * (words(sizeof h) + h.n_used * words(sizeof(ppc::SecGenRange)) +
                              words(sizeof(RadBatch)) + words(own_bytes) +
                              words(h.n_kv * (int64_t)sizeof(RadKVGroupBatch)) + words(h.array_bytes));
    if (n != want) return fail("a GENPASS section of the wrong length");

    const uint8_t* p = rec + 8 * words(sizeof h);
    auto take = [&](void* dst, int64_t k) {
        if (k > 0) std::memcpy(dst, p, (size_t)k);
        p += 8 * words(k);
    };
    for (int32_t i = 0; i < h.n_used; ++i) {
        ppc::SecGenRange r{};
        take(&r, sizeof r);
        if (r.off < 0 || r.bytes <= 0 || r.off > bytes_ || r.bytes > bytes_ - r.off)
            return fail("a staged region outside the slab");
        if (const int st = rad_memcpy_async(dev_ + r.off, host_ + r.off, r.bytes, stream_); st < 0)
            return fail(std::string("the upload failed: ") + rad_strerror(st));
    }
    take(&b, sizeof b);
    own_.assign((size_t)words(own_bytes), 0);
    take(own_.data(), own_bytes);
    kv_.assign((size_t)h.n_kv, RadKVGroupBatch{});
    take(kv_.data(), h.n_kv * (int64_t)sizeof(RadKVGroupBatch));
    arrays_.assign((size_t)words(h.array_bytes) + 1, 0);   /* one more: an empty array has an address */
    take(arrays_.data(), h.array_bytes);

    std::string bad;
    auto decode = [&](auto& q, const char* name) {
        using P = std::remove_reference_t<decltype(q)>;
        const uint64_t v = (uint64_t)(uintptr_t)q;
        if (!v) return;
        const uint64_t area = v >> kAreaShift;
        const int64_t off = (int64_t)(v & ((1ull << kAreaShift) - 1));
        char* const base = area == kDevice ? dev_ : area == kHost ? host_
                         : area == kArrays ? reinterpret_cast<char*>(arrays_.data()) : nullptr;
        if (!base || off > (area == kArrays ? h.array_bytes : bytes_)) {
            if (bad.empty()) bad = name;
            q = nullptr;
            return;
        }
        q = (P)(base + off);
    };
    each_pointer(b, decode);
    for (RadKVGroupBatch& g : kv_) {
        if (g.stream) return fail("a KV group's view names a stream");
        each_pointer(g, decode);
    }
    with_own(b, h.own, [&](auto& q) {
        auto* o = reinterpret_cast<Pointee<decltype(q)>*>(own_.data());
        each_pointer(*o, decode);
        q = reinterpret_cast<Named<decltype(q)>*>(o);
    });
    if (!bad.empty()) return fail("the leader's '" + bad + "' names a place this rank does not have");
    if (b.step != h.step) return fail("a GENPASS section whose batch is another step's");
    b.kv = h.n_kv ? kv_.data() : nullptr;
    lora_slot_ = h.lora_slot;
    batch_ = b;
    return &batch_;
}

}  /* namespace gen */
}  /* namespace rad */
