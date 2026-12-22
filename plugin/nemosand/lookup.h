// One gather per TP group. Only the group's gather worker writes these caches.
#pragma once
#include "memory.h"
#include <algorithm>
#include <chrono>
#include <sys/mman.h>

namespace sand {
using Clock = std::chrono::steady_clock;
inline double usec(Clock::time_point t) {
    return std::chrono::duration<double,std::micro>(Clock::now()-t).count();
}
constexpr int heads=24, row_bytes=272, packed=heads*row_bytes, batch_limit=512;
using Block = std::array<uint8_t,row_bytes>;
struct Lookup {
    struct Window {
        std::array<int32_t,8> ids;
        std::array<uint32_t,heads> rows;
        bool valid=false;
    };
    struct Cached { uint32_t tag=UINT32_MAX; Block block; };
    Memory memory;
    std::vector<std::string> pieces;
    std::vector<Window> memo;
    // 276 MiB upper bound, independent of context. Avoid allocating many GiB on short runs.
    std::vector<Cached> cache;
    std::vector<int32_t> encoded;
    std::string suffix;
    std::array<std::array<uint32_t,heads>,batch_limit> batch;
    std::vector<uint32_t> misses;
    std::vector<brl_prefetch_range> ranges;
    uint64_t visits=0,hits=0,windows=0,reused=0;
    explicit Lookup(const char* path):memory(path),pieces(262144),memo(65536),cache(1<<20) {
        for(int i=1000;i<262144;i++) pieces[i]=memory.nano.piece(i,false);
        misses.reserve(batch_limit*heads);
        ranges.reserve(batch_limit*heads*2);
    }
    static size_t slot(uint32_t id) { return (id*2654435761u)>>12; }
    void identify(int i,const std::vector<int32_t>& h) {
        auto& out=batch[i];
        out.fill(UINT32_MAX);
        std::array<int32_t,8> ids{};
        uint32_t hash=2166136261u;
        const int n=int(std::min<size_t>(8,h.size()));
        for(int j=0;j<n;j++) {
            int32_t v=h[h.size()-1-j];
            require(v>=0 && v<262144,"Nano token");
            if(v<1000 || pieces[v].empty()) break;
            ids[j]=v;
            hash=(hash^uint32_t(v))*16777619u;
        }
        if(!ids[0]) return;
        ++windows;
        auto& entry=memo[(hash^(hash>>16))&65535];
        if(entry.valid && entry.ids==ids) { ++reused; out=entry.rows; return; }
        suffix.clear();
        for(int j=n-1;j>=0;--j) if(ids[j]) suffix+=pieces[ids[j]];
        encoded.clear();
        require(memory.ds.encode(suffix,encoded,false,false)==RAD_OK,"donor tokenizer");
        memory.ids(encoded,out.data());
        entry={ids,out,true};
    }
    // Invalid windows get an all-zero projection and therefore a zero residual.
    void gather(int n,uint8_t* dst) {
        misses.clear();
        for(int i=0;i<n;i++) for(uint32_t id:batch[i]) {
            if(id==UINT32_MAX) continue;
            ++visits;
            if(cache[slot(id)].tag==id) ++hits;
            else misses.push_back(id);
        }
        if(!misses.empty()) {
            std::sort(misses.begin(),misses.end());
            ranges.clear();
            size_t end=0;
            for(uint32_t id:misses) {
                size_t offset=size_t(id)*row_bytes;
                size_t page=offset&~size_t(4095);
                size_t next=(offset+row_bytes+4095)&~size_t(4095);
                if(next<=end) continue;
                if(!ranges.empty() && page<=end) ranges.back().bytes+=next-end;
                else ranges.push_back({const_cast<uint8_t*>(memory.codes)+page,next-page});
                end=next;
            }
            // Prefetch is advisory. A failed hint falls back to normal mapped reads.
            brl_prefetch_ranges(ranges.data(),ranges.size(),nullptr,0);
        }
        for(int i=0;i<n;i++) for(uint32_t id:batch[i]) {
            if(id==UINT32_MAX) std::memset(dst,0,row_bytes);
            else {
                auto& cell=cache[slot(id)];
                if(cell.tag!=id) {
                    std::memcpy(cell.block.data(),memory.codes+size_t(id)*row_bytes,row_bytes);
                    cell.tag=id;
                }
                std::memcpy(dst,cell.block.data(),row_bytes);
            }
            dst+=row_bytes;
        }
    }
};
} // namespace sand
