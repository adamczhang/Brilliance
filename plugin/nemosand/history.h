#pragma once
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>
#if defined(__HIP__)
#define SAND_BOTH __host__ __device__ inline
#else
#define SAND_BOTH inline
#endif
// The lookup reads a token and the seven before it (lookup.h). Those seven live in a RAD_KV_CONV
// group the engine owns: it clears a slot for a new sequence, copies the window with each prefix
// checkpoint and gives it back on a restore. No token history is kept between steps here.
constexpr int sand_past = 7;

// Copy out the seven tokens before rows [lo, hi) and leave the window for the next step, in
// ngram_ids' two layouts (docs/OPS.md). `accepted` is one-based as RadBatch::num_accepted is, or 0
// for a prefill chunk, whose rows all commit. A verify step stores every row and the next step
// reads past the rejected ones. `W` is sand_past plus the draft depth.
SAND_BOTH void sand_roll(const int32_t* tok, int lo, int hi, int accepted, int32_t* win, int W,
                         int32_t* past) {
    const int at = accepted > 0 ? accepted - 1 : 0;
    if (hi <= lo || accepted < 0 || at + sand_past > W || (accepted && hi - lo > W - sand_past + 1)) {
        for (int i = 0; i < sand_past; ++i) past[i] = -1;   // refused on the host
        return;
    }
    for (int i = 0; i < sand_past; ++i) past[i] = win[at + i];
    if (accepted) {
        for (int i = 1; i < sand_past; ++i) win[i - 1] = past[i];
        for (int i = lo; i < hi; ++i) win[sand_past - 1 + i - lo] = tok[i];
    } else {
        const int n = hi - lo;
        for (int i = 0; i < sand_past; ++i) {
            const int from = n - sand_past + i;
            win[i] = from >= 0 ? tok[lo + from] : past[sand_past + from];
        }
    }
}

// Rebuild each packed row's recent tokens. Positions bound how much of the window is real, so the
// cleared slots of a sequence shorter than seven tokens are never read.
struct Histories {
    std::vector<int32_t> recent;
    template<class Callback>
    void visit(int n,int count,const int32_t* bounds,const int32_t* past,
               const int32_t* pos,const int32_t* tokens,Callback consume) {
        const auto need=[](bool yes,const char* why){ if(!yes) throw std::runtime_error(why); };
        need(count>=1 && count<=8 && bounds[0]==0 && bounds[count]==n,"sequence spans");
        for(int j=0;j<count;++j) {
            const int lo=bounds[j], hi=bounds[j+1];
            need(lo>=0 && hi>lo && hi<=n && pos[lo]>=0,"bad sequence");
            for(int i=lo;i<hi;++i) need(int64_t(pos[i])-pos[lo]==i-lo,"bad position");
            const int32_t* seven=past+j*sand_past;
            for(int i=sand_past-std::min(sand_past,pos[lo]);i<sand_past;++i)
                need(seven[i]>=0,"missing token window");
        }
        for(int j=0;j<count;++j) {
            const int lo=bounds[j], have=std::min(sand_past,pos[lo]);
            const int32_t* end=past+(j+1)*sand_past;
            recent.assign(end-have,end);
            for(int i=lo;i<bounds[j+1];++i) {
                recent.push_back(tokens[i]);
                consume(i,recent);
            }
        }
    }
};
