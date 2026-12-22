#pragma once
#include "memory.h"
// seq_ids are stable scheduler slots. Packed row order can change every step.
// A new request starts at zero. A rejected draft revisits an earlier position.
struct Histories {
    std::array<std::vector<int32_t>,8> slots;
    template<class Callback>
    void visit(int n,int count,const int32_t* bounds,const int32_t* ids,
               const int32_t* pos,const int32_t* tokens,Callback consume) {
        sand::require(count>=1 && count<=8 && bounds[0]==0 && bounds[count]==n,"sequence spans");
        unsigned seen=0;
        for(int j=0;j<count;++j) {
            int id=ids[j], lo=bounds[j], hi=bounds[j+1];
            sand::require(id>=0 && id<8 && !(seen & (1u<<id)) && lo>=0 && hi>lo && hi<=n,
                          "bad or duplicate sequence slot");
            seen|=1u<<id;
            sand::require(pos[lo]>=0 && size_t(pos[lo])<=slots[id].size(),"gap in sequence history");
            for(int i=lo;i<hi;i++)
                sand::require(pos[i]>=0 && pos[i]<32768 && pos[i]-pos[lo]==i-lo,"bad position");
        }
        for(int j=0;j<count;++j) {
            auto& history=slots[ids[j]];
            history.resize(pos[bounds[j]]);
            for(int i=bounds[j];i<bounds[j+1];++i) {
                history.push_back(tokens[i]);
                consume(i,history);
            }
        }
    }
};
