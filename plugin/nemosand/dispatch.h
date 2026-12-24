// One TP group's per-step rendezvous. Every rank of this process injects once a step, in any order,
// and the last one lets the next gather start. In one process that is every rank. Under one process per
// card it is the process's own rank alone: each card has the tokens, so each process gathers for itself. No table, tokenizer or device here, so a host test can run it.
#pragma once
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <stdexcept>

namespace sand {
constexpr bool world_ok(int world) { return world==2 || world==4; }
struct Dispatch {
    const int world;
    const int only;   // the one rank this process holds, or -1: it holds them all
    int finished=0;
    uint64_t compared=0, different=0;   // steps whose ranks gave a digest, and those that disagreed
    uint64_t chain=0;                   // over every digest, to compare one process's log with another's
    explicit Dispatch(int ranks,int held=-1):world(ranks),only(held) {
        if(!world_ok(ranks) || held>=ranks) throw std::runtime_error("TP2 or TP4 only");
    }
    int leader() const { return only<0 ? 0 : only; }   // the rank that hands over the metadata
    // The caller holds the group's mutex through `lock`. A digest covers the rank's residual after
    // injection. The wire is exact, so all ranks hold the same bits. Zero means it was not taken.
    void commit(std::unique_lock<std::mutex>& lock,std::condition_variable& wake,const bool& failed,
                int rank,int step,uint64_t digest=0,
                std::chrono::milliseconds limit=std::chrono::seconds(30)) {
        if(rank<0 || rank>=world || (only>=0 && rank!=only) || step!=finished+1 || (seen & (1u<<rank)))
            throw std::runtime_error("rank dispatched out of step");
        if(!seen) { first=digest; same=true; }
        else if(digest!=first) same=false;
        seen|=1u<<rank;
        if(seen==(only<0 ? (1u<<world)-1 : 1u<<only)) {
            if(only<0 && (first || !same)) { ++compared; different+=!same; }
            if(first) chain=(chain^first)*1099511628211ull;
            seen=0;
            finished=step;
            wake.notify_all();
        }
        if(!wake.wait_for(lock,limit,[&]{return finished>=step || failed;}) || failed)
            throw std::runtime_error("TP dispatch rendezvous");
    }
private:
    unsigned seen=0;
    uint64_t first=0;
    bool same=true;
};
} // namespace sand
