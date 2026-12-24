// TP2 and TP4 runtime. A prepare and an injection instance per rank share one group; under one process
// per card a group holds its process's own rank alone (dispatch.h).
// The gather worker reads device-produced metadata only after the leading rank's event completes.
#pragma once
#include "lookup.h"
#include "history.h"
#include "dispatch.h"
#include <mutex>
#include <cstdio>
#include <cstdlib>
#include "rad_device.h"
#include <condition_variable>
#include <thread>
#include <map>
#include <string>
#include "device/device.h"

namespace sand {
using Launch = int (*)(const void*,const float*,const uint8_t*,float*,float*,float*,uint16_t*,int,void*);
inline bool option(const char* name) {
    auto v=std::getenv(name); return v && std::strcmp(v,"1")==0;
}
struct Buffer {
    void* ptr=nullptr;
    int kind=0;
    Buffer()=default;
    Buffer(const Buffer&)=delete;
    void allocate(size_t bytes,int k) {
        kind=k;
        ptr=rad_dev_alloc(bytes,k);
        require(ptr!=nullptr,"adapter allocation");
    }
    ~Buffer() { if(ptr) rad_dev_free(ptr,kind); }
};
struct Event {
    RadEvent ev=nullptr;
    void create() { require(rad_event_create(&ev)==RAD_OK,"create event"); }
    ~Event() { if(ev) rad_event_destroy(ev); }
};
struct Stage {
    int tokens[batch_limit], pos[batch_limit], bounds[9], past[8*sand_past];
};
struct Bench {
    int64_t calls=0,rows=0,active=0,masked=0;
    double meta=0,tokenize=0,lookup=0,wait=0,enqueue=0;
};
// FNV-1a over 64-bit words. Used only by the validation mode.
inline uint64_t digest(const std::vector<uint16_t>& v) {
    uint64_t h=14695981039346656037ull;
    for(size_t i=0;i+4<=v.size();i+=4) {
        uint64_t w;
        std::memcpy(&w,v.data()+i,8);
        h=(h^w)*1099511628211ull;
        h^=h>>32;
    }
    return h|1;
}
inline int band(int n) { return n==1?0:n<=4?1:n<=8?2:n<=32?3:n<=63?4:5; }
inline void copy(void* dst,const void* src,size_t bytes,RadStream q) {
    require(rad_memcpy_async(dst,src,bytes,q)==RAD_OK,"async transfer");
}
struct Group {
    Lookup lookup;
    Histories history;
    Buffer metadata;
    Event available;
    std::vector<uint8_t> packed_rows;
    const bool profile=option("BRL_SAND_PROFILE"), validate=option("BRL_SAND_VALIDATE");
    Bench stats[6]{};
    std::mutex mutex;
    std::condition_variable wake;
    std::thread worker;
    bool stop=false, failed=false;
    int submitted=0,ready=0,n=0,count=0;
    Dispatch dispatch;
    int device=-1;
    Group(const char* file,int world,int only=-1):lookup(file),packed_rows(batch_limit*(packed+1)),dispatch(world,only) {}
    bool leads(int rank) const { return rank==dispatch.leader(); }
    void fail(const char* why) {
        std::lock_guard lock(mutex);
        if(!failed) std::fprintf(stderr,"NemoSand refused: %s\n",why);
        failed=true;
        wake.notify_all();
    }
    void start() {
        require(!worker.joinable(),"duplicate prepare");
        metadata.allocate(sizeof(Stage),RAD_MEM_HOST_PINNED);
        available.create();
        require((device=rad::dev_current())>=0,"get device");
        worker=std::thread([this]{
            try { run(); } catch(const std::exception& e) { fail(e.what()); }
        });
    }
    ~Group() {
        { std::lock_guard lk(mutex); stop=true; wake.notify_all(); }
        if(worker.joinable()) worker.join();
        if(validate)
            std::fprintf(stderr,"Sand ranks world=%d held=%s compared=%llu different=%llu chain=%016llx\n",
                dispatch.world,dispatch.only<0?"all":std::to_string(dispatch.only).c_str(),
                (unsigned long long)dispatch.compared,(unsigned long long)dispatch.different,
                (unsigned long long)dispatch.chain);
        if(profile) {
            std::fprintf(stderr,"Sand cache hits=%llu/%llu suffix_hits=%llu/%llu\n",
                (unsigned long long)lookup.hits,(unsigned long long)lookup.visits,
                (unsigned long long)lookup.reused,(unsigned long long)lookup.windows);
            for(int b=0;b<6;b++) {
                const auto& s=stats[b];
                if(!s.calls) continue;
                std::fprintf(stderr,"Sand band=%d calls=%lld rows=%lld active=%lld masked=%lld mean_us metadata=%.2f tokenize=%.2f lookup=%.2f wait=%.2f enqueue=%.2f\n",
                    b,(long long)s.calls,(long long)s.rows,(long long)s.active,(long long)s.masked,
                    s.meta/s.calls,s.tokenize/s.calls,s.lookup/s.calls,s.wait/s.calls,s.enqueue/s.calls);
            }
        }
    }
    void run() {
        require(rad_dev_set(device)==RAD_OK,"gather device");
        auto* m=static_cast<Stage*>(metadata.ptr);
        for(;;) {
            std::unique_lock lock(mutex);
            wake.wait(lock,[&]{return stop || failed || submitted>ready;});
            if(stop || failed) return;
            int rows=n,seqs=count,generation=submitted;
            lock.unlock();
            auto& s=stats[band(rows)];
            auto t=Clock::now();
            require(rad_event_sync(available.ev)==RAD_OK,"metadata event");
            if(profile) s.meta+=usec(t);
            t=Clock::now();
            history.visit(rows,seqs,m->bounds,m->past,m->pos,m->tokens,[&](int i,const auto& h){
                lookup.identify(i,h);
                bool valid=lookup.batch[i][0]!=UINT32_MAX;
                packed_rows[rows*packed+i]=valid;
                if(!valid) ++s.masked;
            });
            if(profile) s.tokenize+=usec(t);
            t=Clock::now();
            lookup.gather(rows,packed_rows.data());
            if(profile) s.lookup+=usec(t);
            lock.lock();
            ready=generation;
            wake.notify_all();
        }
    }
    // No peer waits here. Block 0 can be issued while the host prepares the table rows.
    void prepare(const RadArgs* a,RadStream q) {
        require(a->n_t==4,"prepare operands");
        for(int i=0;i<4;i++) require(a->t[i].dtype==RAD_I32 && a->t[i].data,"metadata type");
        auto rows=rad_tensor_numel(a->t),seqs=rad_tensor_numel(a->t+2)-1;
        require(rows>0 && rows<=batch_limit && seqs>0 && seqs<=8 &&
            rad_tensor_numel(a->t+1)==rows && rad_tensor_numel(a->t+3)==seqs*sand_past,"metadata size");
        auto* m=static_cast<Stage*>(metadata.ptr);
        copy(m->tokens,a->t[0].data,rows*4,q);
        copy(m->pos,a->t[1].data,rows*4,q);
        copy(m->bounds,a->t[2].data,(seqs+1)*4,q);
        copy(m->past,a->t[3].data,seqs*sand_past*4,q);
        require(rad_event_record(available.ev,q)==RAD_OK,"record metadata");
        std::lock_guard lk(mutex);
        require(submitted==dispatch.finished,"overlapping gather");
        n=int(rows);count=int(seqs);++submitted;wake.notify_all();
    }
    void await(int step,int rows) {
        std::unique_lock lk(mutex);
        require(wake.wait_for(lk,std::chrono::seconds(30),[&]{return ready>=step || failed;}) &&
                !failed && ready==step && n==rows,"gather rendezvous");
    }
    void commit(int rank,int step,uint64_t digest) {
        std::unique_lock lk(mutex);
        dispatch.commit(lk,wake,failed,rank,step,digest);
    }
};
struct Instance {
    std::shared_ptr<Group> group;
    int rank,step=0,previous=0,highwater=0,last_pos=0,last_count=0;
    bool prepare_op;
    Buffer weights,work,staging,report;
    Event done;
    static constexpr size_t matrix_bytes=size_t(width)*2*input*2;
    Instance(std::shared_ptr<Group> g,int r,bool pre):group(std::move(g)),rank(r),prepare_op(pre) {
        if(pre) { if(group && group->leads(rank)) group->start(); return; }
        weights.allocate(matrix_bytes+width*4,RAD_MEM_DEVICE);
        work.allocate(batch_limit*(packed+4+(input+width+1)*4),RAD_MEM_DEVICE);
        staging.allocate(batch_limit*(packed+1),RAD_MEM_HOST_PINNED);
        report.allocate(batch_limit*4,RAD_MEM_HOST_PINNED);
        done.create();
        RadStream q=nullptr;
        require(rad_stream_create(&q,0)==RAD_OK,"weight stream");
        auto& m=group->lookup.memory;
        try {
            copy(weights.ptr,m.matrix,matrix_bytes,q);
            copy(static_cast<uint8_t*>(weights.ptr)+matrix_bytes,m.gain,width*4,q);
            require(rad_stream_sync(q)==RAD_OK,"upload adapter");
        } catch(...) { rad_stream_destroy(q); throw; }
        rad_stream_destroy(q);
    }
    void consume() {
        if(!previous) return;
        require(rad_event_sync(done.ev)==RAD_OK,"injection event");
        settle();
    }
    void settle() {
        if(!previous) return;
        auto* factors=static_cast<float*>(report.ptr);
        float peak=0; int active=0;
        for(int i=0;i<previous;i++) {
            require(std::isfinite(factors[i]) && factors[i]>=0,"nonfinite injection");
            peak=std::max(peak,factors[i]); active+=factors[i]>0;
        }
        if(group && group->leads(rank)) group->stats[band(previous)].active+=active;
        if(step<=4 || previous>=64 || last_count>highwater || (active && step<=32))
            std::fprintf(stderr,"NemoSand rank=%d pos=%d rows=%d active=%d max_factor=%.8g seqs=%d\n",
                rank,last_pos,previous,active,peak,last_count);
        highwater=std::max(highwater,last_count);
        previous=0;
    }
    ~Instance() {
        // The engine drains its streams and destroys them before it closes instances. The last report
        // is complete, and `done` names a stream that is gone: waiting on it is a use after free.
        try { settle(); } catch(const std::exception& e) { group->fail(e.what()); }
    }
    void inject(const RadArgs* a,RadStream q,Launch launch) {
        require(a->n_t==1 && a->t[0].data && a->t[0].dtype==RAD_BF16 && a->t[0].rank==2 &&
                a->t[0].shape[0]>0 && a->t[0].shape[0]<=batch_limit && a->t[0].shape[1]==3*width,
                "residual shape");
        int n=int(a->t[0].shape[0]);
        auto t=Clock::now();
        consume();
        group->await(++step,n);
        auto& stats=group->stats[band(n)];
        if(group->leads(rank)) { ++stats.calls; stats.rows+=n; if(group->profile) stats.wait+=usec(t); }
        t=Clock::now();
        last_pos=static_cast<Stage*>(group->metadata.ptr)->pos[0];
        last_count=group->count;
        auto* raw=static_cast<uint8_t*>(work.ptr);
        auto* x=reinterpret_cast<float*>(raw+batch_limit*(packed+4));
        auto* keys=x+n*input;
        auto* factors=keys+n*width;
        auto* gain=reinterpret_cast<float*>(static_cast<uint8_t*>(weights.ptr)+matrix_bytes);
        auto* streams=static_cast<uint16_t*>(a->t[0].data);
        auto size=n*(packed+1);
        std::memcpy(staging.ptr,group->packed_rows.data(),size);
        copy(raw,staging.ptr,size,q);
        std::vector<uint16_t> ref;
        uint64_t seen=0;
        if(group->validate) {
            ref.resize(n*3*width);
            copy(ref.data(),streams,ref.size()*2,q);
        }
        require(launch(weights.ptr,gain,raw,x,keys,factors,streams,n,q)==0,"adapter kernel");
        copy(report.ptr,factors,n*4,q);
        require(rad_event_record(done.ev,q)==RAD_OK,"injection record");
        previous=n;
        if(group->leads(rank) && group->profile) stats.enqueue+=usec(t);
        if(group->validate) {
            std::vector<uint16_t> actual(ref.size());
            copy(actual.data(),streams,actual.size()*2,q);
            require(rad_stream_sync(q)==RAD_OK,"oracle read");
            float input_row[input];
            int diff=0, ulp=0;
            float delta=0;
            auto& m=group->lookup.memory;
            for(int i=0;i<n;i++) {
                const auto& ids=group->lookup.batch[i];
                if(ids[0]==UINT32_MAX) continue;
                for(int h=0;h<heads;h++) m.row(ids[h],input_row+h*256);
                float expected=m.apply(ref.data()+(3*i+2)*width,input_row);
                float observed=static_cast<float*>(report.ptr)[i];
                delta=std::max(delta,std::abs(observed-expected));
                require(std::isfinite(observed) && (expected>0)==(observed>0) && delta<2e-5f,"GPU gate differs");
            }
            for(size_t i=0;i<ref.size();i++) if(ref[i]!=actual[i]) {
                ++diff;
                ulp=std::max(ulp,std::abs(int(ref[i])-int(actual[i])));
            }
            if(step<4 || n>=64 || diff) std::fprintf(stderr,"Sand oracle rank=%d rows=%d different=%d ulp=%d gate=%.9g\n",rank,n,diff,ulp,delta);
            require(ulp<=1,"BF16 oracle mismatch");
            seen=digest(actual);
        }
        group->commit(rank,step,seen);
    }
};
} // namespace sand
