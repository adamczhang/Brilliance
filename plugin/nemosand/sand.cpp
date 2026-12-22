// NemoSand shares the table and eight sequence histories within one TP2 group.
#include "memory.h"
#include "rad_abi_layout.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include "history.h"
#ifndef SAND_CHECK
#include "fast.h"
extern "C" __declspec(dllexport) int brl_sand_open(const RadParam* p,int n,int rank,int world,void** out,int prepare) {
    try {
        sand::require(world==2 && rank>=0 && rank<2 && out,"TP2 only");
        long long group_id=-1;
        const char* path=nullptr;
        for(int i=0;i<n;i++) {
            if(!std::strcmp(p[i].key,"tp_group")) group_id=p[i].ival;
            if(!std::strcmp(p[i].key,"sand_file") && p[i].kind==RAD_P_STR) path=p[i].sval;
        }
        sand::require(path && *path,"missing NemoSand container");
        sand::require(group_id>=0,"missing TP group");
        static std::mutex guard;
        static std::map<long long,std::weak_ptr<sand::Group>> groups;
        std::shared_ptr<sand::Group> group;
        {
            std::lock_guard lock(guard);
            std::erase_if(groups,[](const auto& entry){return entry.second.expired();});
            group=groups[group_id].lock();
            if(!group) {
                group=std::make_shared<sand::Group>(path);
                groups[group_id]=group;
            }
        }
        *out=new sand::Instance(group,rank,prepare!=0);
        return RAD_OK;
    } catch(const std::exception& e) {
        std::fprintf(stderr,"Sand init: %s\n",e.what());return RAD_E_INVAL;
    }
}
extern "C" __declspec(dllexport) void brl_sand_close(void* ptr) {delete static_cast<sand::Instance*>(ptr);}
extern "C" __declspec(dllexport) int brl_sand_launch(const RadArgs* a,RadStream stream,sand::Launch launch) {
    if(!a || !a->instance || !stream) return RAD_E_INVAL;
    auto& state=*static_cast<sand::Instance*>(a->instance);
    try {
        if(state.prepare_op) {
            if(!state.rank) state.group->prepare(a,stream);
        } else state.inject(a,stream,launch);
        return RAD_OK;
    } catch(const std::exception& e) {
        state.group->fail(e.what());
        // Both ranks must pass block zero before reporting a failed gather.
        return state.prepare_op?RAD_OK:RAD_E_INVAL;
    }
}
#else
#include "lookup.h"
int main(int argc,char** argv) {
    if(argc!=2) return 2;
    try {
        Histories test;
        int32_t b[]={0,2,3}, id[]={7,0}, pos[]={0,1,0}, tok[]={10,11,20};
        auto ignore=[](int,const auto&){};
        test.visit(3,2,b,id,pos,tok,ignore);
        int32_t rev[]={0,7}, next[]={1,2,1}, vals[]={21,22,12};
        test.visit(3,2,b,rev,next,vals,ignore);
        sand::require(test.slots[0]==std::vector<int32_t>({20,21,22}) &&
                      test.slots[7]==std::vector<int32_t>({10,12}),"reorder or rollback");
        test.visit(3,2,b,rev,pos,tok,ignore);
        sand::require(test.slots[7]==std::vector<int32_t>({20}),"slot reuse");
        for(int bad:{0,8,-1}) {
            int32_t badids[]={0,bad};
            bool refused=false;
            try {test.visit(3,2,b,badids,pos,tok,ignore);} catch(const std::runtime_error&){refused=true;}
            sand::require(refused,"invalid slot accepted");
        }
        sand::Lookup lookup(argv[1]);
        auto& m=lookup.memory;
        for(int i=0;i<262144;i++)
            sand::require(lookup.pieces[i]==(i<1000?std::string():m.nano.piece(i,false)),"piece mismatch");
        std::vector<uint8_t> batch(sand::batch_limit*sand::packed);
        for(auto text:{"London, 2026. A second sentence with several tokens.", "Caf\xc3\xa9, \xe6\x9d\xb1\xe4\xba\xac \xf0\x9f\x8c\x8d"}) {
            std::vector<int32_t> ids;
            sand::require(m.nano.encode(text,ids,false,false)==RAD_OK && !ids.empty(),"tokenize");
            std::vector<int32_t> seq;
            for(int n:{1,4,8,32,512}) {
                std::vector<std::vector<int32_t>> histories;
                for(int i=0;i<n;i++) {
                    seq.push_back(i%37==1?999:ids[i%ids.size()]);
                    lookup.identify(i,seq);
                    histories.push_back(seq);
                }
                lookup.gather(n,batch.data());
                for(int i=0;i<n;i++) {
                    float ref[sand::input]{};
                    bool valid=m.gather(histories[i],ref);
                    sand::require(valid==(lookup.batch[i][0]!=UINT32_MAX),"mask mismatch");
                    for(int j=0;j<sand::packed;j++) {
                        auto expected=valid?m.codes[size_t(lookup.batch[i][j/272])*272+j%272]:0;
                        sand::require(expected==batch[i*sand::packed+j],"packed cache mismatch");
                    }
                    if(valid) for(int j=0;j<sand::heads;j++) {
                        float row[256];
                        m.row(lookup.batch[i][j],row);
                        sand::require(!std::memcmp(row,ref+256*j,sizeof(row)),"gather mismatch");
                    }
                }
            }
        }
        sand::require(lookup.reused && lookup.hits,"cache never reused");
        uint32_t collision=1;
        while(sand::Lookup::slot(collision)!=0 && collision<768022849) ++collision;
        sand::require(sand::Lookup::slot(collision)==0,"collision fixture");
        lookup.batch[0].fill(0);
        lookup.batch[0][1]=collision;
        lookup.gather(1,batch.data());
        sand::require(!std::memcmp(batch.data(),m.codes,272) &&
                      !std::memcmp(batch.data()+272,m.codes+size_t(collision)*272,272) &&
                      !std::memcmp(batch.data()+544,m.codes,272),"row replacement");
        std::puts("Pieces, control boundaries, Unicode, cached gather and collisions pass");
        float x[sand::input]{};
        // Independent fixture from the v0.1.0 JSON and little-endian int64 token map.
        constexpr uint32_t expected[]={
            11485983,31348152,36075407,57968358,67057599,86154123,111715018,119926612,
            140565231,155031085,160036560,188880045,203311030,218590681,233590041,243544786,
            270857175,282685958,288368479,315213185,322443783,349291673,354034906,383002994};
        uint32_t rows[24];
        m.ids({1000,1001,1002,1003},rows);
        sand::require(std::equal(rows,rows+24,expected),"24 hash buckets");
        sand::require(!m.gather({1000,999},x),"control mask");
        m.row(0,x);
        std::printf("Q8_0 row0: %.6f %.6f %.6f %.6f\n",x[0],x[1],x[2],x[3]);
        sand::require(std::abs(x[0]+.3031311f)<1e-6f && std::abs(x[1]-.62791443f)<1e-6f,"row layout");
        m.row(768022849,x);
        sand::require(std::abs(x[255]+.2066803f)<1e-6f,"last row");
        // Double-precision dot products from the original donor and adapter, independent of RAD2.
        for(int h=0;h<24;++h) m.row(rows[h],x+256*h);
        float projected[sand::width];
        auto verify=[&](int start,float a,float b,float z) {
            m.project(x,start,projected);
            sand::require(std::abs(projected[0]-a)<1e-4f && std::abs(projected[1]-b)<1e-4f &&
                          std::abs(projected[sand::width-1]-z)<1e-4f,"projection fixture");
        };
        verify(0,.25031141f,-3.31336258f,-1.79475277f);
        verify(sand::width,-.07044581f,-.39818592f,-.01077106f);
        for(const char* sample:{"Paris","Albert Einstein","United States of America","attribute-specifier-sequence"}) {
            std::vector<int32_t> h;
            sand::require(m.nano.encode(sample,h,false,false)==RAD_OK && m.gather(h,x),"suffix");
            std::array<uint16_t,3072> stream{};
            float f=m.apply(stream.data(),x);
            sand::require(f>.3f && f<.4f,"synthetic zero dot");
            sand::require(std::any_of(stream.begin(),stream.end(),[](auto u){return u!=0;}),"unchanged");
            std::printf("%s: %zu tokens, synthetic factor %.6g\n",sample,h.size(),f);
        }
        return 0;
    } catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
}
#endif
