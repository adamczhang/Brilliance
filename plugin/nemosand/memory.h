// Experimental H385 adapter reader. See LICENSE.NemoSand for the adapter terms.
#pragma once
#include "format/radfile.h"
#include "text/tokenizer.h"
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <immintrin.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace sand {
inline void require(bool yes, const char* reason) {
    if (!yes) throw std::runtime_error(reason);
}
constexpr int width = 3072, input = 6144;
struct Hash {
    uint64_t mul[4];
    uint32_t offset[24], prime[24];
};
static_assert(sizeof(Hash)==224);
struct Memory {
    rad::RadFile file;
    rad::Tokenizer nano, ds;
    const uint8_t* codes{};
    const _Float16* matrix{};
    const float* gain{};
    const int64_t* map{};
    Hash hash{};
    static void tokenizer(rad::Tokenizer& tok, const uint8_t* base, size_t size, int count) {
        require(size>=sizeof(RadFileHeader),"vocab header");
        const auto& f=*reinterpret_cast<const RadFileHeader*>(base);
        require(f.magic==RAD_MAGIC && f.version==2 && f.vocab_off<=size-sizeof(RadVocabHeader)
                && f.vocab_off%8==0 && f.vocab_bytes<=size-f.vocab_off,"vocab bounds");
        const auto* h=reinterpret_cast<const RadVocabHeader*>(base+f.vocab_off);
        auto v=std::make_shared<rad::Vocab>();
        rad::VocabBuild b;
        require(h->n_tokens==(uint32_t)count && rad::vocab_deserialize(base,size,h,b)==RAD_OK &&
                v->load(std::move(b))==RAD_OK && tok.init(v)==RAD_OK,"tokenizer initialization");
    }
    explicit Memory(const char* path) {
        require(path && file.open(path)==RAD_OK,"open NemoSand RAD2");
        auto bytes=[&](const char* name, uint64_t size) {
            const auto* e=file.find(name);
            require(e && e->bytes==size && e->n_planes==1 && e->offset%16==0 &&
                    file.plane(*e,0).bytes==size && file.plane(*e,0).offset==e->offset,name);
            return file.data(*e);
        };
        const auto* e=file.find("nemosand.table_q8_0");
        require(e && e->rank==2 && e->shape[0]==768022850 && e->shape[1]==272,"Q8_0 table");
        codes=bytes("nemosand.table_q8_0",768022850ULL*272);
        map=reinterpret_cast<const int64_t*>(bytes("nemosand.map",129280*8));
        gain=reinterpret_cast<const float*>(bytes("nemosand.gate",36864))+2*width;
        matrix=reinterpret_cast<const _Float16*>(bytes("nemosand.kv",150994944))+2*width*input;
        std::memcpy(&hash,bytes("nemosand.hash",sizeof(hash)),sizeof(hash));
        for(int h=0;h<24;++h)
            require(hash.prime[h] && uint64_t(hash.offset[h])+hash.prime[h]<=768022850,"hash range");
        tokenizer(nano,file.base(),file.size(),262144);
        tokenizer(ds,bytes("nemosand.vocab",14680064),14680064,129280);
    }
    void row(uint32_t id,float* result) const {
        require(id<768022850,"Engram row");
        const auto* q=codes+size_t(id)*272;
        for(int block=0;block<8;++block,q+=34) {
            _Float16 scale;
            std::memcpy(&scale,q,sizeof(scale));
            const auto* values=reinterpret_cast<const int8_t*>(q+2);
            for(int k=0;k<32;++k) result[block*32+k]=float(scale)*values[k];
        }
    }
    void ids(const std::vector<int32_t>& tokens, uint32_t* rows) const {
        uint64_t state=0;
        bool pad=false;
        for(int i=0;i<4;++i) {
            int id=i<(int)tokens.size()?tokens[tokens.size()-1-i]:-1;
            int64_t mapped=id>=0 && id<129280?map[id]:-1;
            pad=pad || mapped<0;
            state^=uint64_t(pad?2:mapped)*hash.mul[i];
            if(i) for(int h=(i-1)*8;h<i*8;++h) rows[h]=hash.offset[h]+state%hash.prime[h];
        }
    }
    bool gather(const std::vector<int32_t>& history, float* x) const {
        std::string suffix;
        for(size_t i=history.size()>8?history.size()-8:0;i<history.size();++i) {
            const auto id=history[i];
            require(id>=0 && id<262144,"Nano token id");
            if(id<1000) { suffix.clear(); continue; }
            auto piece=nano.piece(id,false);
            if(piece.empty()) suffix.clear();
            else suffix+=piece;
        }
        if(suffix.empty()) return false;
        std::vector<int32_t> tokens;
        require(ds.encode(suffix,tokens,false,false)==RAD_OK,"donor tokenizer");
        uint32_t rows[24]; ids(tokens,rows);
        for(int h=0;h<24;++h) row(rows[h],x+h*256);
        return true;
    }
    // Only stream 2 survives the M4 post-sigmoid mask. Keys 0 and 1 can be skipped.
    __attribute__((target("avx2,fma,f16c")))
    void project(const float* x,int first,float* result) const {
        for(int j=0;j<width;++j) {
            const auto* w=matrix+(first+j)*input;
            __m256 a=_mm256_setzero_ps(), b=a, c=a, d=a;
            for(int k=0;k<input;k+=32) {
#define SAND_ACC(acc,off) acc=_mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128( \
                reinterpret_cast<const __m128i*>(w+k+off))),_mm256_loadu_ps(x+k+off),acc)
                SAND_ACC(a,0); SAND_ACC(b,8); SAND_ACC(c,16); SAND_ACC(d,24);
#undef SAND_ACC
            }
            float sums[8];
            _mm256_storeu_ps(sums,_mm256_add_ps(_mm256_add_ps(a,b),_mm256_add_ps(c,d)));
            float sum=0;
            for(float v:sums) sum+=v;
            result[j]=sum;
        }
    }
    float apply(uint16_t* trunk, const float* x) const {
        float key[width], val[width];
        project(x,0,key);
        float norm=0,knorm=0,dot=0;
        for(int j=0;j<width;++j) {
            float v=std::bit_cast<float>(uint32_t(trunk[j])<<16);
            norm+=v*v; knorm+=key[j]*key[j]; dot+=v*key[j]*gain[j];
        }
        dot/=std::sqrt(width*(norm/width+1.e-5f)*(knorm/width+1.e-5f));
        require(std::isfinite(dot),"nonfinite gate");
        const float signed_root=std::copysign(std::sqrt(std::max(std::abs(dot),1.e-6f)),dot);
        float factor=.80f*std::max(0.f,1.f/(1.f+std::exp(-signed_root))-.05f);
        if(factor>0) {
            project(x,width,val);
            for(int j=0;j<width;++j) {
                float v=std::bit_cast<float>(uint32_t(trunk[j])<<16)+factor*val[j];
                require(std::isfinite(v),"nonfinite residual");
                uint32_t bits=std::bit_cast<uint32_t>(v);
                trunk[j]=uint16_t((bits+0x7fff+((bits>>16)&1))>>16);
            }
        }
        return factor;
    }
};
} // namespace sand
