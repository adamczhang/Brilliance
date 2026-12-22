#include "rad_abi_layout.h"
#include <windows.h>
#include <cstdint>
extern "C" int sand_device(const void*,const float*,const uint8_t*,float*,float*,float*,uint16_t*,int,void*);
namespace {
template<typename T> T host(const char* name) {
    return reinterpret_cast<T>(GetProcAddress(GetModuleHandleW(nullptr),name));
}
template<bool Prepare>
int init(const RadParam* p,int n,int rank,int world,void** out) {
    static auto fn=host<int(*)(const RadParam*,int,int,int,void**,int)>("brl_sand_open");
    return fn ? fn(p,n,rank,world,out,Prepare) : RAD_E_UNSUPPORTED;
}
void fini(void* instance) {
    static auto fn=host<void(*)(void*)>("brl_sand_close");
    if(fn) fn(instance);
}
int launch(const RadArgs* a,RadStream stream) {
    static auto fn=host<int(*)(const RadArgs*,RadStream,decltype(&sand_device))>("brl_sand_launch");
    return fn ? fn(a,stream,sand_device) : RAD_E_UNSUPPORTED;
}
const RadPluginInfo info={RAD_PLUGIN_KERNEL,"sand_mem","0.2.0","H385 TP2 M4-Sparse GPU adapter",SAND_TARGETS};
const RadParamSpec params[]={{"M",RAD_P_INT,RAD_REQUIRED,0}};
const RadOperandSpec inputs[]={{"tokens",RAD_OPD_IN,0},{"positions",RAD_OPD_IN,0},
    {"cu_seqlens",RAD_OPD_IN,0},{"seq_ids",RAD_OPD_IN,0}};
const RadOperandSpec outputs[]={{"streams",RAD_OPD_INOUT,0}};
const RadOpSchema schemas[]={{"sand_prepare",params,1,inputs,4,"Gather token windows before block zero"},
                            {"sand_inject",params,1,outputs,1,"NemoSand layer-one stream 2 injection"}};
RadKernelInfo row(bool pre) {
    RadKernelInfo r{};
    r.name=pre?"h385_prepare":"h385_sand";r.op=pre?"sand_prepare":"sand_inject";r.family="engram";
    r.computes=pre?"Q8_0 gather":"M4-Sparse conditional residual";
    r.shape=pre?"M":"M x 3 x 3072"; r.dtypes=pre?"i32":"bf16";
    r.domain=RAD_DOMAIN_DEVICE;r.priority=100;r.init=pre?init<true>:init<false>;
    r.fini=fini;r.launch=launch;
    return r;
}
}
extern "C" uint32_t rad_plugin_abi_version(){return RAD_ABI_VERSION;}
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(){return &info;}
extern "C" int rad_kernel_chain(int){return 0;}
extern "C" int rad_plugin_reference(){return 0;}
extern "C" int rad_kernel_schema_count(){return 2;}
extern "C" const RadOpSchema* rad_kernel_schema_at(int i){return unsigned(i)<2?schemas+i:nullptr;}
extern "C" int rad_kernel_count(){return 2;}
extern "C" const RadKernelInfo* rad_kernel_at(int i) {
    static const RadKernelInfo rows[]={row(true),row(false)};
    return unsigned(i)<2?rows+i:nullptr;
}
