#include "rad_abi_layout.h"
#include <windows.h>
#include <cstdint>
#include "history.h"
extern "C" int sand_device(const void*,const float*,const uint8_t*,float*,float*,float*,uint16_t*,int,void*);
extern "C" int sand_window_device(const int32_t*,const int32_t*,int32_t*,const int32_t*,const int32_t*,int32_t*,int,int,int,int,void*);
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
// tokens, cu_seqlens, state [slots,1,W], slots [n,pitch], past [n,7], then num_accepted on a verify.
int roll(const RadArgs* a,RadStream stream) {
    if(!a || !stream || a->n_t<5) return RAD_E_INVAL;
    for(int i=0;i<5;i++) if(!a->t[i].data || a->t[i].dtype!=RAD_I32) return RAD_E_DTYPE;
    const RadTensor &state=a->t[2],&slots=a->t[3];
    const auto* accepted=a->n_t>5 && a->t[5].data ? static_cast<const int32_t*>(a->t[5].data) : nullptr;
    const auto n=rad_tensor_numel(a->t+1)-1;
    if(n<1 || n>8 || state.rank<2 || rad_tensor_numel(a->t+4)!=n*sand_past ||
       rad_tensor_numel(&slots)<n || rad_tensor_numel(&slots)%n) return RAD_E_SHAPE;
    const auto W=state.shape[state.rank-1];
    if(W<sand_past || rad_tensor_numel(&state)%W) return RAD_E_SHAPE;
    return sand_window_device(static_cast<const int32_t*>(a->t[0].data),static_cast<const int32_t*>(a->t[1].data),
        static_cast<int32_t*>(state.data),static_cast<const int32_t*>(slots.data),accepted,
        static_cast<int32_t*>(a->t[4].data),int(n),int(rad_tensor_numel(&slots)/n),int(W),
        int(rad_tensor_numel(&state)/W),stream)==0 ? RAD_OK : RAD_E_INVAL;
}
const RadPluginInfo info={RAD_PLUGIN_KERNEL,"sand_mem","0.2.0","H385 TP2/TP4 M4-Sparse GPU adapter",SAND_TARGETS};
const RadParamSpec params[]={{"M",RAD_P_INT,RAD_REQUIRED,0}};
const RadOperandSpec inputs[]={{"tokens",RAD_OPD_IN,0},{"positions",RAD_OPD_IN,0},
    {"cu_seqlens",RAD_OPD_IN,0},{"past",RAD_OPD_IN,0}};
const RadOperandSpec rolls[]={{"tokens",RAD_OPD_IN,0},{"cu_seqlens",RAD_OPD_IN,0},{"state",RAD_OPD_INOUT,0},
    {"slots",RAD_OPD_IN,0},{"past",RAD_OPD_OUT,0},{"num_accepted",RAD_OPD_IN,1}};
const RadOperandSpec outputs[]={{"streams",RAD_OPD_INOUT,0}};
const RadOpSchema schemas[]={{"sand_prepare",params,1,inputs,4,"Gather token windows before block zero"},
                            {"sand_inject",params,1,outputs,1,"NemoSand layer-one stream 2 injection"},
                            {"sand_window",params,1,rolls,6,"Seven tokens before each sequence's rows"}};
RadKernelInfo row(bool pre) {
    RadKernelInfo r{};
    r.name=pre?"h385_prepare":"h385_sand";r.op=pre?"sand_prepare":"sand_inject";r.family="engram";
    r.computes=pre?"Q8_0 gather":"M4-Sparse conditional residual";
    r.shape=pre?"M":"M x 3 x 3072"; r.dtypes=pre?"i32":"bf16";
    r.domain=RAD_DOMAIN_DEVICE;r.priority=100;r.init=pre?init<true>:init<false>;
    r.fini=fini;r.launch=launch;
    return r;
}
RadKernelInfo window() {
    RadKernelInfo r{};
    r.name="h385_window";r.op="sand_window";r.family="engram";
    r.computes="rolling token window";r.shape="M x 7";r.dtypes="i32";
    r.domain=RAD_DOMAIN_DEVICE;r.priority=100;r.launch=roll;
    return r;
}
}
extern "C" uint32_t rad_plugin_abi_version(){return RAD_ABI_VERSION;}
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(){return &info;}
extern "C" int rad_kernel_chain(int){return 0;}
extern "C" int rad_plugin_reference(){return 0;}
extern "C" int rad_kernel_schema_count(){return 3;}
extern "C" const RadOpSchema* rad_kernel_schema_at(int i){return unsigned(i)<3?schemas+i:nullptr;}
extern "C" int rad_kernel_count(){return 3;}
extern "C" const RadKernelInfo* rad_kernel_at(int i) {
    static const RadKernelInfo rows[]={row(true),row(false),window()};
    return unsigned(i)<3?rows+i:nullptr;
}
