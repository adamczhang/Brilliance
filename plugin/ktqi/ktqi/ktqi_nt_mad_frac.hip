// ktqi_nt_mad_frac.hip -- fractional-rate dense KTQ kernels (codebook mad).
#include "ktqi_mad.hip.h"

extern "C" int ktqi_launch_nt_mad_frac(const KtqiGemm* a, int npw, void* stream) {
  return ktqi_launch_cb_frac<KTQI_DEV_CB_MAD>(a, npw, stream);
}

extern "C" int ktqi_launch_mad_gemv_frac(const KtqiGemm* a, int npw, void* stream) {
  return ktqi_mad_launch_frac(a, npw, stream);
}
