// ktqi_moe_mad_frac.hip -- fractional-rate routed-expert KTQ kernels (codebook mad).
#include "ktqi_moe.hip.h"

extern "C" int ktqi_launch_moe_mad_frac(const KtqiMoe* a, void* stream) {
  return ktqi_moe_launch_cb_frac<KTQI_DEV_CB_MAD>(a, stream);
}
