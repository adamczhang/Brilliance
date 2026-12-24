/* brl_mesh_compat.h -- Brilliance: what upstream's arch/mistrallarge5 reads that this tree's ABI lacks.
 *
 * radiance-mesh appends pipeline fields to RadBuildCtx (abi/rad_builder.h) and nine operands to
 * gdp_update (abi/rad_op_schemas.h). Neither is taken: a changed ABI would rebuild every plugin.
 * These accessors answer "no pipeline" and "no fused operands", so the plugin's own source stays
 * upstream's. Drop each one when the ABI gains the field (plugin/radiance-mesh/UPSTREAM.md). */
#ifndef BRL_MESH_COMPAT_H
#define BRL_MESH_COMPAT_H

#include "rad_builder.h"
#include "rad_op_schemas.h"

/* --pp: one stage, whose tensor-parallel group is the whole world. */
static inline int rad_build_pp_size(const RadBuildCtx*) { return 1; }
static inline int rad_build_pp_stage(const RadBuildCtx*) { return 0; }
static inline int rad_build_tp_inner(const RadBuildCtx* c) {
    return c && c->world_size > 0 ? c->world_size : 1;
}
static inline int rad_build_pp_split0(const RadBuildCtx*) { return 0; }
static inline int rad_build_pp_split1(const RadBuildCtx*) { return 0; }

/* Whether gdp_update carries upstream's conv, [a | b] and gate-norm-quant operands. */
static inline bool brl_mesh_gdp_fused_operands() {
    return sizeof kRadSo_gdp_update / sizeof kRadSo_gdp_update[0] >= 22;
}

#endif
