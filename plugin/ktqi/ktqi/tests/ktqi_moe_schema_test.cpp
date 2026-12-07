/* ktqi_moe_schema_test.cpp -- verifies the moe_ktq_gate_up / moe_ktq_down / moe_ktq_up schemas
 * declared by ktqi (common/ktqimport/include/ktqi_moe_abi.h). */
#include "ktqi_moe_abi.h"

#include <cstdio>
#include <cstring>

static int fails = 0;

int main() {
    if (ktqi_moe_schema_count() != 3) {
        std::printf("FAIL: ktqi declares %d moe ops, want 3\n", ktqi_moe_schema_count());
        return 1;
    }
    const RadOpSchema* g = ktqi_moe_schema_at(0), *d = ktqi_moe_schema_at(1), *u = ktqi_moe_schema_at(2);
    if (!g || !d || !u || std::strcmp(g->op, "moe_ktq_gate_up") != 0 ||
        std::strcmp(d->op, "moe_ktq_down") != 0 || std::strcmp(u->op, "moe_ktq_up") != 0) {
        std::printf("FAIL: unexpected op names\n");
        return 1;
    }
    if (g->n_params != 15 || g->n_operands != KTQI_GU_N_OPD || std::strcmp(g->params[14].key, "glu") != 0) {
        std::printf("FAIL: gate_up slot 14 or operand count mismatch\n");
        ++fails;
    }
    if (d->n_params != 10 || d->n_operands != KTQI_DN_N_OPD) {
        std::printf("FAIL: down param or operand count mismatch\n");
        ++fails;
    }
    if (u->n_params != 11 || u->n_operands != KTQI_UP_N_OPD ||
        std::strcmp(u->params[10].key, "act") != 0 || u->params[10].type != RAD_P_STR ||
        u->params[10].required != RAD_REQUIRED) {
        std::printf("FAIL: moe_ktq_up schema slot 10 or operand count mismatch\n");
        ++fails;
    }
    for (int i = 0; i < 10; ++i) {
        if (std::strcmp(u->params[i].key, d->params[i].key) != 0 ||
            u->params[i].type != d->params[i].type ||
            u->params[i].required != d->params[i].required) {
            std::printf("FAIL: moe_ktq_up param %d differs from moe_ktq_down\n", i);
            ++fails;
        }
    }
    if (u->operands[KTQI_UP_A].role != RAD_OPD_IN || u->operands[KTQI_UP_A].optional != 0 ||
        u->operands[KTQI_UP_DN_SUH].role != RAD_OPD_WTAB || u->operands[KTQI_UP_DN_SUH].optional != 1 ||
        u->operands[KTQI_UP_H].role != RAD_OPD_OUT || u->operands[KTQI_UP_H].optional != 0) {
        std::printf("FAIL: moe_ktq_up operand role/optionality mismatch\n");
        ++fails;
    }
    const KtqiMoePos* pu = ktqi_moe_positions(KTQI_MOE_UP);
    if (!pu || pu->n_opd != KTQI_UP_N_OPD ||
        pu->plane[0][KTQI_MP_SUH1] != -1 || pu->plane[1][KTQI_MP_SUH1] != -1 ||
        pu->plane[0][KTQI_MP_RECORD] != KTQI_UP_RECORD ||
        pu->plane[0][KTQI_MP_DN_SUH] != KTQI_UP_DN_SUH) {
        std::printf("FAIL: moe_ktq_up position table mismatch\n");
        ++fails;
    }
    std::printf(fails ? "FAIL (%d)\n" : "PASS\n", fails);
    return fails ? 1 : 0;
}
