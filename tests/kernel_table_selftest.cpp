/* kernel_table_selftest.cpp -- Fast host-only table, constraint, tunable, and schema-parity
 * audit over EVERY built kernel plugin: libgeneric (57 .hip units), libr2d, libv20,
 * libcdna, libr3d, libhalo, libr4d, spechub, glm, libavx, libref.
 *
 * Catches broken constraint keys, invalid tunable defaults, missing launches/fini hooks,
 * duplicate row names, and schema drift across plugins in milliseconds without needing a GPU. */
#include "rad_abi.h"

#include "../core/plugin/plugin_dlopen.h"

#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace {

struct PluginView {
    std::string path;
    void* handle = nullptr;
    int (*count)() = nullptr;
    const RadKernelInfo* (*at)(int) = nullptr;
    int (*scount)() = nullptr;
    const RadOpSchema* (*sat)(int) = nullptr;

    bool open(const std::string& p) {
        path = p;
        handle = rad::plugin_dlopen(p.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!handle) {
            std::fprintf(stderr, "FAIL %s: dlopen(RTLD_NOW) failed: %s\n", p.c_str(), dlerror());
            return false;
        }
        count  = (int (*)())dlsym(handle, "rad_kernel_count");
        at     = (const RadKernelInfo* (*)(int))dlsym(handle, "rad_kernel_at");
        scount = (int (*)())dlsym(handle, "rad_kernel_schema_count");
        sat    = (const RadOpSchema* (*)(int))dlsym(handle, "rad_kernel_schema_at");
        if (!count || !at || !scount || !sat) {
            std::fprintf(stderr, "FAIL %s: missing kernel plugin entrypoints\n", p.c_str());
            dlclose(handle);
            handle = nullptr;
            return false;
        }
        return true;
    }

    ~PluginView() { if (handle) dlclose(handle); }
};

struct SchemaEntry {
    const RadOpSchema* schema;
    const PluginView* plugin;
};
using SchemaMap = std::map<std::string_view, SchemaEntry>;

const RadParamSpec* find_param(const RadOpSchema* s, const char* key) {
    if (!s || !key) return nullptr;
    for (int i = 0; i < s->n_params; ++i)
        if (s->params[i].key && !std::strcmp(s->params[i].key, key)) return &s->params[i];
    return nullptr;
}

int audit_plugin(const PluginView& pv, const SchemaMap& schemas) {
    int fails = 0;
    auto fail = [&](const std::string& msg) {
        std::fprintf(stderr, "FAIL %s: %s\n", pv.path.c_str(), msg.c_str());
        ++fails;
    };

    const int n_rows = pv.count();
    const int n_sch = pv.scount();
    if (n_rows <= 0) fail("declares 0 kernel rows");

    std::set<std::string> seen_names;
    for (int i = 0; i < n_rows; ++i) {
        const RadKernelInfo* k = pv.at(i);
        if (!k) { fail("row " + std::to_string(i) + " is null"); continue; }
        if (!k->name || !*k->name) fail("row " + std::to_string(i) + " has empty name");
        else if (!seen_names.insert(k->name).second)
            fail(std::string("duplicate row name '") + k->name + "'");
        const std::string rn = (k->name && *k->name) ? k->name : ("#" + std::to_string(i));
        if (!k->launch) fail("row '" + rn + "' has null launch");
        if (k->domain == RAD_DOMAIN_DEVICE && k->init && !k->fini)
            fail("row '" + rn + "' has device init without fini");
        if (!k->op || !*k->op) fail("row '" + rn + "' has empty op");

        const auto it = k->op ? schemas.find(k->op) : schemas.end();
        if (it == schemas.end()) {
            fail("row '" + rn + "' implements '" + (k->op ? k->op : "(null)") + "' with no schema");
        } else {
            const RadOpSchema* s = it->second.schema;
            for (int c = 0; c < k->n_constraints; ++c) {
                const RadConstraint& x = k->constraints[c];
                if (x.key && std::strncmp(x.key, "device.", 7) == 0) continue;
                const RadParamSpec* p = find_param(s, x.key);
                if (!p) {
                    fail("row '" + rn + "' constrains unknown param '" +
                         (x.key ? x.key : "(null)") + "' on op '" + k->op + "'");
                    continue;
                }
                if (x.op == RAD_C_IN) {
                    if (p->type == RAD_P_F64)
                        fail("row '" + rn + "' uses RAD_C_IN on float param '" + x.key + "'");
                    if (!x.sval || !*x.sval)
                        fail("row '" + rn + "' uses RAD_C_IN with empty set on '" + x.key + "'");
                }
                if (x.op == RAD_C_EQ && p->type == RAD_P_STR && !x.sval)
                    fail("row '" + rn + "' compares string param '" + x.key + "' to null");
                if (x.op == RAD_C_DIV && x.ival <= 0)
                    fail("row '" + rn + "' uses non-positive divisor on '" + x.key + "'");
            }
        }

        for (int t = 0; t < k->n_tunables; ++t) {
            const RadTunable& a = k->tunables[t];
            if (!a.key || a.n_values <= 0 || !a.values) {
                fail("row '" + rn + "' tunable axis " + std::to_string(t) + " is empty");
                continue;
            }
            bool has_default = false;
            std::set<int64_t> seen_vals;
            for (int v = 0; v < a.n_values; ++v) {
                if (!seen_vals.insert(a.values[v]).second)
                    fail("row '" + rn + "' tunable '" + a.key + "' has duplicate value");
                if (a.values[v] == a.deflt) has_default = true;
            }
            if (!has_default)
                fail("row '" + rn + "' tunable '" + a.key + "' default not in values");
            if (!a.doc || !*a.doc)
                fail("row '" + rn + "' tunable '" + a.key + "' missing doc");
        }
    }

    /* As in the loader, every declaration of a shared op must agree with the first. */
    for (int i = 0; i < n_sch; ++i) {
        const RadOpSchema* mine = pv.sat(i);
        if (!mine || !mine->op || !*mine->op) continue;
        const SchemaEntry& shared = schemas.at(mine->op);
        const RadOpSchema* theirs = shared.schema;
        if (mine == theirs) continue;
        const std::string op = std::string("op '") + mine->op + "' ";
        const std::string mismatch = " disagrees with " + shared.plugin->path;
        if (mine->n_params != theirs->n_params) {
            fail(op + "param count" + mismatch);
            continue;
        }
        for (int q = 0; q < mine->n_params; ++q) {
            const RadParamSpec& x = mine->params[q];
            const RadParamSpec& y = theirs->params[q];
            if (!x.key || !y.key || std::strcmp(x.key, y.key) || x.type != y.type ||
                x.required != y.required || x.role != y.role) {
                fail(op + "param " + std::to_string(q) + mismatch);
                break;
            }
        }
        if (mine->n_operands != theirs->n_operands) {
            fail(op + "operand count" + mismatch);
            continue;
        }
        for (int q = 0; q < mine->n_operands; ++q) {
            const RadOperandSpec& x = mine->operands[q];
            const RadOperandSpec& y = theirs->operands[q];
            if (x.role != y.role || x.optional != y.optional) {
                fail(op + "operand " + std::to_string(q) + mismatch);
                break;
            }
        }
    }
    return fails;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: kernel_table_selftest <plugin1> [plugin2 ...]\n");
        return 2;
    }
    std::vector<PluginView> views((size_t)(argc - 1));
    int fails = 0;
    SchemaMap schemas;
    for (int i = 1; i < argc; ++i) {
        PluginView& pv = views[(size_t)(i - 1)];
        if (!pv.open(argv[i])) {
            ++fails;
            continue;
        }
        /* Collect schemas from every plugin before checking rows, as Registry::check_complete
         * allows a row to use an op declared by any loaded kernel plugin. */
        const int n_sch = pv.scount();
        for (int j = 0; j < n_sch; ++j) {
            const RadOpSchema* s = pv.sat(j);
            if (s && s->op && *s->op) schemas.emplace(s->op, SchemaEntry{s, &pv});
        }
    }
    int checked = 0;
    for (const PluginView& pv : views) {
        if (!pv.handle) continue;
        fails += audit_plugin(pv, schemas);
        ++checked;
    }
    if (fails) return 1;
    if (checked == 0) return 77;
    std::printf("kernel_table_selftest: %d kernel plugin(s) passed table & schema invariants\n", checked);
    return 0;
}
