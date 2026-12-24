/* refusals.h -- everything process-per-card refuses, in one table.
 *
 * Brilliance. One process per card exists only to give Windows more pinned memory, so whatever one
 * process serves should serve under it too, and every row here is a gap to close. A refusal has its
 * row in refusals.cpp and nowhere else: the supervisor (config_refusals), the advisor, the engine,
 * the server and main.cpp take the words from it. tests/ppc_refusals_test.cpp pins the list, so a
 * row is added or removed only together with that test, and tests/ppc_parity_test.cpp holds what
 * each feature does in one process and under process-per-card. win/investigations keeps the
 * inventory: what each gap needs.
 *
 * Faults are not here: a card that is missing, ranks that disagree, a job that does not fit. */
#pragma once
#include <cstddef>
#include <initializer_list>
#include <string>

namespace rad::ppc {

/* The work that closes a refusal, by the letters of the transparency plan. Split: it follows from
 * the ranks being separate processes, and no planned work removes it. */
enum class Group : char {
    Memory  = 'B',   /* where the cache lives and what each rank holds; none is left */
    Inputs  = 'C',   /* inputs and outputs the leader prepares or reads for every card; none is left */
    Program = 'E',   /* program kinds: a generator's adapters are left */
    Launch  = 'F',   /* where several models' cards go, the pipeline prototype */
    Split   = '-',
};

/* Who says it; one text may be said in two places. */
enum : unsigned {
    kSaidByLauncher = 1u << 0,   /* the supervisor or main.cpp, before a rank starts; the advisor too */
    kSaidAtStart    = 1u << 1,   /* a rank's engine, before it serves */
    kSaidPerRequest = 1u << 2,   /* while serving */
};

/* One value a text. Texts of one feature share its id. */
enum class Refuse : int {
    GeneratorAdapters,
    P2pLauncher, P2pStart, P2pCards,
    MailboxSections,
    ModelCardsOpen, ModelsApart, ModelCardsFixed,
    PipelineStart, PipelineStage,
    Count
};

struct Refusal {
    Refuse      key;
    const char* id;       /* the feature */
    Group       group;
    unsigned    said;     /* kSaidBy... */
    bool        config;   /* the configuration alone shows it: no model, card or environment */
    const char* text;     /* "{}" for each argument */
};

const Refusal* refusals(size_t* n);
const Refusal& refusal(Refuse key);
/* The row's text with each "{}" replaced by the next argument. */
std::string refusal_text(Refuse key, std::initializer_list<std::string> args = {});

}  /* namespace rad::ppc */
