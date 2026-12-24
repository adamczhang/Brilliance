/* refusals.cpp -- the table of what process-per-card refuses (refusals.h). Brilliance. */
#include "ppc/refusals.h"

namespace rad::ppc {

static constexpr unsigned kLauncher = kSaidByLauncher, kStart = kSaidAtStart, kRequest = kSaidPerRequest;

static constexpr Refusal kRefusals[] = {
    { Refuse::GeneratorAdapters, "generator-adapters", Group::Program, kStart, false,
      "a generator's LoRA adapters are not carried yet; start it without --lora, --lora-dir and "
      "--max-loras" },

    { Refuse::P2pLauncher, "p2p-on", Group::Split, kLauncher, true,
      "p2p: on cannot hold between processes" },
    { Refuse::P2pStart, "p2p-on", Group::Split, kStart, true,
      "p2p: on is not carried (a one-card process cannot reach its peer)" },
    { Refuse::P2pCards, "p2p-on", Group::Split, kStart, true,
      "p2p: on cannot hold between processes (a one-card process cannot reach its peer); set p2p: "
      "off or auto" },

    { Refuse::MailboxSections, "mailbox-sections-off", Group::Split, kStart, false,
      "BRILLIANCE_MAILBOX_SECTIONS={}, but a job's ranks are separate processes and their collectives "
      "need the section mailboxes; unset it" },
    { Refuse::ModelCardsOpen, "model-placement", Group::Launch, kLauncher | kRequest, true,
      "model {} may go on any of {} cards and takes {}: one process picks the ones with room at each "
      "load, which separate processes do not carry yet; with several models, give each exactly as many "
      "cards as its tp (cards)" },
    { Refuse::ModelsApart, "model-placement", Group::Launch, kLauncher | kRequest, true,
      "no card is used by every model of the file; the process that serves holds one card, and a model "
      "without that card is not carried yet" },
    { Refuse::ModelCardsFixed, "model-placement", Group::Launch, kRequest, false,
      "model {} would use card {}, which this server started no process for, or would not use card {}, "
      "which the serving process holds; restart the server" },
    { Refuse::PipelineStart, "pipeline-prototype", Group::Launch, kStart, false,
      "one process a card (process-per-card)" },
    { Refuse::PipelineStage, "pipeline-prototype", Group::Launch, kStart, false,
      "not with one process a card (BRILLIANCE_PPC): each stage is one process holding its pair of "
      "cards" },
};

static constexpr size_t kCount = sizeof kRefusals / sizeof *kRefusals;
static constexpr bool in_key_order() {
    for (size_t i = 0; i < kCount; ++i)
        if (kRefusals[i].key != (Refuse)i) return false;
    return kCount == (size_t)Refuse::Count;
}
static_assert(in_key_order(), "one row for each Refuse value, in its order");

const Refusal* refusals(size_t* n) {
    if (n) *n = kCount;
    return kRefusals;
}

const Refusal& refusal(Refuse key) { return kRefusals[(size_t)key]; }

std::string refusal_text(Refuse key, std::initializer_list<std::string> args) {
    std::string out;
    auto arg = args.begin();
    for (const char* p = refusal(key).text; *p; ++p) {
        if (p[0] == '{' && p[1] == '}' && arg != args.end()) {
            out += *arg++;
            ++p;
        } else {
            out += *p;
        }
    }
    return out;
}

}  /* namespace rad::ppc */
