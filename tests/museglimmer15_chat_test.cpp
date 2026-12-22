/* museglimmer15_chat_test.cpp -- Meta's own Muse Glimmer 1.5 chat template, unmodified.
 *
 * tests/data/chat/museglimmer15/chat_template.jinja is the template Tangenius's U5 container embeds
 * (rev ddd7b612a2), which is Meta's: it tests `d is not sameas false` with an unparenthesized
 * argument, which the template engine parses since Radiance PR #1433 (Kezi). muse15.jinja beside it
 * is the uploader's copy with only those tests spelled `is sameas(false)`, the one Brilliance's U5
 * profile served before. No Python jinja2 was at hand for reference renders (chat_test's goldens), so:
 *
 *   - the stock template compiles and renders every shared golden request, and the extra requests
 *     below, byte for byte as muse15.jinja does (the uploader compared that one with Meta's in 93
 *     conversations; Brilliance checked it on two R9700 runs);
 *   - the generation prompt and the reasoning-strength ladder read as the template's own text says;
 *     its `sameas` lines sit in the namespace-tool branch, which a chat request never reaches (a
 *     namespace is refused before the template; chat_test covers `sameas` itself);
 *   - an assistant turn the template renders (reasoning, commentary, two calls in their own
 *     `to=NAME` messages) reads back through the Muse reply format as the message it came from,
 *     with no channel header in the content. */
#include "rad_test.h"
#include "text/chat.h"
#include "text/chatfmt.h"
#include "text/chatparse.h"
#include "server/oai.h"
#include "../arch/museglimmer/rad_museglimmer_chat.h"

#include "util/json.h"
#include <string>

using namespace rad;
using json = Json;

namespace {

const std::string kRoot = RAD_CHAT_FIXTURES;

ChatTemplate& stock() {
    static ChatTemplate* t = [] {
        auto* x = new ChatTemplate();
        const std::string src = read_file(kRoot + "/museglimmer15/chat_template.jinja");
        CHECK(!src.empty());
        CHECK_EQ(x->load(src, "", "<|eot|>"), RAD_OK);
        return x;
    }();
    return *t;
}

ChatTemplate& uploader() {
    static ChatTemplate* t = [] {
        auto* x = new ChatTemplate();
        const std::string src = read_file(kRoot + "/museglimmer15/muse15.jinja");
        CHECK(!src.empty());
        CHECK_EQ(x->load(src, "", "<|eot|>"), RAD_OK);
        return x;
    }();
    return *t;
}

const json& tools() {
    static const json t = json::parse(R"([
      {"type":"function","function":{"name":"read","description":"Read a file.",
       "parameters":{"type":"object","properties":{"path":{"type":"string"},"limit":{"type":"integer"}},
                     "required":["path"]}}},
      {"type":"function","function":{"name":"weather","parameters":{"type":"object",
       "properties":{"city":{"type":"string"}}}}}
    ])");
    return t;
}

/* A deferred namespace whose members set defer_loading false, true, 0 and nothing (the shape the
 * template's `sameas` lines read), and a plain function tool. */
const json& namespace_tools() {
    static const json t = json::parse(R"([
      {"type":"namespace","name":"fs","description":"Files.","defer_loading":true,"tools":[
        {"type":"function","name":"eager_one","description":"Kept whole.","defer_loading":false,
         "parameters":{"type":"object","properties":{"a":{"type":"string"}}}},
        {"type":"function","name":"lazy_true","description":"Deferred.","defer_loading":true,
         "parameters":{"type":"object","properties":{"b":{"type":"string"}}}},
        {"type":"function","name":"lazy_zero","description":"Zero is not false.","defer_loading":0,
         "parameters":{"type":"object","properties":{"c":{"type":"string"}}}},
        {"type":"function","name":"lazy_unset","description":"Inherits.",
         "parameters":{"type":"object","properties":{"d":{"type":"string"}}}}]},
      {"type":"function","function":{"name":"plain_fn","defer_loading":false,
       "parameters":{"type":"object","properties":{}}}}
    ])");
    return t;
}

struct Render { int status; std::string prompt, error; };

Render render(ChatTemplate& t, const json& messages, const json& tl, bool gen = true,
              bool think = true, const std::string& effort = "") {
    ChatOptions opt;
    opt.quiet = true;
    opt.add_generation_prompt = gen;
    opt.enable_thinking = think;
    /* A fixed date: the template asks strftime_now for today's otherwise. */
    opt.template_kwargs["current_date"] = json("2026-12-20").dump();
    if (!effort.empty()) opt.template_kwargs["reasoning_effort"] = json(effort).dump();
    ChatPrompt p;
    const int st = t.apply(messages, tl, opt, &p);
    return { st, p.prompt, p.error };
}

const json& hello() {
    static const json m = json::parse(R"([{"role":"user","content":"Hello"}])");
    return m;
}

/* An agent turn as a client sends it back: reasoning, a user-visible note, two calls, results. */
const json& agent_history() {
    static const json m = json::parse(R"([
      {"role":"system","content":"Be brief."},
      {"role":"user","content":"Weather in Paris and Oslo?"},
      {"role":"assistant","reasoning_content":"Two cities, two calls.","content":"Checking both.",
       "tool_calls":[
         {"id":"c1","type":"function","function":{"name":"weather","arguments":"{\"city\":\"Paris\"}"}},
         {"id":"c2","type":"function","function":{"name":"weather","arguments":"{\"city\":\"Oslo\"}"}}]},
      {"role":"tool","tool_call_id":"c1","content":"14 C, light rain"},
      {"role":"tool","tool_call_id":"c2","content":"2 C, snow"},
      {"role":"user","content":"Thanks. Which is warmer?"}
    ])");
    return m;
}

std::shared_ptr<const ReplyParser> muse_parser(const json* tl) {
    ChatFormat f;
    std::string why;
    CHECK_OK(chat_format_from_abi(museglimmer::muse_chat_format(), &f, &why));
    std::shared_ptr<const ReplyFormat> rf;
    std::shared_ptr<const ReplyParser> p;
    CHECK_OK(ReplyFormat::compile(f, &rf, &why));
    ReplyOptions ro;
    ro.extract_reasoning = true;
    ro.terminators = { "<|eot|>" };
    ro.tools = tl;
    if (rf) CHECK_OK(ReplyParser::create(rf, ro, &p, &why));
    return p;
}

}  // namespace

TEST(the_stock_muse_glimmer_15_template_compiles_unmodified) {
    CHECK(read_file(kRoot + "/museglimmer15/chat_template.jinja").find("is not sameas false") !=
          std::string::npos);
    CHECK(stock().ready());
    CHECK(uploader().ready());
}

TEST(the_stock_template_renders_every_request_as_the_uploaders_copy_does) {
    const json spec = json::parse(read_file(kRoot + "/golden/cases.json"), nullptr, false);
    REQUIRE(spec.is_object());
    size_t compared = 0, rendered = 0;
    auto same = [&](const std::string& what, const json& msgs, const json& tl, bool gen, bool think,
                    const std::string& effort, int renders = 1) {
        const Render a = render(stock(), msgs, tl, gen, think, effort);
        const Render b = render(uploader(), msgs, tl, gen, think, effort);
        ++compared;
        if (a.status >= 0) ++rendered;
        if (renders >= 0 && (a.status >= 0) != (renders == 1))
            ::radtest::fail(__FILE__, __LINE__, what + ": stock status " + std::to_string(a.status) +
                            " (" + a.error + ")");
        if (a.status != b.status || a.prompt != b.prompt || a.error != b.error)
            ::radtest::fail(__FILE__, __LINE__, what + ": stock " + std::to_string(a.status) + " (" +
                            a.error + "), uploader " + std::to_string(b.status) + " (" + b.error +
                            "), renders " + (a.prompt == b.prompt ? "equal" : "differ"));
    };
    for (const json& c : spec["cases"]) {
        const json tl = c.value("tools", false) ? spec["tools"] : json::array();
        same(c["name"].get<std::string>(), c["messages"], tl, c.value("add_generation_prompt", true),
             c.value("enable_thinking", true), "", -1);
    }
    for (const char* e : { "low", "medium", "high", "xhigh", "none" }) {
        const int renders = std::string(e) != "none" ? 1 : 0;
        same(std::string("effort ") + e, hello(), json::array(), true, true, e, renders);
        same(std::string("agent effort ") + e, agent_history(), tools(), true, true, e, renders);
    }
    same("namespace tools", hello(), namespace_tools(), true, true, "", 0);
    same("agent history, no generation prompt", agent_history(), tools(), false, true, "");
    CHECK(compared >= 20);
    CHECK(rendered >= 20); /* not a comparison of two refusals */
}

TEST(the_generation_prompt_leaves_the_channel_to_the_model_and_names_the_strength) {
    static const struct { const char* effort; const char* strength; } kLadder[] = {
        { "", "512" }, { "low", "8" }, { "medium", "32" }, { "high", "256" }, { "xhigh", "512" } };
    for (const auto& [effort, strength] : kLadder) {
        const Render r = render(stock(), hello(), json::array(), true, true, effort);
        REQUIRE(r.status >= 0);
        CHECK(r.prompt.ends_with("<|start|>user<|message|>Hello<|eot|><|start|>assistant"));
        CHECK(r.prompt.find(std::string("Reasoning strength: ") + strength + ".") != std::string::npos);
        CHECK(r.prompt.find("Current date: 2026-12-20.") != std::string::npos);
    }
    /* The template has no switch for thinking: enable_thinking false renders the same prompt, so the
     * model still opens its own `to=self` channel. The server answers a request for no thinking
     * with the lowest level (the test below). */
    CHECK_EQ(render(stock(), hello(), json::array(), true, false).prompt,
             render(stock(), hello(), json::array(), true, true).prompt);
    /* A word off its ladder is the template's own refusal. */
    const Render bad = render(stock(), hello(), json::array(), true, true, "none");
    CHECK(bad.status < 0);
    CHECK(bad.error.find("Unsupported reasoning_effort") != std::string::npos);
}

/* Issue #50: a request for no thinking, on Meta's own template through the server's reading of the
 * request. Every spelling renders strength 8, the lowest, never the template's default of 512 nor
 * the profile's 256. The same template with the IQ8R file's three lines, which read the switch,
 * is left to them: strength and closing channel as the template writes them. */
TEST(asking_for_no_thinking_renders_the_lowest_strength_only_where_the_template_has_no_switch) {
    auto rendered = [](ChatTemplate& t, const server::OaiLimits& lim, const char* body, bool* lowest) {
        server::ChatRenderOptions o;
        std::string effort;
        server::ApiError e;
        CHECK_OK(server::parse_thinking(json::parse(body), lim, &o, &effort, lowest, &e));
        ChatOptions c;
        c.quiet = true;
        c.enable_thinking = o.enable_thinking;
        c.template_kwargs = o.template_kwargs;
        c.template_kwargs["current_date"] = json("2026-12-20").dump();
        ChatPrompt p;
        CHECK_OK(t.apply(hello(), json::array(), c, &p));
        return p.prompt;
    };
    static const char* const kOff[] = {
        R"({"reasoning_effort":"none"})", R"({"reasoning_effort":"minimal"})",
        R"({"reasoning_effort":"off"})", R"({"enable_thinking":false})",
        R"({"chat_template_kwargs":{"enable_thinking":false}})",
        R"({"chat_template_kwargs":{"reasoning_effort":"none"}})",
        R"({"reasoning":{"effort":"none"}})", R"({"thinking":{"type":"disabled"}})" };

    server::OaiLimits lim;   /* as the server's probe fills it for this template */
    lim.reasoning_efforts = { "low", "medium", "high", "xhigh" };
    lim.template_ignores_thinking = true;
    lim.default_reasoning_effort = "high";
    bool lowest = false;
    for (const char* body : kOff) {
        lowest = false;
        CHECK_EQ(rendered(stock(), lim, body, &lowest),
                 render(stock(), hello(), json::array(), true, true, "low").prompt);
        CHECK(lowest);
    }
    CHECK_EQ(rendered(stock(), lim, "{}", &lowest),
             render(stock(), hello(), json::array(), true, true, "high").prompt);
    CHECK(!lowest);

    /* The IQ8R file's template: Meta's plus these lines at the end of the generation prompt. */
    std::string src = read_file(kRoot + "/museglimmer15/chat_template.jinja");
    const std::string gen = "{{- '<|start|>assistant' -}}";
    const size_t at = src.rfind(gen);
    REQUIRE(at != std::string::npos);
    src.insert(at + gen.size(), "\n    {%- if enable_thinking is defined and enable_thinking is false and "
                                "not tools -%}\n        {{- ' to=user<|message|>' -}}\n    {%- endif -%}");
    ChatTemplate sw;
    REQUIRE(sw.load(src, "", "<|eot|>") >= 0);
    lim.template_ignores_thinking = false;
    for (const char* body : kOff) {
        if (std::string(body).find("kwargs\":{\"reasoning_effort") != std::string::npos) continue;
        lowest = true;
        const std::string p = rendered(sw, lim, body, &lowest);
        CHECK(!lowest);
        CHECK(p.ends_with("<|start|>assistant to=user<|message|>"));
        /* The level is what it was: the deployment's where only the switch is named, the template's
         * default where an effort word is. */
        const bool word = std::string(body).find("effort") != std::string::npos;
        CHECK_EQ(p, render(sw, hello(), json::array(), true, false, word ? "" : "high").prompt);
    }
}

/* The template's `is sameas false` lines (Python `is`) sit in its namespace-tool branch, which a chat
 * request never reaches: the chat layer takes function tools only, and the Responses route flattens a
 * namespace's tools to `<namespace>__<name>` functions before the template. So a namespace sent here
 * is refused before rendering, and the sameas semantics are covered by chat_test's
 * sameas_and_unparenthesized_tests_follow_jinja2_semantics. */
TEST(a_namespace_tool_is_refused_before_the_template_renders) {
    const Render r = render(stock(), hello(), namespace_tools());
    CHECK(r.status < 0);
    CHECK(r.error.find("Unsupported tool type") != std::string::npos);
    /* The function tool beside it renders whole on its own. */
    const json plain = json::array({ namespace_tools()[1] });
    const Render ok = render(stock(), hello(), plain);
    REQUIRE(ok.status >= 0);
    CHECK(ok.prompt.find("\"plain_fn\"") != std::string::npos);
}

TEST(an_agent_turn_the_template_writes_reads_back_without_channel_headers) {
    /* The assistant turn of agent_history() as the template renders it, from just after the
     * generation prompt (`<|start|>assistant`) to the turn's end. */
    const json one = json::array({ agent_history()[0], agent_history()[1], agent_history()[2] });
    const Render r = render(stock(), one, tools(), false);
    REQUIRE(r.status >= 0);
    const std::string head = "<|start|>assistant";
    const size_t at = r.prompt.find(head);
    REQUIRE(at != std::string::npos);
    const std::string reply = r.prompt.substr(at + head.size());
    CHECK(reply.starts_with(" to=self<|message|>Two cities, two calls.<|eom|>"));
    CHECK(reply.find("<|start|>assistant to=commentary<|message|>Checking both.<|eom|>") != std::string::npos);
    CHECK(reply.ends_with("</atem:function_calls><|eot|>"));

    const auto rp = muse_parser(&tools());
    REQUIRE(rp);
    const ReplyMessage m = reply_parse(*rp, reply);
    CHECK_EQ(m.reasoning, std::string("Two cities, two calls."));
    CHECK_EQ(m.content, std::string("Checking both."));
    REQUIRE(m.calls.size() == 2);
    CHECK_EQ(m.calls[0].name, std::string("weather"));
    CHECK(json::parse(m.calls[0].arguments) == json::parse(R"({"city":"Paris"})"));
    CHECK_EQ(m.calls[1].name, std::string("weather"));
    CHECK(json::parse(m.calls[1].arguments) == json::parse(R"({"city":"Oslo"})"));
    CHECK(m.content.find("to=") == std::string::npos);
    CHECK(m.content.find("<|") == std::string::npos);
    CHECK(m.reasoning.find("<|") == std::string::npos);

    /* A plain answer turn reads back as its text. */
    const json ans = json::parse(R"([{"role":"user","content":"Hi"},
        {"role":"assistant","reasoning_content":"Greet.","content":"Hello there."}])");
    const Render a = render(stock(), ans, json::array(), false);
    REQUIRE(a.status >= 0);
    const size_t aat = a.prompt.find(head);
    REQUIRE(aat != std::string::npos);
    const ReplyMessage am = reply_parse(*muse_parser(nullptr), a.prompt.substr(aat + head.size()));
    CHECK_EQ(am.reasoning, std::string("Greet."));
    CHECK_EQ(am.content, std::string("Hello there."));
    CHECK(am.calls.empty());
}
