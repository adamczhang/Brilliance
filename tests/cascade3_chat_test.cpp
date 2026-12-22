/* cascade3_chat_test.cpp -- Nemotron-Labs-Cascade-3-30B-A3B's chat template, as its containers embed
 * it (tests/data/chat/cascade3/chat_template.jinja, NVIDIA's), with the reply format derived from it
 * as the server does: the thinking switch, no reasoning levels, and tool calls in its XML form. */
#include "rad_test.h"
#include "text/chat.h"
#include "text/chatfmt.h"
#include "text/chatparse.h"
#include "util/json.h"

#include <string>

using namespace rad;
using json = Json;

namespace {

const std::string& source() {
    static const std::string s =
        read_file(std::string(RAD_CHAT_FIXTURES) + "/cascade3/chat_template.jinja");
    return s;
}

ChatTemplate& tmpl() {
    static ChatTemplate* t = [] {
        auto* x = new ChatTemplate();
        CHECK(!source().empty());
        CHECK_EQ(x->load(source(), "<s>", "<|im_end|>"), RAD_OK);
        return x;
    }();
    return *t;
}

const json& tools() {
    static const json t = json::parse(R"([
      {"type":"function","function":{"name":"weather","description":"The weather in a city.",
       "parameters":{"type":"object","properties":{"city":{"type":"string"},
                     "days":{"type":"integer"}},"required":["city"]}}}
    ])");
    return t;
}

const json& hello() {
    static const json m = json::parse(R"([{"role":"user","content":"Hello"}])");
    return m;
}

ChatPrompt render(const json& messages, const json& tl, bool think = true,
                  const char* effort = nullptr) {
    ChatOptions opt;
    opt.quiet = true;
    opt.add_generation_prompt = true;
    opt.enable_thinking = think;
    if (effort) opt.template_kwargs["reasoning_effort"] = json(effort).dump();
    ChatPrompt p;
    CHECK(tmpl().apply(messages, tl, opt, &p) >= 0);
    return p;
}

std::shared_ptr<const ReplyParser> parser(const ChatPrompt& p, const json* tl) {
    ChatFormat f;
    std::string refused, why;
    CHECK_OK(chat_format_from_template(source(), "<s>", "<|im_end|>", &f, &refused, &why));
    CHECK_EQ(refused, std::string());
    std::shared_ptr<const ReplyFormat> rf;
    std::shared_ptr<const ReplyParser> rp;
    CHECK_OK(ReplyFormat::compile(f, &rf, &why));
    ReplyOptions ro;
    ro.generation_prompt = p.generation_prompt;
    ro.tools = tl;
    ro.terminators = { "<|im_end|>" };
    if (rf) CHECK_OK(ReplyParser::create(rf, ro, &rp, &why));
    return rp;
}

}  // namespace

/* Thinking is the template's default; off closes an empty block in the prompt. A reasoning effort
 * renders nothing: the template has no levels. */
TEST(cascade3_thinking_is_a_switch_with_no_levels) {
    const std::string on = render(hello(), json::array()).prompt;
    const std::string off = render(hello(), json::array(), false).prompt;
    CHECK(on.ends_with("<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>"));
    CHECK(off.ends_with(
        "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think></think>"));
    for (const char* e : { "low", "medium", "high" })
        CHECK_EQ(render(hello(), json::array(), true, e).prompt, on);
}

TEST(cascade3_replies_split_reasoning_from_the_answer) {
    const auto on = parser(render(hello(), json::array()), nullptr);
    REQUIRE(on);
    const ReplyMessage a = reply_parse(*on, "Greet them.</think>Hello there.<|im_end|>");
    CHECK_EQ(a.reasoning, std::string("Greet them."));
    CHECK_EQ(a.content, std::string("Hello there."));
    const auto off = parser(render(hello(), json::array(), false), nullptr);
    REQUIRE(off);
    const ReplyMessage b = reply_parse(*off, "Hello there.<|im_end|>");
    CHECK_EQ(b.reasoning, std::string());
    CHECK_EQ(b.content, std::string("Hello there."));
}

/* Two calls in one turn, typed by the request's schema; the same turn goes back into the prompt in
 * the form the model writes. */
TEST(cascade3_parallel_tool_calls_round_trip) {
    const json ask = json::parse(R"([{"role":"user","content":"Paris and Oslo?"}])");
    const ChatPrompt p = render(ask, tools());
    CHECK(p.prompt.find("<tools>\n<function>\n<name>weather</name>") != std::string::npos);
    const auto rp = parser(p, &tools());
    REQUIRE(rp);
    const std::string calls =
        "<tool_call>\n<function=weather>\n<parameter=city>\nParis\n</parameter>\n"
        "<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=weather>\n<parameter=city>\nOslo\n</parameter>\n</function>\n"
        "</tool_call>\n";
    const ReplyMessage m = reply_parse(*rp, "Two cities.</think>" + calls + "<|im_end|>");
    CHECK_EQ(m.reasoning, std::string("Two cities."));
    CHECK_EQ(m.content, std::string());
    REQUIRE_EQ(m.calls.size(), (size_t)2);
    CHECK_EQ(m.calls[0].name, std::string("weather"));
    CHECK(json::parse(m.calls[0].arguments) == json::parse(R"({"city":"Paris","days":3})"));
    CHECK(json::parse(m.calls[1].arguments) == json::parse(R"({"city":"Oslo"})"));

    json turn = ask;
    turn.push_back(json::parse(R"({"role":"assistant","reasoning_content":"Two cities.","content":"",
      "tool_calls":[
       {"id":"a","type":"function","function":{"name":"weather","arguments":"{\"city\":\"Paris\",\"days\":3}"}},
       {"id":"b","type":"function","function":{"name":"weather","arguments":"{\"city\":\"Oslo\"}"}}]})"));
    turn.push_back(json::parse(R"({"role":"tool","tool_call_id":"a","content":"14 C"})"));
    turn.push_back(json::parse(R"({"role":"tool","tool_call_id":"b","content":"2 C"})"));
    const std::string back = render(turn, tools()).prompt;
    CHECK(back.find("<think>Two cities.</think>\n" + calls) != std::string::npos);
    CHECK(back.ends_with("<tool_response>\n14 C\n</tool_response>\n<tool_response>\n2 C\n"
                         "</tool_response>\n<|im_end|>\n<|im_start|>assistant\n<think>"));
}

RAD_TEST_MAIN()
