/* mistral3_chat.h -- the reply format of Mistral's tekken v13+ chat models (Ministral 3, Mistral
 * Medium 3.5): what the server parses out of a reply and constrains a tool call with.
 *
 *   [THINK]reasoning[/THINK]answer
 *   answer[TOOL_CALLS]name[ARGS]{"json": "arguments"}[TOOL_CALLS]other[ARGS]{...}</s>
 *
 * Reasoning is opened by the model itself (the prompt never ends inside a block; reasoning_effort
 * "high" goes in the template's [MODEL_SETTINGS]), and a bare [TOOL_CALLS] inside an unclosed
 * block ends it, as llama.cpp's Ministral-3 parser and vLLM's Mistral parser read it. A call is
 * the name after [TOOL_CALLS] up to [ARGS], then one JSON object; v13 removed call ids from the
 * model's output, so the server's own ids name the calls. */
#pragma once

#include "rad_builder.h"

namespace mistral3 {

inline const RadChatFormat* chat_format_v13() {
    static const char* const kBreaks[]   = { "[TOOL_CALLS]" };
    static const char* const kTriggers[] = { "[TOOL_CALLS]" };
    static const RadChatFormat f = [] {
        RadChatFormat c{};
        c.struct_size         = (uint32_t)sizeof(RadChatFormat);
        c.name                = "plugin:mistral3";
        c.reasoning_open      = "[THINK]";
        c.reasoning_close     = "[/THINK]";
        c.reasoning_breaks    = kBreaks;
        c.n_reasoning_breaks  = 1;
        c.reasoning_in_prompt = RAD_CHAT_THINK_NEVER;
        c.name_prefix         = "[TOOL_CALLS]";
        c.name_suffix         = "[ARGS]";
        c.args_form           = RAD_CHAT_ARGS_OBJECT;
        c.triggers            = kTriggers;
        c.n_triggers          = 1;
        return c;
    }();
    return &f;
}

}  // namespace mistral3
