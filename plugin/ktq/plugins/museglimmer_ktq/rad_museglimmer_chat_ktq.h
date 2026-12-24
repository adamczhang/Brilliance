// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance arch/museglimmer (v2.10.1), modified for KTQ.
/* rad_museglimmer_chat_ktq.h -- Muse Glimmer ATEM reply format for museglimmer_ktq.
 *
 * Muse Glimmer 1.0 and 1.5 open their own channels after `<|start|>assistant`:
 *
 *   to=self<|message|> ...reasoning... <|eom|><|start|>assistant to=user<|message|> ...answer...
 *
 * Muse Glimmer 1.5 adds the `to=commentary<|message|>...<|eom|>` user-visible channel before tool
 * calls and consecutive multi-message ATEM tool calls (`to=TOOL1<|message|><atem:function_calls>...`
 * followed by `<|eom|><|start|>assistant to=TOOL2<|message|><atem:function_calls>...`). When built
 * against a Radiance SDK whose RadChatFormat exposes `commentary_open`, this helper sets that field.
 */
#pragma once

#include <rad_builder.h>

namespace museglimmer_ktq {

inline const RadChatFormat* muse_chat_format() {
    static const RadChatFormat f = [] {
        RadChatFormat x{};
        x.struct_size = (uint32_t)sizeof(x);
        x.name = "plugin:museglimmer_ktq";
        x.reasoning_open = "to=self<|message|>";
        x.reasoning_close = "<|eom|><|start|>assistant to=user<|message|>";
        static const char* const kBreaks[] = {"<atem:function_calls>"};
        x.reasoning_breaks = kBreaks;
        x.n_reasoning_breaks = 1;
        /* The model opens its own channel; the prompt carries none. */
        x.reasoning_in_prompt = RAD_CHAT_THINK_NEVER;
        x.content_open = "to=user<|message|>";
        x.section_open = "<atem:function_calls>";
        x.section_close = "</atem:function_calls>";
        /* Each call is its own assistant message on the tool's channel. */
        [](auto& r) {
            if constexpr (requires { r.call_channel_open; r.call_channel_close; }) {
                r.call_channel_open = "to=";
                r.call_channel_close = "<|message|>";
            }
        }(x);
        x.call_open = "<atem:invoke ";
        x.name_prefix = "name=\"";
        x.name_suffix = "\">";
        x.call_end = "</atem:invoke>";
        x.arg_prefix = "<atem:parameter name=\"";
        x.arg_name_suffix = "\">";
        x.arg_value_suffix = "</atem:parameter>";
        x.string_value = RAD_CHAT_VALUE_RAW;   /* Write string arguments raw. */
        x.other_value = RAD_CHAT_VALUE_JSON;   /* Write booleans, numbers, arrays, and objects as JSON. */
        x.value_newlines = 1;
        /* Set commentary_open when the Radiance SDK exposes it. */
        [](auto& r) {
            if constexpr (requires { r.commentary_open; })
                r.commentary_open = "to=commentary<|message|>";
        }(x);
        return x;
    }();
    return &f;
}

}  /* namespace museglimmer_ktq */
