import { findModelProfile, json } from "./dashboard.js";
import { termButton } from "./glossary.js";

function add(parent, tag, text = "", className = "") {
  const node = document.createElement(tag);
  node.textContent = text;
  if (className) node.className = className;
  parent.append(node);
  return node;
}

function button(parent, label, action) {
  const node = add(parent, "button", label, "secondary");
  node.type = "button";
  node.addEventListener("click", action);
  return node;
}

function tokenCount(value) {
  return Number.isSafeInteger(value) && value >= 0 ? value.toLocaleString() : "";
}

function money(cost) {
  if (!cost || !Number.isFinite(cost.amount) || cost.amount < 0 ||
      !/^[A-Z]{3}$/.test(cost.currency)) return "";
  const price = cost.amount > 0 && cost.amount < 0.000001 ? "< " +
    new Intl.NumberFormat(undefined, { style: "currency", currency: cost.currency,
      maximumFractionDigits: 6 }).format(0.000001) :
    new Intl.NumberFormat(undefined, { style: "currency", currency: cost.currency,
      maximumFractionDigits: 6 }).format(cost.amount);
  const source = cost.source === "estimated" ? " (canonical pricing estimate)" :
    cost.source === "provider_reported" ? " (provider reported)" : "";
  return price + source;
}

export function renderContextMessage(row, message) {
  let thought = row.querySelector(".context-thought");
  if (typeof message.thought === "string" && message.thought.trim()) {
    if (!thought) {
      thought = add(row, "details", "", "context-thought");
      add(thought, "summary", "Model thinking");
      add(thought, "div", "", "context-thought-text");
      row.querySelector(".message-text")?.before(thought);
    }
    const content = thought.lastElementChild;
    if (content.textContent !== message.thought) content.textContent = message.thought;
  } else {
    thought?.remove();
  }
  renderReplyDetails(row, message);
}

function renderReplyDetails(row, message) {
  const metrics = message.metrics || {};
  const stats = message.message_usage || {};
  const rate = Number.isFinite(metrics.decode) && metrics.decode >= 0 ? `${metrics.decode.toFixed(1)} tok/s` : "";
  const budget = tokenCount(metrics.context);
  const entries = [
    ["Generation rate", rate],
    ["Prompt tokens", tokenCount(metrics.prompt)],
    ["Prompt budget", budget && `${budget} tokens`],
    ["Generated tokens", tokenCount(metrics.completion)],
    ["Input tokens", tokenCount(stats.inputTokens)],
    ["Output tokens", tokenCount(stats.outputTokens)],
    ["Total tokens", tokenCount(stats.totalTokens)],
    ["Cache-read tokens", tokenCount(stats.cacheReadTokens)],
    ["Cache-write tokens", tokenCount(stats.cacheWriteTokens)],
    ["Cost", money({ amount: stats.cost, currency: "USD", source: stats.costSource })],
  ].filter(([, value]) => value);
  let details = row.querySelector(".context-message-details");
  if (!entries.length) {
    details?.remove();
    return;
  }
  if (stats.isCompaction) entries.unshift(["Turn", "Compaction"]);
  if (!details) {
    details = add(row, "details", "", "context-message-details hint");
    add(details, "summary", "Details").setAttribute("aria-label", "Reply details");
    add(details, "dl");
  }
  const values = JSON.stringify(entries);
  if (details.dataset.values === values) return;
  details.dataset.values = values;
  const list = details.lastElementChild;
  list.replaceChildren();
  for (const [label, value] of entries) {
    add(list, "dt", label);
    add(list, "dd", value);
  }
}

export function renderContextNotices(thread, messages, notices, rows) {
  const nodes = new Map(Array.from(thread.querySelectorAll(":scope > .context-notice"),
    (node) => [node.dataset.notice, node]));
  const ordered = new Map();
  const before = messages[0]?.time;
  for (const notice of notices) {
    if (typeof notice.id !== "string" || typeof notice.text !== "string") continue;
    let anchor = rows.get(notice.after);
    if (!anchor && notice.after && before && notice.time < before) continue;
    if (!anchor && notice.time !== undefined) {
      const prior = messages.findLast((message) => message.time <= notice.time);
      anchor = rows.get(prior?.id);
    }
    const after = ordered.get(anchor) || anchor;
    const node = nodes.get(notice.id) || add(thread, "p", "", "context-notice hint");
    node.dataset.notice = notice.id;
    if (node.textContent !== notice.text) node.textContent = notice.text;
    node.classList.toggle("context-failed", Boolean(notice.failed));
    if (after && after.nextElementSibling !== node) after.after(node);
    else if (!after && thread.firstElementChild !== node) thread.prepend(node);
    ordered.set(anchor, node);
    nodes.delete(notice.id);
  }
  for (const node of nodes.values()) node.remove();
}

function scope(context) {
  return JSON.stringify(context?.identity || null);
}

function renderReport(parent, report) {
  if (!report) return;
  if (report.unavailable) {
    add(parent, "p", "This ACP server does not provide a context breakdown.", "hint");
    return;
  }
  if (report.providerManagesContext) {
    add(parent, "p", "This provider manages its own context.", "hint");
    return;
  }
  const { model } = report;
  const used = tokenCount(report.totalTokens);
  const limit = tokenCount(model.contextLimit);
  add(parent, "p", [model.modelName, used + (limit ? " / " + limit : "") + " tokens (Goose estimate)"]
    .filter(Boolean).join(" · "));
  if (report.autoCompactionPending) add(parent, "p", "Goose expects to compact before the next prompt.", "hint");
  if (!report.segments.length) return;
  const list = add(parent, "ul", "", "xray-segments");
  for (const segment of report.segments) {
    const section = add(list, "li");
    const group = segment.parts.length ? add(section, "details") : section;
    const heading = add(group, segment.parts.length ? "summary" : "div", "", "xray-segment");
    add(heading, "span", segment.label || segment.category || "Context");
    add(heading, "span", tokenCount(segment.tokenCount), "xray-count");
    if (segment.source) add(group, "p", segment.source, "hint");
    if (!segment.parts.length) continue;
    const parts = add(group, "ul", "", "xray-parts");
    for (const part of segment.parts) {
      const item = add(parts, "li", "", "xray-segment");
      add(item, "span", part.source ? part.label + " · " + part.source : part.label || "Context");
      add(item, "span", tokenCount(part.tokenCount), "xray-count");
    }
  }
}

// Goose spends about 9K tokens on instructions and tools before the first message.
export const CONTEXT_CANT_CHAT = 12288;
export const CONTEXT_SHORT_CHAT = 20480;

export function smallContextNotice(chat) {
  const tokens = chat?.local ? chat.model_context : null;
  if (!Number.isSafeInteger(tokens) || tokens <= 0 || tokens >= CONTEXT_SHORT_CHAT) return "";
  return tokens < CONTEXT_CANT_CHAT ?
    `This model is loaded with ${tokens.toLocaleString()} tokens of context. Sandbox uses about 6K tokens in Chat or 9K in Agent mode before your first message. Replies may fail. Raise Context tokens and load again.` :
    `This model is loaded with ${tokens.toLocaleString()} tokens of context, enough for short chats only. Raise Context tokens for longer ones.`;
}

const sizeMount = document.querySelector('[data-sandbox-mount="context"]');
if (sizeMount) {
  const note = document.createElement("p");
  note.id = "context-size-note";
  note.className = "hint context-size-note";
  note.hidden = true;
  const text = add(note, "span");
  const open = add(note, "button", "Open Local Models", "secondary");
  open.type = "button";
  let shown = null;
  open.addEventListener("click", async () => {
    await findModelProfile(shown?.model);
    const settings = document.getElementById("context-picker");
    if (settings) settings.open = true;
    document.getElementById("context")?.focus();
  });
  sizeMount.before(note);
  document.getElementById("chat").addEventListener("sandboxchange", ({ detail }) => {
    shown = detail;
    const message = smallContextNotice(detail);
    note.hidden = !message;
    if (text.textContent !== message) text.textContent = message ? message + " " : "";
  });
}

const mount = document.querySelector('[data-sandbox-mount="context"]');
if (mount) {
  mount.classList.add("sandbox-context");
  const meterButton = button(mount, "", openDialog);
  meterButton.setAttribute("aria-haspopup", "dialog");
  const meter = add(meterButton, "meter");
  meter.setAttribute("aria-hidden", "true");
  const label = add(meterButton, "span");
  add(meterButton, "span", "Details", "hint");
  termButton(mount, "sandbox");
  const dialog = add(document.body, "dialog", "", "context-xray");
  dialog.setAttribute("aria-labelledby", "context-xray-title");
  const header = add(dialog, "div", "", "panel-head");
  add(header, "h2", "Context X-Ray").id = "context-xray-title";
  button(header, "Close", () => dialog.close()).autofocus = true;
  const totals = add(dialog, "p", "", "hint");
  const status = add(dialog, "p", "", "hint");
  status.setAttribute("role", "status");
  const breakdown = add(dialog, "div", "", "xray-breakdown");
  const actions = add(dialog, "div", "", "context-xray-actions");
  const refresh = button(actions, "Refresh breakdown", () => void loadReport());
  const compact = button(actions, "Compact", () => void compactContext());
  let chat, report, error = "", loading = false, starting = false, serial = 0;

  function render() {
    const context = chat?.context;
    mount.hidden = !context || chat.state === "starting";
    if (!context) return;
    const { usage } = context;
    const used = tokenCount(usage.used);
    const limit = tokenCount(usage.limit);
    meter.hidden = !used || !limit || context.report === "managed";
    if (!meter.hidden) {
      meter.max = usage.limit;
      meter.value = Math.min(usage.used, usage.limit);
    }
    const known = used ? used + (limit ? " / " + limit : "") + " tokens" :
      limit ? limit + " token limit · usage unavailable" : "Usage unavailable";
    const text = "Context · " + (context.report === "managed" ? "Provider managed" : known);
    if (label.textContent !== text) {
      label.textContent = text;
      meterButton.setAttribute("aria-label", text + ". Details");
    }
    meterButton.disabled = chat.state !== "ready";
    const cost = money(usage.cost);
    const input = tokenCount(usage.totals.accumulatedInputTokens);
    const output = tokenCount(usage.totals.accumulatedOutputTokens);
    totals.textContent = [
      input && input + " session input tokens", output && output + " session output tokens",
      cost ? (usage.cost.partial ? "Known session cost " : "Session cost ") + cost :
        chat.local ? "Local inference · no provider charge" : "Session cost unavailable",
    ].filter(Boolean).join(" · ");
    const busy = chat.state !== "ready" || chat.busy || chat.operating || starting;
    refresh.disabled = Boolean(busy || loading || context.report === "unavailable");
    compact.disabled = Boolean(busy || loading || !context.can_compact || report?.providerManagesContext);
    status.textContent = starting || context.compacting ? "Compacting conversation…" :
      error || (loading ? "Loading context breakdown…" : "") || context.compact_block ||
      (chat.busy ? "Breakdown and Compact are available when this turn finishes." : "") ||
      (context.report === "managed" ? "This provider manages its own context." : "") ||
      (!context.can_compact ? "Compact becomes available when Goose supports it and the conversation has a reply." : "");
  }

  function openDialog() {
    if (dialog.open) return;
    dialog.showModal();
    void loadReport();
  }

  function clearReport() {
    serial += 1;
    loading = starting = false;
    report = null;
    error = "";
    breakdown.replaceChildren();
  }

  async function loadReport() {
    if (!chat?.context || refresh.disabled) return;
    const expected = chat.context;
    const request = ++serial;
    error = "";
    loading = true;
    render();
    try {
      const result = await json("/api/goose/context/report", expected.identity);
      if (request !== serial || scope({ identity: result.identity }) !== scope(chat?.context)) return;
      report = result;
      breakdown.replaceChildren();
      renderReport(breakdown, report);
    } catch (failure) {
      if (request === serial) error = failure.message;
    } finally {
      if (request === serial) {
        loading = false;
        render();
      }
    }
  }

  async function compactContext() {
    if (compact.disabled) return;
    const expected = chat.context;
    const request = ++serial;
    error = "";
    starting = true;
    render();
    try {
      await json("/api/goose/context/compact", expected.identity);
      if (request === serial) dialog.close();
    } catch (failure) {
      if (request === serial) error = failure.message;
    } finally {
      if (request === serial) {
        starting = false;
        render();
      }
    }
  }

  dialog.addEventListener("close", () => { clearReport(); render(); });
  document.getElementById("chat").addEventListener("sandboxchange", ({ detail }) => {
    const previous = chat?.context;
    chat = detail;
    if (scope(previous) !== scope(chat.context)) {
      clearReport();
      if (dialog.open && (previous?.identity.session !== chat.context?.identity.session ||
          previous?.identity.connection !== chat.context?.identity.connection ||
          previous?.identity.provider !== chat.context?.identity.provider ||
          previous?.identity.model !== chat.context?.identity.model)) dialog.close();
    }
    render();
  });
}
