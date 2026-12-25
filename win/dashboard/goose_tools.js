const levels = new Map([
  ["ask_before", "Ask before use"], ["always_allow", "Always allow"], ["never_allow", "Never allow"],
]);

function add(parent, tag, text = "", className = "") {
  const node = document.createElement(tag);
  node.textContent = text;
  if (className) node.className = className;
  parent.append(node);
  return node;
}

function button(parent, text, action, style = "secondary") {
  const node = add(parent, "button", text, style);
  node.type = "button";
  node.addEventListener("click", action);
  return node;
}

export function revealApproval(panel) {
  const viewport = panel.closest(".conversation");
  // Keep the heading for ordinary calls. For long arguments, show the
  // repeated tool identity and the actual decision controls together.
  const tall = viewport && panel.offsetHeight > viewport.clientHeight;
  panel.scrollIntoView({ block: tall ? "end" : "start" });
}

export function mountTurnApproval(host, { tool, session, command }) {
  const approval = tool.permission;
  const panel = add(host, "section", "", "permission");
  add(panel, "strong", "Allow Goose to run this tool?").setAttribute("role", "status");
  add(panel, "p", "Working folder: " + approval.workspace, "hint");
  add(panel, "p", "Allow once runs this action with your Windows account’s filesystem permissions.", "hint");
  if (tool.input) add(panel, "pre", tool.input);
  if (!tool.input || tool.input_incomplete) {
    add(panel, "p", "The full tool inputs are required to approve this call.", "hint");
  }
  const actions = add(panel, "div", "", "composer-actions");
  add(actions, "strong", "Tool: " + (tool.title || tool.native_tool?.toolName || "Goose tool"));
  for (const option of [...approval.options].sort((a, b) => (a.label === "Allow once") - (b.label === "Allow once"))) {
    button(actions, option.label, async () => {
      for (const item of actions.querySelectorAll("button")) item.disabled = true;
      const ok = await command("permission", { session, request: approval.id, option: option.id });
      if (!ok) for (const item of actions.querySelectorAll("button")) item.disabled = false;
    }, option.label === "Allow once" ? "primary" : "secondary");
  }
  return panel;
}

function fieldControl(host, name, field) {
  const label = field.title || name;
  if (field.type === "array") {
    const group = add(host, "fieldset", "", "elicitation-choices");
    add(group, "legend", label);
    if (field.description) add(group, "p", field.description, "hint");
    const inputs = field.choices.map(({ value, label }) => {
      const row = add(group, "label");
      const input = add(row, "input");
      input.type = "checkbox";
      input.value = value;
      input.checked = field.default?.includes(value) || false;
      row.append(document.createTextNode(label));
      return input;
    });
    return () => {
      const selected = inputs.filter(input => input.checked).map(input => input.value);
      return selected.length || field.required ? selected : undefined;
    };
  }
  const wrapper = add(host, "label", "", "elicitation-field");
  add(wrapper, "span", label);
  if (field.description) add(wrapper, "span", field.description, "hint");
  const options = field.type === "boolean" ? [{ value: "false", label: "No" }, { value: "true", label: "Yes" }] :
    field.choices;
  if (options) {
    const select = add(wrapper, "select");
    select.required = field.required;
    select.append(new Option(field.required ? "Choose an answer" : "Leave unanswered", ""));
    options.forEach((option, index) => select.append(new Option(option.label, String(index))));
    const initial = options.findIndex(option => option.value === String(field.default));
    if (initial >= 0) select.value = String(initial);
    return () => {
      if (select.value === "") return undefined;
      const value = options[Number(select.value)].value;
      return field.type === "boolean" ? value === "true" : value;
    };
  }
  const input = add(wrapper, "input");
  input.autocomplete = "off";
  const numeric = field.type === "number" || field.type === "integer";
  if (numeric) {
    input.type = "number";
    input.step = field.type === "integer" ? "1" : "any";
    if (field.minimum !== null) input.min = field.minimum;
    if (field.maximum !== null) input.max = field.maximum;
    input.required = field.required;
  } else {
    input.type = ({ date: "date", email: "email", uri: "url" })[field.format] || "text";
    input.minLength = field.minLength;
    input.maxLength = field.maxLength;
    input.required = field.required && field.minLength > 0;
    if (field.format === "date-time") input.placeholder = "2026-12-09T12:30:00-06:00";
  }
  input.value = field.default ?? "";
  return () => input.value === "" && !field.required ? undefined :
    numeric ? input.valueAsNumber : input.value;
}

function mountForm(host, card, session, command) {
  const form = add(host, "form", "", "elicitation-form");
  form.autocomplete = "off";
  add(form, "strong", card.requester ? "Tool question from " + card.requester : "Tool question")
    .setAttribute("role", "status");
  if (card.message) add(form, "p", card.message);
  const controls = Object.entries(card.fields).map(([name, field]) => [name, fieldControl(form, name, field)]);
  add(form, "p", "Your answers are kept in this chat’s Goose history and are removed when you delete the chat.", "hint");
  const actions = add(form, "div", "", "composer-actions");
  let sending = false;
  async function respond(action) {
    if (sending) return;
    sending = true;
    const body = { session, request: card.id, action };
    if (action === "accept") body.content = Object.fromEntries(controls.map(([name, read]) => [name, read()]));
    for (const item of form.elements) item.disabled = true;
    if (await command("elicitation", body)) form.reset();
    for (const item of form.elements) item.disabled = false;
    sending = false;
  }
  button(actions, "Cancel", () => void respond("cancel"));
  button(actions, "Decline", () => void respond("decline"));
  const submit = add(actions, "button", "Submit answers", "primary");
  submit.type = "submit";
  form.addEventListener("submit", event => {
    event.preventDefault();
    void respond("accept");
  });
  return form;
}

function toolBlock(host, block) {
  if (block.type === "text") add(host, "pre", block.text);
  else if (block.type === "diff") {
    add(host, "p", block.path || "Changed file");
    if ("oldText" in block) add(host, "pre", block.oldText, "tool-diff-before").setAttribute("aria-label", "Before");
    if ("newText" in block) add(host, "pre", block.newText, "tool-diff-after").setAttribute("aria-label", "After");
  } else if (block.type === "resource") {
    const resource = block.resource || {};
    add(host, "p", ["Resource", resource.uri, resource.mimeType].filter(Boolean).join(" · "));
  } else {
    const names = { image: "Image", audio: "Audio", resource_link: "Resource link", terminal: "Terminal" };
    if (names[block.type]) {
      add(host, "p", [names[block.type], block.title || block.name || block.uri || block.terminalId, block.mimeType]
        .filter(Boolean).join(" · "));
    }
  }
}

function toolDetails(details, tool) {
  details.replaceChildren();
  add(details, "summary", "Arguments and results");
  if (tool.input) {
    add(details, "p", tool.input_incomplete ? "Arguments (partial)" : "Arguments", "hint");
    add(details, "pre", tool.input);
  }
  if (tool.form_result_private) {
    add(details, "p", "Results from this call may contain form answers and are hidden in the transcript.", "hint");
  } else if (tool.content?.length) {
    add(details, "p", "Results", "hint");
    for (const block of tool.content) toolBlock(details, block);
  } else if (tool.output) add(details, "pre", tool.output);
  for (const location of tool.locations || []) {
    if (location.path) add(details, "p", location.path + (location.line ? ":" + location.line : ""), "hint");
  }
  details.hidden = !(tool.input || tool.form_result_private || tool.content?.length || tool.output ||
    tool.locations?.length);
}

function status(tool, waiting) {
  if (tool.permission) return "Awaiting permission";
  if (waiting) return "Waiting for an answer";
  return [tool.status?.replaceAll("_", " "), tool.decision].filter(Boolean).join(" · ");
}

function cardFor(thread) {
  const row = add(thread, "article", "", "inline-tool");
  row.tabIndex = -1;
  return { row, heading: add(row, "strong"), meta: add(row, "p", "", "hint"),
    details: add(row, "details"), actions: add(row, "div", "", "tool-actions") };
}

export function createToolTranscript({ thread, dock, summary, list, attention, command }) {
  const cards = new Map();
  const interactions = new Map();
  const visibility = new IntersectionObserver(entries => {
    for (const entry of entries) {
      if (entry.target === dock.controls) dock.hidden = entry.intersectionRatio >= 1;
    }
  }, { root: thread.parentElement, threshold: 1 });
  let session;
  let summaryKey = "";
  function render(chat, messages, messageRows) {
    chat ||= {};
    if (session !== chat.session) {
      for (const card of cards.values()) card.row.remove();
      for (const node of interactions.values()) node.remove();
      cards.clear();
      interactions.clear();
      session = chat.session;
      summaryKey = "";
    }
    const tools = chat.tools || [];
    const { forms = [], notices = [] } = chat.elicitation || {};
    const byNative = new Map(messages.filter(message => message.anchor?.message_id)
      .map(message => [message.anchor.message_id, message.id]));
    const tails = new Map();
    const keep = new Set();
    const interact = new Set();
    const pending = [];
    function place(node, after) {
      const tail = tails.get(after) || messageRows.get(after);
      // A turn can start before ACP has attached a native anchor.
      if (tail && tail.nextElementSibling !== node) tail.after(node);
      else if (!tail && node.parentElement !== thread) thread.append(node);
      tails.set(after, node);
    }
    function question(card, host, isForm) {
      let node = interactions.get(card.id);
      if (node && isForm !== (node.tagName === "FORM")) {
        node.remove();
        node = undefined;
      }
      if (!node) {
        node = isForm ? mountForm(host, card, session, command) :
          add(host, "p", card.message, "tool-question-notice");
        if (!isForm) node.setAttribute("role", "status");
        interactions.set(card.id, node);
      } else if (host !== thread && node.parentElement !== host) {
        host.append(node);
      }
      interact.add(card.id);
      if (isForm) pending.push(node);
      return node;
    }
    const attached = new Set();
    for (const tool of tools) {
      const formsForTool = forms.filter(form => form.tool === tool.id);
      const notesForTool = notices.filter(note => note.tool === tool.id);
      const after = byNative.get(tool.anchor?.message_id) || byNative.get(tool.after_native) || tool.after;
      if (!messageRows.has(after) && !tool.permission && !formsForTool.length && !notesForTool.length) continue;
      keep.add(tool.id);
      if (!cards.has(tool.id)) cards.set(tool.id, cardFor(thread));
      const card = cards.get(tool.id);
      const title = tool.title || tool.native_tool?.toolName || "Goose tool";
      card.heading.textContent = title;
      card.meta.textContent = status(tool, formsForTool.length);
      const fingerprint = JSON.stringify([tool.input, tool.input_incomplete, tool.content, tool.output,
        tool.locations, tool.form_result_private]);
      if (card.fingerprint !== fingerprint) {
        toolDetails(card.details, tool);
        card.fingerprint = fingerprint;
      }
      const approvalKey = tool.permission ? JSON.stringify([title, tool.permission, tool.input, tool.input_incomplete]) : "";
      if (card.approvalKey !== approvalKey) {
        card.approval?.remove();
        card.approval = tool.permission ? mountTurnApproval(card.actions, { tool, session, command }) : null;
        card.approvalKey = approvalKey;
      }
      if (card.approval) pending.push(card.approval);
      for (const form of formsForTool) {
        question(form, card.actions, true);
        attached.add(form.id);
      }
      for (const note of notesForTool) {
        question(note, card.actions, false);
        attached.add(note.id);
      }
      place(card.row, messageRows.has(after) ? after : null);
    }
    for (const [cardsToPlace, isForm] of [[forms, true], [notices, false]]) {
      for (const card of cardsToPlace) {
        if (!attached.has(card.id)) place(question(card, thread, isForm), card.after);
      }
    }
    for (const [id, card] of cards) {
      if (!keep.has(id)) {
        card.row.remove();
        cards.delete(id);
      }
    }
    for (const [id, node] of interactions) {
      if (!interact.has(id)) {
        node.remove();
        interactions.delete(id);
      }
    }
    attention.hidden = !pending.length;
    attention.parentElement.setAttribute("aria-label", pending.length ? "Sandbox, tool response pending" : "Sandbox");
    const target = pending[0];
    if (target && !dock.firstElementChild) {
      button(dock, "Review pending tool request", () => {
        const element = dock.target;
        if (element.matches(".permission")) revealApproval(element);
        else element.scrollIntoView({ block: "start" });
        (element.querySelector("input, select, button") || element).focus({ preventScroll: true });
      });
    } else if (!target) dock.replaceChildren();
    const changed = dock.target !== target;
    if (changed) {
      visibility.disconnect();
      dock.hidden = false;
      dock.target = target;
      dock.controls = target?.querySelector(".composer-actions") || target;
      if (dock.controls) visibility.observe(dock.controls);
    }
    summary.hidden = !tools.length;
    const key = JSON.stringify([tools, forms.map(form => form.tool)]);
    if (key !== summaryKey) {
      list.replaceChildren();
      for (const tool of tools) {
        const row = add(list, "article", "", "tool-row");
        add(row, "strong", tool.title);
        add(row, "p", status(tool, forms.some(form => form.tool === tool.id)), "hint");
        toolDetails(add(row, "details"), tool);
      }
      summaryKey = key;
    }
    return changed && target?.matches(".permission") ? target : null;
  }
  return { render };
}

export function mountToolPermissionEditor(host, { json, chat, dialog }) {
  const details = add(host, "details", "", "model-section tool-permission-editor");
  const summary = add(details, "summary", "Tool permissions");
  add(summary, "span", "Rules apply across chats", "hint");
  add(details, "p", "Effective permissions are shown for the current chat. Always allow lets a tool run without asking.", "hint");
  const info = add(details, "p", "", "hint");
  info.setAttribute("role", "status");
  const groups = add(details, "div", "", "tool-permission-groups");
  let key = "";
  let request = 0;
  let writing = false;
  function identity(current) {
    return JSON.stringify([current?.session, current?.extension_revision, current?.state, current?.busy]);
  }
  function disabled() {
    const current = chat();
    return writing || !current || current.state !== "ready" || current.busy || current.operating;
  }
  function statusText(message, error = false) {
    info.textContent = message;
    info.classList.toggle("error", error);
  }
  function updateButtons() {
    for (const button of groups.querySelectorAll("button")) button.disabled = disabled();
  }
  async function load() {
    const current = chat();
    const serial = ++request;
    key = identity(current);
    groups.replaceChildren();
    if (current?.state !== "ready" || current.busy) {
      statusText("Open a chat and wait for Goose to finish before browsing its tools.");
      return;
    }
    const params = new URLSearchParams({ session: current.session, extension_revision: current.extension_revision });
    statusText("Reading tool permissions…");
    try {
      const inventory = await json("/api/goose/tool-permissions?" + params, undefined, 45_000);
      if (request !== serial || identity(chat()) !== key) return;
      statusText(inventory.sync_error || (inventory.groups.length ? "" : "Goose reported no tools for this chat."),
        Boolean(inventory.sync_error));
      for (const group of inventory.groups) {
        const section = add(groups, "section", "", "tool-permission-group");
        add(section, "strong", group.name);
        if (group.status !== "loaded" || !group.tools.length) {
          add(section, "p", group.status === "failed" ? "Extension failed to load." :
            group.status === "unavailable" ? "Extension inventory changed." : "No tools reported.", "hint");
        }
        for (const item of group.tools) {
          const row = add(section, "div", "", "tool-rule");
          const heading = add(row, "div");
          add(heading, "strong", item.name);
          if (item.description) add(heading, "p", item.description, "hint");
          const effective = add(heading, "p", "Effective rule: " +
            (levels.get(item.permission) || "Goose mode default"), "hint");
          const controls = add(row, "div", "", "tool-rule-controls");
          const select = add(controls, "select");
          select.setAttribute("aria-label", "Permission for " + item.name);
          if (!item.permission) select.append(new Option("Choose a rule", ""));
          for (const [value, text] of levels) select.append(new Option(text, value));
          select.value = item.permission || "";
          button(controls, "Save rule", async () => {
            const level = select.value;
            if (disabled() || !levels.has(level)) return;
            const confirmed = level === "always_allow";
            if (confirmed && !window.confirm("Always allow " + item.name + " in Goose chats in this app?")) return;
            writing = true;
            updateButtons();
            try {
              const result = await json("/api/goose/tool-permissions", {
                session: current.session, extension_revision: inventory.revision, tool: item.name,
                permission: level, confirmed,
              }, 45_000);
              if (serial === request) {
                select.value = result.permission;
                effective.textContent = "Effective rule: " + levels.get(result.permission);
                statusText("Saved globally and verified for this chat.");
              }
            } catch (error) {
              if (serial === request) statusText(error.message, true);
            } finally {
              writing = false;
              updateButtons();
              if (dialog.open && details.open && key !== identity(chat())) void load();
            }
          });
        }
      }
      updateButtons();
    } catch (error) {
      if (serial === request) statusText(error.message, true);
    }
  }
  details.addEventListener("toggle", () => { if (details.open && dialog.open) void load(); });
  dialog.addEventListener("close", () => { ++request; key = ""; });
  return {
    refresh() {
      if (!details.open || !dialog.open || writing) return;
      if (key !== identity(chat())) void load();
      else updateButtons();
    },
  };
}
