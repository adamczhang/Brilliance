const base = "/api/goose/composer";

function node(parent, tag, text = "", className = "") {
  const element = document.createElement(tag);
  element.textContent = text;
  element.className = className;
  parent.append(element);
  return element;
}

function button(parent, label, click, disabled = false) {
  const element = node(parent, "button", label, "secondary");
  element.type = "button";
  element.disabled = disabled;
  element.addEventListener("click", click);
  return element;
}

function inputTrigger(input) {
  if (input.selectionStart !== input.selectionEnd) return null;
  const end = input.selectionStart;
  const before = input.value.slice(0, end);
  const slash = before.match(/^\s*\/([^\s/]*)$/u);
  if (slash) return { kind: "commands", start: before.indexOf("/"), end, query: slash[1] };
  const file = before.match(/(?:^|\s)@([^@\r\n]*)$/u);
  return file ? { kind: "files", start: end - file[1].length - 1, end, query: file[1] } : null;
}

function commandChoices(commands, query) {
  const needle = query.toLowerCase();
  return commands.flatMap((item) => {
    const label = "/" + item.name;
    if (!label.toLowerCase().startsWith("/" + needle)) return [];
    const kind = { builtin: "Built-in", recipe: "Recipe", skill: "Skill", prompt: "MCP prompt" }[item.kind];
    const choice = { ...item, label, kindLabel: kind || "Command" };
    if (item.kind !== "prompt") return [choice];
    if (item.name === "prompts") {
      return [{ ...choice, hint: "Optional extension name" }];
    }
    return [
      { ...choice, hint: "Enter a prompt name followed by key=value arguments" },
      { ...choice, label: "/prompt … --info", hint: "Inspect a prompt’s arguments", info: true },
    ];
  }).slice(0, 60);
}

export class SandboxComposer {
  constructor({ root, mount, field, input, json, refresh, controls, chat, workspace, submit }) {
    Object.assign(this, { root, field, input, json, refresh, controls, chat, workspace, submit });
    this.refs = [];
    this.items = [];
    this.request = 0;
    this.active = -1;
    this.queuePending = false;
    this.menu = node(field, "div", "", "composer-menu");
    this.menu.hidden = true;
    field.insertBefore(this.menu, input);
    if ("showPopover" in HTMLElement.prototype) {
      this.menu.popover = "manual";
      const position = () => { if (!this.menu.hidden) this.positionMenu(); };
      window.addEventListener("resize", position);
      field.closest(".chat-dock").addEventListener("scroll", position);
    }
    this.options = node(this.menu, "div", "", "composer-options");
    this.options.id = "composer-options";
    this.options.setAttribute("role", "listbox");
    this.menuStatus = node(this.menu, "p", "", "hint composer-menu-status");
    this.menuStatus.setAttribute("role", "status");
    input.setAttribute("aria-autocomplete", "list");
    input.setAttribute("aria-controls", this.options.id);
    this.chips = node(field, "ul", "", "attachment-previews composer-references");
    this.chips.setAttribute("aria-label", "Workspace file references");
    this.chips.hidden = true;
    field.insertBefore(this.chips, field.querySelector(".composer-footer"));
    this.panel = node(mount, "section", "", "composer-queue");
    this.panel.setAttribute("aria-label", "Queued drafts");
    this.list = node(this.panel, "ol");
    this.queueStatus = node(this.panel, "p", "", "hint");
    this.queueStatus.setAttribute("role", "status");
    this.resume = button(this.panel, "Send next", () => {
      const head = this.chat()?.composer?.queue[0];
      if (head) void this.queueAction("resume", head.id);
    });
    this.notice = node(mount, "p", "", "hint composer-notice");
    this.notice.setAttribute("role", "status");
    this.steerStatus = node(mount, "p", "", "hint composer-notice");
    this.steerStatus.setAttribute("role", "status");
    this.panel.hidden = this.notice.hidden = this.steerStatus.hidden = true;
    mount.hidden = false;
    this.queueButton = button(field.querySelector(".composer-actions"), "Queue draft", () => void submit("queue"));
    this.queueButton.hidden = true;
    this.steerButton = button(field.querySelector(".composer-actions"), "Steer reply", () => void submit("steer"));
    this.steerButton.hidden = true;
    input.addEventListener("input", () => {
      this.attempt = null;
      if (this.recipeName && !this.isSelectedRecipe()) this.recipeName = null;
      this.dismissed = null;
      this.scheduleMenu();
    });
    input.addEventListener("click", () => this.scheduleMenu());
    input.addEventListener("keyup", (event) => {
      if (["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) this.scheduleMenu();
    });
    input.addEventListener("blur", () => this.closeMenu());
    input.addEventListener("keydown", (event) => this.menuKey(event));
    // The stage 9 library publishes this event after changing shortcut mappings.
    window.addEventListener("recipeschange", () => {
      this.catalog = null;
      if (document.activeElement === input && inputTrigger(input)?.kind === "commands") this.scheduleMenu();
    });
  }

  isSelectedRecipe() {
    return this.input.value.trim().split(" ")[0].replace(/^\/+/u, "").toLowerCase() === this.recipeName?.toLowerCase();
  }

  scope() {
    return (this.chat()?.session || "") + "|" + this.workspace();
  }

  url(path, query = {}) {
    const params = new URLSearchParams(query);
    const id = this.chat()?.session;
    if (id) params.set("session", id);
    return base + path + "?" + params;
  }

  closeMenu(dismiss = false) {
    clearTimeout(this.timer);
    ++this.request;
    this.dismissed = dismiss ? this.input.value : null;
    if (!this.menu.hidden && this.menu.popover) this.menu.hidePopover();
    this.menu.hidden = true;
    this.input.removeAttribute("aria-activedescendant");
    this.items = [];
    this.active = -1;
  }

  scheduleMenu() {
    clearTimeout(this.timer);
    const trigger = inputTrigger(this.input);
    if (!trigger || this.input.disabled || this.dismissed === this.input.value) {
      this.closeMenu(this.dismissed === this.input.value);
      return;
    }
    const request = ++this.request;
    const scope = this.scope();
    this.setMenu(trigger, [], trigger.kind === "files" ? "Looking for files…" : "Loading commands…");
    this.timer = setTimeout(async () => {
      try {
        let data;
        if (trigger.kind === "commands") {
          if (this.catalog?.scope !== scope) {
            this.catalog = { scope, result: this.json(this.url("/commands")) };
          }
          const catalog = this.catalog;
          try {
            data = await catalog.result;
          } catch (error) {
            if (this.catalog === catalog) this.catalog = null;
            throw error;
          }
        } else {
          data = await this.json(this.url("/files", { q: trigger.query }));
        }
        if (request !== this.request || scope !== this.scope()) return;
        const entries = trigger.kind === "commands" ? commandChoices(data.commands, trigger.query) : data.files;
        this.setMenu(trigger, entries, data.truncated ? "Type the full file or folder name for an exact match." :
          entries.length ? "" : trigger.kind === "commands" ? "No matching commands." : "No matching workspace files.");
      } catch (error) {
        if (request === this.request && scope === this.scope()) this.setMenu(trigger, [], error.message);
      }
    }, 125);
  }

  setMenu(trigger, entries, message) {
    this.trigger = trigger;
    this.items = entries;
    this.options.replaceChildren();
    this.options.setAttribute("aria-label", trigger.kind === "files" ? "Workspace files" : "Slash commands");
    entries.forEach((item, index) => {
      const row = node(this.options, "div", "", "composer-option");
      row.id = "composer-option-" + index;
      row.setAttribute("role", "option");
      row.addEventListener("pointerdown", (event) => event.preventDefault());
      row.addEventListener("click", () => this.choose(index));
      node(row, "span", item.label || item.path);
      if (item.kindLabel || item.directory) node(row, "small", item.kindLabel || "Folder");
      if (item.hint || item.input?.hint || item.description) {
        node(row, "small", item.hint || item.input?.hint || item.description, "composer-option-hint");
      }
    });
    this.menuStatus.textContent = message;
    this.menuStatus.hidden = !message;
    if (this.menu.hidden) {
      this.menu.hidden = false;
      if (this.menu.popover) this.menu.showPopover();
    }
    if (this.menu.popover) this.positionMenu();
    this.select(entries.length ? 0 : -1);
  }

  positionMenu() {
    const { left, top, width } = this.field.getBoundingClientRect();
    this.menu.style.left = left + "px";
    this.menu.style.bottom = Math.max(0, window.innerHeight - top + 5) + "px";
    this.menu.style.width = width + "px";
    this.menu.style.maxHeight = Math.max(54, Math.min(265, top - 8, window.innerHeight * 0.38)) + "px";
  }

  select(index) {
    this.active = index;
    Array.from(this.options.children).forEach((row, current) => row.setAttribute("aria-selected", String(current === index)));
    const selected = this.options.children[index];
    if (selected) this.input.setAttribute("aria-activedescendant", selected.id);
    else this.input.removeAttribute("aria-activedescendant");
  }

  menuKey(event) {
    if (this.menu.hidden || event.isComposing) return;
    if (event.key === "Escape") {
      event.preventDefault();
      event.stopPropagation();
      this.closeMenu(true);
    } else if (this.items.length && ["ArrowDown", "ArrowUp"].includes(event.key)) {
      event.preventDefault();
      const offset = event.key === "ArrowDown" ? 1 : -1;
      this.select((this.active + offset + this.items.length) % this.items.length);
      this.options.children[this.active].scrollIntoView({ block: "nearest" });
    } else if (this.active >= 0 && !event.shiftKey && !event.ctrlKey && !event.metaKey &&
               (event.key === "Enter" || event.key === "Tab")) {
      event.preventDefault();
      this.choose(this.active);
    }
  }

  choose(index) {
    const item = this.items[index];
    if (!item) return;
    const { start, end, kind } = this.trigger;
    const current = inputTrigger(this.input);
    if (current?.start !== start || current.end !== end || current.query !== this.trigger.query) return;
    this.attempt = null;
    if (kind === "files" && item.directory) {
      this.input.setRangeText("@" + item.path + "/", start, end, "end");
      this.scheduleMenu();
      return;
    }
    this.closeMenu(true);
    if (kind === "files") {
      if (this.refs.length >= 8 && !this.refs.includes(item.path)) {
        this.say("Reference up to eight files per message.", true);
        return;
      }
      if (!this.refs.includes(item.path)) this.refs.push(item.path);
      this.input.setRangeText("", start, end, "end");
      this.renderRefs();
    } else {
      const replacement = item.info ? "/prompt <name> --info" : "/" + item.name + " ";
      this.input.setRangeText(replacement, start, end, "end");
      if (item.info) this.input.setSelectionRange(start + 8, start + 14);
      this.recipeName = item.kind === "recipe" ? item.name : null;
      this.say(item.kind === "prompt" ? item.hint : "");
    }
    this.input.focus();
    this.controls();
  }

  renderRefs() {
    this.chips.replaceChildren();
    for (const path of this.refs) {
      const chip = node(this.chips, "li");
      node(chip, "span", path, "hint filename").title = path;
      const remove = button(chip, "Remove", () => {
        this.refs = this.refs.filter((item) => item !== path);
        this.attempt = null;
        this.renderRefs();
        this.controls();
        this.input.focus();
      });
      remove.setAttribute("aria-label", "Remove reference " + path);
    }
    this.chips.hidden = !this.refs.length;
  }

  payload(text, files) {
    const previous = this.attempt;
    if (previous && previous.session === this.chat()?.session && previous.text === text &&
        previous.files.length === files.length && previous.files.every((file, index) => file === files[index])) {
      return previous.data;
    }
    const id = Array.from(crypto.getRandomValues(new Uint8Array(16)),
      (byte) => byte.toString(16).padStart(2, "0")).join("");
    const data = { id, text, references: [...this.refs] };
    if (this.isSelectedRecipe()) data.recipe_name = this.recipeName;
    this.attempt = { session: this.chat()?.session, text, files, data };
    return data;
  }

  clear() {
    this.refs = [];
    this.recipeName = null;
    this.attempt = null;
    this.recovering = false;
    this.closeMenu();
    this.renderRefs();
    this.say("");
  }

  say(message, error = false) {
    this.notice.hidden = !message;
    this.notice.textContent = message;
    this.notice.classList.toggle("error", error);
  }

  async act(action, data, session) {
    const result = await this.json(base, { ...data, action, session });
    await this.refresh(true);
    if (result.recipe) {
      if (this.chat()?.session !== result.recipe.session) throw new Error("The chat changed before recipe review.");
      const event = new CustomEvent("sandboxrecipe", { bubbles: true, cancelable: true, detail: result.recipe });
      if (this.root.dispatchEvent(event)) this.say("Recipe review is unavailable in this build.", true);
      return false;
    }
    return true;
  }

  async queueAction(action, id, fields = {}) {
    if (this.queuePending) return;
    const session = this.chat()?.session;
    this.queuePending = true;
    this.say("");
    try {
      if (await this.act(action, { id, ...fields }, session) && this.chat()?.session === session) {
        if (action === "begin-edit") {
          const draft = this.chat()?.composer?.queue.find((item) => item.id === id);
          if (draft) this.editing = { id, text: draft.text, focus: true };
        }
        if (["end-edit", "edit", "remove"].includes(action)) this.editing = null;
      }
    } catch (error) {
      this.say(error.message, true);
    } finally {
      this.queuePending = false;
      this.renderQueue(this.chat());
    }
  }

  render(chat, locked) {
    const scope = this.scope();
    const version = JSON.stringify(chat?.projection?.commands || []);
    if (this.menuScope !== scope || this.commandVersion !== version) {
      this.menuScope = scope;
      this.commandVersion = version;
      this.catalog = null;
      if (!this.menu.hidden) this.scheduleMenu();
    }
    if (this.input.disabled && !this.menu.hidden) this.closeMenu();
    const ready = chat?.state === "ready";
    this.queueButton.hidden = !this.recovering || !ready || chat.busy;
    this.queueButton.disabled = locked;
    this.steerButton.hidden = !chat?.busy || this.recovering;
    this.steerButton.disabled = locked || !chat.composer?.run_id;
    for (const btn of this.chips.querySelectorAll("button")) btn.disabled = locked;
    this.renderQueue(chat);
  }

  renderQueue(chat) {
    const { queue = [], paused, steers = [], editing: held, run_id: run } = chat?.composer || {};
    const disabled = Boolean(chat?.operating || this.queuePending);
    const editing = this.editing?.id;
    const ready = chat?.state === "ready" && !chat?.busy;
    const key = JSON.stringify([chat?.session, queue, paused, steers, disabled, editing, held, ready, run]);
    if (key === this.queueView) return;
    this.queueView = key;
    this.panel.hidden = !queue.length;
    this.queueStatus.textContent = paused || (held ? "Finish editing to send the drafts in order." :
      "Drafts send in order when the reply finishes.");
    this.resume.hidden = !paused;
    this.resume.disabled = !ready || disabled || Boolean(held);
    const last = steers.at(-1);
    this.steerStatus.hidden = !last;
    this.steerStatus.textContent = last ? ({
      sending: "Sending steer…", accepted: "Steer accepted. Waiting for Goose to apply it.",
      applied: "Steer applied.", failed: last.error,
    })[last.status] || "" : "";
    this.steerStatus.classList.toggle("error", last?.status === "failed");
    this.list.replaceChildren();
    queue.forEach((draft, index) => this.queueRow(draft, index, queue.length, disabled, run));
  }

  queueRow(draft, index, length, disabled, run) {
    const row = node(this.list, "li", "", "composer-draft");
    const editing = this.editing?.id === draft.id;
    if (editing) {
      const edit = node(row, "textarea");
      edit.value = this.editing.text;
      edit.maxLength = 64_000;
      edit.rows = 2;
      edit.setAttribute("aria-label", "Edit queued draft " + (index + 1));
      edit.addEventListener("input", () => { this.editing.text = edit.value; });
      if (this.editing.focus) {
        edit.focus();
        this.editing.focus = false;
      }
    } else {
      node(row, "p", draft.text || "Files only", "composer-draft-text");
    }
    const files = [...draft.references, ...draft.files];
    if (files.length) node(row, "p", files.join(" · "), "hint composer-draft-files");
    const actions = node(row, "div", "", "composer-draft-actions");
    if (editing) {
      button(actions, "Save", () => void this.queueAction("edit", draft.id, { text: this.editing.text }), disabled);
      button(actions, "Cancel", () => void this.queueAction("end-edit", draft.id), disabled);
    } else {
      if (run) button(actions, "Steer reply", () => void this.queueAction("steer", draft.id, { run_id: run }), disabled);
      const edit = button(actions, "Edit", () => void this.queueAction("begin-edit", draft.id), disabled);
      edit.setAttribute("aria-label", "Edit draft " + (index + 1));
      button(actions, "Move up", () => void this.queueAction("move", draft.id, { direction: -1 }), disabled || index === 0);
      button(actions, "Move down", () => void this.queueAction("move", draft.id, { direction: 1 }), disabled || index === length - 1);
      const remove = button(actions, "Remove", () => void this.queueAction("remove", draft.id), disabled);
      remove.setAttribute("aria-label", "Remove draft " + (index + 1));
    }
  }
}
