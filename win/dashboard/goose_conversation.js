import { json } from "./dashboard.js";

const route = "/api/goose/conversation/";
const el = (id) => document.getElementById(id);

function add(parent, tag, text, className) {
  const node = document.createElement(tag);
  if (text) node.textContent = text;
  if (className) node.className = className;
  parent.append(node);
  return node;
}

function button(parent, label, handler) {
  const control = add(parent, "button", label, "secondary");
  control.type = "button";
  control.addEventListener("click", () => handler(control));
  return control;
}

function messageList(target, rows) {
  target.replaceChildren();
  for (const row of rows) {
    const item = add(target, "li");
    add(item, "strong", row.role === "user" ? "You" : "Goose");
    if (row.text) add(item, "p", row.text);
    if (row.attachments.length) add(item, "small", row.attachments.join(", "), "hint");
  }
}

export function createConversation({ openHistory, refreshChat }) {
  const dialog = el("conversation-review");
  const status = el("conversation-review-status");
  const title = el("conversation-review-title");
  const counts = el("conversation-review-counts");
  const alternative = el("conversation-review-alternative");
  const prefix = el("conversation-review-prefix");
  const suffix = el("conversation-review-suffix");
  const suffixDetails = el("conversation-review-suffix-details");
  const workspace = el("conversation-review-folder");
  const input = el("conversation-replacement");
  const text = el("conversation-replacement-text");
  const retain = el("conversation-retain-attachments");
  const retainLabel = el("conversation-retain-label");
  const submit = el("conversation-confirm");
  const close = el("conversation-review-close");
  const result = el("conversation-result");
  const draftMount = el("conversation-draft");
  let review;
  let selection;
  let opener;
  let request = 0;
  let committing = false;
  let draftKey;

  function history(id) {
    opener = null;
    dialog.close();
    void openHistory(id);
  }

  async function inspect(choice, control) {
    const id = ++request;
    opener = control;
    selection = choice;
    review = null;
    title.textContent = choice.action === "fork" ? "Fork conversation" :
      choice.action === "retry" ? "Retry replacement prompt" : "Edit prompt";
    input.hidden = true;
    suffixDetails.hidden = true;
    alternative.hidden = true;
    result.replaceChildren();
    counts.textContent = workspace.textContent = "";
    prefix.replaceChildren();
    submit.hidden = true;
    status.textContent = "Checking Goose’s saved conversation…";
    dialog.showModal();
    try {
      const data = await json(route + "preview", choice, 90_000);
      if (id !== request || !dialog.open) return;
      review = data;
      if (choice.action !== "retry") {
        counts.textContent = "Keeps " + data.retained + " displayed messages and " + data.retained_native +
          " native rows." + (data.context_notice ? " Includes Goose’s compaction summary." : "");
        messageList(prefix, data.prefix);
        workspace.textContent = (choice.action === "fork" ? "Both chats use " :
          "This chat and its recovery copy use ") + data.working_folder +
          ". Files changed by earlier tool calls stay in that folder.";
        alternative.hidden = !data.adjusted;
      }
      if (choice.action !== "fork") {
        if (choice.action === "edit") {
          suffixDetails.hidden = false;
          suffixDetails.open = true;
          el("conversation-review-suffix-label").textContent =
            "Replace this prompt and the following messages (" + data.removed + " displayed)";
          messageList(suffix, data.suffix);
        } else if (data.recovery) {
          button(result, "View recovery copy", () => history(data.recovery));
        }
        input.hidden = false;
        text.value = data.text;
        retain.checked = choice.action === "retry" ? data.keep_attachments : data.attachments.length > 0;
        retainLabel.hidden = data.attachments.length === 0;
        retainLabel.querySelector("span").textContent = "Reuse attachments: " + data.attachments.join(", ");
      }
      submit.textContent = choice.action === "fork" ? "Create fork" :
        choice.action === "edit" ? "Replace and resend" : "Resend";
      submit.hidden = false;
      status.textContent = "";
    } catch (error) {
      if (id === request && dialog.open) status.textContent = error.message;
    }
  }

  close.addEventListener("click", () => dialog.close());
  dialog.addEventListener("cancel", (event) => {
    if (committing) event.preventDefault();
  });
  dialog.addEventListener("close", async () => {
    if (dialog.open) return;
    const target = opener;
    opener = null;
    if (!target?.isConnected) return;
    const id = request;
    if (target.disabled) await refreshChat();
    if (!dialog.open && id === request && target.isConnected) target.focus({ preventScroll: true });
  });
  submit.addEventListener("click", async () => {
    if (!review || committing) return;
    committing = true;
    submit.disabled = close.disabled = true;
    status.textContent = selection.action === "fork" ? "Creating and verifying the fork…" : "Saving recovery and preparing the replacement…";
    try {
      const saved = await json(route + "commit", {
        ...selection, fingerprint: review.fingerprint,
        ...(selection.action !== "fork" ? { text: text.value, keepAttachments: retain.checked } : {}),
      }, 180_000);
      submit.hidden = true;
      if (selection.action === "fork") {
        status.textContent = "The verified fork is saved in History.";
        button(result, "Open fork", () => history(saved.id));
        button(result, "Open source", () => history(saved.source));
      } else {
        status.textContent = "The replacement was submitted.";
        result.replaceChildren();
        button(result, "View recovery copy", () => history(saved.recovery));
      }
      void refreshChat();
    } catch (error) {
      status.textContent = error.message;
      void refreshChat();
    } finally {
      committing = false;
      submit.disabled = close.disabled = false;
    }
  });

  function actions(parent, message, source, saved = false) {
    const action = message.role === "goose" ? "fork" : "edit";
    let control = parent.querySelector(".conversation-action");
    const eligible = source && (saved ? source.resumable && !source.needs_provider && action === "fork" :
      source.editable_context) &&
      !message.status && !message.partial && !message.context_retired &&
      (action === "fork" || !message.display_only);
    if (!eligible) {
      control?.remove();
      return;
    }
    if (!control) {
      control = button(parent, action === "fork" ? "Fork" : "Edit", () => void inspect(control.selection, control));
      control.classList.add("quiet", "conversation-action");
      control.setAttribute("aria-label", action === "fork" ? "Fork through this reply" : "Edit this prompt");
    }
    control.selection = { session: saved ? source.id : source.session, generation: source.generation,
      message: message.id, action };
    control.disabled = !saved && (source.state !== "ready" || source.busy || source.operating);
  }

  el("history").addEventListener("sandboxhistoryselect", ({ detail }) => {
    const messages = new Map(detail.messages.map((row) => [row.id, row]));
    for (const row of el("saved-messages").querySelectorAll("[data-sandbox-message]")) {
      const message = messages.get(row.dataset.sandboxMessage);
      if (message) actions(row, message, detail, true);
    }
  });

  function update(chat) {
    const draft = chat?.edit_draft;
    const usable = draft && draft.generation === chat.generation;
    const key = usable ? JSON.stringify([chat.session, chat.generation, chat.busy, chat.operating, chat.state]) : "";
    if (key === draftKey) return;
    draftKey = key;
    draftMount.replaceChildren();
    draftMount.hidden = !usable;
    if (!usable) return;
    add(draftMount, "span", "Replacement draft");
    const choice = { session: chat.session, generation: chat.generation, action: "retry" };
    const disabled = chat.state !== "ready" || chat.busy || chat.operating;
    button(draftMount, "Review and retry", (control) => void inspect(choice, control)).disabled = disabled;
    button(draftMount, "View recovery copy", () => void openHistory(draft.recovery));
    button(draftMount, "Discard draft", async (control) => {
      control.disabled = true;
      try {
        await json(route + "discard", choice);
        await refreshChat();
      } catch (error) {
        if (control.isConnected) add(draftMount, "span", error.message, "hint");
      } finally {
        control.disabled = false;
      }
    }).disabled = disabled;
  }

  return { actions, update };
}
