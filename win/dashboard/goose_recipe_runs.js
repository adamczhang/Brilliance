import { json } from "./dashboard.js";
import { beginChatSwitch } from "./goose.js";

const API = "/api/goose/recipe-run/";
const chat = document.getElementById("chat");
const recipes = document.getElementById("recipes");
const runMount = recipes.querySelector("[data-recipes-mount='run']");

function element(parent, tag, text) {
  const node = document.createElement(tag);
  if (text) node.textContent = text;
  parent.append(node);
  return node;
}

function button(parent, text, type = "button") {
  const control = element(parent, "button", text);
  control.type = type;
  control.className = type === "submit" ? "primary" : "secondary";
  return control;
}

function field(parent, title, tag) {
  return element(element(parent, "label", title), tag);
}

function options(control, rows) {
  control.replaceChildren();
  for (const row of rows) control.add(new Option(row.label, row.id));
}

function parameter(parent, spec, shortcutArguments) {
  const kind = spec.input_type;
  const isChoice = kind === "select" || kind === "boolean";
  const control = field(parent, spec.key, isChoice ? "select" : kind === "string" ? "textarea" : "input");
  control.name = "parameter-" + spec.key;
  control.required = true;
  if (isChoice) {
    const choices = kind === "boolean" ? ["true", "false"] : spec.options || [];
    options(control, [{ id: "", label: "Choose a value" }, ...choices.map(id => ({ id, label: id }))]);
  } else if (kind === "date" || kind === "number") {
    control.type = kind;
    if (kind === "number") control.step = "any";
  } else {
    control.maxLength = 4096;
    if (kind === "string") control.rows = 2;
    if (kind === "file") control.placeholder = "Relative path in the working folder";
  }
  control.value = shortcutArguments || spec.default || "";
  if (spec.description) element(parent, "small", spec.description);
  return control;
}

function details(parent, caption, value) {
  const section = element(parent, "details");
  element(section, "summary", caption);
  element(section, "pre", value);
  return section;
}

function extensionList(parent, extensions) {
  if (extensions.length) details(parent, "Extensions starting with this recipe", JSON.stringify(extensions, null, 2));
  else element(parent, "p", "Extensions: none");
}

function displayBinding(parent, binding, cronPreview, scheduled = false) {
  const info = element(parent, "dl");
  for (const [name, value] of [
    ["Provider", binding.external ? binding.provider_label || binding.provider : "Brilliance (local)"],
    ["Model", binding.model],
    ["Working folder", binding.workspace],
  ]) {
    element(info, "dt", name);
    element(info, "dd", value);
  }
  if (binding.new_workspace) element(parent, "p", "Brilliance creates this private working folder for the new chat.");
  if (binding.external) {
    const provider = binding.provider_label || binding.provider;
    element(parent, "p", binding.cron
      ? "Goose sends the reviewed recipe text to " + provider + "."
      : "This recipe sends its instructions, prompt and included file contents to " + provider + ".");
  }
  if (binding.cron) {
    element(parent, "p", "Cron " + binding.cron + " · " + binding.timezone);
    if (cronPreview) element(parent, "p", cronPreview.describe(binding.next_occurrence)).className = "schedule-next-occurrence";
    if (binding.endpoint) {
      element(parent, "p", "Provider endpoint " + binding.endpoint + (binding.api_path ? " · API path " + binding.api_path : ""));
    }
    if (binding.keyed) {
      element(parent, "p", "You enabled this provider for schedules. Goose uses its saved Windows Credential Manager key.");
    }
    if (binding.replaces) {
      element(parent, "p", "The old schedule will be retired and the replacement will start enabled.");
    }
    element(parent, "p", "Scheduled Goose runs in Auto mode. Approved tools can run without asking at each turn.");
    element(parent, "p", "Goose's built-in load_skill tool can read skill instructions and supporting files from " +
      "the scheduler workspace, its private store, and user-level skill and plugin directories in your Windows profile." +
      (binding.external ? " The provider can receive skill names, descriptions, and loaded content." : ""));
  }
  const definition = binding.definition;
  if (definition.instructions) details(parent, "Rendered instructions", definition.instructions).open = !definition.prompt;
  if (definition.prompt) details(parent, "Rendered initial prompt", definition.prompt).open = true;
  const { instructions, prompt, extensions, title, description, ...advanced } = definition;
  if (Object.keys(advanced).length) details(parent, "Recipe settings and other fields", JSON.stringify(advanced, null, 2));
  const bundledMemory = !scheduled && binding.extensions.some(item => {
    if (!item || item.bundled !== true) return false;
    const name = item.server?.name || item.name || "";
    return String(name).replace(/\s/g, "").toLowerCase() === "memory";
  });
  if (bundledMemory) {
    const provider = binding.provider_label || binding.provider;
    const notice = element(parent, "p", "Memory can automatically send user-wide notes to " +
      (binding.external ? "the external provider " + provider : "the selected model") + " for this run.");
    notice.className = "recipe-run-memory-notice";
  }
  extensionList(parent, binding.extensions);
  for (const file of binding.dependencies) {
    details(parent, "Referenced input · " + file.label, file.content).open = true;
  }
}

/** Shared interactive consent view. Schedules supply their own transport and completion action. */
export function mountRecipeConsent(host, {
  prepare, bind, approve, cancel, status, onDone, submitLabel = "Run recipe", scheduled = false, cronPreview,
}) {
  const dialog = element(host, "dialog");
  dialog.className = "recipes-dialog " + (scheduled ? "schedule-consent" : "recipe-run-dialog");
  dialog.setAttribute("aria-label", scheduled ? "Review scheduled recipe" : "Review recipe run");
  const form = element(dialog, "form");
  form.autocomplete = "off";
  const title = element(form, "h2", "Review recipe");
  title.tabIndex = -1;
  const fields = element(form, "div");
  const note = element(form, "p");
  note.className = "hint";
  note.setAttribute("role", "status");
  const actions = element(form, "div");
  actions.className = "recipe-actions";
  const next = button(actions, "Review inputs", "submit");
  const back = button(actions, "Back");
  const decline = button(actions, "Cancel");
  back.hidden = true;
  let operation;
  let review;
  let consentId;
  let dependencyApproval;
  let step;
  let collect;
  let busy;
  let priorFocus;
  let inputs;
  let refreshCron;
  let committing = false;

  function setNote(text, failed = false) {
    note.textContent = text;
    note.classList.toggle("error", failed);
  }

  function setBusy(waiting) {
    busy = waiting;
    next.disabled = back.disabled = waiting;
    dialog.ariaBusy = waiting ? "true" : "false";
  }

  function close(completed = false) {
    if (committing && !completed) return;
    const token = review;
    operation = review = consentId = undefined;
    inputs = [];
    refreshCron = undefined;
    fields.replaceChildren();
    collect = undefined;
    const previous = priorFocus;
    dialog.addEventListener("close", () => {
      if (!dialog.open && previous?.isConnected) previous.focus();
    }, { once: true });
    dialog.close();
    if (token) void cancel(token).then(result => {
      if (!completed && result?.state === "done" && !dialog.open) onDone(result);
    }).catch(() => {});
  }

  function showInputs(data, shortcutArguments) {
    step = "inputs";
    fields.replaceChildren();
    fields.className = "recipe-run-fields";
    title.textContent = data.title;
    if (data.description) element(fields, "p", data.description);
    const provider = field(fields, "Provider", "select");
    const providers = data.providers.map(item => ({ id: item.id, label: item.label }));
    if (scheduled) providers.unshift({ id: "", label: "Choose a provider" });
    options(provider, providers);
    provider.required = true;
    provider.value = data.provider;
    const model = field(fields, "Model", "select");
    model.required = true;
    function showModels(selected) {
      const entry = data.providers.find(item => item.id === provider.value);
      const models = entry?.models.filter(item => !data.fixed_model || item.id === data.fixed_model) || [];
      const fallback = entry?.default_model;
      if (fallback && !models.some(item => item.id === fallback) && (!data.fixed_model || data.fixed_model === fallback)) {
        models.push({ id: fallback, label: fallback });
      }
      options(model, [{ id: "", label: "Choose a model" }, ...models]);
      model.value = models.some(item => item.id === selected) ? selected : fallback || "";
    }
    provider.addEventListener("change", () => showModels());
    showModels(data.model);
    let cron;
    let workspace;
    if (scheduled) {
      cron = field(fields, "Cron expression (" + data.timezone + ")", "input");
      cron.name = "cron";
      cron.maxLength = 120;
      cron.required = true;
      cron.value = data.cron;
      element(fields, "small", "Use minute, hour, day, month and weekday. A sixth field adds seconds at the start.");
      refreshCron = cronPreview?.attach(fields, cron, "schedule-review-occurrence");
      element(fields, "p", "Working folder " + data.workspace);
    } else {
      workspace = field(fields, "Working folder", "input");
      workspace.placeholder = "New private folder";
      workspace.maxLength = 1024;
      workspace.value = data.workspace;
    }
    if (data.parameters.length) {
      element(fields, "p", scheduled
        ? "Every parameter needs a value. Approved values are saved with the schedule and can appear in Goose history."
        : "Enter shareable inputs only. Answers and included content can appear in this chat's Goose history. Leave passwords and API keys out.");
    }
    const parameters = data.parameters.map(spec => [spec.key, parameter(fields, spec,
      data.parameters.length === 1 && spec.input_type === "string" ? shortcutArguments : "")]);
    if (shortcutArguments && (data.parameters.length !== 1 || data.parameters[0].input_type !== "string")) {
      element(fields, "p", "Fill in the recipe fields below. This shortcut does not apply positional arguments.");
    }
    if (data.instructions) details(fields, "Instructions template", data.instructions);
    if (data.prompt) details(fields, "Initial prompt template", data.prompt);
    collect = () => ({ provider: provider.value, model: model.value,
      ...(scheduled ? { cron: cron.value } : { workspace: workspace.value }),
      parameters: Object.fromEntries(parameters.map(([key, control]) => [key, control.value])) });
    inputs = [...fields.childNodes];
    next.textContent = "Review inputs";
    back.hidden = true;
  }

  async function open(request, returnFocus = document.activeElement) {
    if (dialog.open) return;
    priorFocus = returnFocus;
    priorFocus?.focus();
    (priorFocus?.closest("dialog") || host).append(dialog);
    const attempt = operation = {};
    step = "loading";
    title.textContent = "Review recipe";
    fields.replaceChildren();
    back.hidden = next.hidden = true;
    setNote("Loading recipe…");
    setBusy(true);
    dialog.showModal();
    title.focus();
    try {
      const data = await prepare(request);
      if (operation !== attempt) {
        await cancel(data.review);
        return;
      }
      review = data.review;
      showInputs(data, request.arguments);
      next.hidden = false;
      setNote("");
    } catch (error) {
      if (operation === attempt) setNote(error.message, true);
    } finally {
      if (operation === attempt) setBusy(false);
    }
  }

  async function submit(event) {
    event.preventDefault();
    if (!review || busy) return;
    const attempt = operation;
    const token = review;
    let finishSwitch;
    setBusy(true);
    setNote("");
    try {
      if (step === "inputs") {
        const binding = await bind(token, collect());
        if (operation !== attempt) return;
        step = "consent";
        consentId = binding.consent;
        fields.replaceChildren();
        displayBinding(fields, binding, cronPreview, scheduled);
        dependencyApproval = undefined;
        if (binding.dependencies.length) {
          const acknowledgement = element(fields, "label");
          acknowledgement.className = "recipe-run-confirm";
          dependencyApproval = element(acknowledgement, "input");
          dependencyApproval.type = "checkbox";
          dependencyApproval.required = true;
          acknowledgement.append("I approve the referenced file contents above.");
        }
        const label = element(fields, "label");
        label.className = "recipe-run-confirm";
        const check = element(label, "input");
        check.type = "checkbox";
        check.required = true;
        label.append(scheduled
          ? "I approve this exact recipe, provider, model, working folder, extension set and skill access for unattended Auto runs."
          : "I approve this recipe, its inputs and the setup shown above.");
        next.textContent = submitLabel;
        back.hidden = false;
        title.focus();
        return;
      }
      if (!scheduled) {
        finishSwitch = beginChatSwitch();
        if (!finishSwitch) return;
      }
      committing = scheduled;
      decline.disabled = committing;
      let result = await approve(token, consentId, dependencyApproval?.checked === true);
      while (result.state === "starting" && operation === attempt) {
        setNote("Starting the approved recipe…");
        await new Promise(resolve => setTimeout(resolve, 220));
        if (operation !== attempt) return;
        result = await status(token);
      }
      if (operation !== attempt) return;
      if (result.state !== "done") throw new Error(result.error || "The recipe setup was cancelled.");
      const done = result;
      close(true);
      onDone(done);
    } catch (error) {
      if (operation === attempt) setNote(error.message, true);
    } finally {
      if (finishSwitch) await finishSwitch();
      committing = decline.disabled = false;
      if (operation === attempt) setBusy(false);
    }
  }

  form.addEventListener("submit", submit);
  decline.addEventListener("click", () => close());
  dialog.addEventListener("keydown", event => {
    if (event.key !== "Escape" || event.isComposing) return;
    event.preventDefault();
    event.stopPropagation();
    close();
  });
  dialog.addEventListener("cancel", event => { event.preventDefault(); close(); });
  back.addEventListener("click", () => {
    step = "inputs";
    fields.replaceChildren(...inputs);
    refreshCron?.();
    next.textContent = "Review inputs";
    back.hidden = true;
    setNote("");
    title.focus();
  });
  return { dialog, open };
}

const consent = mountRecipeConsent(document.body, {
  prepare: ({ id, digest, source, draft_id, shortcut }) => json(API + "prepare", { id, digest, source, draft_id, shortcut }),
  bind: (review, values) => json(API + "bind", { review, ...values }, 30_000),
  approve: (review, consent, reviewed_dependencies) =>
    json(API + "approve", { review, consent, confirmed: true, reviewed_dependencies }, 30_000),
  cancel: review => json(API + "cancel", { review }),
  status: review => json(API + "status", { review }),
  onDone: () => {
    document.getElementById("recipes-editor")?.close();
    location.hash = "chat";
    chat.dispatchEvent(new Event("sandboxrefresh"));
  },
});

let selected;
const run = button(runMount, "Run saved recipe");
run.setAttribute("aria-haspopup", "dialog");
recipes.addEventListener("recipeeditorchange", event => {
  selected = event.detail;
  runMount.hidden = !selected;
});
run.addEventListener("click", () => {
  if (selected && recipes.dispatchEvent(new Event("reciperunrequest", { cancelable: true }))) {
    void consent.open(selected, run);
  }
});
chat.addEventListener("sandboxrecipe", event => {
  event.preventDefault();
  const data = event.detail;
  void consent.open({ id: data.recipe_id, source: data.session, draft_id: data.draft_id,
    shortcut: data.name, arguments: data.arguments });
});

const context = document.getElementById("recipe-run-context");
const instructions = details(context, "Recipe instructions", "");
instructions.open = true;
const detached = element(context, "p");
detached.setAttribute("role", "status");
const returnButton = button(context, "Return to source chat");
const status = element(context, "p");
status.className = "hint";
status.setAttribute("role", "status");
let session;
chat.addEventListener("sandboxchange", event => {
  const current = event.detail;
  if (session !== current.session) status.textContent = "";
  session = current.session;
  context.hidden = !current.recipe_instructions && !current.recipe_source && !current.recipe_detached;
  detached.hidden = !current.recipe_detached;
  if (current.recipe_detached) {
    const recovery = current.state === "failed" ? "Fresh chat unavailable." :
      current.state === "ready" ? "Fresh chat without recipe instructions." : "Opening a fresh chat.";
    detached.textContent = "Recipe ended. " + recovery + " Review and approve the recipe again to restart it.";
  }
  instructions.hidden = !current.recipe_instructions;
  instructions.querySelector("pre").textContent = current.recipe_instructions || "";
  returnButton.hidden = !current.recipe_source;
  returnButton.disabled = current.busy || current.operating || !["ready", "failed"].includes(current.state);
});
returnButton.addEventListener("click", async () => {
  const finishSwitch = beginChatSwitch();
  if (!finishSwitch) return;
  try {
    await json(API + "return", { session });
  } catch (error) {
    status.textContent = error.message;
  } finally {
    await finishSwitch();
  }
});
