import { json } from "./dashboard.js";

const workspace = document.getElementById("recipes");
const byId = (id) => document.getElementById(id);
const url = "/api/goose/recipes";
const list = byId("recipes-list");
const search = byId("recipes-search");
const status = byId("recipes-status");
const recipeLimit = 192 * 1024;
const initialFields = { title: "", description: "", instructions: "", prompt: "" };
let entries = [];
let selected;
let baseline;
let reviewed;
let reading = 0;
let afterEditorClose;

function dialog(id, label, markup) {
  const node = document.createElement("dialog");
  node.id = id;
  node.className = "recipes-dialog";
  node.setAttribute("aria-label", label);
  node.innerHTML = markup;
  node.addEventListener("cancel", (event) => {
    if (node.ariaBusy === "true") event.preventDefault();
  });
  workspace.append(node);
  for (const cancel of node.querySelectorAll("[data-close]")) {
    cancel.addEventListener("click", () => node.close());
  }
  return node;
}

const editor = dialog("recipes-editor", "Recipe editor", `
  <form id="recipe-form" autocomplete="off">
    <div class="panel-head">
      <h2 id="recipe-editor-title">New recipe</h2>
      <button class="secondary" type="button" aria-label="Close recipe editor" data-close>Close</button>
    </div>
    <ul class="recipe-warnings" id="recipe-warnings" hidden></ul>
    <div class="recipe-fields">
      <label>Title <input id="recipe-title" maxlength="160" required></label>
      <label>Instructions <textarea id="recipe-instructions" rows="4" aria-describedby="recipe-message-help"></textarea></label>
      <label>Initial message <textarea id="recipe-prompt" rows="2" aria-describedby="recipe-message-help"></textarea></label>
      <span id="recipe-message-help" class="hint">Use instructions, an initial message or both. Without a message, the chat waits for your first prompt.</span>
    </div>
    <details id="recipe-extras">
      <summary>Description and activities</summary>
      <div class="recipe-fields">
        <label>Description <input id="recipe-description" maxlength="4096"></label>
        <label>Activities <textarea id="recipe-activities" rows="3" placeholder="One activity per line"></textarea></label>
      </div>
    </details>
    <details id="recipe-parameter-settings">
      <summary>Parameters</summary>
      <div class="recipe-parameters" id="recipe-parameters"></div>
      <button class="secondary" type="button" id="recipe-add-parameter">Add parameter</button>
    </details>
    <details>
      <summary>Model, extensions and output</summary>
      <div class="recipe-fields">
        <div class="recipe-pair">
          <label>Goose provider <input id="recipe-provider" maxlength="1024" placeholder="Use current provider"></label>
          <label>Model ID <input id="recipe-model" maxlength="1024" placeholder="Use current model"></label>
        </div>
        <label>Extensions (JSON) <textarea id="recipe-extensions" rows="4" spellcheck="false" placeholder="[]"></textarea></label>
        <p class="hint">Existing private extension settings are hidden. Use YAML import for advanced definitions such as sub-recipes or retry checks.</p>
        <label>Output schema (JSON) <textarea id="recipe-schema" rows="4" spellcheck="false" placeholder="{}"></textarea></label>
      </div>
    </details>
    <details id="recipe-advanced-review" hidden>
      <summary>Advanced fields from the recipe</summary>
      <label>Reviewed fields <textarea id="recipe-advanced" rows="6" readonly spellcheck="false"></textarea></label>
    </details>
    <p class="hint" id="recipe-editor-status" role="status"></p>
    <div class="recipe-actions">
      <button class="primary" type="submit">Save recipe</button>
      <button class="secondary" type="button" id="recipe-share">Share</button>
      <button class="secondary" type="button" id="recipe-delete">Delete</button>
      <div data-recipes-mount="run" hidden></div>
    </div>
  </form>
  <form id="recipe-shortcut-form" class="recipe-shortcut" autocomplete="off" hidden>
    <label>Sandbox shortcut
      <input id="recipe-shortcut" maxlength="41" placeholder="/my-recipe" spellcheck="false">
    </label>
    <div class="recipe-actions">
      <button type="submit" class="secondary">Save shortcut</button>
      <button type="button" class="quiet" id="recipe-shortcut-remove">Remove shortcut</button>
    </div>
  </form>`);

const importer = dialog("recipes-import-dialog", "Import recipe", `
  <form id="recipe-import-form" autocomplete="off">
    <div class="panel-head"><h2>Import recipe</h2><button class="secondary" type="button" data-close>Cancel</button></div>
    <div class="recipe-fields">
      <label>Format
        <select id="recipe-import-format"><option value="yaml">YAML</option><option value="link">Goose link</option></select>
      </label>
      <label id="recipe-import-file-label">Choose a YAML file
        <input id="recipe-import-file" type="file" accept=".yaml,.yml,application/yaml,text/yaml">
      </label>
      <label><span id="recipe-import-label">Or paste YAML</span><textarea id="recipe-import-content" rows="8" required spellcheck="false"></textarea></label>
    </div>
    <p class="hint" id="recipe-import-status" role="status"></p>
    <button type="submit" class="primary">Review recipe</button>
  </form>`);

const sharing = dialog("recipes-share-dialog", "Review recipe sharing", `
  <div class="panel-head"><h2>Review recipe sharing</h2><button class="secondary" type="button" data-close>Close</button></div>
  <p class="hint">This copy omits private extension settings, local launch and retry commands, and parameter values. Optional parameters with a removed default become required. Review the text for anything else you want to keep private.</p>
  <ul class="recipe-warnings" id="recipe-share-warnings" hidden></ul>
  <label>YAML to share <textarea id="recipe-share-yaml" rows="12" readonly spellcheck="false"></textarea></label>
  <label id="recipe-share-link-label" hidden>Goose link <input id="recipe-share-link-text" readonly></label>
  <p class="hint" id="recipe-share-status" role="status"></p>
  <div class="recipe-actions">
    <button type="button" id="recipe-save-yaml" class="primary">Save YAML</button>
    <button type="button" id="recipe-copy-link" class="secondary">Copy link</button>
  </div>`);

const deletion = dialog("recipes-delete-dialog", "Delete recipe", `
  <div class="panel-head"><h2>Delete recipe</h2><button class="secondary" type="button" data-close>Cancel</button></div>
  <p id="recipe-delete-impact"></p>
  <p>Saved schedule snapshots are independent. Manage those in Schedules.</p>
  <p class="hint" id="recipe-delete-status" role="status"></p>
  <button type="button" class="primary" id="recipe-confirm-delete">Delete recipe</button>`);

function element(parent, tag, content, className) {
  const node = document.createElement(tag);
  node.textContent = content || "";
  if (className) node.className = className;
  parent.append(node);
  return node;
}

function showWarnings(target, items = []) {
  target.replaceChildren();
  target.hidden = !items.length;
  for (const item of items) element(target, "li", item);
}

function displayError(target, error) {
  target.classList.toggle("error", Boolean(error));
  target.textContent = error?.message || "";
}

async function action(container, errorTarget, run) {
  if (container.ariaBusy === "true") return;
  container.ariaBusy = "true";
  const buttons = [...container.querySelectorAll("button:not(:disabled)")];
  for (const button of buttons) button.disabled = true;
  displayError(errorTarget);
  try {
    await run();
  } catch (error) {
    displayError(errorTarget, error);
  } finally {
    for (const button of buttons) button.disabled = false;
    container.ariaBusy = "false";
  }
}

function paintList() {
  const query = search.value.trim().toLowerCase();
  const matches = entries.filter((entry) =>
    [entry.title, entry.description, entry.shortcut].some((value) => value.toLowerCase().includes(query)));
  list.replaceChildren();
  status.textContent = matches.length ? "" : query ? "No recipes match your search." :
    "Recipes save a prompt and settings you reuse. Choose New recipe to make one.";
  document.querySelector(".recipes-body")?.classList.toggle("no-recipes", !entries.length);
  for (const entry of matches) {
    const item = element(list, "li");
    const button = element(item, "button", "", "recipe-list-item");
    button.type = "button";
    button.dataset.recipeId = entry.id;
    element(button, "strong", entry.title);
    if (entry.shortcut) element(button, "span", "/" + entry.shortcut, "recipe-command");
    if (entry.description) element(button, "span", entry.description, "recipe-description");
    button.addEventListener("click", () => void action(list, status, async () => {
      const data = await json(url + "/entry?" + new URLSearchParams({ id: entry.id }));
      if (location.hash === "#recipes" && !editor.open && !importer.open) openEditor(data);
    }));
  }
}

async function loadLibrary() {
  const request = ++reading;
  displayError(status);
  status.textContent = "Loading recipes…";
  try {
    const data = await json(url);
    if (reading !== request) return;
    entries = data.recipes;
    paintList();
  } catch (error) {
    if (reading === request) displayError(status, error);
  }
}

function changed(data) {
  window.dispatchEvent(new CustomEvent("recipeschange", { detail: { id: data.id || selected?.id || null } }));
  return loadLibrary();
}

function makeField(parent, label, field, value, options) {
  const wrapper = element(parent, "label", label);
  const control = element(wrapper, options ? "select" : "input");
  control.dataset.field = field;
  if (options) {
    for (const option of options) element(control, "option", option).value = option;
  }
  control.value = value ?? "";
  return control;
}

function addParameter(parameter = {}, focus = false) {
  const row = element(byId("recipe-parameters"), "fieldset", "", "recipe-parameter");
  element(row, "legend", "Parameter");
  const fields = element(row, "div", "", "recipe-fields");
  const key = makeField(fields, "Key", "key", parameter.key);
  key.required = true;
  key.maxLength = 128;
  const pair = element(fields, "div", "", "recipe-pair");
  const inputType = makeField(pair, "Input type", "input_type", parameter.input_type || "string",
    ["string", "number", "boolean", "date", "file", "select"]);
  makeField(pair, "Requirement", "requirement", parameter.requirement || "required",
    ["required", "optional", "user_prompt"]);
  makeField(fields, "Description", "description", parameter.description);
  const defaultField = makeField(fields, "Default value", "default", parameter.default);
  const useLabel = element(fields, "label", "", "recipe-checkbox");
  const useDefault = element(useLabel, "input");
  useDefault.type = "checkbox";
  useDefault.dataset.field = "useDefault";
  useDefault.checked = parameter.default !== undefined;
  useLabel.append(" Use default");
  const optionsLabel = element(fields, "label", "Options, one per line");
  const options = element(optionsLabel, "textarea");
  options.dataset.field = "options";
  options.rows = 2;
  options.value = (parameter.options || []).join("\n");
  function update() {
    const file = inputType.value === "file";
    optionsLabel.hidden = inputType.value !== "select";
    useLabel.hidden = file;
    defaultField.parentElement.hidden = file || !useDefault.checked;
  }
  inputType.addEventListener("change", update);
  useDefault.addEventListener("change", update);
  update();
  const remove = element(row, "button", "Remove parameter", "quiet");
  remove.type = "button";
  remove.addEventListener("click", () => {
    row.remove();
    byId("recipe-add-parameter").focus();
  });
  if (focus) key.focus();
}

function lines(value) {
  return value.split(/\r?\n/).filter((line) => line.trim());
}

function parameters() {
  return [...byId("recipe-parameters").children].map((row) => {
    const read = (name) => row.querySelector('[data-field="' + name + '"]');
    const value = {
      key: read("key").value.trim(),
      input_type: read("input_type").value,
      requirement: read("requirement").value,
      description: read("description").value,
    };
    if (value.input_type !== "file" && read("useDefault").checked) value.default = read("default").value;
    if (value.input_type === "select") value.options = lines(read("options").value);
    return value;
  });
}

function readJson(id, label, check) {
  const value = byId(id).value.trim();
  if (!value) return null;
  try {
    const result = JSON.parse(value);
    if (check(result)) return result;
  } catch {
    // Report the field name without echoing the content.
  }
  throw new Error("Enter valid JSON for " + label + ".");
}

function displayFields() {
  const schema = readJson("recipe-schema", "the output schema", (value) => typeof value === "boolean" ||
    (value && typeof value === "object" && !Array.isArray(value)));
  return {
    title: byId("recipe-title").value.trim(),
    description: byId("recipe-description").value,
    instructions: byId("recipe-instructions").value || null,
    prompt: byId("recipe-prompt").value || null,
    activities: lines(byId("recipe-activities").value),
    parameters: parameters(),
    goose_provider: byId("recipe-provider").value.trim() || null,
    goose_model: byId("recipe-model").value.trim() || null,
    extensions: readJson("recipe-extensions", "extensions", Array.isArray),
    response: schema === null ? null : { json_schema: schema },
  };
}

function announceSelection() {
  const detail = selected?.id ? { id: selected.id, digest: selected.digest } : null;
  workspace.dispatchEvent(new CustomEvent("recipeeditorchange", { bubbles: true, detail }));
}

function openEditor(data = { fields: initialFields }) {
  selected = data;
  const saved = Boolean(data.id);
  const fields = data.fields;
  byId("recipe-editor-title").textContent = saved ? "Edit recipe" : data.import_token ? "Review imported recipe" : "New recipe";
  for (const key of ["title", "description", "instructions", "prompt"]) byId("recipe-" + key).value = fields[key] ?? "";
  byId("recipe-activities").value = (fields.activities || []).join("\n");
  byId("recipe-provider").value = fields.goose_provider || "";
  byId("recipe-model").value = fields.goose_model || "";
  byId("recipe-extensions").value = fields.extensions ? JSON.stringify(fields.extensions, null, 2) : "";
  byId("recipe-schema").value = fields.response ? JSON.stringify(fields.response.json_schema, null, 2) : "";
  byId("recipe-parameters").replaceChildren();
  for (const parameter of fields.parameters || []) addParameter(parameter);
  byId("recipe-shortcut-form").hidden = !saved;
  byId("recipe-shortcut").value = data.shortcut ? "/" + data.shortcut : "";
  byId("recipe-shortcut-remove").hidden = !data.shortcut;
  byId("recipe-share").hidden = byId("recipe-delete").hidden = !saved;
  const advanced = Object.keys(data.advanced || {}).length > 0;
  byId("recipe-advanced-review").hidden = !advanced;
  byId("recipe-advanced").value = advanced ? JSON.stringify(data.advanced, null, 2) : "";
  showWarnings(byId("recipe-warnings"), data.warnings);
  displayError(byId("recipe-editor-status"));
  baseline = displayFields();
  // Reveal existing description and activities without exposing private parameter defaults.
  for (const details of editor.querySelectorAll("details")) {
    details.open = details.id === "recipe-extras" && Boolean(fields.description || fields.activities?.length);
  }
  if (!editor.open) editor.showModal();
  byId("recipe-title").focus();
  announceSelection();
}

function currentRequest() {
  return { id: selected?.id, digest: selected?.digest };
}

function editedFields(fields = displayFields()) {
  return Object.fromEntries(Object.entries(fields).filter(([key, value]) =>
    JSON.stringify(value) !== JSON.stringify(baseline[key])));
}

workspace.addEventListener("reciperunrequest", (event) => {
  try {
    if (!Object.keys(editedFields()).length) return;
    displayError(byId("recipe-editor-status"), new Error("Save the recipe changes before running it."));
  } catch (error) {
    displayError(byId("recipe-editor-status"), error);
  }
  event.preventDefault();
});

function setImportFormat() {
  const yaml = byId("recipe-import-format").value === "yaml";
  byId("recipe-import-file-label").hidden = !yaml;
  byId("recipe-import-label").textContent = yaml ? "Or paste YAML" : "Paste a Goose recipe link";
  byId("recipe-import-content").maxLength = yaml ? recipeLimit : 512 * 1024;
}

search.addEventListener("input", paintList);
window.addEventListener("hashchange", () => {
  if (location.hash === "#recipes") void loadLibrary();
});
if (location.hash === "#recipes") void loadLibrary();

export function openNewRecipe(onClose) {
  afterEditorClose = onClose;
  openEditor();
}

byId("recipes-new").addEventListener("click", () => openNewRecipe());
byId("recipe-add-parameter").addEventListener("click", () => {
  if (byId("recipe-parameters").childElementCount < 32) addParameter({}, true);
});
editor.addEventListener("keydown", (event) => {
  if (event.key !== "Escape" || event.isComposing || !afterEditorClose) return;
  event.preventDefault();
  event.stopPropagation();
  if (editor.ariaBusy !== "true") editor.close();
});
editor.addEventListener("close", () => {
  const id = selected?.id;
  const onClose = afterEditorClose;
  afterEditorClose = undefined;
  selected = baseline = null;
  byId("recipe-form").reset();
  byId("recipe-parameters").replaceChildren();
  announceSelection();
  if (onClose) onClose(id);
  else if (id && !workspace.hidden) {
    const previous = [...list.querySelectorAll(".recipe-list-item")].find((item) => item.dataset.recipeId === id);
    (previous || byId("recipes-new")).focus();
  }
});

byId("recipes-import").addEventListener("click", () => {
  byId("recipe-import-form").reset();
  setImportFormat();
  displayError(byId("recipe-import-status"));
  importer.showModal();
});
importer.addEventListener("close", () => byId("recipe-import-form").reset());
byId("recipe-import-format").addEventListener("change", () => {
  byId("recipe-import-content").value = "";
  byId("recipe-import-file").value = "";
  setImportFormat();
});
byId("recipe-import-file").addEventListener("change", (event) => {
  const file = event.target.files[0];
  if (!file) return;
  void action(importer, byId("recipe-import-status"), async () => {
    if (file.size > recipeLimit) throw new Error("Choose a YAML file of 192 KiB or less.");
    byId("recipe-import-content").value = await file.text();
  });
});
byId("recipe-import-form").addEventListener("submit", (event) => {
  event.preventDefault();
  void action(importer, byId("recipe-import-status"), async () => {
    const content = byId("recipe-import-content").value;
    const format = byId("recipe-import-format").value;
    if (new TextEncoder().encode(content).length > (format === "yaml" ? recipeLimit : 512 * 1024)) {
      throw new Error("This recipe import is too large.");
    }
    const preview = await json(url + "/import", { content, format });
    importer.close();
    openEditor(preview);
  });
});

byId("recipe-form").addEventListener("submit", (event) => {
  event.preventDefault();
  void action(editor, byId("recipe-editor-status"), async () => {
    const fields = selected.id || selected.import_token ? editedFields() : displayFields();
    const data = await json(url + "/save", { ...currentRequest(), import_token: selected.import_token, fields });
    await changed(data);
    openEditor(await json(url + "/entry?" + new URLSearchParams({ id: data.id })));
    byId("recipe-editor-status").textContent = "Recipe saved.";
  });
});

function updateShortcut(name) {
  void action(editor, byId("recipe-editor-status"), async () => {
    const data = await json(url + "/shortcut", { ...currentRequest(), shortcut: name, previous: selected.shortcut });
    selected.shortcut = data.shortcut;
    byId("recipe-shortcut").value = data.shortcut ? "/" + data.shortcut : "";
    byId("recipe-shortcut-remove").hidden = !data.shortcut;
    byId("recipe-editor-status").textContent = data.shortcut ? "Shortcut saved." : "Shortcut removed.";
    await changed(data);
  });
}
byId("recipe-shortcut-form").addEventListener("submit", (event) => {
  event.preventDefault();
  updateShortcut(byId("recipe-shortcut").value);
});
byId("recipe-shortcut-remove").addEventListener("click", () => updateShortcut(""));

byId("recipe-share").addEventListener("click", () => {
  void action(editor, byId("recipe-editor-status"), async () => {
    if (Object.keys(editedFields()).length) throw new Error("Save your changes before sharing this recipe.");
    reviewed = await json(url + "/share", currentRequest());
    byId("recipe-share-yaml").value = reviewed.yaml;
    displayError(byId("recipe-share-status"));
    showWarnings(byId("recipe-share-warnings"), reviewed.warnings);
    sharing.showModal();
  });
});
sharing.addEventListener("close", () => {
  reviewed = null;
  byId("recipe-share-yaml").value = byId("recipe-share-link-text").value = "";
  byId("recipe-share-link-label").hidden = true;
});
byId("recipe-save-yaml").addEventListener("click", () => {
  if (!reviewed) return;
  const blob = URL.createObjectURL(new Blob([reviewed.yaml], { type: "application/yaml;charset=utf-8" }));
  const anchor = document.createElement("a");
  anchor.href = blob;
  anchor.download = "recipe.yaml";
  document.body.append(anchor);
  anchor.click();
  anchor.remove();
  setTimeout(() => URL.revokeObjectURL(blob), 30_000);
});
byId("recipe-copy-link").addEventListener("click", () => {
  if (!reviewed) return;
  void action(sharing, byId("recipe-share-status"), async () => {
    const { link } = await json(url + "/share-link", { id: selected.id, digest: reviewed.digest });
    try {
      await navigator.clipboard.writeText(link);
      byId("recipe-share-status").textContent = "Link copied.";
    } catch {
      byId("recipe-share-link-label").hidden = false;
      const input = byId("recipe-share-link-text");
      input.value = link;
      input.focus();
      input.select();
      byId("recipe-share-status").textContent = "Copy the selected link.";
    }
  });
});

byId("recipe-delete").addEventListener("click", () => {
  const impact = selected.shortcut ? " Its /" + selected.shortcut + " shortcut will also be removed." : "";
  byId("recipe-delete-impact").textContent = 'Delete "' + selected.fields.title + '"?' + impact;
  displayError(byId("recipe-delete-status"));
  deletion.showModal();
});
byId("recipe-confirm-delete").addEventListener("click", () => {
  void action(deletion, byId("recipe-delete-status"), async () => {
    const data = await json(url + "/delete", { ...currentRequest(), shortcut: selected.shortcut });
    deletion.close();
    editor.close();
    await changed(data);
    status.textContent = "Recipe deleted.";
    byId("recipes-new").focus();
  });
});
