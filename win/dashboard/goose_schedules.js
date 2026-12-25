import { json } from "./dashboard.js";
import { openNewRecipe } from "./goose_recipes.js";
import { mountRecipeConsent } from "./goose_recipe_runs.js";

const api = "/api/goose/schedules";
const mount = document.querySelector('[data-recipes-mount="schedules"]');
mount.hidden = false;

function element(parent, tag, text, className) {
  const node = document.createElement(tag);
  if (text) node.textContent = text;
  if (className) node.className = className;
  parent.append(node);
  return node;
}

function button(parent, label, handler, className = "secondary") {
  const control = element(parent, "button", label, className);
  control.type = "button";
  control.addEventListener("click", handler);
  return control;
}

function dialog(label) {
  const node = element(mount, "dialog", "", "recipes-dialog");
  node.setAttribute("aria-label", label);
  element(node, "h2", label);
  return node;
}

function status(parent) {
  const line = element(parent, "p", "", "hint");
  line.setAttribute("role", "status");
  return line;
}

function date(value) {
  const parsed = new Date(value);
  return value && Number.isFinite(parsed.getTime()) ? parsed.toLocaleString() : "Time unavailable";
}

function duration(seconds) {
  if (!Number.isFinite(seconds) || seconds < 0) return "";
  const total = Math.round(seconds);
  if (total < 60) return total + " s";
  const minutes = Math.floor(total / 60);
  if (minutes < 60) {
    const rest = total % 60;
    return rest ? minutes + " min " + rest + " s" : minutes + " min";
  }
  const hours = Math.floor(minutes / 60);
  const rest = minutes % 60;
  return rest ? hours + " h " + rest + " min" : hours + " h";
}

function tokenCount(tokens) {
  return Number.isSafeInteger(tokens) && tokens > 0 ? tokens.toLocaleString() + " tokens" : "";
}

const runLabels = {
  starting: "Run now requested",
  running: "Running",
  completed: "Completed",
  cancelled: "Cancelled",
  skipped: "Skipped",
  interrupted: "Interrupted",
  unknown: "Outcome unknown",
  failed: "Run failed",
};

function outcome(result) {
  if (!result) return "";
  return [runLabels[result.state] || "Outcome unknown", duration(result.seconds),
          tokenCount(result.tokens), result.message].filter(Boolean).join(" · ");
}

function occurrenceText(occurrence) {
  if (occurrence?.state === "invalid") return "Invalid cron expression. " + occurrence.message;
  if (occurrence?.state === "available") {
    // Format the scheduler's wall-clock time without converting it to the viewer's zone.
    const when = new Date(occurrence.wall_time + "Z");
    const readable = new Intl.DateTimeFormat(undefined, {
      dateStyle: "full", timeStyle: when.getUTCSeconds() ? "medium" : "short", timeZone: "UTC",
    }).format(when);
    return "Next occurrence is " + readable + " · " + occurrence.timezone;
  }
  return "Next occurrence unavailable for preview.";
}

function attachCronPreview(parent, input, id) {
  const note = status(parent);
  note.id = id;
  note.classList.add("schedule-next-occurrence");
  input.setAttribute("aria-describedby", id);
  let timer;
  let generation = 0;

  function update() {
    const request = ++generation;
    const value = input.value.trim();
    clearTimeout(timer);
    input.removeAttribute("aria-invalid");
    note.textContent = value ? "Checking next occurrence…" : "Enter a cron expression to preview the next occurrence.";
    if (!value) return;
    timer = setTimeout(async () => {
      let occurrence;
      try {
        occurrence = await json(api + "/cron-preview?" + new URLSearchParams({ cron: value }));
      } catch {
        occurrence = { state: "unavailable" };
      }
      if (generation !== request || !input.closest("dialog")?.open) return;
      note.textContent = occurrenceText(occurrence);
      if (occurrence?.state === "invalid") input.setAttribute("aria-invalid", "true");
    }, 250);
  }

  input.addEventListener("input", update);
  if (input.value) update();
  return update;
}

const heading = element(mount, "div", "", "panel-head");
element(heading, "h2", "Schedules");
const headingActions = element(heading, "div", "", "recipe-actions schedule-heading-actions");
const access = button(headingActions, "Provider access", () => void openProviderAccess());
const add = button(headingActions, "New schedule", () => void chooseRecipe(null, add), "primary");
access.disabled = add.disabled = true;
const lifecycle = element(mount, "p", "", "hint");
const notice = status(mount);
const list = element(mount, "ul", "", "schedule-list");
list.setAttribute("aria-label", "Scheduled recipes");

const detail = element(mount, "section", "", "schedule-detail");
detail.hidden = true;
const title = element(detail, "h3");
const configuration = element(detail, "p");
const next = element(detail, "p", "", "hint schedule-next-run");
const last = element(detail, "p", "", "hint");
const live = element(detail, "p", "", "hint");
const providerNote = element(detail, "p", "", "hint");
const controls = element(detail, "div", "", "recipe-actions");
const run = button(controls, "Run now", () => void mutate("run-now"));
let stop;
const pause = button(controls, "Pause", () => void mutate(current.paused ? "unpause" : "pause"));
const edit = button(controls, "Edit cron", () => openTiming());
const replace = button(controls, "Replace recipe or setup", () => void chooseRecipe(current, replace));
const remove = button(controls, "Delete", () => openDeletion());
const runTitle = element(detail, "h4", "Recent runs");
runTitle.tabIndex = -1;
const history = element(detail, "ul", "", "schedule-list");
history.setAttribute("aria-label", "Recent scheduled runs");
const empty = element(detail, "p", "No scheduled sessions yet.", "hint");

const providerDialog = dialog("Scheduled provider access");
element(providerDialog, "p", "Enable each keyed custom provider you want to use with schedules. Goose uses its saved Windows Credential Manager key. Providers that use OAuth or a sign-in command are unavailable.");
element(providerDialog, "p", "Removing access pauses this provider's schedules.");
const providerRows = element(providerDialog, "ul", "", "schedule-list");
const providerStatus = status(providerDialog);
button(element(providerDialog, "div", "", "recipe-actions"), "Close", () => providerDialog.close());
providerDialog.addEventListener("close", () => {
  if (providerDialog.open) return; // A queued close may follow a fresh open.
  ++accessGeneration;
  access.focus();
});
let accessBusy = false;
let accessGeneration = 0;

function renderProviders(data) {
  providerRows.replaceChildren();
  if (!data.providers.length) element(providerRows, "li", "No keyed custom providers are configured.");
  for (const provider of data.providers) {
    const row = element(providerRows, "li", "", "schedule-run");
    const summary = element(row, "div");
    element(summary, "strong", provider.name);
    if (provider.endpoint) element(summary, "div", provider.endpoint, "hint");
    if (provider.reason) element(summary, "div", provider.reason, "hint");
    else element(summary, "div", provider.enabled ? "Enabled for schedules" : "Disabled for schedules", "hint");
    const actions = element(row, "div", "", "recipe-actions");
    if (provider.eligible && !provider.enabled) {
      button(actions, "Enable", () => void changeProvider(provider, true))
        .setAttribute("aria-label", "Enable " + provider.name + " for schedules");
    }
    if (provider.revocable) {
      button(actions, "Remove access", () => void changeProvider(provider, false))
        .setAttribute("aria-label", "Remove schedule access for " + provider.name);
    }
  }
}

async function openProviderAccess() {
  const generation = ++accessGeneration;
  providerRows.replaceChildren();
  providerStatus.textContent = "Loading custom providers…";
  if (!providerDialog.open) providerDialog.showModal();
  if (accessBusy) return; // The pending write refreshes the reopened dialog.
  try {
    const data = await json(api + "/provider-access");
    if (!providerDialog.open || generation !== accessGeneration) return;
    renderProviders(data);
    providerStatus.textContent = "";
  } catch (error) {
    if (providerDialog.open && generation === accessGeneration) providerStatus.textContent = error.message;
  }
}

async function changeProvider(provider, enabled) {
  if (accessBusy) return;
  accessBusy = true;
  const generation = ++accessGeneration;
  providerStatus.textContent = "";
  for (const control of providerRows.querySelectorAll("button")) control.disabled = true;
  try {
    const data = await json(api + "/provider-access", { id: provider.id, revision: provider.revision, enabled });
    if (providerDialog.open && generation === accessGeneration) {
      renderProviders(data);
      providerStatus.textContent = enabled ? "Provider enabled for schedules." : "Provider access removed.";
      providerDialog.querySelector(".schedule-list button, button")?.focus();
    }
    ++revision;
    void refresh();
  } catch (error) {
    if (providerDialog.open && generation === accessGeneration) providerStatus.textContent = error.message;
  } finally {
    accessBusy = false;
    if (providerDialog.open && generation !== accessGeneration) void openProviderAccess();
    else for (const control of providerRows.querySelectorAll("button")) control.disabled = false;
  }
}

const picker = dialog("Choose a saved recipe");
const pickerForm = element(picker, "form");
const recipesLabel = element(pickerForm, "label", "Recipe");
const recipes = element(recipesLabel, "select");
recipes.required = true;
const pickerNote = status(pickerForm);
const pickerActions = element(pickerForm, "div", "", "recipe-actions");
const reviewButton = element(pickerActions, "button", "Review schedule", "primary");
reviewButton.type = "submit";
const createRecipe = button(pickerActions, "Create a recipe", () => {
  openNewRecipe(id => {
    if (!picker.open) return;
    if (!id) {
      createRecipe.focus();
      return;
    }
    cancelPicker.focus();
    void loadPicker(id);
  });
}, "primary");
createRecipe.setAttribute("aria-haspopup", "dialog");
const cancelPicker = button(pickerActions, "Cancel", () => picker.close());
let pickerReturn;
let changing;
let pickerRequest = 0;

const consent = mountRecipeConsent(mount, {
  scheduled: true,
  cronPreview: { attach: attachCronPreview, describe: occurrenceText },
  submitLabel: "Approve and schedule",
  prepare: request => json(api + "/prepare", request, 25_000),
  bind: (review, values) => json(api + "/bind", { review, ...values }, 25_000),
  approve: (review, consent) => json(api + "/approve", { review, consent, confirmed: true }, 45_000),
  cancel: review => json(api + "/cancel-review", { review }),
  onDone: result => {
    picker.close();
    select(result.schedule.id);
    notice.textContent = result.warning || "Schedule saved.";
  },
});
pickerForm.addEventListener("submit", event => {
  event.preventDefault();
  if (recipes.value) void consent.open({ id: recipes.value, replaces: changing?.id }, reviewButton);
});
picker.addEventListener("close", () => pickerReturn?.focus());

function chooseRecipe(job, trigger) {
  pickerReturn = trigger;
  changing = job;
  void loadPicker(job?.recipe_id);
  picker.showModal();
}

async function loadPicker(preferred) {
  const request = ++pickerRequest;
  recipes.replaceChildren();
  reviewButton.disabled = true;
  recipesLabel.hidden = reviewButton.hidden = createRecipe.hidden = true;
  pickerNote.textContent = "Loading saved recipes…";
  try {
    const data = await json("/api/goose/recipes");
    if (!picker.open || pickerRequest !== request) return;
    if (!data.recipes.length) {
      pickerNote.textContent = "Save a recipe to use it in this schedule.";
      createRecipe.hidden = false;
      createRecipe.focus();
      return;
    }
    recipes.add(new Option("Choose a recipe", ""));
    for (const item of data.recipes) recipes.add(new Option(item.title, item.id));
    recipes.value = data.recipes.some(item => item.id === preferred) ? preferred : "";
    recipesLabel.hidden = reviewButton.hidden = reviewButton.disabled = false;
    pickerNote.textContent = "";
    recipes.focus();
  } catch (error) {
    if (!picker.open || pickerRequest !== request) return;
    pickerNote.textContent = error.message;
    cancelPicker.focus();
  }
}

const timing = dialog("Edit cron");
const timingForm = element(timing, "form");
const timingLabel = element(timingForm, "label");
const timingText = document.createTextNode("Cron expression");
timingLabel.append(timingText);
const cron = element(timingLabel, "input");
cron.required = true;
cron.maxLength = 120;
const updateTimingPreview = attachCronPreview(timingForm, cron, "schedule-timing-occurrence");
const timingNote = status(timingForm);
const timingActions = element(timingForm, "div", "", "recipe-actions");
const saveTiming = element(timingActions, "button", "Save timing", "primary");
saveTiming.type = "submit";
button(timingActions, "Cancel", () => timing.close());
timing.addEventListener("close", () => edit.focus());
timingForm.addEventListener("submit", async event => {
  event.preventDefault();
  saveTiming.disabled = true;
  await mutate("cron", { cron: cron.value }, timingNote, timing);
  saveTiming.disabled = false;
});

const deletion = dialog("Delete schedule");
const impact = element(deletion, "p");
const deletionNote = status(deletion);
const deleteActions = element(deletion, "div", "", "recipe-actions");
const confirmDelete = button(deleteActions, "Delete schedule", async () => {
  confirmDelete.disabled = true;
  await mutate("delete", {}, deletionNote, deletion);
  confirmDelete.disabled = false;
}, "primary");
button(deleteActions, "Cancel", () => deletion.close());
deletion.addEventListener("close", () => (detail.hidden ? add : remove).focus());

const preview = dialog("Scheduled session preview");
const previewStatus = status(preview);
const transcript = element(preview, "pre", "", "schedule-transcript");
button(preview, "Close", () => preview.close());
let previewReturn;
let previewGeneration = 0;
preview.addEventListener("close", () => {
  previewGeneration++;
  transcript.textContent = "";
  (previewReturn?.isConnected ? previewReturn : runTitle).focus();
});

let selected;
let current;
let timezone = "";
let revision = 0;
let loading = false;
let mutating = false;
let listKey = "";
let historyKey = "";

function openTiming() {
  timingText.data = "Cron expression (" + timezone + ")";
  cron.value = current.cron;
  timingNote.textContent = "";
  timing.showModal();
  updateTimingPreview();
  cron.focus();
}

function openDeletion() {
  impact.textContent = 'Delete the schedule for "' + current.title + '"? Future runs will stop.';
  deletionNote.textContent = "";
  deletion.showModal();
}

function select(id) {
  selected = id;
  current = undefined;
  revision++;
  historyKey = "";
  detail.hidden = true;
  void refresh();
}

function renderList(jobs) {
  const key = JSON.stringify(jobs.map(job => [job.id, job.title, job.paused, job.running, job.manual?.state]));
  if (listKey !== key) {
    listKey = key;
    const focused = document.activeElement.dataset?.scheduleId;
    list.replaceChildren();
    for (const job of jobs) {
      const item = element(list, "li");
      const label = job.running ? "Running" : job.manual?.state === "starting" ? "Starting" : job.paused ? "Paused" : "Enabled";
      const open = button(item, "", () => select(job.id), "recipe-list-item");
      open.dataset.scheduleId = job.id;
      element(open, "strong", job.title);
      element(open, "span", label, "recipe-description");
      if (focused === job.id) open.focus();
    }
  }
  for (const control of list.querySelectorAll("button")) {
    control.setAttribute("aria-pressed", control.dataset.scheduleId === selected ? "true" : "false");
  }
}

function renderDetail(data) {
  current = data.job;
  title.textContent = current.title;
  configuration.textContent = [current.provider, current.model, current.cron].filter(Boolean).join(" · ");
  next.textContent = current.next_run
    ? "Next run " + date(current.next_run) + (current.paused ? " (paused)" : "")
    : current.paused ? "Paused · no next run scheduled." : "Next run not scheduled.";
  const lastOutcome = outcome(current.last_result);
  last.textContent = [
    current.last_run ? "Last run " + date(current.last_run) : "",
    lastOutcome ? "Last outcome: " + lastOutcome : "",
  ].filter(Boolean).join(" · ");
  live.textContent = data.active.running
    ? [data.active.started ? "Running since " + date(data.active.started) : "Running",
       duration(data.active.seconds)].filter(Boolean).join(" · ")
    : "";
  providerNote.textContent = current.provider_enabled
    ? (current.last_result?.message ? "" : data.provider_message || "")
    : "This provider's schedule access is disabled.";
  const busy = current.running || data.active.running || current.manual?.state === "starting";
  pause.textContent = current.paused ? "Resume" : "Pause";
  edit.disabled = replace.disabled = remove.disabled = busy || mutating;
  run.disabled = busy || mutating || !current.provider_enabled;
  pause.disabled = mutating || (current.paused && (busy || !current.provider_enabled));
  // A poll that changes the run must not retarget a button already being pressed.
  const id = current.id, session = data.active.session_id;
  if (!stop || stop.dataset.job !== id || stop.dataset.session !== (session || "")) {
    stop?.remove();
    const control = button(controls, "Cancel run", () => {
      if (control === stop && current?.id === id && session) void mutate("cancel-run", { session_id: session });
    });
    control.dataset.job = id;
    control.dataset.session = session || "";
    pause.before(control);
    stop = control;
  }
  stop.hidden = !data.active.running;
  stop.disabled = !data.active.can_cancel || data.active.cancelling || mutating;
  if (data.active.cancelling) live.textContent += " · Cancellation pending";
  else if (data.active.running && !data.active.can_cancel) live.textContent += " · Individual cancellation unavailable";
  const key = JSON.stringify(data.runs);
  if (key !== historyKey) {
    historyKey = key;
    history.replaceChildren();
    for (const entry of data.runs) {
      const row = element(history, "li", "", "schedule-run");
      const summary = element(row, "div", "", "schedule-run-summary");
      element(summary, "strong", runLabels[entry.state] || "Outcome unknown");
      const meta = [entry.created ? date(entry.created) : "", duration(entry.seconds),
                    tokenCount(entry.tokens)].filter(Boolean).join(" · ");
      if (meta) element(summary, "div", meta, "hint");
      if (entry.message) element(summary, "div", entry.message, "hint schedule-run-message");
      const inspect = button(row, "Preview", () => void viewRun(current.id, entry.id, inspect));
      inspect.setAttribute("aria-label", "Preview run from " + (entry.created ? date(entry.created) : "this session"));
    }
  }
  empty.hidden = data.runs.length > 0;
  detail.hidden = false;
}

async function viewRun(id, session, trigger) {
  previewReturn = trigger;
  const generation = ++previewGeneration;
  previewStatus.textContent = "Loading preview…";
  transcript.textContent = "";
  preview.showModal();
  try {
    const data = await json(api + "/preview?" + new URLSearchParams({ id, session }), undefined, 18_000);
    if (generation !== previewGeneration) return;
    previewStatus.textContent = "";
    transcript.textContent = data.text || "No output is available for this session.";
  } catch (error) {
    if (generation === previewGeneration) previewStatus.textContent = error.message;
  }
}

async function refresh() {
  if (loading || mutating || location.hash !== "#recipes" || document.hidden) return;
  loading = true;
  const generation = revision;
  try {
    const data = await json(api);
    if (revision !== generation) return;
    timezone = data.timezone;
    lifecycle.textContent = "Brilliance runs schedules locally. " +
      "Cron uses " + timezone + ". With Keep running on, schedules continue in the tray. " +
      "Full Quit cancels active runs and stops scheduling until you reopen Brilliance. " +
      (data.runtime.available ? "Keep running is " + (data.keep_running ? "on." : "off.") : "");
    access.disabled = add.disabled = !data.runtime.available;
    if (!data.runtime.available) {
      notice.textContent = data.runtime.message || "Starting the scheduler…";
      notice.dataset.runtime = "unavailable";
      detail.hidden = true;
      renderList([]);
      return;
    }
    if (notice.dataset.runtime === "unavailable") notice.textContent = "";
    notice.dataset.runtime = "ready";
    renderList(data.jobs);
    if (!data.jobs.some(job => job.id === selected)) {
      detail.hidden = true;
      current = undefined;
      return;
    }
    const result = await json(api + "/detail?" + new URLSearchParams({ id: selected }));
    if (revision === generation) renderDetail(result);
  } catch (error) {
    if (revision === generation) notice.textContent = error.message;
  } finally {
    loading = false;
    if (revision !== generation) void refresh();
  }
}

async function mutate(action, fields = {}, message = notice, modal) {
  if (mutating || !current) return;
  mutating = true;
  revision++;
  const id = current.id;
  message.textContent = "";
  for (const control of controls.querySelectorAll("button")) control.disabled = true;
  try {
    const result = await json(api + "/" + action, { id, ...fields });
    if (action === "delete") {
      if (selected === id) select(undefined);
      notice.textContent = "Schedule deleted.";
    } else if (action === "run-now") {
      notice.textContent = result.accepted ? "Run requested." : "A run is already active.";
    } else if (action === "cancel-run") {
      if (result.cancellation_requested) live.textContent = "Cancellation pending…";
    } else {
      notice.textContent = "Schedule updated.";
    }
    modal?.close();
  } catch (error) {
    message.textContent = error.message;
  } finally {
    mutating = false;
    void refresh();
  }
}

window.addEventListener("hashchange", () => void refresh());
document.addEventListener("visibilitychange", () => { if (!document.hidden) void refresh(); });
setInterval(() => void refresh(), 3_000);
void refresh();
