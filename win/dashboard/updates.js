import { json } from "./dashboard.js";
import { brandHeading } from "./markdown.js";

const $ = (id) => document.getElementById(id);
let snapshot;
let confirmation;
let requested = false;
let timer;
let refreshSerial = 0;

function error(message) {
  $("update-error").textContent = message;
  $("update-error").hidden = !message;
}

function render(data) {
  snapshot = data;
  const { app, offer, phase, installed, desktop } = data;
  const candidate = offer.candidate;
  const packageApp = app.kind === "package";
  const scoop = offer.kind === "scoop";
  const updating = phase === "installing";
  $("app-version").textContent = app.kind === "checkout" ? `Development checkout ${app.version || ""}` :
    packageApp ? `Brilliance ${app.version}` : "App version unavailable";
  if (packageApp) brandHeading($("app-version"));
  $("app-commit").textContent = app.commit ? `Commit ${app.commit.slice(0, 9)}${app.dirty ? " · modified source" : ""}` : "";
  $("app-commit").title = app.commit || "";
  $("update-preference").textContent = packageApp && offer.channel ?
    `${offer.channel === "prerelease" ? "Prerelease" : "Stable"} channel · Automatic checks ${offer.automatic ? "on" : "off"}` : "";
  let status = "";
  if (app.kind === "checkout") status = "Update the checkout with Git and rebuild with win/build.ps1.";
  else if (!packageApp) status = "An intact package manifest is required for app updates.";
  else if (phase === "checking") status = "Checking the release feed…";
  else if (updating) status = data.install_progress || "Confirming and preparing the update…";
  else if (phase === "reopening") status = "Reopening Brilliance…";
  else if (installed) status = `Brilliance ${installed.version} is installed. ${desktop ? "Reopen to use it." : `Open ${data.launcher} to use it.`}`;
  else if (scoop) status = "Scoop manages this installation. Run scoop update brilliance.";
  else if (offer.outcome === "current") status = "Brilliance is up to date.";
  else if (offer.outcome === "missing-checksum") status = `Brilliance ${candidate?.version || "update"} is missing its package checksum.`;
  else if (offer.outcome === "offline") status = "The release feed could not be checked.";
  else if (candidate) status = `Brilliance ${candidate.version} is available${offer.stale ? " (stale offer)" : ""}.`;
  else status = "Check for the latest version.";
  $("update-status").textContent = status;
  const asset = candidate?.asset ?
    `${candidate.asset} · ${Number(candidate.size / 1048576).toLocaleString(undefined, { maximumFractionDigits: 1 })} MiB` : "";
  const available = candidate && (scoop || offer.stale) ?
    `Brilliance ${candidate.version}${offer.stale ? " (stale offer)" : ""}` : "";
  $("update-asset").textContent = [available, asset].filter(Boolean).join(" · ");
  $("update-progress").hidden = !updating;
  const availableOffer = offer.outcome === "available" && !installed;
  $("update-attention").hidden = !availableOffer;
  $("update-attention").parentElement.setAttribute("aria-label", availableOffer ? "Updates, new release available" : "Updates");
  const notes = $("update-notes");
  const release = candidate?.url;
  notes.hidden = typeof release !== "string" || !/^https:\/\/github\.com\/adamczhang\/Brilliance\/releases\//i.test(release);
  if (!notes.hidden) notes.href = release;
  $("update-settings").hidden = !packageApp || scoop;
  $("update-notify-option").hidden = !desktop;
  const config = $("update-settings-form");
  if (!config.matches(":focus-within") && !config.dataset.changed) {
    $("update-channel").value = offer.channel || "stable";
    $("update-automatic").checked = offer.automatic === true;
    $("update-notify").checked = data.notify === true && offer.automatic === true;
    $("update-notify").disabled = !$("update-automatic").checked;
  }
  error(data.error || offer.error || "");
  $("check-update").hidden = !packageApp || Boolean(installed);
  $("check-update").disabled = requested || phase !== "idle";
  $("install-update").hidden = !packageApp || scoop || phase !== "idle" || offer.outcome !== "available";
  $("install-update").disabled = requested;
  $("reopen-update").hidden = !desktop || phase !== "installed";
  $("reopen-update").disabled = requested;
}

function scheduleRefresh(delay) {
  clearTimeout(timer);
  if (!document.hidden) timer = setTimeout(refresh, delay);
}

function showSnapshot(data) {
  render(data);
  if (data.phase !== "installed" && data.app.kind === "package") {
    scheduleRefresh(location.hash !== "#updates" ? 15_000 : data.phase === "idle" ? 5000 : 1000);
  }
}

async function refresh() {
  clearTimeout(timer);
  if (document.hidden || requested) return;
  const request = ++refreshSerial;
  try {
    const data = await json("/api/update");
    if (request !== refreshSerial) return;
    showSnapshot(data);
  } catch (failure) {
    if (request !== refreshSerial) return;
    error(failure.message);
    scheduleRefresh(5000);
  }
}

async function action(name, body = {}) {
  if (requested) return;
  clearTimeout(timer);
  ++refreshSerial;
  requested = true;
  $("check-update").disabled = $("install-update").disabled = $("reopen-update").disabled = true;
  try {
    await json(`/api/update/${name}`, body);
  } catch (failure) {
    error(failure.message);
  } finally {
    requested = false;
    if (name !== "reopen") scheduleRefresh(1000);
    else $("reopen-update").disabled = false;
  }
}

$("check-update").addEventListener("click", () => void action("check"));
$("install-update").addEventListener("click", () => {
  const candidate = snapshot.offer.candidate;
  confirmation = { confirmation: candidate.confirmation, drain: snapshot.owned };
  $("update-confirm-details").textContent = `Install Brilliance ${candidate.version} from ${candidate.asset}?` +
    (confirmation.drain ? " Brilliance will stop the running model before installing." : "");
  $("update-confirm").showModal();
});
$("confirm-update").addEventListener("click", () => {
  $("update-confirm").close();
  void action("install", confirmation);
});
$("cancel-update").addEventListener("click", () => $("update-confirm").close());
$("reopen-update").addEventListener("click", () => void action("reopen"));
$("update-confirm").addEventListener("close", () => $("install-update").focus());
const settingsForm = $("update-settings-form");
$("update-automatic").addEventListener("change", () => {
  $("update-notify").disabled = !$("update-automatic").checked;
  if ($("update-notify").disabled) $("update-notify").checked = false;
});
settingsForm.addEventListener("change", () => { settingsForm.dataset.changed = "true"; });
settingsForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (requested) return;
  ++refreshSerial;
  requested = true;
  clearTimeout(timer);
  const submit = settingsForm.querySelector('button[type="submit"]');
  submit.disabled = true;
  $("check-update").disabled = $("install-update").disabled = true;
  const changes = settingsForm.dataset.changed;
  delete settingsForm.dataset.changed;
  try {
    const data = await json("/api/update/preferences", { channel: $("update-channel").value,
      automatic: $("update-automatic").checked,
      ...(snapshot?.desktop ? { notify: $("update-notify").checked } : {}) });
    requested = false;
    showSnapshot(data);
  } catch (failure) {
    if (changes) settingsForm.dataset.changed = changes;
    $("check-update").disabled = snapshot?.phase !== "idle";
    $("install-update").disabled = false;
    error(failure.message);
    scheduleRefresh(5000);
  } finally {
    requested = false;
    submit.disabled = false;
  }
});
window.addEventListener("hashchange", () => {
  if (document.hidden || snapshot?.app?.kind === "checkout") return;
  if (location.hash === "#updates" || !snapshot) void refresh();
});
document.addEventListener("visibilitychange", () => {
  if (document.hidden) clearTimeout(timer);
  else if (!snapshot || (snapshot.phase !== "installed" && snapshot.app.kind === "package")) void refresh();
});
void refresh();
