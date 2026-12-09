import { json } from "./dashboard.js";
import { brandHeading } from "./markdown.js";

const $ = (id) => document.getElementById(id);
let snapshot;
let confirmation;
let requested = false;
let timer;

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
  $("app-commit").textContent = app.commit ? `Commit ${app.commit}${app.dirty ? " · modified source" : ""}` : "";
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
  else if (offer.outcome === "missing-checksum") status = `Brilliance ${candidate.version} is missing its package checksum.`;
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
  const config = $("update-settings-form");
  if (!config.matches(":focus-within") && !config.dataset.changed) {
    $("update-channel").value = offer.channel || "stable";
    $("update-automatic").checked = offer.automatic === true;
  }
  error(data.error || offer.error || "");
  $("check-update").hidden = !packageApp || Boolean(installed);
  $("check-update").disabled = requested || phase !== "idle";
  $("install-update").hidden = !packageApp || scoop || phase !== "idle" || offer.outcome !== "available";
  $("install-update").disabled = requested;
  $("reopen-update").hidden = !desktop || phase !== "installed";
  $("reopen-update").disabled = requested;
}

async function refresh() {
  clearTimeout(timer);
  try {
    const data = await json("/api/update");
    render(data);
    if (data.phase !== "installed" && data.app.kind === "package") {
      timer = setTimeout(refresh, location.hash !== "#updates" ? 15_000 : data.phase === "idle" ? 5000 : 1000);
    }
  } catch (failure) {
    error(failure.message);
    timer = setTimeout(refresh, 5000);
  }
}

async function action(name, body = {}) {
  if (requested) return;
  clearTimeout(timer);
  requested = true;
  $("check-update").disabled = $("install-update").disabled = $("reopen-update").disabled = true;
  try {
    await json(`/api/update/${name}`, body);
  } catch (failure) {
    error(failure.message);
  } finally {
    requested = false;
    if (name !== "reopen") timer = setTimeout(refresh, 1000);
    else $("reopen-update").disabled = false;
  }
}

$("check-update").addEventListener("click", () => void action("check"));
$("install-update").addEventListener("click", () => {
  const candidate = snapshot.offer.candidate;
  confirmation = { confirmation: candidate.confirmation, drain: snapshot.owned };
  $("update-confirm-details").textContent = `Install Brilliance ${candidate.version} from ${candidate.asset}?` +
    (confirmation.drain ? " Brilliance will stop its managed model before installing." : "");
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
settingsForm.addEventListener("change", () => { settingsForm.dataset.changed = "true"; });
settingsForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (requested) return;
  try {
    const data = await json("/api/update/preferences", { channel: $("update-channel").value,
      automatic: $("update-automatic").checked });
    delete settingsForm.dataset.changed;
    render(data);
  } catch (failure) {
    error(failure.message);
  }
});
window.addEventListener("hashchange", () => void refresh());
void refresh();
