// Plain-language explanations of the words new users meet in Desktop. Each term is an ⓘ button that
// shows or hides one sentence beside it, so it works with a mouse, a keyboard and a touch screen.
// DASHBOARD.md's "Glossary" section says the same things; keep the two in step.
export const GLOSSARY = {
  profile: ["Profile", "A ready-made set of settings for one model on a set number of GPUs."],
  gpu: ["GPU and PCI bus", "GPU is your graphics card. The PCI bus number tells cards apart when a PC has more than one; Brilliance picks one if you leave it to the profile."],
  context: ["Context", "How much text the model can see at once, in tokens. A token is about three quarters of a word."],
  parallel: ["Parallel requests", "How many conversations the model serves at the same time. They share one pool of context memory, so one long conversation can make the others wait."],
  drafting: ["Drafting", "Guessing ahead so replies come faster, by a small helper model or one built into the model file. Off turns every kind off. Leave it on unless a load fails."],
  kv: ["KV cache", "GPU memory that holds the conversation the model has read so far. Longer context needs more of it."],
  quant: ["IQ4R, IQ8R and other quant names", "How tightly the model's weights are compressed, like Q4 and Q8 elsewhere. A lower number is smaller and faster; a higher one keeps more quality."],
  held: ["Held by model", "GPU memory the model reserved when it loaded: its weights plus room for the conversation (context) and several requests at once, set aside up front."],
  sandbox: ["Context in the Sandbox", "Goose uses about 6K tokens in Chat or 9K in Agent mode before you type. When this fills up, use Compact or start a New chat."],
};

let serial = 0;

export function termButton(parent, key, before = null) {
  const [name, text] = GLOSSARY[key] || [];
  if (!name) return null;
  const id = `term-${key}-${++serial}`;
  const control = document.createElement("button");
  control.type = "button";
  control.className = "term";
  control.textContent = "ⓘ";
  control.dataset.term = key;
  control.setAttribute("aria-label", `What is ${name}?`);
  control.setAttribute("aria-expanded", "false");
  control.setAttribute("aria-controls", id);
  const note = document.createElement("span");
  note.className = "term-text";
  note.id = id;
  note.hidden = true;
  note.textContent = text;
  control.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    note.hidden = !note.hidden;
    control.setAttribute("aria-expanded", String(!note.hidden));
  });
  parent.insertBefore(control, before);
  parent.insertBefore(note, before);
  return control;
}

// Static places in index.html say where a term goes: <span data-glossary="context"></span>.
for (const slot of document.querySelectorAll("[data-glossary]")) termButton(slot, slot.dataset.glossary);
