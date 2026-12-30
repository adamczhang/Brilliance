// Text and markup from models and guides always become DOM nodes.
export function element(parent, tag, text = "") {
  const node = document.createElement(tag);
  node.textContent = text;
  parent.append(node);
  return node;
}

export function copyButton(parent, label, getText) {
  const control = element(parent, "button", label);
  control.type = "button";
  control.className = "quiet";
  control.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(getText());
      control.textContent = "Copied";
    } catch {
      control.textContent = "Could not copy";
    }
    setTimeout(() => { control.textContent = label; }, 1600);
  });
  return control;
}

function inline(parent, value, localLink) {
  const pattern = /`([^`]+)`|\*\*([^*]+)\*\*|\*([^*\s](?:[^*]*[^*\s])?)\*|\[([^\]]+)\]\(([^\s)]+)\)/g;
  let end = 0;
  for (const match of value.matchAll(pattern)) {
    parent.append(document.createTextNode(value.slice(end, match.index)));
    const [, code, strong, italic, label, address] = match;
    if (code) element(parent, "code", code);
    else if (strong) element(parent, "strong", strong);
    else if (italic) element(parent, "em", italic);
    else if (!localLink?.(parent, label, address)) {
      if (/^https?:\/\//i.test(address)) {
        const link = element(parent, "a", label);
        link.href = address;
        link.target = "_blank";
        link.rel = "noreferrer noopener";
      } else parent.append(document.createTextNode(label));
    }
    end = match.index + match[0].length;
  }
  parent.append(document.createTextNode(value.slice(end)));
}

export function sectionId(title) {
  return title.toLowerCase().trim().replace(/[^\p{L}\p{N} _-]/gu, "").replaceAll(" ", "-");
}

const heading = /^(#{1,6})\s+(.+)$/;
const listItem = /^(\s*)([-*]|\d+\.)\s+(.+)$/;
const quote = /^>\s?(.*)$/;
const rule = /^\s*(?:---+|\*\*\*+|___+)\s*$/;
const divider = /^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$/;
const cells = (line) => line.trim().replace(/^\||\|$/g, "").split("|").map((cell) => cell.trim());

export function brandHeading(heading) {
  const walker = document.createTreeWalker(heading, NodeFilter.SHOW_TEXT);
  const matches = [];
  while (walker.nextNode()) {
    const node = walker.currentNode;
    if (/\bBrilliance\b/.test(node.data)) matches.push(node);
  }
  for (const node of matches) {
    const parts = node.data.split(/\b(Brilliance)\b!?/).map((part) => {
      if (part !== "Brilliance") return part;
      const word = document.createElement("span");
      word.className = "brand-word";
      word.textContent = part;
      const mark = element(word, "span", "!");
      mark.setAttribute("aria-hidden", "true");
      return word;
    });
    node.replaceWith(...parts);
  }
}

export function renderMarkdown(parent, source, localLink) {
  parent.replaceChildren();
  const lines = source.split(/\r?\n/);
  let paragraph = null;
  let list = null;
  for (let index = 0; index < lines.length; index++) {
    const line = lines[index];
    const title = line.match(heading);
    const item = line.match(listItem);
    const fence = line.match(/^```([^\s`]*)/);
    if (!item) list = null;
    if (!line.trim() || title || item || fence || quote.test(line) || rule.test(line)) paragraph = null;
    if (!line.trim()) continue;
    if (fence) {
      const code = [];
      while (++index < lines.length && !lines[index].startsWith("```")) code.push(lines[index]);
      const panel = element(parent, "section");
      panel.className = "code-block";
      const head = element(panel, "div");
      head.className = "code-head";
      element(head, "span", fence[1] ? fence[1].slice(0, 24) : "code").className = "code-lang";
      copyButton(head, "Copy code", () => code.join("\n"));
      element(element(panel, "pre"), "code", code.join("\n"));
    } else if (quote.test(line)) {
      const block = element(parent, "blockquote");
      while (index < lines.length && quote.test(lines[index])) {
        const text = lines[index].match(quote)[1];
        if (text.trim()) inline(element(block, "p"), text, localLink);
        index++;
      }
      index--;
    } else if (rule.test(line)) {
      element(parent, "hr");
    } else if (title) {
      const display = element(parent, `h${Math.min(6, title[1].length + 2)}`);
      display.dataset.section = sectionId(title[2]);
      inline(display, title[2], localLink);
    } else if (item) {
      const tag = item[2].endsWith(".") ? "ol" : "ul";
      if (list?.localName !== tag) list = element(parent, tag);
      inline(element(list, "li"), item[3], localLink);
    } else if (line.includes("|") && divider.test(lines[index + 1] || "")) {
      paragraph = null;
      const wrap = element(parent, "div");
      wrap.className = "scroll-table";
      const table = element(wrap, "table");
      const row = element(element(table, "thead"), "tr");
      for (const text of cells(line)) inline(element(row, "th"), text, localLink);
      const body = element(table, "tbody");
      index += 2;
      for (; index < lines.length && lines[index].includes("|"); index++) {
        const row = element(body, "tr");
        for (const text of cells(lines[index])) inline(element(row, "td"), text, localLink);
      }
      index--;
    } else {
      if (!paragraph) paragraph = element(parent, "p");
      else paragraph.append(document.createTextNode("\n"));
      inline(paragraph, line, localLink);
    }
  }
}
