// Read the session once from the harness pipe. Never put it in a browser profile or URL.
export async function dashboardSession(base, { legacy = false } = {}) {
  const { origin } = new URL(base);
  if (!/^http:\/\/127\.0\.0\.1:\d+$/.test(origin) || base !== origin + "/")
    throw Error("Expected a loopback dashboard origin");
  let token = "";
  for await (const part of process.stdin) {
    token += part.toString("utf8");
    if (token.length > 64) throw Error("Invalid dashboard session");
  }
  if (legacy ? token !== "" : !/^[0-9a-f]{64}$/.test(token))
    throw Error("Invalid dashboard session");

  // Install before the fixture's other fetch wrappers and the initial navigation.
  // Reloads get a new closure. Frames and other origins never get the wrapper.
  function install(origin, token) {
    if (window !== top || location.origin !== origin) return;
    const real = window.fetch.bind(window);
    window.fetch = async (input, init) => {
      const request = new Request(input, init);
      const target = new URL(request.url);
      if (target.origin !== origin || !target.pathname.startsWith("/api/") ||
          request.headers.get("X-Brilliance-Dashboard") !== "1") return real(request);
      if (token) request.headers.set("Authorization", "Bearer " + token);
      return real(request, { mode: "same-origin", redirect: "error" });
    };
  }
  return {
    async attach(page) {
      return page.send("Page.addScriptToEvaluateOnNewDocument", {
        source: "(" + install.toString() + ")(..." + JSON.stringify([origin, token]) + ")",
      });
    },
    async get(path) {
      const target = new URL(path, base);
      if (target.origin !== origin || !target.pathname.startsWith("/api/"))
        throw Error("Invalid dashboard API path");
      const headers = { "X-Brilliance-Dashboard": "1" };
      if (token) headers.Authorization = "Bearer " + token;
      const response = await fetch(target, { headers, redirect: "error" });
      if (!response.ok) throw Error("Dashboard HTTP " + response.status);
      return response.json();
    },
  };
}
