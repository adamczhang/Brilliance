// Private walkthrough only. The companion credential never leaves the native host.
import { connect } from "./packaged_cdp.mjs";

const [debug, port, path] = process.argv.slice(2);
if (!/^\d+$/.test(debug) || !/^\d+$/.test(port) || !["catalog", "verified-models", "chat"].includes(path)) {
  throw new Error("Invalid observation");
}
const view = await connect(debug, port);
try {
  const reply = await view.api(path);
  if (reply.status !== 200) throw new Error("Dashboard observation refused");
  process.stdout.write(JSON.stringify(reply.body));
} finally {
  view.close();
}
