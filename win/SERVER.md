# Brilliance Server

## Start a profile

Double-click `Brilliance Server.cmd` to see recommended profile names. Choose one that fits your
cards using the [model table](SUPPORT.md#at-a-glance). To choose particular cards, find their PCI bus
numbers in Device Manager and pass `-Bus`, such as `-Bus 3` or `-Bus 3,9`.

For multi-card profiles, add `-Advise` to compare process layouts without
loading weights. Check each rank after startup to see whether experts use
pinned memory, ordinary RAM or disk. See [pinning and streaming](MEMORY.md#4-one-process-a-card).

From the extracted folder, run `"Brilliance Server.cmd" <profile>` in Command Prompt.
In PowerShell, for example:

```powershell
& ".\Brilliance Server.cmd" minicpm5-2b-1card -Bus 3
```

Use the same command with `-Fetch` for a model you need to download, or `-Fetch -WhatIf` to see its
plan. Use `serve.ps1` directly for PowerShell scripting, `-Setup`, `-Update` and background starts.
[Full setup and profile guide](PREVIEW.md)

## Check a request

Wait for the listening address in the console. The shipped profiles normally listen at
`http://127.0.0.1:8000`. From another PowerShell window, try:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
$body = @{model = 'minicpm5-2b'; messages = @(@{role = 'user'; content = 'What is the capital of France?'});
          max_tokens = 24; temperature = 0} | ConvertTo-Json -Depth 4
(Invoke-RestMethod http://127.0.0.1:8000/v1/chat/completions -Method Post -ContentType application/json -Body $body).choices[0].message.content
```

## Connect a client

Use `http://<host>:<port>/v1` for OpenAI-compatible clients and `http://<host>:<port>` for
Anthropic-compatible clients. Open WebUI and OpenCode can use the model name returned by
`/v1/models`. If a different port is needed, pass `-Port`.

To serve the LAN, use `-Listen 0.0.0.0 -ApiKey env:MY_KEY` with the key set in the
launcher's environment. Put the server's LAN address in the client's base URL and give
the client the key. Allow only the intended subnet and port in the Windows firewall.
`-ApiKey off` leaves the API open to anyone who can reach that port.
[LAN and client details](PREVIEW.md#connecting-a-client)

## Stop

In the server console, press Ctrl-C and wait for in-flight requests to finish and the process
to exit. For a background server, run `.\tools\stop-server.ps1 -ProcessId <pid>` to send Ctrl-Break.
Send it once and wait for the drain. The foreground console or the background log has the result.
