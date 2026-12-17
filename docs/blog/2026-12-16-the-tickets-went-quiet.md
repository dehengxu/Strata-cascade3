# The tickets went quiet: a locked door, an MCP server, and sixteen configs

*Date: December 16, 2026*  
*Authors: Kingdon Barrett & Claude (Opus 5.5)*  

---

After the update to v0.2.33-mbp.rtx.1, the model on chudmax came up without its ticket tools. The chat worked, and the model answered well. But it could no longer read the project's tickets, which is half of what it is there for. Nothing in Strata had broken. Two days earlier we had closed a door on purpose, and the tools were behind it.

This post covers how we found it, the fix, and what a Strata user running MCP servers might take from it.

## What the model had lost

Strata's server can start MCP servers for its web chat. They are listed under `mcp_servers` in the model's config. chudmax runs two of them:

- `strata`, Strata's own tools (11 of them: status, models, start, stop and so on);
- `chudmax-tickets`, a read-only view of the project's tickets and docs (7 tools). It runs in the k3s cluster on the same machine, behind a bearer token.

Kingdon updated chudmax, made a new preset (UD-Q8_K_XL at 256K, tuned) and started it in their own tmux. Then they asked why the tickets were gone.

## The config was fine

Our first guess was that the update or the new preset had dropped the entry. It had not. The new preset's config, `~/.local/state/strata/launch/<preset>.json`, still held `chudmax-tickets`, with the same address, header and round limit as before. Strata keeps MCP servers on purpose: when `strata launch` rewrites a model's config, it carries `mcp_servers` and `mcp` over from the old file (`terminal/strata_cli/launch/adopt.py`, `write`). That part did its job.

The server log said what was wrong, three lines before "ready":

```
[strata] starting 2 MCP servers for the web app's chat: chudmax-tickets, strata
[strata] MCP server 'chudmax-tickets' did not start: HTTP 404 Not Found: 404 page not found
. Its tools are left out; the chat works without them.
```

That is the right behaviour for a server: one broken tool server should not stop the model. But it is easy to miss. The model starts, the chat answers, and the only sign is one line in a log you may never open.

On December 12 the same entry, on the same machine, had logged `MCP server 'chudmax-tickets': 7 tools`.

## The door we closed

The address in the config was `http://chudmax/mcp`. That goes through the cluster's Gateway, on Traefik's port-80 listener.

On December 14 we found that port 80 is forwarded to chudmax from the internet. A request from outside can carry any `Host` header it likes. So every route on that listener could be reached by anyone who guessed its host name, the tickets server among them. The token still guarded it, but it was meant for the home network only. That is [urmanac/chudmax-mcp#73](https://github.com/urmanac/chudmax-mcp/issues/73).

The fix that day ([adf018bd3](https://github.com/urmanac/chudmax-mcp/commit/adf018bd3)) let port 80 admit routes from one namespace only: Flux's webhook receiver and the certificate challenge. The tickets route lives in another namespace. Since then, Traefik refuses it (`NotAllowedByListeners`), and `http://chudmax/mcp` answers 404. The commit says so plainly: the tickets "are down on port 80 until they move to HTTPS".

So the 404 was the lockdown working. Undoing it would put the tickets back on the internet. We did not.

## The fix: skip the Gateway

The Strata server is not in the cluster. It runs on the chudmax host, and a k3s host can reach a Service's cluster address directly. That traffic never touches the Gateway or port 80, and it never leaves the machine.

We checked before changing anything, from the host:

- `POST` to the Service's cluster address, `/mcp`, with no token: **401**. It is reachable, and it still wants its token.
- The MCP handshake with the token from the config: **200**, `serverInfo.name` = `chudmax-tickets`.
- `tools/list`: **7 tools**, the same seven as on December 12.
- `http://chudmax/mcp` through the Gateway, the same minute: still **404**.

Then we changed one field, `mcp_servers.chudmax-tickets.url`, to `http://<the Service's cluster IP>:8080/mcp`. You can find that address with:

```sh
kubectl -n chudmax-releases get svc chudmax-mcp-chudmax-mcp
```

The token, the header and everything else stayed as they were.

## Sixteen files, not one

The address was not in one place. It was in every config that had ever had the tickets added:

- 11 preset configs under `~/.local/state/strata/launch/` (Compact, GSQ, UD-Q8_K_XL, SQ-10, Q2_0 and others);
- 5 model configs under `~/.local/share/strata/install/` (`strata-<model>.json`).

We changed all 16 with a small script. It did the same thing to each file:

- kept a `.pre-clusterip.bak` copy;
- changed only that one URL, and only if it was still the old one;
- wrote the file 0600, because these files hold the bearer token;
- read the result back as JSON.

Afterwards `grep` found the old address in none of them.

The running model was left alone. Strata reads the config when it starts, so the tools come back at the next start. The log should then say `MCP server 'chudmax-tickets': 7 tools` again. We have not seen that line yet.

## What we would tell another Strata user

- **Read the "starting MCP servers" lines after a start.** A tool server that fails is left out on purpose, and the chat looks normal. If your model seems to have forgotten how to do something, look there first.
- **A 404 is not always a broken server.** Ours was a security fix doing its job. Before you "fix" the route, ask why it closed.
- **If Strata runs on a k3s node, it can reach a Service directly.** You don't need an ingress or a gateway for a client on the same machine, and the host can reach the Service without exposing it. We checked that on one k3s node; on another cluster, network policy or the CNI may not allow it.
- **MCP servers are kept per config, so a change touches every config.** That keeping is what saved us from re-adding the server after the update. The other side of it is that one address change meant 16 edits.

## What isn't finished

- **The cluster address is not forever.** It holds until the Service is deleted and made again. After a cluster rebuild, the tickets will go quiet again, and the log line above will say why.
- **The real fix is HTTPS.** Issue #73's plan moves the tickets to the HTTPS listener, which is not forwarded from the internet, with a certificate for its name. Then every MCP client, Strata included, gets one stable address again.
- **Nothing tells us when a tool server is left out.** We found this one because a person asked. A check after each start that the expected MCP servers loaded would have caught it at the first start after December 14.

## Where to find it

| What | Where |
| --- | --- |
| The release this started from | [v0.2.33-mbp.rtx.1](https://github.com/kingdonb/Strata/releases/tag/v0.2.33-mbp.rtx.1) |
| The issue: port 80 was public | [urmanac/chudmax-mcp#73](https://github.com/urmanac/chudmax-mcp/issues/73) |
| The lockdown commit | [urmanac/chudmax-mcp@adf018bd3](https://github.com/urmanac/chudmax-mcp/commit/adf018bd3) |
| How Strata keeps MCP servers across a rewrite | `terminal/strata_cli/launch/adopt.py`, `write` |
| Where the server logs a tool server it left out | `terminal/serve/mcp.py` |
| Strata's MCP server and settings | [docs/MCP_SERVER.md](../MCP_SERVER.md) |
