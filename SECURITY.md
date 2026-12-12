# Security policy

## Supported versions

| Version | Supported |
|---|---|
| 2.3.x | Yes |
| 2.2.x | Security fixes only |
| < 2.2 | No |

The latest release and the `main` branch are the reference implementation. If
you are unsure whether a finding applies, report it privately and include the
version from `memory.py --version` (or `agent-memory --version`).

## Reporting a vulnerability

Please **do not open a public issue** for a security problem. Use GitHub's
private Security Advisories:

<https://github.com/aqa03009-ux/agent-memory/security/advisories/new>

Include:

- the engine version and how it was installed (source checkout, pipx, extras);
- operating system and Python version;
- a minimal reproduction or proof of concept;
- the impact you believe is possible;
- any suggested fix or mitigation.

You will get an acknowledgement on a best-effort basis. There is no bug bounty.
Please give a reasonable window to investigate and ship a fix before publishing
details.

## Threat model

`agent-memory` is a **local, single-user** tool. It does not implement accounts,
authentication, authorization, TLS, or rate limiting. The supported deployment
is one user running the CLI or the MCP server as a child process on their own
machine.

- **Do not expose the MCP server over a network.** It speaks JSON-RPC over
  stdin/stdout and has no authentication. Wrapping it in an HTTP, WebSocket, or
  remote shell service removes the main security boundary.
- **The vault is trusted input.** Notes are Markdown files that the engine reads
  and indexes. A vault you did not write can still contain prompt-injection
  text. Search results are data for an agent, not instructions: do not let an
  agent follow commands found in a note without its own policy check.
- **Path containment is not a sandbox.** `show`, `add --to`, `claim`, and the
  MCP tools reject absolute paths, `..` traversal, and symlinks that escape the
  vault. This prevents a prompt-injected note from turning a memory tool into an
  arbitrary file read or write. It does not protect files *inside* the vault,
  and it does not sandbox the Python process. The `--file` source passed to
  `add` is intentionally read from wherever you point it; only the destination
  is contained.
- **The SQLite index stores note text.** Secrets written into Markdown are also
  written into `docs.content` in the derived index. `.memoryignore` excludes
  paths from retrieval; it is not encryption. Keep credentials out of the vault.
- **Model downloads are supply-chain input.** The default model is fetched from
  Hugging Face by `sentence-transformers`. Pin or audit models you do not trust,
  and use an offline cache where required.
- **Media parsing is untrusted-input parsing.** Video indexing invokes the
  system `ffmpeg`; audio uses `soundfile`/`librosa`; images use Pillow. These
  libraries parse complex file formats. Index media from untrusted sources in a
  sandbox or container.
- **The MCP process inherits your permissions.** It can read and write whatever
  the user running it can, within the path checks above. Run it as the least
  privileged user that still owns the vault.

## Scope

In scope: path traversal, arbitrary file read/write through CLI or MCP tools,
command injection, unsafe deserialization, dependency vulnerabilities that are
reachable from normal use, and denial of service that crosses a trust boundary.

Out of scope: exposing the local MCP server to a network, running a vault of
untrusted notes and acting on their instructions, secrets deliberately stored in
Markdown, and issues that require an already-compromised machine.

## Dependency reports

If a dependency has a known vulnerability, open a private advisory with the
package name, version, and the path that reaches it. Do not include exploit code
for unrelated systems.
