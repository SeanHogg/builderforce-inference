# BuilderForce Desktop (developer docs)

BuilderForce Desktop is built from the Code-OSS source (the open-source base of VS Code) using a build recipe,
the way VSCodium does. This repo does **not** contain the editor source: `scripts/build.mjs` clones
the pinned upstream tag into `app/.build/vscode` (gitignored), overlays BuilderForce Desktop's branding and
extensions, and runs upstream's own packaging. Design: `Builderforce.ai/docs/specs/tasks/synapse-vscode-fork.md` section 1.

Windows Setup selects **Create a desktop icon** on a fresh install. The shortcut targets
BuilderForce Desktop.exe directly and uses its embedded BuilderForce logo. Clear the checkbox to opt out
or pass `/MERGETASKS=!desktopicon` for unattended installs. Setup remembers earlier choices.
The first-run Welcome page offers **New Project from Starter** without a Copilot login.

## Browser and network protection

The browser is upstream's own (`workbench.action.browser.open`; tabs, history, find, permissions). BuilderForce puts a
network guard in front of it and of the rest of the app: a connection that leaves this computer is refused unless
its host is approved.

| `security.network.access` | Reaches |
|---|---|
| `approved` (default) | This computer and `security.network.approvedHosts` (default: BuilderForce only) |
| `local` | This computer only |
| `open` | Everything |

When `builderforce.inferenceMode` is `local-only`, the person's approvals are suspended: only this computer and
BuilderForce (needed for sign-in) are reachable. Both settings are application-scoped, so a folder cannot change them.

The status bar shows the state. A blocked page or extension request asks once whether to approve the host. What a page
loads from other hosts is only listed, under **Review Blocked Connections**. The list holds hosts, never addresses,
stays in the user data folder and is emptied at each start.

| Traffic | Where it is checked |
|---|---|
| Workbench, webviews, browser pages (http, https, WebSocket, service workers) | `sessionGuard.ts`, on every Electron session |
| Extensions, and the main and utility processes | `networkGuard.ts`, on Node's sockets and `fetch` |
| Extension gallery and downloads (Electron `net` in the shared process) | `guardRawRequest`, on each request and redirect |

Without a readable policy, only this computer is reachable. An extension that talks to a model provider, and a model
download from Hugging Face, need their hosts approved. The address bar does not search until a search engine is chosen.

Not covered, so this is **not** a replacement for an operating system firewall:

- Programs that run as their own process: terminal commands, Git, language servers, MCP servers and `bfi`.
- Worker threads of an extension, and an extension that sets out to evade the guard. Extensions have the person's rights.
- Extension requests sent with Node's `http` through a proxy: the guard sees the proxy, so approving the proxy approves them.
- WebRTC in a webview while access is `approved`. Browser pages cannot open direct UDP connections, and in `local` nothing can.

Tests: `scripts/network-guard.test.mjs` (rules and real sockets) and `scripts/session-guard.electron.mjs` (a real Electron
session). `.github/workflows/desktop-guard.yml` runs them and type-checks the patched upstream on each change to `app/`.

## Files

| Path | Purpose |
|---|---|
| `upstream.json` | The pinned upstream tag (`vscodeTag`). Confirm the tag exists and still matches the extension's `chatSessionsProvider` proposal before the first CI build. |
| `product.json` | Merged over upstream's `product.json`: names, ids, `synapse:` URL scheme, Open VSX gallery (`serviceUrl`, `itemUrl`, `resourceUrlTemplate`; `controlUrl`/`latestUrlTemplate` are deliberately omitted, as their Open VSX values are unconfirmed), enabled API proposals. Upstream's `builtInExtensions` (the JS debugger) are kept. No Microsoft telemetry keys. The `{{GUID}` win32 ids are Inno Setup escaped braces: keep that form. |
| `patches/` | Minimal `*.patch` files applied with `git apply`, in order. See `patches/README.md`. |
| `overlay/` | BuilderForce's own source files, copied into the upstream checkout before the patches (`scripts/overlay.mjs`). Put new code here and keep the patch to the lines that call it. |
| `icons/` | BuilderForce Desktop icons (`icon.ico`, `icon.icns`, `icon.png`, sized PNGs), copied over upstream's `resources/*/code.*`. |
| `scripts/lib.mjs` | Pure helpers: `mergeProduct`, `installerName`, `gulpTask`, `appRootPath`, the bundled-`bfi` paths. |
| `scripts/lib.test.mjs`, `scripts/bundle.test.mjs` | `node:test` tests for the helpers (`node --test app/scripts`). |
| `scripts/build.mjs` | The build CLI. |
| `scripts/check-bundle.mjs` | CI gate: fails unless `bfi`, `LICENSE`, `THIRD_PARTY_NOTICES`, `NOTICE.md` and the bundled model are at `<appRoot>/bfi/` in the packaged app (and `bfi --version` runs) and inside the `.deb` / `.dmg` / the silently installed Windows setup. |
| `scripts/sign-macos.mjs` | Inside-out macOS signing of the packaged `.app` (tested in `sign-macos.test.mjs`). |
| `scripts/make-dmg.mjs` | Creates the `.dmg`. Repeats `hdiutil create`, three attempts at most, only for "Resource busy" (tested in `make-dmg.test.mjs`). |
| `../.github/workflows/synapse.yml` | CI matrix: win32-x64, darwin-arm64, darwin-x64, linux-x64. |

Installer names (`BuilderForce-Desktop_<v>_x64-setup.exe`, `_aarch64.dmg`, `_x64.dmg`, `_amd64.deb`) are matched by the
site's download resolver, `Builderforce.ai/api/src/application/desktop/synapseInstallers.ts`. Change them in both places or not at all.

## Build locally

Prerequisites: git, the Node version in upstream's `.nvmrc`, and upstream's native toolchain for your OS
(Windows: VS 2022 Build Tools, Python and the Windows SDK with `signtool.exe` on PATH; Linux: `libx11-dev libxkbfile-dev libsecret-1-dev libkrb5-dev fakeroot dpkg`; macOS: Xcode CLI tools).
You also need the two extension packages as `.vsix` files (the Builderforce extension and the Roblox extension).
Set `SYNAPSE_BUILD_DIR` to use a different scratch directory. Windows CI uses a short path for Inno Setup.

```
cargo build --release -p bfi --features webgpu
node app/scripts/build.mjs --platform win32 --arch x64 --version 2026.12.23 \
  --builderforce-vsix path/to/builderforce-ai.vsix --spawn-vsix path/to/spawn.vsix \
  --bfi target/release/bfi.exe
```

The build runs in stages (`--stage fetch|patch|package|installer|all`, default `all`) so CI can sign in between:

1. `fetch`: clone upstream at `vscodeTag` (or reuse a checkout already at it), so CI can read its `.nvmrc`.
2. `package`: write the merged `product.json` (a `null` value deletes an upstream key, an array replaces), apply the patches, copy the
   icons, run `npm ci` and the upstream `-min` gulp task, then unpack both VSIX files into the PACKAGED app's built-in extensions folder
   (`VSCode-<plat>-<arch>/resources/app/extensions/<publisher>.<name>`; on macOS `BuilderForce Desktop.app/Contents/Resources/app/extensions/`),
   and copy the `--bfi` binary to `<appRoot>/bfi/bfi[.exe]` (`appRoot` = `resources/app`, `vscode.env.appRoot` at run time) with the
   repository's `LICENSE`, `THIRD_PARTY_NOTICES` and `NOTICE.md` beside it. The Builderforce extension looks for `bfi` at exactly that path.
   `BUNDLED_MODEL` (`scripts/lib.mjs`, pinned in `bench/models.mjs`) is downloaded, checked and put in `<appRoot>/bfi/models/` with its licence. It adds 248 MB
   to each installer. On first start the extension copies it into the person's model store, so the chat answers offline and without an account.
3. CI signs the packaged app here: macOS `scripts/sign-macos.mjs` (every Mach-O file found by magic bytes, inside-out, then helper bundles, then the main bundle, then `codesign --verify --deep --strict`) with `build/darwin/entitlements.plist` (includes microphone access for dictation; one entitlements file signs the main app and every helper, whereas upstream's `build/darwin/sign.js` uses separate Renderer/GPU/Plugin sets, which are not reproduced offline); Windows
   `scripts/sign-windows.ps1` over every `.exe`/`.dll` (looks up `signtool.exe` in the Windows SDK for the `.pfx` path).
4. `installer`: upstream's installer tasks in order (Windows `user-setup`, after `inno-updater` ran in the package stage so it is signed; Linux `prepare-deb` then `build-deb`), or on
   macOS `scripts/make-dmg.mjs` (`hdiutil`), then rename into `app/.build/out/`. CI then signs the installer (macOS: sign, notarize,
   staple the `.dmg`). Linux ships only the `.deb`: the AppImage was dropped because Electron's sandbox aborts there.

Unit tests (no network): `node --test app/scripts`.

Assumptions to confirm at the first real build: upstream still uses npm (`npm ci`) at the pinned tag; the gulp task names
(`vscode-<os>-<arch>-min`, `vscode-win32-<arch>-user-setup`, `vscode-linux-<arch>-build-deb`) and the output paths
(`.build/win32-x64/user-setup/VSCodeSetup.exe`, `.build/linux/deb/<arch>/deb/*.deb`, `VSCode-<os>-<arch>` next to the checkout) are unchanged.

The build must keep `ELECTRON_RUN_AS_NODE` working (the extension spawns `process.execPath` with it) and the `vscode-webview://`
origin unchanged (the gateway's CORS allows it).

## Cut a release

For CI verification, dispatch **BuilderForce Desktop** with `verify_only` and the Builderforce VSIX URL
or a draft release in this repository carrying an asset named `builderforce.vsix`. Supply the Roblox extension
VSIX URL or let CI package the pinned Roblox extension source. This run uploads installers to Actions artifacts.

1. Make sure the Builderforce extension version you want is on the Visual Studio Marketplace (or pass its `.vsix` URL).
2. Either push a tag `synapse-v<version>` (for example `synapse-v2026.12.23`), or run the **BuilderForce Desktop** workflow by hand with
   `version`. The Builderforce VSIX is the `builderforce_vsix_url` input, else the `BUILDERFORCE_VSIX_URL` repository variable, else the
   newest `builderforce.builderforce-ai` on the Visual Studio Marketplace. Set `spawn_vsix_url` or `SPAWN_VSIX_URL`
   to bundle a different Roblox extension build. Otherwise CI packages the pinned Roblox extension source. Every leg builds `bfi` from the checkout and
   bundles it at `<appRoot>/bfi/`; `check-bundle.mjs` fails the leg if it is missing.
   On macOS, people who installed Synapse must delete the old `Synapse.app` from Applications: a `.dmg` cannot replace an app that has a
   different name. The Windows installer removes the old program and shortcuts itself. Settings, sign-ins and extensions carry over on both (patches 006 and 007).
3. The workflow builds all four targets, signs them with the composite actions in `.github/actions/`, and attaches the installers to
   the release `v<version>`, which it creates as a DRAFT (at the workflow's commit). The `publish` job checks that every expected
   installer is attached (`expectedInstallers` in `lib.mjs`) and only then runs `gh release edit v<version> --draft=false --latest`; if any
   leg failed it fails and the release stays a draft. The headless `cli-release.yml` (`bfi`, `bf-context`) is tagged `bfi-v<version>` (never `v*`, which the site's resolver reads as a
   BuilderForce Desktop release) and publishes with `--latest=false`.
   darwin-x64 builds on `macos-15-intel`; if that label goes away, cross-build x64 on `macos-latest` with `npm_config_arch=x64`.

## Known gaps

- **No self-update.** `updateUrl` is deliberately unset: there is no BuilderForce Desktop update server yet, so an installed BuilderForce Desktop does not
  self-update until an update endpoint exists (users reinstall from the release page). Do not point it at a made-up URL.
- Product fields that need checking against the pinned tag on the first build: the `win32ContextMenu` shape (only the `clsid`s are
  overridden; `appx` names come from upstream) and whether the `win32Tunnel*Mutex` / `darwinProfile*UUID` keys exist upstream.
