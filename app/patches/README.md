# Patches

Each `*.patch` file here is a unified diff (the output of `git diff` or `git format-patch`)
made against the upstream checkout pinned in `../upstream.json`.

- `scripts/build.mjs` applies them with `git apply`, in filename order. Number them
  (`0001-branding.patch`, `0002-update-url.patch`) to control the order.
- Keep each patch minimal and single-purpose. Put product configuration in
  `../product.json`.
- A patch that no longer applies after a tag bump fails the build; regenerate it.

`001-skip-unconfigured-copilot-shim.patch` skips the bundled Copilot extension and its ripgrep
shim when the product has no default Copilot agent. BuilderForce Desktop ships its own agent extension.

`002-linux-generated-dependencies.patch` calculates package dependencies from the files
BuilderForce Desktop ships. The desktop build omits the separately packaged tunnel CLI and uses the
generated dependency list in its Debian package.

`003-download-debian-dependency-tool-once.patch` fetches the pinned Chromium scanner once per
dependency calculation and stops on an HTTP error before invoking Perl.

`004-synapse-welcome.patch` enables the Windows desktop shortcut by default and keeps
the installer opt-out. The desktop opens the BuilderForce Desktop Welcome page with the bundled
BuilderForce project starter. The upstream sign-in overlay requires a default chat agent,
which BuilderForce Desktop deliberately omits. Keep its registration and startup dependency out together.

`005-optional-account-provider.patch` lets the account service finish initializing without
a default chat provider. Skip its provider registration, extension migration rules and
terms prompt when absent. The Windows installer check launches a fresh profile to catch
startup failures that inspecting the packaged files cannot detect.

`009-network-guard.patch` calls the network guard (`../overlay/src/vs/platform/networkGuard`) from upstream: at
startup in the main process, in the bootstrap of every utility process, in front of every session request listener
and around the shared process's Electron requests. The patch holds only those calls; the code is in the overlay.

`006-keep-user-data-folder.patch` keeps user data in the `Synapse` folder. Upstream names the
folder after `nameShort`, so renaming the product would hide existing settings and sign-ins.

`007-keep-sign-in-key-name.patch` keeps `Synapse` as the internal name on macOS and Linux. Electron names
the macOS Keychain and Linux keyring key that decrypts saved sign-ins after it, so with a new name
the kept folder would hold sign-ins the app cannot read. On Windows, gulp-electron names the executable
after the package, so the package uses the same product name as Inno Setup.

`008-builderforce-is-the-chat.patch` hides the built-in Chat view, its status bar item and its banners.
Upstream hides them only through a default chat agent's setup state, which BuilderForce Desktop does not have,
so an empty Chat opened in the secondary sidebar in front of the BuilderForce chat.
