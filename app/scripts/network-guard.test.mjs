import assert from 'node:assert/strict';
import dgram from 'node:dgram';
import http from 'node:http';
import net from 'node:net';
import tls from 'node:tls';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { registerHooks } from 'node:module';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import test, { after, before, beforeEach } from 'node:test';
import { applyOverlay, assertSessionsGuarded } from './overlay.mjs';

// The sources import each other as `.js`, as upstream compiles them. Node runs the `.ts` files directly.
registerHooks({
  resolve: (specifier, context, next) =>
    next(context.parentURL?.includes('/overlay/') && specifier.startsWith('.') ? specifier.replace(/\.js$/, '.ts') : specifier, context),
});
const overlay = new URL('../overlay/src/vs/', import.meta.url);
const load = path => import(new URL(path, overlay).href);
const policyModule = await load('platform/networkGuard/common/networkPolicy.ts');
const logModule = await load('platform/networkGuard/common/blockedLog.ts');
const guard = await load('platform/networkGuard/node/networkGuard.ts');
const { networkGuardCatalog, networkGuardMessages } = await load('workbench/contrib/networkGuard/common/networkGuardMessages.ts');
const { CLOSED_POLICY, FIRST_PARTY_HOSTS, isHostAllowed, isLoopbackHost, isUrlAllowed, normalizeHostPattern, resolveNetworkPolicy } = policyModule;

const approved = (...approvedHosts) => ({ access: 'approved', approvedHosts, suspended: false });

test('third parties are refused by default and BuilderForce is not', () => {
  const policy = resolveNetworkPolicy({});
  assert.deepEqual(policy, approved(...FIRST_PARTY_HOSTS));
  for (const url of ['https://api.builderforce.ai/x', 'wss://builderforce.ai', 'http://localhost:3000', 'http://127.0.0.1:8080', 'http://[::1]:1']) {
    assert.ok(isUrlAllowed(policy, url), url);
  }
  for (const url of ['https://www.bing.com/search?q=secret', 'https://huggingface.co', 'wss://example.com', 'https://open-vsx.org']) {
    assert.ok(!isUrlAllowed(policy, url), url);
  }
});

test('Local only suspends approvals, even in open access, and a stricter choice stays stricter', () => {
  for (const access of ['approved', 'open']) {
    const policy = resolveNetworkPolicy({ access, approvedHosts: ['example.com'], inferenceMode: 'local-only' });
    assert.ok(policy.suspended);
    assert.ok(!isHostAllowed(policy, 'example.com'));
    assert.ok(isHostAllowed(policy, 'api.builderforce.ai'));
  }
  const local = resolveNetworkPolicy({ access: 'local', approvedHosts: ['example.com'], inferenceMode: 'local-only' });
  assert.ok(!isHostAllowed(local, 'builderforce.ai') && isHostAllowed(local, 'localhost'));
});

test('a host cannot pass for another', () => {
  const policy = approved('example.com', '*.trusted.dev');
  for (const host of ['example.com', 'EXAMPLE.com', 'example.com.', 'trusted.dev', 'a.b.trusted.dev']) assert.ok(isHostAllowed(policy, host), host);
  for (const host of ['www.example.com', 'example.com.evil.net', 'notexample.com', 'eviltrusted.dev', 'example.com@evil.net', 'example.com/..', '', ' ']) {
    assert.ok(!isHostAllowed(policy, host), host);
  }
  assert.ok(!isUrlAllowed(policy, 'https://example.com@evil.net/'));
  assert.ok(!isUrlAllowed(policy, 'not a url'));
});

test('only this computer counts as loopback', () => {
  for (const host of ['localhost', '127.0.0.1', '127.9.9.9', '::1', '[::1]', '::ffff:127.0.0.1', '0x7f.1']) assert.ok(isLoopbackHost(host), host);
  for (const host of ['localhost.evil.net', '127.0.0.1.evil.net', '192.168.0.1', '10.0.0.1', '0.0.0.0', '::2', '169.254.169.254']) {
    assert.ok(!isLoopbackHost(host), host);
  }
});

test('the app\'s own schemes pass, and a pasted address approves its host', () => {
  for (const url of ['vscode-file://vscode-app/x', 'vscode-webview://abc/index.html', 'data:text/plain,x', 'about:blank']) assert.ok(isUrlAllowed(CLOSED_POLICY, url), url);
  assert.equal(normalizeHostPattern(' https://Example.com:8443/a?b '), 'example.com');
  assert.equal(normalizeHostPattern('*.Example.com'), '*.example.com');
  for (const entry of ['*', '*.', 'a.*.com', '']) assert.equal(normalizeHostPattern(entry), undefined, entry);
});

test('the blocked list skips torn lines and counts each host', () => {
  const records = logModule.parseBlockedLog('{"at":1,"host":"a.com","source":"app"}\n{"at":3,"host":"b.com","source":"page"}\n{"at":4,"host":"a.com","source":"app"}\n{"at":5,"ho');
  assert.deepEqual(logModule.summarizeBlocked(records), [{ host: 'a.com', count: 2, lastAt: 4 }, { host: 'b.com', count: 1, lastAt: 3 }]);
});

test('every language has every message with the same placeholders', () => {
  assert.deepEqual(Object.keys(networkGuardCatalog).sort(), ['de', 'en', 'es', 'fr', 'zh']);
  const placeholders = value => value.match(/\{\d\}/g) ?? [];
  for (const [language, catalog] of Object.entries(networkGuardCatalog)) {
    assert.deepEqual(Object.keys(catalog), Object.keys(networkGuardCatalog.en), language);
    for (const [key, value] of Object.entries(catalog)) {
      assert.ok(value.trim(), `${language}.${key}`);
      assert.deepEqual(placeholders(value), placeholders(networkGuardCatalog.en[key]), `${language}.${key}`);
    }
  }
  assert.equal(networkGuardMessages('zh-cn'), networkGuardCatalog.zh);
  assert.equal(networkGuardMessages('constructor'), networkGuardCatalog.en);
});

// Real sockets from here on. `.invalid` never resolves, so a refusal is told apart from a DNS failure by its code.
const folder = mkdtempSync(join(tmpdir(), 'network-guard-'));
const server = http.createServer((_request, response) => response.end('ok'));
const outcome = emitter => new Promise(resolve => {
  emitter.once('error', error => resolve(error.code));
  emitter.once('connect', () => { emitter.destroy(); resolve('connected'); });
});
const BLOCKED = 'ERR_NETWORK_BLOCKED';

before(async () => {
  guard.installNetworkGuard(folder);
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
});
after(() => {
  server.close();
  rmSync(folder, { recursive: true, force: true });
});
beforeEach(() => guard.writePolicy(folder, approved('approved.invalid')));

test('each Node client is refused, with listeners added after the call', async () => {
  const { port } = server.address();
  assert.equal(await outcome(net.connect(443, 'net.invalid')), BLOCKED);
  assert.equal(await outcome(net.connect({ host: 'netopts.invalid', port: 443 })), BLOCKED);
  assert.equal(await outcome(new net.Socket().connect(443, 'socket.invalid')), BLOCKED);
  assert.equal(await outcome(tls.connect({ host: 'tls.invalid', port: 443, servername: 'tls.invalid' })), BLOCKED);
  assert.equal(await outcome(http.get('http://http.invalid/')), BLOCKED);
  await assert.rejects(fetch('https://fetch.invalid/?q=secret'), { code: BLOCKED });
  const socket = dgram.createSocket('udp4');
  const sent = await new Promise(resolve => socket.send('x', 53, 'udp.invalid', error => resolve(error?.code)));
  socket.close();
  assert.equal(sent, BLOCKED);
  assert.equal(await (await fetch(`http://127.0.0.1:${port}`)).text(), 'ok');
  assert.equal(await outcome(net.connect(port, '127.0.0.1')), 'connected');

  const log = readFileSync(join(folder, logModule.BLOCKED_FILE), 'utf8');
  const hosts = logModule.parseBlockedLog(log).map(({ host }) => host);
  for (const name of ['net', 'netopts', 'socket', 'tls', 'http', 'fetch', 'udp']) assert.ok(hosts.includes(`${name}.invalid`), name);
  assert.doesNotMatch(log, /secret/);
});

test('an approval applies to a running process, and a lost policy closes the network', async () => {
  // An allowed host gets as far as DNS, which has no `.invalid`.
  assert.notEqual(await outcome(net.connect(443, 'approved.invalid')), BLOCKED);
  assert.equal(await outcome(net.connect(443, 'later.invalid')), BLOCKED);
  guard.writePolicy(folder, approved('approved.invalid', 'later.invalid'));
  assert.notEqual(await outcome(net.connect(443, 'later.invalid')), BLOCKED);
  writeFileSync(join(folder, logModule.POLICY_FILE), '{"access":');
  assert.equal(await outcome(net.connect(443, 'approved.invalid')), BLOCKED);
});

test('regression: a second copy of the module, as in another bundle, sees the installed guard', async () => {
  const copy = await load('platform/networkGuard/node/networkGuard.ts?bundle=2');
  assert.notEqual(copy.guardRawRequest, guard.guardRawRequest);
  assert.ok(copy.isNetworkGuardInstalled());
  assert.throws(() => copy.guardRawRequest(() => assert.fail('the request was sent'))({ hostname: 'open-vsx.org' }), { code: BLOCKED });
});

test('a redirect to a host that is not approved stops the request', () => {
  const listeners = {};
  const events = [];
  const request = { on: (name, listener) => { listeners[name] = listener; }, abort: () => events.push('abort'), emit: (name, error) => events.push(name, error.code) };
  guard.guardRawRequest(() => request)({ hostname: 'approved.invalid' });
  listeners.redirect(302, 'GET', 'https://approved.invalid/next');
  assert.deepEqual(events, []);
  listeners.redirect(302, 'GET', 'https://elsewhere.invalid/');
  assert.deepEqual(events, ['abort', 'error', BLOCKED]);
});

test('the build refuses an upstream that would replace the guard of a session', () => {
  const root = join(folder, 'checkout');
  applyOverlay(root);
  assertSessionsGuarded(root);
  const file = join(root, 'src/vs/platform/other/electron-main/other.ts');
  mkdirSync(dirname(file), { recursive: true });
  writeFileSync(file, 'session.webRequest.onBeforeRequest(() => {});');
  assert.throws(() => assertSessionsGuarded(root), /other\/electron-main\/other\.ts/);
});
