// Runs the session guard in a real Electron: the third-party hosts below resolve to a local server, so a request that
// gets past the guard arrives there and is counted. Started by desktop-guard.yml with the bundled guard as its argument:
//   electron app/scripts/session-guard.electron.mjs <bundled sessionGuard.mjs>
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { app, BrowserWindow, session } from 'electron';

const arrived = [];
const server = createServer((request, response) => {
  arrived.push(request.headers.host.split(':')[0]);
  if (request.url === '/redirect') {
    response.writeHead(302, { location: `http://blocked.test:${server.address().port}/` }).end();
    return;
  }
  response.writeHead(200, { 'content-type': 'text/html', 'access-control-allow-origin': '*' }).end('<title>arrived</title>');
});

async function main() {
  await new Promise(done => server.listen(0, '127.0.0.1', done));
  const { port } = server.address();
  app.commandLine.appendSwitch('host-resolver-rules', 'MAP *.test 127.0.0.1');
  app.commandLine.appendSwitch('no-proxy-server');
  await app.whenReady();

  const { guardSession, startNetworkGuard } = await import(pathToFileURL(resolve(process.argv.at(-1))).href);
  const folder = mkdtempSync(join(tmpdir(), 'session-guard-'));
  const settings = { access: 'approved', approvedHosts: ['approved.test'], suspended: false };
  let changed;
  startNetworkGuard(folder, { read: () => ({ ...settings }), onDidChange: listener => { changed = listener; } });

  const browser = session.fromPartition('browser-test');
  const window = new BrowserWindow({ show: false, webPreferences: { session: browser, sandbox: true } });
  const open = async (host, path = '/') => {
    arrived.length = 0;
    const error = await window.loadURL(`http://${host}:${port}${path}`).then(() => undefined, failure => failure.code);
    return { error, arrived: [...arrived] };
  };
  const BLOCKED = 'ERR_BLOCKED_BY_CLIENT';

  assert.deepEqual(await open('approved.test'), { error: undefined, arrived: ['approved.test'] });
  assert.deepEqual(await open('blocked.test'), { error: BLOCKED, arrived: [] });
  assert.deepEqual(await open('approved.test', '/redirect'), { error: BLOCKED, arrived: ['approved.test'] });

  // What an approved page asks other hosts for.
  await open('approved.test');
  arrived.length = 0;
  const inPage = await window.webContents.executeJavaScript(`(async () => {
    const settle = promise => promise.then(() => 'sent', () => 'refused');
    return {
      fetch: await settle(fetch('http://blocked.test:${port}/')),
      image: await settle(new Promise((done, fail) => Object.assign(new Image(), { onload: done, onerror: fail, src: 'http://blocked.test:${port}/a.png' }))),
      socket: await settle(new Promise((done, fail) => Object.assign(new WebSocket('ws://blocked.test:${port}/'), { onopen: done, onerror: fail }))),
      beacon: navigator.sendBeacon('http://blocked.test:${port}/') && 'queued',
    };
  })()`);
  await new Promise(done => setTimeout(done, 500));
  assert.equal(inPage.fetch, 'refused');
  assert.equal(inPage.socket, 'refused');
  assert.ok(!arrived.includes('blocked.test'), `reached the blocked host: ${JSON.stringify(inPage)}`);

  // A caller's own listener runs behind the guard and cannot open it.
  const asked = [];
  guardSession(browser, (details, callback) => { asked.push(new URL(details.url).hostname); callback({ cancel: false }); });
  assert.equal((await open('blocked.test')).error, BLOCKED);
  assert.equal((await open('approved.test')).error, undefined);
  assert.ok(asked.includes('approved.test') && !asked.includes('blocked.test'));

  // The main process's own requests pass through the default session.
  guardSession(session.defaultSession, null);
  arrived.length = 0;
  await assert.rejects(session.defaultSession.fetch(`http://blocked.test:${port}/`));
  assert.deepEqual(arrived, []);

  // A change of settings applies to sessions that are already open.
  settings.approvedHosts = ['approved.test', 'blocked.test'];
  changed();
  assert.deepEqual(await open('blocked.test'), { error: undefined, arrived: ['blocked.test'] });
  settings.access = 'local';
  changed();
  assert.equal((await open('approved.test')).error, BLOCKED);
  assert.equal((await open('127.0.0.1')).error, undefined);

  const log = readFileSync(join(folder, 'network-guard-blocked.jsonl'), 'utf8').trim().split('\n').map(line => JSON.parse(line));
  for (const source of ['page', 'subresource', 'app']) assert.ok(log.some(record => record.host === 'blocked.test' && record.source === source), source);
}

main().then(
  () => { console.log('session guard: ok'); app.exit(0); },
  error => { console.error(`::error::session guard: ${String(error?.stack ?? error).replaceAll('\n', '%0A')}`); app.exit(1); },
);
