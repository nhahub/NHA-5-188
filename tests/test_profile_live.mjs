import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import test from 'node:test';

const source = await readFile(new URL('../frontend/live.js', import.meta.url), 'utf8');
const {setupLive} = await import('data:text/javascript;base64,' + Buffer.from(source).toString('base64'));

function fixture(getUserMedia) {
  const elements = new Map();
  const $ = id => {
    if (!elements.has(id)) elements.set(id, {
      getContext: () => ({clearRect() {}}), play: async () => {},
    });
    return elements.get(id);
  };
  const events = new Map();
  globalThis.window = {addEventListener: (name, handler) => events.set(name, handler)};
  globalThis.document = {createElement: () => ({}), addEventListener() {}};
  Object.defineProperty(globalThis, 'navigator', {configurable: true, value: {mediaDevices: {getUserMedia}}});
  globalThis.location = {hash: '#elder/11/live', protocol: 'http:', host: 'localhost'};
  const sockets = [];
  globalThis.WebSocket = class {
    constructor(url) { this.url = url; sockets.push(this); }
    close() { this.closed = true; }
  };
  const state = {elderId: 11, profiles: [{id: 11, full_name: 'A'}, {id: 12, full_name: 'B'}]};
  setupLive({$, state, status() {}});
  return {$, events, sockets, state};
}

test('live camera uses the open profile and closes on profile navigation', async () => {
  let stopped = false;
  const track = {stop() { stopped = true; }};
  const stream = {getTracks: () => [track], getVideoTracks: () => [track]};
  const {$, events, sockets, state} = fixture(async () => stream);
  try {
    await $('live-start').onclick();
    assert.equal(sockets[0].url, 'ws://localhost/profiles/11/live');
    state.elderId = 12;
    location.hash = '#elder/12/live';
    events.get('hashchange')();
    assert.equal(stopped, true);
    assert.equal(sockets[0].closed, true);
    assert.equal($('live-video').srcObject, null);
    await $('live-start').onclick();
    assert.equal(sockets[1].url, 'ws://localhost/profiles/12/live');
  } finally { events.get('pagehide')(); }
});

test('permission resolving after navigation cannot start the previous profile camera', async () => {
  let resolvePermission, stopped = false;
  const {$, events, sockets} = fixture(() => new Promise(resolve => { resolvePermission = resolve; }));
  const start = $('live-start').onclick();
  location.hash = '#overview';
  events.get('hashchange')();
  resolvePermission({getTracks: () => [{stop() { stopped = true; }}]});
  await start;
  assert.equal(stopped, true);
  assert.equal(sockets.length, 0);
  await $('live-start').onclick();
  assert.equal(sockets.length, 0);
});
