import assert from 'node:assert/strict';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { decodeAudio, preflightAudioDuration } from '../src/lib/audio.ts';

function mediaFixture(t: TestContext, duration: number, outcome: 'metadata' | 'error' | 'pending' = 'metadata') {
  const revoked: string[] = [];
  class MetadataAudio extends EventTarget {
    duration = duration;
    src = '';
    preload = '';
    reset = false;
    removeAttribute(name: string) { if (name === 'src') { this.src = ''; this.reset = true; } }
    load() {
      if (this.src && outcome !== 'pending') queueMicrotask(() => this.dispatchEvent(new Event(outcome === 'metadata' ? 'loadedmetadata' : 'error')));
    }
  }
  const media = new MetadataAudio();
  const original = Object.getOwnPropertyDescriptor(globalThis, 'document');
  Object.defineProperty(globalThis, 'document', { configurable: true, value: { createElement: (tag: string) => { assert.equal(tag, 'audio'); return media; } } });
  t.after(() => { if (original) Object.defineProperty(globalThis, 'document', original); else Reflect.deleteProperty(globalThis, 'document'); });
  const create = t.mock.method(URL, 'createObjectURL', () => 'blob:metadata-test');
  t.mock.method(URL, 'revokeObjectURL', (url: string) => revoked.push(url));
  return { media, revoked, create };
}

test('known-overlong compressed media is rejected before PCM allocation or file arrayBuffer', async (t) => {
  const fixture = mediaFixture(t, 3600);
  const file = new File(['compressed audio'], 'long.mp3', { type: 'audio/mpeg' });
  const read = t.mock.method(file, 'arrayBuffer', async () => { throw new Error('PCM decoding must not start'); });
  await assert.rejects(decodeAudio(file, new AbortController().signal), /longer than 60 seconds/);
  assert.equal(read.mock.callCount(), 0);
  assert.equal(fixture.media.reset, true);
  assert.deepEqual(fixture.revoked, ['blob:metadata-test']);
});

test('short or indefinite recorder metadata permits the existing decode path', async (t) => {
  const fixture = mediaFixture(t, 5);
  const file = new Blob(['recorded audio']);
  for (const duration of [5, Infinity, NaN]) {
    fixture.media.duration = duration;
    await preflightAudioDuration(file, new AbortController().signal);
  }
  assert.equal(fixture.revoked.length, 3);
  assert.equal(fixture.media.reset, true);
});

test('metadata cancellation releases the media source and object URL', async (t) => {
  const fixture = mediaFixture(t, NaN, 'pending');
  const abort = new AbortController();
  const waiting = preflightAudioDuration(new Blob(['audio']), abort.signal);
  abort.abort();
  await assert.rejects(waiting, { name: 'AbortError' });
  assert.equal(fixture.media.reset, true);
  assert.deepEqual(fixture.revoked, ['blob:metadata-test']);
  await assert.rejects(preflightAudioDuration(new Blob(['audio']), abort.signal), { name: 'AbortError' });
  assert.equal(fixture.create.mock.callCount(), 1);
});

test('unavailable metadata has a bounded timeout and cleans up before decoding', async (t) => {
  const fixture = mediaFixture(t, NaN, 'pending');
  await preflightAudioDuration(new Blob(['audio']), new AbortController().signal, 5);
  assert.equal(fixture.media.reset, true);
  assert.deepEqual(fixture.revoked, ['blob:metadata-test']);
});

test('metadata format errors fall back without leaving an object URL', async (t) => {
  const fixture = mediaFixture(t, NaN, 'error');
  await preflightAudioDuration(new Blob(['audio']), new AbortController().signal);
  assert.equal(fixture.media.reset, true);
  assert.deepEqual(fixture.revoked, ['blob:metadata-test']);
});
