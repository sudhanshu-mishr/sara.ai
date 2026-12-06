import assert from 'node:assert/strict';
import test from 'node:test';
import { validateAudioFile, validateAudioDuration, validateAudioSamples, repetitionNote } from '../src/lib/validation.ts';

test('oversized and non-audio uploads are rejected before processing', () => {
  assert.throws(() => validateAudioFile({ name: 'speech.wav', type: 'audio/wav', size: 26 * 1024 * 1024 }), /25 MB/);
  assert.throws(() => validateAudioFile({ name: 'notes.pdf', type: 'application/pdf', size: 100 }), /audio file/);
  assert.doesNotThrow(() => validateAudioFile({ name: 'speech.M4A', type: '', size: 100 }));
});
test('long recordings are rejected rather than silently truncated', () => {
  assert.throws(() => validateAudioDuration(60.1), /no audio has been cut off/);
  assert.doesNotThrow(() => validateAudioDuration(60));
});
test('silent and nonfinite audio never reaches the recognizer', () => {
  assert.throws(() => validateAudioSamples(new Float32Array(16000)), /No audible signal/);
  const invalid = new Float32Array(16000).fill(0.1); invalid[300] = NaN;
  assert.throws(() => validateAudioSamples(invalid), /decoded safely/);
});
test('a short valid waveform is accepted', () => {
  assert.doesNotThrow(() => validateAudioSamples(new Float32Array(16000).fill(0.02)));
});
test('repetition diagnostic flags a loop without rewriting text', () => {
  const text = 'यह एक छोटी बात है '.repeat(5);
  assert.ok(repetitionNote(text));
  assert.equal(text, 'यह एक छोटी बात है '.repeat(5));
  assert.equal(repetitionNote('मेरा Python project आज तैयार हो गया है।'), null);
});
