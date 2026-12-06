import assert from 'node:assert/strict';
import test from 'node:test';
import { SAMPLE_RATE, validateAudioFile, validateAudioDuration, validateAudioSamples, repetitionNote, speechReviewNote } from '../src/lib/validation.ts';

function tone(amplitude: number, offset = 0): Float32Array {
  return Float32Array.from({ length: SAMPLE_RATE }, (_, i) => offset + amplitude * Math.sin(2 * Math.PI * 440 * i / SAMPLE_RATE));
}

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
test('constant DC and effectively silent variations are rejected', () => {
  for (const offset of [0.02, -0.8]) {
    assert.throws(() => validateAudioSamples(new Float32Array(SAMPLE_RATE).fill(offset)), /No audible signal/);
  }
  assert.throws(() => validateAudioSamples(tone(0.00000001)), /No audible signal/);
});
test('a short valid waveform is accepted', () => {
  assert.doesNotThrow(() => validateAudioSamples(tone(0.02)));
});
test('quiet varying audio with a DC offset is accepted without changing samples', () => {
  const quiet = tone(0.0001, 0.4);
  const original = quiet.slice();
  assert.doesNotThrow(() => validateAudioSamples(quiet));
  assert.deepEqual(quiet, original);
});
test('repetition diagnostic flags a loop without rewriting text', () => {
  const text = 'यह एक छोटी बात है '.repeat(5);
  assert.ok(repetitionNote(text));
  assert.equal(text, 'यह एक छोटी बात है '.repeat(5));
  assert.equal(repetitionNote('मेरा Python project आज तैयार हो गया है।'), null);
});

test('Hindi-mode Latin-only output receives a review note without rewriting words', () => {
  const recognized = 'you are just seeing that people are writing';
  assert.match(speechReviewNote(recognized, 'hindi') ?? '', /may have changed or translated/);
  assert.equal(speechReviewNote(recognized, 'english'), null);
  assert.equal(speechReviewNote('मेरा Python project आज तैयार है।', 'hindi'), null);
  assert.equal(recognized, 'you are just seeing that people are writing');
});
