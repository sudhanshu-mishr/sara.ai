import test from 'node:test';
import assert from 'node:assert/strict';
import { generationDiagnostics, parseArguments, readPcm16Wav, validateRows } from '../scripts/evaluate-speech-model.mjs';

function chunk(name: string, data: Buffer): Buffer {
  const result = Buffer.alloc(8 + data.length + data.length % 2);
  result.write(name); result.writeUInt32LE(data.length, 4); data.copy(result, 8);
  return result;
}
function wav({ rate = 16000, channels = 1 } = {}): Buffer {
  const format = Buffer.alloc(16);
  format.writeUInt16LE(1); format.writeUInt16LE(channels, 2); format.writeUInt32LE(rate, 4);
  format.writeUInt32LE(rate * channels * 2, 8); format.writeUInt16LE(channels * 2, 12); format.writeUInt16LE(16, 14);
  const pcm = Buffer.alloc(6);
  [-32768, 0, 32767].forEach((value, index) => pcm.writeInt16LE(value, index * 2));
  const body = Buffer.concat([Buffer.from('WAVE'), chunk('JUNK', Buffer.from([1, 2, 3])), chunk('fmt ', format), chunk('LIST', Buffer.from('metadata')), chunk('data', pcm)]);
  const header = Buffer.alloc(8); header.write('RIFF'); header.writeUInt32LE(body.length, 4);
  return Buffer.concat([header, body]);
}

test('speech parity WAV parser skips metadata and odd RIFF padding without shifting samples', () => {
  const result = readPcm16Wav(wav());
  assert.equal(result.sampleRate, 16000);
  assert.equal(result.frames, 3);
  assert.deepEqual([...result.samples], [-1, 0, 32767 / 32768]);
});

test('speech parity WAV parser rejects truncation, wrong rate, and stereo', () => {
  assert.throws(() => readPcm16Wav(wav().subarray(0, -1)), /Truncated/);
  assert.throws(() => readPcm16Wav(wav({ rate: 8000 })), /16 kHz/);
  assert.throws(() => readPcm16Wav(wav({ channels: 2 })), /mono/);
});

test('speech parity accepts all frozen validation rows and rejects hidden blind/test selection', () => {
  const row = { id: 'clip', split: 'validation', original_public_split: 'train', audio_path: '/audio.wav', text: 'नमस्ते world', duration_seconds: 1 };
  validateRows([row], 1);
  assert.throws(() => validateRows([row], 32), /all 32 frozen/);
  assert.throws(() => validateRows([{ ...row, split: 'test' }], 1), /validation only/);
  assert.throws(() => validateRows([{ ...row, dataset: 'MUCS blind' }], 1), /held-out/);
  assert.throws(() => validateRows([row, row], 2), /duplicate/);
});

test('speech parity token diagnostics verify prompt and distinguish EOS from budget exhaustion', () => {
  const prefix = [50258, 50276, 50359, 50363];
  const ended = generationDiagnostics([...prefix, 100, 50257], prefix, [50257]);
  assert.equal(ended.ended_with_eos, true);
  assert.equal(ended.hit_generation_limit, false);
  const limited = generationDiagnostics([...prefix, ...Array(256).fill(100)], prefix, [50257]);
  assert.equal(limited.hit_generation_limit, true);
  assert.throws(() => generationDiagnostics([50258, 50363, 100, 50257], prefix, [50257]), /prefix/);
});

test('speech parity CPU thread count is bounded to eight', () => {
  const arguments_ = ['--bundle-dir', '/model', '--model-id', 'candidate', '--manifest', '/validation.jsonl', '--output-dir', '/report'];
  assert.equal(parseArguments(arguments_).cpuThreads, 8);
  assert.equal(parseArguments(arguments_).expectedCount, 32);
  assert.throws(() => parseArguments([...arguments_, '--cpu-threads', '9']), /between 1 and 8/);
});
