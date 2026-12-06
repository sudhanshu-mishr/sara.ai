import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { access, mkdtemp, mkdir, readFile, readdir, rm, symlink, unlink, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { assembleSpeechModel, SPEECH_ASSET_SCHEMA, validateSpeechAssetManifest } from '../scripts/assemble-speech-model.mjs';

const hash = (value: Uint8Array) => createHash('sha256').update(value).digest('hex');

async function temporaryRoot(t: TestContext) {
  const webRoot = await mkdtemp(path.join(tmpdir(), 'sara-speech-assets-test-'));
  t.after(() => rm(webRoot, { recursive: true, force: true }));
  return webRoot;
}

async function fixture(t: TestContext) {
  const webRoot = await temporaryRoot(t);
  const assets = path.join(webRoot, 'speech-assets');
  await mkdir(path.join(assets, 'chunks'), { recursive: true });
  const pieces = [Buffer.from('first binary chunk\0'), Buffer.from('second binary chunk\xff')];
  const config = Buffer.from('{"model_type":"fixture"}\n');
  const chunks = pieces.map((buffer, index) => ({ path: `chunks/model.part-${index}`, bytes: buffer.length, sha256: hash(buffer) }));
  for (let index = 0; index < pieces.length; index++) await writeFile(path.join(assets, chunks[index].path), pieces[index]);
  await writeFile(path.join(assets, 'chunks/config.part-0'), config);
  const complete = Buffer.concat(pieces);
  const manifest = {
    schema: SPEECH_ASSET_SCHEMA,
    model_id: 'sara-test-20261207-a1b2c3',
    files: [
      { path: 'onnx/encoder.onnx', bytes: complete.length, sha256: hash(complete), chunks },
      { path: 'config.json', bytes: config.length, sha256: hash(config), chunks: [{ path: 'chunks/config.part-0', bytes: config.length, sha256: hash(config) }] },
    ],
  };
  const manifestPath = path.join(assets, 'manifest.json');
  await writeFile(manifestPath, JSON.stringify(manifest));
  return { webRoot, assets, manifest, manifestPath, complete, config, pieces,
    target: path.join(webRoot, 'public/models/speech', manifest.model_id) };
}

test('speech assembly without a manifest is a filesystem no-op', async (t) => {
  const webRoot = await temporaryRoot(t);
  const result = await assembleSpeechModel({ webRoot, log() {} });
  assert.equal(result.status, 'absent');
  assert.deepEqual(await readdir(webRoot), []);
});

test('speech assembly verifies chunks, exact file bytes, and repeat builds', async (t) => {
  const f = await fixture(t);
  const result = await assembleSpeechModel({ webRoot: f.webRoot, log() {} });
  assert.equal(result.status, 'assembled');
  assert.equal(result.bytes, f.complete.length + f.config.length);
  assert.deepEqual(await readFile(path.join(f.target, 'onnx/encoder.onnx')), f.complete);
  assert.deepEqual(await readFile(path.join(f.target, 'config.json')), f.config);
  assert.equal((await assembleSpeechModel({ webRoot: f.webRoot, log() {} })).status, 'verified');
  assert.equal((await readdir(f.webRoot)).some((name) => name.startsWith('.speech-model-assembly-')), false);
  f.manifest.files[0].chunks.reverse();
  await writeFile(f.manifestPath, JSON.stringify(f.manifest));
  await assert.rejects(assembleSpeechModel({ webRoot: f.webRoot, log() {} }), /Combined speech chunk SHA256 mismatch/);
  assert.deepEqual(await readFile(path.join(f.target, 'onnx/encoder.onnx')), f.complete);
});

test('changed or incomplete chunks fail before a model directory is published', async (t) => {
  const f = await fixture(t);
  const first = path.join(f.assets, f.manifest.files[0].chunks[0].path);
  const tampered = Buffer.from(f.pieces[0]);
  tampered[0] ^= 1;
  await writeFile(first, tampered);
  await assert.rejects(assembleSpeechModel({ webRoot: f.webRoot, log() {} }), /chunk SHA256 mismatch/);
  await assert.rejects(access(f.target), { code: 'ENOENT' });
  await writeFile(first, f.pieces[0]);
  await unlink(path.join(f.assets, f.manifest.files[0].chunks[1].path));
  await assert.rejects(assembleSpeechModel({ webRoot: f.webRoot, log() {} }), /Missing speech asset chunk/);
  assert.equal((await readdir(f.webRoot)).some((name) => name.startsWith('.speech-model-assembly-')), false);
});

test('complete-file integrity and immutable model IDs are independently enforced', async (t) => {
  const f = await fixture(t);
  const incorrect = structuredClone(f.manifest);
  incorrect.files[0].sha256 = '0'.repeat(64);
  await writeFile(f.manifestPath, JSON.stringify(incorrect));
  await assert.rejects(assembleSpeechModel({ webRoot: f.webRoot, log() {} }), /Assembled speech file SHA256 mismatch/);
  await writeFile(f.manifestPath, JSON.stringify(f.manifest));
  await assembleSpeechModel({ webRoot: f.webRoot, log() {} });
  const replacement = Buffer.from(f.config);
  replacement[2] ^= 1;
  const configEntry = f.manifest.files[1];
  configEntry.sha256 = hash(replacement);
  configEntry.chunks[0].sha256 = hash(replacement);
  await writeFile(path.join(f.assets, configEntry.chunks[0].path), replacement);
  await writeFile(f.manifestPath, JSON.stringify(f.manifest));
  await assert.rejects(assembleSpeechModel({ webRoot: f.webRoot, log() {} }), /model IDs are immutable/);
  assert.deepEqual(await readFile(path.join(f.target, 'config.json')), f.config);
});

test('unsafe paths, chunk length inconsistencies, oversized chunks, and symlinks are rejected', async (t) => {
  const f = await fixture(t);
  for (const unsafe of ['../escape', '/absolute', 'onnx/../../escape', 'onnx\\escape', 'onnx//file', 'onnx/./file']) {
    const invalid = structuredClone(f.manifest);
    invalid.files[0].path = unsafe;
    assert.throws(() => validateSpeechAssetManifest(invalid), /safe relative POSIX path/);
    invalid.files[0].path = 'onnx/model.onnx';
    invalid.files[0].chunks[0].path = unsafe;
    assert.throws(() => validateSpeechAssetManifest(invalid), /safe relative POSIX path/);
  }
  const inconsistent = structuredClone(f.manifest);
  inconsistent.files[0].bytes++;
  assert.throws(() => validateSpeechAssetManifest(inconsistent), /do not sum/);
  const oversized = structuredClone(f.manifest);
  oversized.files[0].chunks[0].bytes = 2097153;
  assert.throws(() => validateSpeechAssetManifest(oversized), /2097152/);
  const first = path.join(f.assets, f.manifest.files[0].chunks[0].path);
  const outside = path.join(f.webRoot, 'outside-chunk');
  await writeFile(outside, f.pieces[0]);
  await unlink(first);
  await symlink(outside, first);
  await assert.rejects(assembleSpeechModel({ webRoot: f.webRoot, log() {} }), /Symlink is not allowed/);
  assert.deepEqual(await readFile(outside), f.pieces[0]);
});
