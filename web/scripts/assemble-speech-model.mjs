import { createHash } from 'node:crypto';
import { createReadStream } from 'node:fs';
import { lstat, mkdir, mkdtemp, open, readFile, readdir, realpath, rename, rm } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

export const SPEECH_ASSET_SCHEMA = 'sara.speech_assets.v1';
export const MAX_CHUNK_BYTES = 2 * 1024 * 1024;
const DEFAULT_WEB_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const SHA256 = /^[a-f0-9]{64}$/;

function relativeAssetPath(value, label) {
  if (typeof value !== 'string' || !value || value.length > 512 || value.includes('\\') ||
      value.split('/').some((part) => !/^[A-Za-z0-9._-]+$/.test(part) || part === '.' || part === '..')) {
    throw new Error(`${label} must be a safe relative POSIX path: ${JSON.stringify(value)}`);
  }
  return value;
}

function positiveBytes(value, label, maximum = Number.MAX_SAFE_INTEGER) {
  if (!Number.isSafeInteger(value) || value <= 0 || value > maximum) {
    throw new Error(`${label} must be a positive integer no larger than ${maximum}.`);
  }
}

function sha256(value, label) {
  if (typeof value !== 'string' || !SHA256.test(value)) {
    throw new Error(`${label} must be 64 lowercase hexadecimal characters.`);
  }
}

export function validateSpeechAssetManifest(manifest) {
  if (!manifest || manifest.schema !== SPEECH_ASSET_SCHEMA) {
    throw new Error(`Speech asset manifest schema must be ${SPEECH_ASSET_SCHEMA}.`);
  }
  if (typeof manifest.model_id !== 'string' || !/^[a-z0-9][a-z0-9._-]{0,127}$/.test(manifest.model_id)) {
    throw new Error('Speech model_id must be an immutable lowercase version slug, up to 128 characters.');
  }
  if (!Array.isArray(manifest.files) || !manifest.files.length) {
    throw new Error('Speech asset manifest must declare at least one file.');
  }
  const destinations = new Set();
  for (const file of manifest.files) {
    if (!file || typeof file !== 'object') throw new Error('Invalid speech file declaration.');
    relativeAssetPath(file.path, 'Speech output path');
    if (destinations.has(file.path)) throw new Error(`Duplicate speech output path: ${file.path}`);
    destinations.add(file.path);
    positiveBytes(file.bytes, `${file.path} byte length`);
    sha256(file.sha256, `${file.path} SHA256`);
    if (!Array.isArray(file.chunks) || !file.chunks.length) {
      throw new Error(`${file.path} must declare its chunks in concatenation order.`);
    }
    let bytes = 0;
    for (const chunk of file.chunks) {
      if (!chunk || typeof chunk !== 'object') throw new Error(`Invalid chunk for ${file.path}.`);
      relativeAssetPath(chunk.path, 'Speech chunk path');
      positiveBytes(chunk.bytes, `${chunk.path} byte length`, MAX_CHUNK_BYTES);
      sha256(chunk.sha256, `${chunk.path} SHA256`);
      bytes += chunk.bytes;
      if (!Number.isSafeInteger(bytes)) throw new Error(`Chunk sizes overflow for ${file.path}.`);
    }
    if (bytes !== file.bytes) throw new Error(`Chunk lengths do not sum to ${file.path} byte length.`);
  }
  for (const destination of destinations) {
    const components = destination.split('/');
    for (let length = 1; length < components.length; length++) {
      if (destinations.has(components.slice(0, length).join('/'))) {
        throw new Error(`Speech file/directory path conflict: ${destination}`);
      }
    }
  }
  return manifest;
}

async function optionalStat(file) {
  try { return await lstat(file); }
  catch (error) { if (error.code === 'ENOENT') return null; throw error; }
}

async function checkedInputFile(root, relative, label) {
  relativeAssetPath(relative, label);
  const rootStat = await optionalStat(root);
  if (!rootStat || !rootStat.isDirectory() || rootStat.isSymbolicLink()) {
    throw new Error(`${label} root must be an existing directory without a symlink: ${root}`);
  }
  const parts = relative.split('/');
  let current = root;
  for (let index = 0; index < parts.length; index++) {
    current = path.join(current, parts[index]);
    const entry = await optionalStat(current);
    if (!entry) throw new Error(`Missing ${label}: ${relative}`);
    if (entry.isSymbolicLink()) throw new Error(`Symlink is not allowed for ${label}: ${relative}`);
    if (index < parts.length - 1 ? !entry.isDirectory() : !entry.isFile()) {
      throw new Error(`${label} is not a regular file in regular directories: ${relative}`);
    }
  }
  return current;
}

async function ensureOutputParents(webRoot) {
  let current = webRoot;
  for (const part of ['public', 'models', 'speech']) {
    current = path.join(current, part);
    await mkdir(current, { recursive: false }).catch((error) => { if (error.code !== 'EEXIST') throw error; });
    const entry = await lstat(current);
    if (!entry.isDirectory() || entry.isSymbolicLink()) {
      throw new Error(`Speech output directory must not be a symlink or file: ${current}`);
    }
  }
  return current;
}

async function verifyFile(filePath, expected, label) {
  const entry = await lstat(filePath);
  if (!entry.isFile() || entry.isSymbolicLink()) throw new Error(`${label} is not a regular file: ${expected.path}`);
  if (entry.size !== expected.bytes) throw new Error(`${label} byte length mismatch: ${expected.path}`);
  const hash = createHash('sha256');
  for await (const buffer of createReadStream(filePath)) hash.update(buffer);
  if (hash.digest('hex') !== expected.sha256) throw new Error(`${label} SHA256 mismatch: ${expected.path}`);
}

async function listedFiles(root, prefix = '') {
  const files = [];
  for (const entry of await readdir(path.join(root, prefix), { withFileTypes: true })) {
    const relative = prefix ? `${prefix}/${entry.name}` : entry.name;
    if (entry.isSymbolicLink()) throw new Error(`Existing speech model contains a symlink: ${relative}`);
    if (entry.isDirectory()) files.push(...await listedFiles(root, relative));
    else if (entry.isFile()) files.push(relative);
    else throw new Error(`Existing speech model contains a special file: ${relative}`);
  }
  return files.sort();
}

async function verifyExistingModel(target, manifest) {
  const entry = await optionalStat(target);
  if (!entry) return false;
  if (!entry.isDirectory() || entry.isSymbolicLink()) {
    throw new Error(`Existing speech model path is not a regular directory: ${manifest.model_id}`);
  }
  const actual = await listedFiles(target);
  const expected = manifest.files.map((file) => file.path).sort();
  if (JSON.stringify(actual) !== JSON.stringify(expected)) {
    throw new Error(`Existing speech model ${manifest.model_id} has a different file set; choose a new model_id.`);
  }
  for (const file of manifest.files) {
    try { await verifyFile(path.join(target, file.path), file, 'Existing speech file'); }
    catch (error) { throw new Error(`${error.message} Existing model IDs are immutable; choose a new model_id.`); }
  }
  return true;
}

async function readVerifiedChunk(assetRoot, chunk) {
  const source = await checkedInputFile(assetRoot, chunk.path, 'speech asset chunk');
  const size = (await lstat(source)).size;
  if (size !== chunk.bytes) throw new Error(`Speech chunk byte length mismatch: ${chunk.path}`);
  const buffer = await readFile(source);
  if (buffer.length !== chunk.bytes) throw new Error(`Speech chunk changed while reading: ${chunk.path}`);
  if (createHash('sha256').update(buffer).digest('hex') !== chunk.sha256) {
    throw new Error(`Speech chunk SHA256 mismatch: ${chunk.path}`);
  }
  return buffer;
}

async function verifyDeclaredChunks(assetRoot, files) {
  for (const file of files) {
    const completeHash = createHash('sha256');
    for (const chunk of file.chunks) completeHash.update(await readVerifiedChunk(assetRoot, chunk));
    if (completeHash.digest('hex') !== file.sha256) {
      throw new Error(`Combined speech chunk SHA256 mismatch: ${file.path}`);
    }
  }
}

async function assembleFile(staging, assetRoot, file) {
  const destination = path.join(staging, file.path);
  await mkdir(path.dirname(destination), { recursive: true });
  const handle = await open(destination, 'wx');
  let position = 0;
  try {
    for (const chunk of file.chunks) {
      const buffer = await readVerifiedChunk(assetRoot, chunk);
      let offset = 0;
      while (offset < buffer.length) {
        const { bytesWritten } = await handle.write(buffer, offset, buffer.length - offset, position + offset);
        if (!bytesWritten) throw new Error(`Unable to write assembled speech file: ${file.path}`);
        offset += bytesWritten;
      }
      position += buffer.length;
    }
  } finally {
    await handle.close();
  }
  await verifyFile(destination, file, 'Assembled speech file');
}

export async function assembleSpeechModel({ webRoot = DEFAULT_WEB_ROOT, log = console.log } = {}) {
  webRoot = await realpath(webRoot);
  const assets = path.join(webRoot, 'speech-assets');
  const manifestPath = path.join(assets, 'manifest.json');
  if (!await optionalStat(manifestPath)) {
    log('No optional speech asset manifest; assembly skipped.');
    return { status: 'absent', files: 0 };
  }
  await checkedInputFile(assets, 'manifest.json', 'speech asset manifest');
  if ((await lstat(manifestPath)).size > 1024 * 1024) throw new Error('Speech asset manifest exceeds 1 MiB.');
  let manifest;
  try { manifest = JSON.parse(await readFile(manifestPath, 'utf8')); }
  catch (error) { throw new Error(`Cannot parse speech asset manifest JSON: ${error.message}`); }
  validateSpeechAssetManifest(manifest);

  const parent = await ensureOutputParents(webRoot);
  const target = path.join(parent, manifest.model_id);
  const report = (status) => {
    const bytes = manifest.files.reduce((sum, file) => sum + file.bytes, 0);
    log(`Speech model ${manifest.model_id}: ${status} ${manifest.files.length} files (${bytes} bytes), all SHA256 checks passed.`);
    return { status, modelId: manifest.model_id, files: manifest.files.length, bytes, target };
  };
  if (await verifyExistingModel(target, manifest)) {
    // Validate the actual source chunks and their declared concatenation too;
    // an existing good output must not hide incomplete or reordered input.
    await verifyDeclaredChunks(assets, manifest.files);
    return report('verified');
  }

  // Staging stays outside public/, so an interrupted build cannot publish a
  // partial model. Rename publishes the verified complete directory atomically.
  const staging = await mkdtemp(path.join(webRoot, '.speech-model-assembly-'));
  try {
    for (const file of manifest.files) await assembleFile(staging, assets, file);
    // Another build may have completed while this one assembled its files.
    const alreadyPresent = await verifyExistingModel(target, manifest);
    if (!alreadyPresent) await rename(staging, target);
    return report(alreadyPresent ? 'verified' : 'assembled');
  } finally {
    await rm(staging, { recursive: true, force: true });
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  try { await assembleSpeechModel(); }
  catch (error) { console.error(`Speech asset assembly failed: ${error.message}`); process.exitCode = 1; }
}
