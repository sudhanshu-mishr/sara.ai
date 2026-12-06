#!/usr/bin/env node
/** Fixed-validation parity runner. Native Node/ORT CPU, NOT browser WASM. */
import fs from 'node:fs/promises';
import { createReadStream } from 'node:fs';
import crypto from 'node:crypto';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const DECODING = Object.freeze({
  task: 'transcribe', language: 'hindi', chunk_length_s: 30, stride_length_s: 5,
  return_timestamps: false, max_new_tokens: 256, do_sample: false, num_beams: 1,
  no_repeat_ngram_size: 0, repetition_penalty: 1.0,
});
const USAGE = `Usage: node web/scripts/evaluate-speech-model.mjs
  --bundle-dir LOCAL_BROWSER_BUNDLE --model-id CANDIDATE_ID
  --manifest FROZEN_VALIDATION_JSONL --output-dir NEW_REPORT_DIRECTORY
  [--expected-manifest-sha256 SHA256] [--expected-count 32] [--cpu-threads 8]
  [--check-only]

Runs all validation rows in order using local q8 assets and native Node CPU.
No downloads, browser automation, training, or publication. --check-only loads
no model and performs no inference. Fixed decoding: Hindi/transcribe, 256 new
tokens, greedy, one beam, 30-second chunks, 5-second stride.
`;

export function parseArguments(argv) {
  if (argv.includes('--help') || argv.includes('-h')) return { help: true };
  const result = { expectedCount: 32, cpuThreads: 8, checkOnly: false };
  const names = { '--bundle-dir': 'bundleDir', '--model-id': 'modelId', '--manifest': 'manifest',
    '--output-dir': 'outputDir', '--expected-manifest-sha256': 'expectedManifestSha256',
    '--expected-count': 'expectedCount', '--cpu-threads': 'cpuThreads' };
  for (let index = 0; index < argv.length; index++) {
    const option = argv[index];
    if (option === '--check-only') { result.checkOnly = true; continue; }
    if (!names[option] || !argv[index + 1] || argv[index + 1].startsWith('--')) {
      throw new Error(`Unknown option or missing value: ${option}`);
    }
    result[names[option]] = argv[++index];
  }
  for (const key of ['bundleDir', 'modelId', 'manifest', 'outputDir']) {
    if (!result[key]) throw new Error(`Missing required ${key}`);
  }
  result.expectedCount = Number(result.expectedCount);
  result.cpuThreads = Number(result.cpuThreads);
  if (!Number.isInteger(result.expectedCount) || result.expectedCount < 1) throw new Error('Expected count must be positive');
  if (!Number.isInteger(result.cpuThreads) || result.cpuThreads < 1 || result.cpuThreads > 8) throw new Error('CPU threads must be between 1 and 8');
  if (result.expectedManifestSha256 && !/^[a-f0-9]{64}$/i.test(result.expectedManifestSha256)) throw new Error('Invalid manifest SHA256');
  for (const key of ['bundleDir', 'manifest', 'outputDir']) result[key] = path.resolve(result[key]);
  return result;
}

/** Read RIFF chunks; do not assume a 44-byte header or reinterpret PCM as float. */
export function readPcm16Wav(buffer) {
  if (buffer.length < 12 || buffer.toString('ascii', 0, 4) !== 'RIFF' || buffer.toString('ascii', 8, 12) !== 'WAVE') throw new Error('Expected a RIFF/WAVE file');
  const end = buffer.readUInt32LE(4) + 8;
  if (end > buffer.length || end < 12) throw new Error('Truncated or invalid RIFF size');
  let format;
  const chunks = [];
  let offset = 12;
  while (offset < end) {
    if (offset + 8 > end) throw new Error('Truncated WAV chunk header');
    const name = buffer.toString('ascii', offset, offset + 4);
    const size = buffer.readUInt32LE(offset + 4);
    const start = offset + 8, stop = start + size;
    if (stop > end) throw new Error(`Truncated WAV ${name} chunk`);
    if (name === 'fmt ') {
      if (format || size < 16) throw new Error('Missing or duplicate WAV format');
      const tag = buffer.readUInt16LE(start);
      format = { tag, channels: buffer.readUInt16LE(start + 2), sampleRate: buffer.readUInt32LE(start + 4),
        byteRate: buffer.readUInt32LE(start + 8), blockAlign: buffer.readUInt16LE(start + 12), bits: buffer.readUInt16LE(start + 14) };
      if (tag === 0xfffe) {
        const pcmGuid = '0100000000001000800000aa00389b71';
        if (size < 40 || buffer.readUInt16LE(start + 16) < 22 || buffer.readUInt16LE(start + 18) !== 16 || buffer.subarray(start + 24, start + 40).toString('hex') !== pcmGuid) throw new Error('Unsupported extensible WAV format');
      } else if (tag !== 1) throw new Error('Expected integer PCM WAV');
    } else if (name === 'data') chunks.push([start, stop]);
    offset = stop + (size % 2); // RIFF chunks are padded to an even boundary.
    if (offset > end) throw new Error('Missing WAV chunk padding');
  }
  if (!format || format.channels !== 1 || format.sampleRate !== 16000 || format.bits !== 16 || format.blockAlign !== 2 || format.byteRate !== 32000) throw new Error('Expected mono 16 kHz PCM16 audio');
  if (!chunks.length || chunks.some(([a, b]) => (b - a) % 2)) throw new Error('Missing or misaligned PCM data');
  const frames = chunks.reduce((total, [a, b]) => total + (b - a) / 2, 0);
  if (!frames || frames > 480000) throw new Error('Expected nonempty audio of at most 30 seconds');
  const samples = new Float32Array(frames);
  let cursor = 0;
  for (const [start, stop] of chunks) for (let position = start; position < stop; position += 2) samples[cursor++] = buffer.readInt16LE(position) / 32768;
  return { samples, frames, sampleRate: 16000, durationSeconds: frames / 16000 };
}

export function validateRows(rows, expectedCount) {
  if (rows.length !== expectedCount) throw new Error(`Expected all ${expectedCount} frozen rows; found ${rows.length}`);
  const seen = new Set();
  for (const row of rows) {
    if (typeof row.id !== 'string' || !row.id || seen.has(row.id)) throw new Error('Missing or duplicate clip ID');
    seen.add(row.id);
    if (row.split !== 'validation') throw new Error(`${row.id}: this parity runner accepts validation only`);
    const origin = ['dataset', 'original_public_split', 'source_key', 'reference_type', 'id'].map(key => row[key] ?? '').join(' ').toLowerCase();
    if (origin.includes('blind') || ['test', 'testing'].includes(String(row.original_public_split).toLowerCase())) throw new Error(`${row.id}: held-out test data is not allowed in validation parity`);
    if (typeof row.audio_path !== 'string' || typeof row.text !== 'string' || !row.text.trim() || !Number.isFinite(row.duration_seconds) || row.duration_seconds <= 0 || row.duration_seconds > 30) throw new Error(`${row.id}: incomplete manifest row`);
  }
}

export function generationDiagnostics(tokens, prefix, eosIds) {
  if (prefix.some((token, i) => tokens[i] !== token)) throw new Error('Actual generated language/task prefix differs from the configured prefix');
  const generated = tokens.slice(prefix.length), ended = eosIds.includes(generated.at(-1));
  if (!generated.length || generated.length > 256 || generated.slice(0, -1).some(token => eosIds.includes(token))) throw new Error('Unexpected generated token sequence');
  return { prefix_verified: true, generated_tokens_including_eos: generated.length,
    ended_with_eos: ended, hit_generation_limit: generated.length === 256 && !ended,
    stopped_without_eos: !ended, token_ids: tokens };
}

const sha256 = buffer => crypto.createHash('sha256').update(buffer).digest('hex');
async function hashFile(filename) {
  const hash = crypto.createHash('sha256');
  for await (const chunk of createReadStream(filename)) hash.update(chunk);
  return hash.digest('hex');
}
async function bundleFiles(directory, relative = '') {
  const result = {};
  for (const entry of (await fs.readdir(path.join(directory, relative), { withFileTypes: true })).sort((a, b) => a.name.localeCompare(b.name))) {
    const name = path.join(relative, entry.name), filename = path.join(directory, name);
    if (entry.isDirectory()) Object.assign(result, await bundleFiles(directory, name));
    else if (entry.isFile()) result[name] = { bytes: (await fs.stat(filename)).size, sha256: await hashFile(filename) };
    else throw new Error(`Unsupported non-file model asset: ${name}`);
  }
  return result;
}
async function writeJson(filename, value) { await fs.writeFile(filename, JSON.stringify(value, null, 2) + '\n'); }

export async function main(argv = process.argv.slice(2)) {
  const args = parseArguments(argv);
  if (args.help) { console.log(USAGE); return; }
  if (args.outputDir === args.bundleDir || args.outputDir.startsWith(args.bundleDir + path.sep)) throw new Error('Reports must be outside the model bundle');
  const manifestBytes = await fs.readFile(args.manifest), manifestHash = sha256(manifestBytes);
  if (args.expectedManifestSha256 && manifestHash !== args.expectedManifestSha256.toLowerCase()) throw new Error('Frozen validation manifest SHA256 differs');
  const rows = manifestBytes.toString('utf8').split(/\r?\n/).filter(line => line.trim()).map(line => JSON.parse(line));
  validateRows(rows, args.expectedCount);
  const files = await bundleFiles(args.bundleDir);
  for (const name of ['config.json', 'generation_config.json', 'preprocessor_config.json', 'tokenizer.json', 'tokenizer_config.json', 'onnx/encoder_model_quantized.onnx', 'onnx/decoder_model_merged_quantized.onnx']) {
    if (!files[name]) throw new Error(`Missing browser bundle asset: ${name}`);
  }
  const config = JSON.parse(await fs.readFile(path.join(args.bundleDir, 'config.json'), 'utf8'));
  const generationConfig = JSON.parse(await fs.readFile(path.join(args.bundleDir, 'generation_config.json'), 'utf8'));
  const prefix = [config.decoder_start_token_id, generationConfig.lang_to_id?.['<|hi|>'], generationConfig.task_to_id?.transcribe, generationConfig.no_timestamps_token_id];
  if (config.model_type !== 'whisper' || !prefix.every(Number.isInteger) || !Number.isInteger(config.max_target_positions) || prefix.length + 256 > config.max_target_positions) throw new Error('Invalid Whisper model configuration or generation prefix');
  const eos = generationConfig.eos_token_id ?? config.eos_token_id;
  const eosIds = Array.isArray(eos) ? eos : [eos];
  if (!eosIds.every(Number.isInteger)) throw new Error('Invalid EOS configuration');
  const clips = [];
  for (const row of rows) {
    const filename = path.resolve(path.dirname(args.manifest), row.audio_path);
    const bytes = await fs.readFile(filename), hash = sha256(bytes), wav = readPcm16Wav(bytes);
    if (row.audio_sha256 && row.audio_sha256 !== hash) throw new Error(`${row.id}: frozen audio SHA256 differs`);
    if (Math.abs(wav.durationSeconds - row.duration_seconds) > 0.08) throw new Error(`${row.id}: manifest/audio duration differs`);
    clips.push({ row, filename, sha256: hash, frames: wav.frames, durationSeconds: wav.durationSeconds });
  }
  const packageJson = async name => JSON.parse(await fs.readFile(path.join(HERE, '../node_modules', name, 'package.json'), 'utf8'));
  const versions = { transformers_js: (await packageJson('@huggingface/transformers')).version, onnxruntime_node: (await packageJson('onnxruntime-node')).version, node: process.version };
  if (versions.transformers_js !== '3.8.1') throw new Error('This parity protocol requires Transformers.js 3.8.1');
  const run = { schema: 'sara.whisper_node_parity.v1', status: 'preflight_complete', model_id: args.modelId,
    bundle_directory: args.bundleDir, model_assets: files, manifest: args.manifest, manifest_sha256: manifestHash,
    sample_ids: rows.map(row => row.id), sample_count: rows.length,
    audio_sha256: Object.fromEntries(clips.map(clip => [clip.row.id, clip.sha256])),
    selection: 'Every frozen validation row in manifest order; no prediction-based filtering',
    runtime: 'Transformers.js 3.8.1 / ONNX Runtime native CPU under Node.js', browser_wasm: false,
    versions, device: 'cpu', dtype: 'q8', cpu_threads: args.cpuThreads, decoding: DECODING,
    prefix_token_ids: prefix, source_sha256: await hashFile(fileURLToPath(import.meta.url)),
    limitation: 'Native Node parity does not verify browser WASM or general speech accuracy.' };
  if (args.checkOnly) { console.log(JSON.stringify(run, null, 2)); return; }
  await fs.mkdir(args.outputDir, { recursive: false }); // Never overwrite an earlier evaluation.
  const runPath = path.join(args.outputDir, 'run.json');
  run.status = 'running'; run.started_at_utc = new Date().toISOString();
  await writeJson(runPath, run);
  let transcriber, predictions;
  const started = performance.now();
  try {
    const { pipeline, env } = await import('@huggingface/transformers');
    env.allowLocalModels = true; env.allowRemoteModels = false;
    env.useFSCache = false; env.useBrowserCache = false;
    transcriber = await pipeline('automatic-speech-recognition', args.bundleDir, {
      local_files_only: true, dtype: 'q8', device: 'cpu',
      session_options: { intraOpNumThreads: args.cpuThreads, interOpNumThreads: 1, executionMode: 'sequential' },
    });
    // Observe the unmodified generation return for EOS/token diagnostics. This
    // changes neither inputs, generation settings, returned tensors, nor text.
    const originalGenerate = transcriber.model.generate.bind(transcriber.model);
    let observed = [];
    transcriber.model.generate = async (...parameters) => {
      const result = await originalGenerate(...parameters);
      observed.push(result.tolist()[0].map(Number));
      return result;
    };
    predictions = await fs.open(path.join(args.outputDir, 'predictions.jsonl'), 'wx');
    for (let index = 0; index < clips.length; index++) {
      const clip = clips[index], bytes = await fs.readFile(clip.filename);
      if (sha256(bytes) !== clip.sha256) throw new Error(`${clip.row.id}: audio changed during evaluation`);
      const { samples } = readPcm16Wav(bytes);
      observed = [];
      const clipStarted = performance.now(), raw = await transcriber(samples, { ...DECODING });
      const result = Array.isArray(raw) ? raw[0] : raw;
      if (typeof result?.text !== 'string' || observed.length !== 1) throw new Error(`${clip.row.id}: unexpected pipeline output or chunk count`);
      const prediction = { id: clip.row.id, source_id: clip.row.source_id, reference: clip.row.text,
        prediction: result.text, split: 'validation', label_status: clip.row.label_status,
        reference_type: clip.row.reference_type, audio_sha256: clip.sha256, duration_seconds: clip.durationSeconds,
        elapsed_seconds: (performance.now() - clipStarted) / 1000,
        generation: generationDiagnostics(observed[0], prefix, eosIds) };
      await predictions.write(JSON.stringify(prediction) + '\n');
      run.completed_samples = index + 1;
      console.log(JSON.stringify({ stage: 'decoded', index: index + 1, total: clips.length, id: clip.row.id, elapsed_seconds: prediction.elapsed_seconds }));
    }
    await predictions.close(); predictions = undefined;
    if (JSON.stringify(await bundleFiles(args.bundleDir)) !== JSON.stringify(files)) throw new Error('Model bundle changed during parity evaluation');
    run.status = 'completed';
    run.predictions_sha256 = await hashFile(path.join(args.outputDir, 'predictions.jsonl'));
  } catch (error) {
    run.status = 'failed'; run.error = error instanceof Error ? error.message : String(error);
    throw error;
  } finally {
    if (predictions) await predictions.close();
    if (transcriber) await transcriber.dispose();
    run.finished_at_utc = new Date().toISOString();
    run.elapsed_seconds = (performance.now() - started) / 1000;
    await writeJson(runPath, run);
  }
  console.log(JSON.stringify({ status: run.status, output_directory: args.outputDir, samples: run.completed_samples, browser_wasm: false }));
}

if (process.argv[1] && pathToFileURL(path.resolve(process.argv[1])).href === import.meta.url) {
  main().catch(error => { console.error(error instanceof Error ? error.stack : String(error)); process.exitCode = 1; });
}
