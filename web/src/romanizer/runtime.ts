/** Real encoder/decoder inference, executed inside a browser Worker. No API calls. */
import * as ort from 'onnxruntime-web/wasm';
import {decodeBeam} from './beam';
import {planText, finishText, canonicalWord, RomanizationError} from './formatter';
import type {ModelMetadata, Progress, RomanizeResult} from './types';

interface FileEntry {filename: string; sha256: string; bytes: number;}
interface Manifest {
  schema: string;
  model_id: string;
  checkpoint_sha256: string;
  precision: string;
  files: {encoder: FileEntry; decoder: FileEntry; vocabulary: FileEntry;};
  generation: {beam: number; min_len: number; max_len_b: number; max_source_positions: number; length_penalty: number;};
}
interface Vocabulary {
  source_symbols: string[]; target_symbols: string[]; source_hindi_id: number;
  source_pad_id: number; source_eos_id: number; source_unk_id: number;
  target_pad_id: number; target_eos_id: number;
}
interface Loaded {
  manifest: Manifest; vocabulary: Vocabulary; sourceIndex: Map<string, number>;
  encoder: ort.InferenceSession; decoder: ort.InferenceSession; metadata: ModelMetadata;
}
let loaded: Loaded | undefined;
let loading: Promise<Loaded> | undefined;
const predictionCache = new Map<string, string>();
const basePath = import.meta.env.BASE_URL;
const modelBase = `${basePath}models/romanizer/`;

function checkedManifest(value: unknown): Manifest {
  const m = value as Manifest;
  if (m?.schema !== 'sara.browser_romanizer.v1' || !m.model_id || !/^[a-f0-9]{64}$/.test(m.checkpoint_sha256)) throw new Error('Invalid Romanizer model manifest.');
  for (const role of ['encoder', 'decoder', 'vocabulary'] as const) {
    const f = m.files?.[role];
    if (!f || !/^[a-zA-Z0-9._-]+$/.test(f.filename) || !/^[a-f0-9]{64}$/.test(f.sha256) || !Number.isInteger(f.bytes) || f.bytes <= 0) throw new Error('Invalid Romanizer model file record.');
  }
  if (m.generation?.beam !== 4 || m.generation.length_penalty !== 1 || m.generation.max_len_b !== 200) throw new Error('Unsupported Romanizer decoding configuration.');
  return m;
}
async function download(entry: FileEntry, progress?: (p: Progress) => void): Promise<Uint8Array> {
  for (let attempt = 0; attempt < 2; attempt++) {
    const response = await fetch(modelBase + entry.filename, {cache: attempt ? 'reload' : 'force-cache'});
    if (!response.ok) throw new Error(`Model download failed (${response.status}). Please retry.`);
    const chunks: Uint8Array[] = [];
    let received = 0;
    const reader = response.body?.getReader();
    if (reader) {
      while (true) {
        const part = await reader.read();
        if (part.done) break;
        received += part.value.byteLength; chunks.push(part.value);
        progress?.({stage: 'downloading', completed: received, total: entry.bytes, message: `Downloading ${entry.filename}`});
      }
    } else {
      const chunk = new Uint8Array(await response.arrayBuffer());
      chunks.push(chunk); received = chunk.length;
    }
    const bytes = new Uint8Array(received);
    let offset = 0;
    for (const part of chunks) {bytes.set(part, offset); offset += part.length;}
    const hash = [...new Uint8Array(await crypto.subtle.digest('SHA-256', bytes))].map(n => n.toString(16).padStart(2, '0')).join('');
    if (received === entry.bytes && hash === entry.sha256) return bytes;
    if (attempt === 1) throw new Error('Model integrity check failed. No prediction was made; reload the page and retry.');
  }
  throw new Error('Unreachable model download state.');
}
export async function loadRuntime(progress?: (p: Progress) => void): Promise<Loaded> {
  if (loaded) return loaded;
  if (loading) return loading;
  loading = (async () => {
    const response = await fetch(modelBase + 'manifest.json', {cache: 'no-store'});
    if (!response.ok) throw new Error('The trained Romanizer model is unavailable. Please retry later.');
    const manifest = checkedManifest(await response.json());
    const vocabulary = JSON.parse(new TextDecoder().decode(await download(manifest.files.vocabulary, progress))) as Vocabulary;
    if (vocabulary.source_symbols.length !== 806 || vocabulary.target_symbols.length !== 54) throw new Error('Unexpected Romanizer vocabulary.');
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.proxy = false;
    ort.env.wasm.wasmPaths = `${basePath}onnx/`;
    // Sequential downloads/sessions bound peak memory on phones.
    const encoderBytes = await download(manifest.files.encoder, progress);
    progress?.({stage: 'loading', completed: 0, total: 2, message: 'Preparing the neural encoder'});
    const options: ort.InferenceSession.SessionOptions = {executionProviders: ['wasm'], graphOptimizationLevel: 'all'};
    const encoder = await ort.InferenceSession.create(encoderBytes, options);
    let decoder: ort.InferenceSession;
    try {
      const decoderBytes = await download(manifest.files.decoder, progress);
      progress?.({stage: 'loading', completed: 1, total: 2, message: 'Preparing the neural decoder'});
      decoder = await ort.InferenceSession.create(decoderBytes, options);
    } catch (error) {await encoder.release(); throw error;}
    const metadata: ModelMetadata = {modelId: manifest.model_id, checkpointSha256: manifest.checkpoint_sha256, precision: manifest.precision, runtime: 'onnxruntime-web/wasm', modelBytes: Object.values(manifest.files).reduce((sum, f) => sum + f.bytes, 0), beam: manifest.generation.beam};
    loaded = {manifest, vocabulary, sourceIndex: new Map(vocabulary.source_symbols.map((x, i) => [x, i])), encoder, decoder, metadata};
    progress?.({stage: 'ready', completed: 2, total: 2, message: 'Trained Romanizer ready on this device'});
    return loaded;
  })();
  try {return await loading;} catch (error) {loading = undefined; throw error;}
}
function integerTensor(values: number[], dims: number[]): ort.Tensor {
  return new ort.Tensor('int64', BigInt64Array.from(values, n => BigInt(n)), dims);
}
async function predictWord(model: Loaded, word: string): Promise<string> {
  if (predictionCache.has(word)) return predictionCache.get(word)!;
  const {vocabulary: v, manifest} = model;
  const source = [v.source_hindi_id];
  for (const character of canonicalWord(word)) {
    const index = model.sourceIndex.get(character);
    if (index === undefined || index === v.source_unk_id) throw new RomanizationError('This word contains a character outside the trained model vocabulary. Original text is retained for review.');
    source.push(index);
  }
  source.push(v.source_eos_id);
  if (source.length > manifest.generation.max_source_positions) throw new RomanizationError('A word exceeds the model context. No text was truncated.');
  const sourceTensor = integerTensor(source, [1, source.length]);
  let memory: ort.Tensor;
  try {memory = (await model.encoder.run({source_tokens: sourceTensor})).encoder_memory;} finally {sourceTensor.dispose();}
  try {
    const memoryData = memory.data as Float32Array;
    const result = await decodeBeam(async prefixes => {
      const batch = prefixes.length, targetLength = prefixes[0].length;
      const replicated = new Float32Array(batch * memoryData.length);
      for (let i = 0; i < batch; i++) replicated.set(memoryData, i * memoryData.length);
      const previous = integerTensor(prefixes.flat(), [batch, targetLength]);
      const encoderMemory = new ort.Tensor('float32', replicated, [batch, source.length, memory.dims[2]]);
      const sourceMask = new ort.Tensor('bool', new Uint8Array(batch * source.length), [batch, source.length]);
      try {
        const result = await model.decoder.run({previous_tokens: previous, encoder_memory: encoderMemory, source_padding_mask: sourceMask});
        const logits = Float32Array.from(result.logits.data as Float32Array);
        result.logits.dispose();
        return logits;
      } finally {previous.dispose(); encoderMemory.dispose(); sourceMask.dispose();}
    }, v.target_symbols, {beam: manifest.generation.beam, maxLength: manifest.generation.max_len_b, pad: v.target_pad_id, eos: v.target_eos_id, minLength: manifest.generation.min_len});
    predictionCache.set(word, result.text);
    if (predictionCache.size > 4096) predictionCache.delete(predictionCache.keys().next().value!);
    return result.text;
  } finally {memory.dispose();}
}
export async function runRomanize(text: string, progress?: (p: Progress) => void): Promise<RomanizeResult> {
  const started = performance.now();
  const plan = planText(text);
  const model = await loadRuntime(progress);
  const predictions = new Map<string, string>();
  for (let i = 0; i < plan.unknownWords.length; i++) {
    progress?.({stage: 'transliterating', completed: i, total: plan.unknownWords.length, message: `Converting word ${i + 1} of ${plan.unknownWords.length} on this device`});
    const word = plan.unknownWords[i];
    predictions.set(word, await predictWord(model, word));
  }
  const result = finishText(plan, predictions);
  progress?.({stage: 'ready', completed: plan.unknownWords.length, total: plan.unknownWords.length, message: 'Roman Hinglish ready'});
  return {text: result, metadata: {...model.metadata, neuralWords: plan.devanagariWords - plan.preferenceWords, neuralUniqueWords: plan.unknownWords.length, preferenceWords: plan.preferenceWords, phraseMatches: plan.phraseMatches, protectedSpans: plan.protectedSpans, elapsedMs: performance.now() - started, quality: 'experimental_word_transliteration'}};
}
