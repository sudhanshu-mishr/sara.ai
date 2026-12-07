/// <reference lib="webworker" />
import { env, pipeline, LogitsProcessor, LogitsProcessorList } from '@huggingface/transformers';
import { SPEECH_MODEL, ENGLISH_SPEECH_MODEL } from './types';
import type { SpeechLanguage, SpeechProgress, SpeechResult } from './types';
import { SAMPLE_RATE, validateAudioSamples } from '../lib/validation';

// No model is fetched until this worker receives an explicit load/run request.
env.allowLocalModels = true;
env.localModelPath = new URL(`${import.meta.env.BASE_URL}models/speech/`, self.location.origin).href;
env.useBrowserCache = true;
if (env.backends.onnx.wasm) {
  env.backends.onnx.wasm.numThreads = 1;
  env.backends.onnx.wasm.proxy = false;
  env.backends.onnx.wasm.wasmPaths = new URL(`${import.meta.env.BASE_URL}onnx/`, self.location.origin).href;
}
type Transcriber = ((audio: Float32Array, options: Record<string, unknown>) => Promise<{ text: string } | Array<{ text: string }>>) & { dispose(): Promise<void>; model: { generation_config: { suppress_tokens?: number[] }; config: { vocab_size: number } } };
class CheckpointSuppressTokens extends LogitsProcessor {
  constructor(private ids: number[], private vocabSize: number) { super(); }
  _call(inputIds: Parameters<LogitsProcessor['_call']>[0], logits: Parameters<LogitsProcessor['_call']>[1]) {
    if (logits.dims.at(-1) !== this.vocabSize || logits.data.length !== inputIds.length * this.vocabSize) throw new Error('Incompatible checkpoint logits');
    // Tensor.data is the contiguous backing buffer. Avoid untyped numeric Tensor indexing.
    const data = logits.data;
    if (!(data instanceof Float32Array || data instanceof Float64Array)) throw new Error('Expected floating-point checkpoint logits');
    for (let batch = 0; batch < inputIds.length; batch++) {
      const offset = batch * this.vocabSize;
      for (const id of this.ids) data[offset + id] = -Infinity;
    }
    return logits;
  }
}
type DownloadEvent = { status: string; file?: string; loaded?: number; total?: number };
// Keep this boundary narrow: the library's union of every supported pipeline is
// too large for TypeScript to expand when compiling the isolated worker.
const createAsrPipeline = pipeline as unknown as (task: 'automatic-speech-recognition', model: string, options: {
  revision: string; dtype: 'q8' | typeof SPEECH_MODEL.dtype; device: 'wasm'; progress_callback: (event: DownloadEvent) => void;
}) => Promise<Transcriber>;
let transcriber: Transcriber | undefined;
let active = false;
let loadedLanguage: SpeechLanguage | undefined;

function progress(id: number, value: SpeechProgress): void { self.postMessage({ id, type: 'progress', progress: value }); }
async function getTranscriber(id: number, language: SpeechLanguage): Promise<Transcriber> {
  if (transcriber && loadedLanguage === language) return transcriber;
  if (transcriber) { await transcriber.dispose(); transcriber = undefined; loadedLanguage = undefined; }
  const model = language === 'hindi' ? SPEECH_MODEL : ENGLISH_SPEECH_MODEL;
  env.allowRemoteModels = language === 'english';
  env.allowLocalModels = language === 'hindi';
  progress(id, { stage: 'downloading', message: 'Getting the speech model ready…' });
  const files = new Map<string, number>();
  transcriber = await createAsrPipeline('automatic-speech-recognition', model.id, {
    revision: model.revision,
    dtype: model.dtype, device: 'wasm',
    progress_callback: (event) => {
      if (event.status === 'progress' && event.file && event.loaded !== undefined) {
        files.set(event.file, event.loaded);
        progress(id, {
          stage: 'downloading', message: 'Downloading the speech model…',
          completed: Math.min(model.approximateBytes - 1, [...files.values()].reduce((a, b) => a + b, 0)),
          total: model.approximateBytes,
        });
      } else if (event.status === 'ready') {
        progress(id, { stage: 'loading', message: 'Opening the speech model on your device…' });
      }
    },
  });
  loadedLanguage = language;
  progress(id, { stage: 'ready', message: 'Speech model ready.' });
  return transcriber;
}

self.onmessage = async (event: MessageEvent<{ id: number; action: 'load' | 'transcribe'; audio?: Float32Array; language: SpeechLanguage }>) => {
  const { id, action, audio, language } = event.data;
  if (active) { self.postMessage({ id, type: 'error', message: 'A speech operation is already running.' }); return; }
  active = true;
  try {
    if (action === 'transcribe') {
      if (!(audio instanceof Float32Array)) throw new Error('The audio samples were not available. Please select the recording again.');
      validateAudioSamples(audio);
    }
    const engine = await getTranscriber(id, language);
    if (action === 'load') {
      self.postMessage({ id, type: 'result', result: null });
      return;
    }
    progress(id, { stage: 'transcribing', message: 'Listening to your recording…' });
    const started = performance.now();
    const model = language === 'hindi' ? SPEECH_MODEL : ENGLISH_SPEECH_MODEL;
    const processors = new LogitsProcessorList();
    if (language === 'hindi') {
      const ids = engine.model.generation_config.suppress_tokens ?? [];
      const vocab = engine.model.config.vocab_size;
      if (!Number.isInteger(vocab) || !Array.isArray(ids) || ids.some(id => !Number.isInteger(id) || id < 0 || id >= vocab)) throw new Error('Invalid Swift checkpoint suppression settings.');
      if (ids.length) processors.push(new CheckpointSuppressTokens(ids, vocab));
    }
    const raw = await engine(audio!, {
      task: 'transcribe',
      // Transformers.js 3.8.1 defaults to English when language is omitted;
      // it does not implement Whisper language detection. Always be explicit.
      language: 'english',
      ...(language === 'hindi' ? { logits_processor: processors } : {}),
      chunk_length_s: 30, stride_length_s: 5,
      return_timestamps: false, max_new_tokens: language === 'hindi' ? 256 : 440,
      do_sample: false, num_beams: 1,
    });
    const result = Array.isArray(raw) ? raw[0] : raw;
    if (!result || typeof result.text !== 'string' || !result.text.trim()) {
      throw new Error('No speech was recognized. Try a clearer recording, or paste a transcript in Text mode.');
    }
    const output: SpeechResult = {
      text: result.text,
      metadata: { modelId: model.id, revision: model.revision, pretrained: true,
        language, task: 'transcribe', device: 'wasm', dtype: model.dtype, outputFormat: language === 'hindi' ? 'roman' : 'native', audioSeconds: audio!.length / SAMPLE_RATE,
        elapsedMs: performance.now() - started, chunkLengthSeconds: 30, strideLengthSeconds: 5 },
    };
    self.postMessage({ id, type: 'result', result: output });
  } catch (error) {
    self.postMessage({ id, type: 'error', message: error instanceof Error ? error.message : 'The speech model could not finish this recording.' });
  } finally {
    active = false;
  }
};
