/// <reference lib="webworker" />
import { env, pipeline } from '@huggingface/transformers';
import { SPEECH_MODEL } from './types';
import type { SpeechLanguage, SpeechProgress, SpeechResult } from './types';
import { SAMPLE_RATE, validateAudioSamples } from '../lib/validation';

// No model is fetched until this worker receives an explicit load/run request.
env.allowLocalModels = false;
env.useBrowserCache = true;
if (env.backends.onnx.wasm) {
  env.backends.onnx.wasm.numThreads = 1;
  env.backends.onnx.wasm.proxy = false;
  env.backends.onnx.wasm.wasmPaths = new URL(`${import.meta.env.BASE_URL}onnx/`, self.location.origin).href;
}
type Transcriber = (audio: Float32Array, options: Record<string, unknown>) => Promise<{ text: string } | Array<{ text: string }>>;
type DownloadEvent = { status: string; file?: string; loaded?: number; total?: number };
// Keep this boundary narrow: the library's union of every supported pipeline is
// too large for TypeScript to expand when compiling the isolated worker.
const createAsrPipeline = pipeline as unknown as (task: 'automatic-speech-recognition', model: string, options: {
  revision: string; dtype: 'q8'; device: 'wasm'; progress_callback: (event: DownloadEvent) => void;
}) => Promise<Transcriber>;
let transcriber: Transcriber | undefined;
let active = false;

function progress(id: number, value: SpeechProgress): void { self.postMessage({ id, type: 'progress', progress: value }); }
async function getTranscriber(id: number): Promise<Transcriber> {
  if (transcriber) return transcriber;
  progress(id, { stage: 'downloading', message: 'Getting the speech model ready…' });
  const files = new Map<string, number>();
  transcriber = await createAsrPipeline('automatic-speech-recognition', SPEECH_MODEL.id, {
    revision: SPEECH_MODEL.revision,
    dtype: 'q8', device: 'wasm',
    progress_callback: (event) => {
      if (event.status === 'progress' && event.file && event.loaded !== undefined) {
        files.set(event.file, event.loaded);
        progress(id, {
          stage: 'downloading', message: 'Downloading the speech model…',
          completed: Math.min(SPEECH_MODEL.approximateBytes - 1, [...files.values()].reduce((a, b) => a + b, 0)),
          total: SPEECH_MODEL.approximateBytes,
        });
      } else if (event.status === 'ready') {
        progress(id, { stage: 'loading', message: 'Opening the speech model on your device…' });
      }
    },
  });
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
    const engine = await getTranscriber(id);
    if (action === 'load') {
      self.postMessage({ id, type: 'result', result: null });
      return;
    }
    progress(id, { stage: 'transcribing', message: 'Listening to your recording…' });
    const started = performance.now();
    const raw = await engine(audio!, {
      task: 'transcribe',
      // Transformers.js 3.8.1 defaults to English when language is omitted;
      // it does not implement Whisper language detection. Always be explicit.
      language,
      chunk_length_s: 30, stride_length_s: 5,
      return_timestamps: false, max_new_tokens: 440,
      do_sample: false, num_beams: 1,
    });
    const result = Array.isArray(raw) ? raw[0] : raw;
    if (!result || typeof result.text !== 'string' || !result.text.trim()) {
      throw new Error('No speech was recognized. Try a clearer recording, or paste a transcript in Text mode.');
    }
    const output: SpeechResult = {
      text: result.text,
      metadata: { modelId: SPEECH_MODEL.id, revision: SPEECH_MODEL.revision, pretrained: true,
        language, task: 'transcribe', device: 'wasm', dtype: 'q8', audioSeconds: audio!.length / SAMPLE_RATE,
        elapsedMs: performance.now() - started, chunkLengthSeconds: 30, strideLengthSeconds: 5 },
    };
    self.postMessage({ id, type: 'result', result: output });
  } catch (error) {
    self.postMessage({ id, type: 'error', message: error instanceof Error ? error.message : 'The speech model could not finish this recording.' });
  } finally {
    active = false;
  }
};
