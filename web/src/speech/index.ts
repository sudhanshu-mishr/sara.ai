import type { SpeechOptions, SpeechResult } from './types';
export { SPEECH_MODEL } from './types';
export type { SpeechOptions, SpeechLanguage, SpeechProgress, SpeechResult } from './types';

let worker: Worker | undefined;
let sequence = 0;
let ready = false;
let readyLanguage: SpeechOptions['language'];
let pending: { id: number; resolve: (value: unknown) => void; reject: (error: Error) => void; options: SpeechOptions } | undefined;
export function isSpeechReady(language: SpeechOptions['language'] = 'hindi'): boolean { return ready && readyLanguage === language; }

function createWorker(): Worker {
  const instance = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
  instance.onmessage = (event) => {
    const message = event.data;
    if (!pending || message.id !== pending.id) return;
    if (message.type === 'progress') {
      if (message.progress.stage === 'ready') { ready = true; readyLanguage = pending.options.language ?? 'hindi'; }
      pending.options.onProgress?.(message.progress);
      return;
    }
    const current = pending;
    pending = undefined;
    if (message.type === 'error') {
      instance.terminate(); worker = undefined; ready = false;
      current.reject(new Error(message.message));
    } else {
      ready = true; readyLanguage = current.options.language ?? 'hindi';
      current.resolve(message.result);
    }
  };
  instance.onerror = (event) => {
    const current = pending;
    pending = undefined; ready = false;
    instance.terminate(); worker = undefined;
    current?.reject(new Error(event.message || 'The speech model stopped unexpectedly. Try again with a shorter clip.'));
  };
  return instance;
}

async function request<T>(action: 'load' | 'transcribe', audio: Float32Array | undefined, options: SpeechOptions): Promise<T> {
  options.signal?.throwIfAborted();
  if (pending) throw new Error('Another speech operation is running. Wait for it or cancel it first.');
  worker ??= createWorker();
  const instance = worker;
  const id = ++sequence;
  let onAbort: (() => void) | undefined;
  try {
    return await new Promise<T>((resolve, reject) => {
      pending = { id, resolve: (value) => resolve(value as T), reject, options };
      onAbort = () => {
        if (pending?.id !== id) return;
        instance.terminate(); worker = undefined; pending = undefined; ready = false;
        reject(new DOMException('Speech processing was canceled.', 'AbortError'));
      };
      options.signal?.addEventListener('abort', onAbort, { once: true });
      const message = { id, action, audio, language: options.language ?? 'hindi' };
      instance.postMessage(message, audio ? [audio.buffer as ArrayBuffer] : []);
    });
  } finally {
    if (onAbort) options.signal?.removeEventListener('abort', onAbort);
  }
}

export function loadSpeech(options: SpeechOptions = {}): Promise<void> {
  options.signal?.throwIfAborted();
  return isSpeechReady(options.language) ? Promise.resolve() : request<void>('load', undefined, options);
}
export function transcribe(audio: Float32Array, options: SpeechOptions = {}): Promise<SpeechResult> {
  return request<SpeechResult>('transcribe', audio, options);
}
