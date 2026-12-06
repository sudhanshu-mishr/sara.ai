/** User-triggered browser API. Importing this module fetches no model assets. */
import type {ModelMetadata, ModelStatus, Progress, RomanizeOptions, RomanizeResult} from './types';
export type {ModelMetadata, ModelStatus, Progress, RomanizeOptions, RomanizeResult} from './types';
let worker: Worker | undefined;
let status: ModelStatus = {state: 'idle'};
let serial = 0;
let pending: {id: number; action: string; resolve(value: unknown): void; reject(error: Error): void; onProgress?: (progress: Progress) => void;} | undefined;

export function getModelStatus(): ModelStatus {return {...status};}
function abortError(): DOMException {return new DOMException('Romanization was cancelled.', 'AbortError');}
function createWorker(): Worker {
  const instance = new Worker(new URL('./worker.ts', import.meta.url), {type: 'module'});
  instance.onmessage = event => {
    const message = event.data;
    if (!pending || message.id !== pending.id) return;
    if (message.type === 'progress') {
      if (message.progress.stage === 'downloading' || message.progress.stage === 'loading') status = {state: 'loading'};
      pending.onProgress?.(message.progress);
      return;
    }
    const current = pending; pending = undefined;
    if (message.type === 'error') {
      status = {state: 'error', error: message.message};
      current.reject(new Error(message.message));
    } else {
      const metadata: ModelMetadata = current.action === 'load' ? message.result : message.result.metadata;
      status = {state: 'ready', metadata};
      current.resolve(message.result);
    }
  };
  instance.onerror = event => {
    if (worker !== instance) return;
    const error = new Error(event.message || 'The browser neural runtime stopped unexpectedly.');
    status = {state: 'error', error: error.message};
    const current = pending; pending = undefined;
    instance.terminate(); worker = undefined;
    current?.reject(error);
  };
  return instance;
}
async function request<T>(action: string, text: string | undefined, options: RomanizeOptions): Promise<T> {
  if (options.signal?.aborted) throw abortError();
  if (pending) throw new Error('A Romanizer operation is already running. Wait or cancel it before starting another.');
  worker ??= createWorker();
  const instance = worker;
  const id = ++serial;
  let onAbort: (() => void) | undefined;
  try {
    return await new Promise<T>((resolve, reject) => {
      pending = {id, action, resolve: value => resolve(value as T), reject, onProgress: options.onProgress};
      onAbort = () => {
        if (pending?.id !== id) return;
        // Terminating the isolated worker also stops a currently executing WASM
        // call; cancellation never returns a partial or fabricated transcript.
        instance.terminate(); worker = undefined; pending = undefined; status = {state: 'idle'};
        reject(abortError());
      };
      options.signal?.addEventListener('abort', onAbort, {once: true});
      instance.postMessage({id, action, text});
    });
  } finally {
    if (onAbort) options.signal?.removeEventListener('abort', onAbort);
  }
}
export async function loadModel(options: RomanizeOptions = {}): Promise<ModelMetadata> {
  if (options.signal?.aborted) throw abortError();
  if (status.state === 'ready' && status.metadata) return status.metadata;
  return request<ModelMetadata>('load', undefined, options);
}
export async function romanize(text: string, options: RomanizeOptions = {}): Promise<RomanizeResult> {
  if (typeof text !== 'string') throw new TypeError('romanize expects a string.');
  return request<RomanizeResult>('romanize', text, options);
}
