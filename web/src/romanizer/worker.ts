import {loadRuntime, runRomanize} from './runtime';
import type {Progress} from './types';
const context = globalThis as unknown as {onmessage: ((event: MessageEvent) => void) | null; postMessage(value: unknown): void;};
let busy = false;
context.onmessage = async (event: MessageEvent) => {
  const {id, action, text} = event.data as {id: number; action: string; text?: string;};
  if (busy) {context.postMessage({id, type: 'error', message: 'A Romanizer operation is already running.'}); return;}
  busy = true;
  const progress = (value: Progress) => context.postMessage({id, type: 'progress', progress: value});
  try {
    if (action === 'load') {
      const model = await loadRuntime(progress);
      context.postMessage({id, type: 'result', result: model.metadata});
    } else if (action === 'romanize' && typeof text === 'string') {
      context.postMessage({id, type: 'result', result: await runRomanize(text, progress)});
    } else throw new TypeError('Unknown Romanizer request.');
  } catch (error) {
    context.postMessage({id, type: 'error', message: error instanceof Error ? error.message : String(error)});
  } finally {busy = false;}
};
