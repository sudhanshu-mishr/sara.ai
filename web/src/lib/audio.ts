import { SAMPLE_RATE, validateAudioDuration, validateAudioFile, validateAudioSamples } from './validation.ts';

// Metadata normally gives compressed uploads a duration without allocating the
// whole PCM recording. Recorder WebM can report Infinity, so unknown durations
// still reach the authoritative post-decode check below.
export async function preflightAudioDuration(file: Blob, signal: AbortSignal, timeoutMs = 2500): Promise<void> {
  signal.throwIfAborted();
  const media = document.createElement('audio');
  const url = URL.createObjectURL(file);
  await new Promise<void>((resolve, reject) => {
    let finished = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const finish = (error?: unknown) => {
      if (finished) return;
      finished = true;
      clearTimeout(timer);
      signal.removeEventListener('abort', aborted);
      media.removeEventListener('loadedmetadata', loaded);
      media.removeEventListener('error', unavailable);
      media.removeAttribute('src');
      try { media.load(); } catch { /* Release the URL even if this browser cannot reset the element. */ }
      URL.revokeObjectURL(url);
      if (error !== undefined) reject(error); else resolve();
    };
    const aborted = () => finish(signal.reason ?? new DOMException('Audio preparation was canceled.', 'AbortError'));
    const unavailable = () => finish();
    const loaded = () => {
      if (Number.isFinite(media.duration) && media.duration > 0) {
        try { validateAudioDuration(media.duration); } catch (error) { finish(error); return; }
      }
      finish();
    };
    signal.addEventListener('abort', aborted, { once: true });
    media.addEventListener('loadedmetadata', loaded, { once: true });
    media.addEventListener('error', unavailable, { once: true });
    timer = setTimeout(unavailable, timeoutMs);
    media.preload = 'metadata';
    media.src = url;
    try { media.load(); } catch { finish(); }
  });
  signal.throwIfAborted();
}

export async function decodeAudio(file: File, signal: AbortSignal): Promise<{ samples: Float32Array; duration: number }> {
  validateAudioFile(file);
  await preflightAudioDuration(file, signal);
  const AudioContextClass = window.AudioContext;
  if (!AudioContextClass || !window.OfflineAudioContext) throw new Error('This browser cannot decode audio locally. Try a current desktop browser.');
  const context = new AudioContextClass();
  try {
    const bytes = await file.arrayBuffer();
    signal.throwIfAborted();
    let decoded: AudioBuffer;
    try {
      decoded = await context.decodeAudioData(bytes);
    } catch {
      throw new Error('This browser could not open that audio format. Please try a WAV or MP3 version.');
    }
    signal.throwIfAborted();
    validateAudioDuration(decoded.duration);
    const renderer = new OfflineAudioContext(1, Math.ceil(decoded.duration * SAMPLE_RATE), SAMPLE_RATE);
    const source = renderer.createBufferSource();
    source.buffer = decoded;
    source.connect(renderer.destination);
    source.start();
    const resampled = await renderer.startRendering();
    signal.throwIfAborted();
    const samples = new Float32Array(resampled.getChannelData(0));
    validateAudioSamples(samples);
    return { samples, duration: samples.length / SAMPLE_RATE };
  } finally {
    await context.close();
  }
}

export function microphoneError(error: unknown): string {
  if (error instanceof DOMException) {
    if (error.name === 'NotAllowedError' || error.name === 'SecurityError') {
      return 'Microphone access was not allowed. Enable it in your browser, or upload a recording instead.';
    }
    if (error.name === 'NotFoundError') return 'No microphone was found. Connect one, or upload an audio file.';
    if (error.name === 'NotReadableError') return 'Your microphone is busy or unavailable. Close other recording apps and try again.';
  }
  return error instanceof Error ? error.message : 'Recording could not start. You can still upload audio or try text.';
}
