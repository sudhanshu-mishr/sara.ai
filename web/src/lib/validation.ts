export const MAX_AUDIO_SECONDS = 60;
export const MAX_AUDIO_FILE_BYTES = 25 * 1024 * 1024;
export const MAX_TEXT_CHARACTERS = 2000;
export const SAMPLE_RATE = 16000;

export function validateAudioFile(file: { name: string; size: number; type: string }): void {
  if (file.size === 0) throw new Error('This audio file is empty. Please choose another recording.');
  if (file.size > MAX_AUDIO_FILE_BYTES) throw new Error('Please choose an audio file smaller than 25 MB.');
  if (!file.type.startsWith('audio/') && !/\.(?:wav|mp3|m4a|mp4|webm|ogg|opus|flac|aac)$/i.test(file.name)) {
    throw new Error('Choose an audio file, such as WAV, MP3, M4A, or WebM.');
  }
}

export function validateAudioDuration(duration: number): void {
  if (!Number.isFinite(duration) || duration < 0.35) throw new Error('That recording is too short. Please record at least a second of speech.');
  if (duration > MAX_AUDIO_SECONDS + 0.05) {
    throw new Error('This clip is longer than 60 seconds. Please trim it before trying again; no audio has been cut off.');
  }
}

export function validateAudioSamples(audio: Float32Array): void {
  validateAudioDuration(audio.length / SAMPLE_RATE);
  let peak = 0;
  for (const sample of audio) {
    if (!Number.isFinite(sample)) throw new Error('This audio could not be decoded safely. Try exporting it as a WAV file.');
    peak = Math.max(peak, Math.abs(sample));
  }
  if (peak < 0.000001) throw new Error('No audible signal was found. Check your microphone or choose another recording.');
}

export function formatDuration(seconds: number): string {
  const whole = Math.max(0, Math.floor(seconds));
  return `${String(Math.floor(whole / 60)).padStart(2, '0')}:${String(whole % 60).padStart(2, '0')}`;
}

export function repetitionNote(text: string): string | null {
  const words = text.toLocaleLowerCase().match(/[\p{L}\p{M}\p{N}]+/gu) ?? [];
  if (words.length < 18) return null;
  const counts = new Map<string, number>();
  for (let i = 0; i + 3 < words.length; i++) {
    const phrase = words.slice(i, i + 4).join(' ');
    const count = (counts.get(phrase) ?? 0) + 1;
    counts.set(phrase, count);
    if (count >= 4) return 'The speech transcript repeats a phrase. Compare it with the recording before using the result.';
  }
  return null;
}
