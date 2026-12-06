export const SPEECH_MODEL = {
  id: 'onnx-community/whisper-base',
  revision: '27a07b4b52b3a4c5886134bb4320e93e1a4bbc7c',
  label: 'Whisper Base',
  approximateBytes: 80_000_000,
  dtype: 'q8',
  source: 'https://huggingface.co/onnx-community/whisper-base',
} as const;

export type SpeechLanguage = 'auto' | 'hindi' | 'english';
export interface SpeechProgress {
  stage: 'downloading' | 'loading' | 'ready' | 'transcribing';
  message: string;
  completed?: number;
  total?: number;
}
export interface SpeechOptions { signal?: AbortSignal; onProgress?: (progress: SpeechProgress) => void; language?: SpeechLanguage; }
export interface SpeechResult {
  text: string;
  metadata: {
    modelId: string; revision: string; pretrained: true;
    language: SpeechLanguage; task: 'transcribe'; device: 'wasm'; dtype: 'q8';
    audioSeconds: number; elapsedMs: number;
    chunkLengthSeconds: 30; strideLengthSeconds: 5;
  };
}
