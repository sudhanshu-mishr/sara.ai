export const SPEECH_MODEL = {
  id: 'sara-hinglish-swift-6118804',
  revision: '6118804d83d1b63f01f57654f1d9809174e7d7fe',
  label: 'Hinglish Swift',
  approximateBytes: 139_555_594,
  dtype: { encoder_model: 'fp32', decoder_model_merged: 'q8' },
  source: 'https://huggingface.co/di12355/whisper-hinglish-swift-onnx',
} as const;

export const ENGLISH_SPEECH_MODEL = {
  id: 'onnx-community/whisper-base',
  revision: '27a07b4b52b3a4c5886134bb4320e93e1a4bbc7c',
  label: 'Whisper Base',
  approximateBytes: 80_000_000,
  dtype: 'q8',
  source: 'https://huggingface.co/onnx-community/whisper-base',
} as const;

export type SpeechLanguage = 'hindi' | 'english';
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
    language: SpeechLanguage; task: 'transcribe'; device: 'wasm'; dtype: 'q8' | typeof SPEECH_MODEL.dtype; outputFormat: 'roman' | 'native';
    audioSeconds: number; elapsedMs: number;
    chunkLengthSeconds: 30; strideLengthSeconds: 5;
  };
}
