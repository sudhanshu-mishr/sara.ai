export interface Progress {
  stage: 'downloading' | 'loading' | 'transliterating' | 'ready';
  completed: number;
  total: number;
  message: string;
}
export interface RomanizeOptions { onProgress?: (progress: Progress) => void; signal?: AbortSignal; }
export interface ModelMetadata {
  modelId: string;
  checkpointSha256: string;
  precision: string;
  runtime: 'onnxruntime-web/wasm';
  modelBytes: number;
  beam: number;
}
export interface RomanizeMetadata extends ModelMetadata {
  neuralWords: number;
  neuralUniqueWords: number;
  preferenceWords: number;
  phraseMatches: number;
  protectedSpans: number;
  elapsedMs: number;
  quality: 'experimental_word_transliteration';
}
export interface RomanizeResult {text: string; metadata: RomanizeMetadata;}
export type ModelStatus = {state: 'idle' | 'loading' | 'ready' | 'error'; metadata?: ModelMetadata; error?: string;};
