// The pinned ORT Web package exposes its /wasm ESM entry without a types
// condition. Its public API is the same ONNX Runtime Common API.
declare module 'onnxruntime-web/wasm' {
  export * from 'onnxruntime-common';
}
