import { copyFile, mkdir, readdir } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const source = path.join(root, 'node_modules/onnxruntime-web/dist');
const destination = path.join(root, 'public/onnx');
await mkdir(destination, { recursive: true });
const files = (await readdir(source)).filter((name) => /^ort-wasm.*\.(?:mjs|wasm)$/.test(name));
if (!files.length) throw new Error('No matching ONNX WASM assets found. Run npm ci first.');
await Promise.all(files.map((name) => copyFile(path.join(source, name), path.join(destination, name))));
console.log(`Prepared ${files.length} pinned browser-runtime assets.`);
