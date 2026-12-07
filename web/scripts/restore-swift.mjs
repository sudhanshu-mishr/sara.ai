import { createHash } from 'node:crypto';
import { createReadStream, createWriteStream } from 'node:fs';
import { mkdir, readFile, rename, rm, stat, writeFile } from 'node:fs/promises';
import { Readable, Transform } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const manifest = JSON.parse(await readFile(path.join(root, 'speech-assets/swift-pinned.json'), 'utf8'));
const output = path.join(root, 'public/models/speech/sara-hinglish-swift-6118804');
const old = "https://sara-hinglish-studio-hctdp1h7e-msudhanshu416-1703s-projects.vercel.app" + '/models/speech/sara-hinglish-swift-6118804/';
const upstream = 'https://huggingface.co/' + manifest.repo + '/resolve/' + manifest.revision + '/';
await mkdir(output, { recursive: true });
async function valid(file, entry) {
  try {
    if ((await stat(file)).size !== entry.bytes) return false;
    const hash = createHash('sha256');
    for await (const chunk of createReadStream(file)) hash.update(chunk);
    return hash.digest('hex') === entry.sha256;
  } catch { return false; }
}
for (const entry of manifest.files) {
  if (!/^[a-zA-Z0-9_.-]+(?:\/[a-zA-Z0-9_.-]+)*$/.test(entry.path) || entry.path.split('/').some(p => p === '..' || p === '.')) throw Error('Invalid manifest path');
  const file = path.join(output, entry.path);
  if (await valid(file, entry)) continue;
  await mkdir(path.dirname(file), { recursive: true });
  let ok = false;
  const sources = ['NOTICE.md','LICENSE.Whisper.txt'].includes(entry.path) ? [old] : [upstream, old];
  for (const base of sources) {
    try {
      const res = await fetch(base + entry.path, { signal: AbortSignal.timeout(180000) });
      if (!res.ok || !res.body) throw Error('HTTP ' + res.status);
      let bytes = 0;
      await pipeline(Readable.fromWeb(res.body), new Transform({ transform(chunk, _, cb) {
        bytes += chunk.length; cb(bytes > entry.bytes ? Error('Asset exceeds expected size') : null, chunk);
      }}), createWriteStream(file + '.tmp'));
      if (!(await valid(file + '.tmp', entry))) throw Error('Asset digest mismatch');
      await rename(file + '.tmp', file);
      console.log('Verified Swift asset:', entry.path);
      ok = true; break;
    } catch (e) { await rm(file + '.tmp', { force: true }); console.warn(entry.path, String(e)); }
  }
  if (!ok) throw Error('Unable to recover exact Swift asset: ' + entry.path);
}
await writeFile(path.join(output, 'assets-manifest.json'), JSON.stringify(manifest, null, 2));
console.log('All 12 pinned Swift assets verified.');
