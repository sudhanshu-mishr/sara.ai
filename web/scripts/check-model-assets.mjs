import { createHash } from 'node:crypto';
import { readFile, stat } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const web = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const assets = path.join(web, 'public/models/romanizer');
let manifest;
try { manifest = JSON.parse(await readFile(path.join(assets, 'manifest.json'), 'utf8')); }
catch { throw new Error('Approved Roman model assets are missing. Place the exported model bundle in web/public/models/romanizer before building. See web/README.md.'); }
if (manifest.model_id !== 'sara-indicxlit-roman-style-v1' || manifest.checkpoint_sha256 !== '846ce1a48bc600c55cc351c686216e0d0f5a97916ae091912dcadb9e220761e0') {
  throw new Error('The approved v1 checkpoint must be used for this release.');
}
for (const role of ['encoder', 'decoder', 'vocabulary']) {
  const item = manifest.files?.[role];
  if (!item || path.basename(item.filename) !== item.filename) throw new Error(`Invalid ${role} file in the model manifest.`);
  const file = path.join(assets, item.filename);
  if ((await stat(file)).size !== item.bytes) throw new Error(`${role} file size does not match its manifest.`);
  const digest = createHash('sha256').update(await readFile(file)).digest('hex');
  if (digest !== item.sha256) throw new Error(`${role} SHA256 does not match its manifest.`);
}
const license = manifest.license;
if (!license || path.basename(license.filename) !== license.filename) throw new Error('The upstream model license is missing.');
const licenseHash = createHash('sha256').update(await readFile(path.join(assets, license.filename))).digest('hex');
if (licenseHash !== license.sha256) throw new Error('Model license SHA256 does not match its manifest.');
console.log('Verified the selected v1 model, vocabulary, and license assets.');
