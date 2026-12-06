#!/usr/bin/env node
/** Verify the browser's actual beam/formatter code with pinned ORT Web WASM. */
import fs from 'node:fs/promises';
import path from 'node:path';
import {createRequire} from 'node:module';
import {fileURLToPath} from 'node:url';
import crypto from 'node:crypto';
const repository = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const require = createRequire(path.join(repository, 'web/package.json'));
const ort = require('onnxruntime-web/wasm');
const {build} = require('esbuild');
const output = process.argv[2];
if (!output) throw new Error('Usage: node scripts/export_romanizer_parity.mjs EXPORT_DIRECTORY');
const read = async name => JSON.parse(await fs.readFile(path.join(output,name),'utf8'));
const manifest = await read('manifest.json'), reference = await read('parity_reference.json'), vocabulary = await read('vocabulary.json'), formats = await read('formatter_parity.json');
const compiled = await build({stdin:{contents:`export {decodeBeam} from './web/src/romanizer/beam.ts'; export {planText,finishText} from './web/src/romanizer/formatter.ts';`,resolveDir:repository,loader:'ts'},bundle:true,platform:'node',format:'esm',write:false});
const {decodeBeam,planText,finishText} = await import('data:text/javascript;base64,'+Buffer.from(compiled.outputFiles[0].contents).toString('base64'));
ort.env.wasm.numThreads=1;ort.env.wasm.proxy=false;
const makeInteger=(values,dims)=>new ort.Tensor('int64',BigInt64Array.from(values,n=>BigInt(n)),dims);
const sourceMap=new Map(vocabulary.source_symbols.map((v,i)=>[v,i]));
const receipt={schema:'sara.browser_romanizer_js_parity.v1',runtime:'onnxruntime-web/wasm',runtimeVersion:ort.env.versions.web,nodeVersion:process.version,scope:'Real WASM execution under Node, using browser beam and formatter source; browser Worker delivery checked separately',modelId:manifest.model_id,checkpointSha256:manifest.checkpoint_sha256,precision:manifest.precision,rows:[],formatterRows:[],sourceFilesSha256:{},startedAt:new Date().toISOString()};
for(const name of ['beam.ts','formatter.ts','roman_hinglish_words.json','roman_hinglish_phrases.json'])receipt.sourceFilesSha256[name]=crypto.createHash('sha256').update(await fs.readFile(path.join(repository,'web/src/romanizer',name))).digest('hex');
const started=performance.now();
if(process.argv.includes('--formatter-only')){
 const current=await read('formatter_current_reference.json');
 const results=current.fixtures.map(example=>{
  const plan=planText(example.input);
  const predictions=new Map(plan.unknownWords.map(word=>[word,formats.neural_predictions[word]]));
  const actual=finishText(plan,predictions);
  return {...example,actual,exact:actual===example.expected,neuralUniqueWords:plan.unknownWords.length};
 });
 const check={schema:'sara.browser_formatter_preferences_parity.v1',scope:'Formatting-only comparison against current Python formatter; no new neural predictions or heldout examples',neuralInferenceRun:false,pythonModuleSha256:current.python_module_sha256,sourceFilesSha256:receipt.sourceFilesSha256,rows:results,passed:results.every(r=>r.exact)};
 await fs.writeFile(path.join(output,'formatter_preferences_parity.json'),JSON.stringify(check,null,2)+'\n');
 if(check.passed){
  manifest.export_parity.formatter_verified=true;
  manifest.export_parity.formatter_parity_sha256=crypto.createHash('sha256').update(await fs.readFile(path.join(output,'formatter_preferences_parity.json'))).digest('hex');
  await fs.writeFile(path.join(output,'manifest.json'),JSON.stringify(manifest,null,2)+'\n');
 }
 console.log(JSON.stringify({formatterOnly:true,passed:check.passed,count:results.length}));
 process.exit(check.passed?0:1);
}
async function checkPrecision(precision, rows){
 const suffix=precision==='int8'?'.int8.onnx':'.onnx';
 const encoder=await ort.InferenceSession.create(new Uint8Array(await fs.readFile(path.join(output,'encoder'+suffix))),{executionProviders:['wasm']});
 const decoder=await ort.InferenceSession.create(new Uint8Array(await fs.readFile(path.join(output,'decoder'+suffix))),{executionProviders:['wasm']});
 const cache=new Map();
 const predict=async word=>{
  if(cache.has(word))return cache.get(word);
  const source=[vocabulary.source_hindi_id,...[...word.normalize('NFC')].map(c=>{if(!sourceMap.has(c))throw new Error('Unknown test character');return sourceMap.get(c);}),vocabulary.source_eos_id];
  const input=makeInteger(source,[1,source.length]);
  const encoded=await encoder.run({source_tokens:input});input.dispose();
  const memory=encoded.encoder_memory, data=memory.data;
  let firstLogits;
  const result=await decodeBeam(async prefixes=>{
   const batch=prefixes.length;
   const copies=new Float32Array(data.length*batch);for(let n=0;n<batch;n++)copies.set(data,n*data.length);
   const tokens=makeInteger(prefixes.flat(),[batch,prefixes[0].length]);
   const mem=new ort.Tensor('float32',copies,[batch,source.length,memory.dims[2]]);
   const mask=new ort.Tensor('bool',new Uint8Array(batch*source.length),[batch,source.length]);
   const raw=await decoder.run({previous_tokens:tokens,encoder_memory:mem,source_padding_mask:mask});
   const logits=Float32Array.from(raw.logits.data);
   if(firstLogits===undefined)firstLogits=Array.from(logits);
   tokens.dispose();mem.dispose();mask.dispose();raw.logits.dispose();
   return logits;
  },vocabulary.target_symbols,{beam:4,maxLength:200,pad:vocabulary.target_pad_id,eos:vocabulary.target_eos_id,minLength:1});
  memory.dispose();
  const record={...result,firstLogits};cache.set(word,record);return record;
 };
 for(const expected of rows){
  const result=await predict(expected.native);
  const errors=result.firstLogits.map((v,i)=>Math.abs(v-expected.first_step_logits[i]));
  const row={native:expected.native,precision,expected:expected.fairseq_beam4,prediction:result.text,exactOutput:result.text===expected.fairseq_beam4,firstStepMaxAbsLogitError:Math.max(...errors),naturalEos:result.naturalEos,steps:result.steps};
  receipt.rows.push(row);console.log(JSON.stringify(row));
 }
 if(precision===manifest.precision){
  for(const example of formats.fixtures){
   const plan=planText(example.input), predictions=new Map();
   for(const word of plan.unknownWords)predictions.set(word,(await predict(word)).text);
   const converted=finishText(plan,predictions);
   receipt.formatterRows.push({input:example.input,expected:example.expected,actual:converted,exact:converted===example.expected,neuralUniqueWords:plan.unknownWords.length,preferenceWords:plan.preferenceWords,protectedSpans:plan.protectedSpans});
  }
 }
 await encoder.release();await decoder.release();
}
await checkPrecision('fp32',reference.rows);
if(manifest.precision==='int8')await checkPrecision('int8',reference.rows);
receipt.fp32Passed=receipt.rows.filter(r=>r.precision==='fp32').every(r=>r.exactOutput&&r.naturalEos&&r.firstStepMaxAbsLogitError<0.001);
receipt.selectedOutputPassed=receipt.rows.filter(r=>r.precision===manifest.precision).every(r=>r.exactOutput&&r.naturalEos);
receipt.formatterPassed=receipt.formatterRows.every(r=>r.exact);
receipt.passed=receipt.fp32Passed&&receipt.selectedOutputPassed&&receipt.formatterPassed;
receipt.elapsedSeconds=(performance.now()-started)/1000;
await fs.writeFile(path.join(output,'javascript_parity.json'),JSON.stringify(receipt,null,2)+'\n');
if(receipt.passed){
 manifest.export_parity.javascript_verified=true;
 manifest.export_parity.javascript_scope=receipt.scope;
 manifest.export_parity.javascript_parity_sha256=crypto.createHash('sha256').update(await fs.readFile(path.join(output,'javascript_parity.json'))).digest('hex');
 await fs.writeFile(path.join(output,'manifest.json'),JSON.stringify(manifest,null,2)+'\n');
}
console.log(JSON.stringify({passed:receipt.passed,fp32Passed:receipt.fp32Passed,selectedOutputPassed:receipt.selectedOutputPassed,formatterPassed:receipt.formatterPassed,elapsedSeconds:receipt.elapsedSeconds}));
if(!receipt.passed)process.exitCode=1;
