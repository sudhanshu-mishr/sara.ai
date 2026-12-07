#!/usr/bin/env node
/** Focused preservation contracts for the browser port, without neural inference. */
import test from 'node:test';
import assert from 'node:assert/strict';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {createRequire} from 'node:module';
const root=path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const require=createRequire(path.join(root,'web/package.json'));
const {build}=require('esbuild');
const bundled=await build({stdin:{contents:"export * from './web/src/romanizer/formatter.ts';",resolveDir:root,loader:'ts'},bundle:true,platform:'node',format:'esm',write:false});
const {planText,finishText}=await import('data:text/javascript;base64,'+Buffer.from(bundled.outputFiles[0].contents).toString('base64'));
const format=(text,predictions=new Map())=>finishText(planText(text),predictions);
test('explicit user spellings keep precedence over the neural path',()=>{
 const first=planText('कोई बात नहीं भाई, होता रहता है');
 assert.deepEqual(first.unknownWords,[]);
 assert.equal(finishText(first,new Map()),'koi baat nahi bhai, hota rehta hai');
 assert.equal(format('दुनिया ऐसी चलती है, दुनिया में डिक्टेशन पर रखा है'),'duniya aisi chalti hai, duniya mei dictation par rakha hai');
});
test('phrases preserve separators, canonical nukta/joiners, and identifier boundaries',()=>{
 assert.equal(format('थैं\u200dक\tयू। फ़ा\u200cइल\nसेव  करो!'),'thank\tyou. file\nsave  karo!');
 const plan=planText('abcथैंक यूxyz');
 assert.equal(plan.phraseMatches,0);
 assert.equal(finishText(plan,new Map(plan.unknownWords.map(x=>[x,'Unknown']))),'abcUnknown Unknownxyz');
});
test('URLs, emails, Latin casing, punctuation, numbers and original spacing survive',()=>{
 const original='WhatsApp Instagram C++ CH aa dd tt ₹ 😀\r\nhttps://example.com/दुनिया?q=मैं me+दुनिया@example.com';
 assert.equal(format(original),original);
 assert.equal(format('१२३। दुनिया'),'123. duniya');
 assert.equal(format('https://example.com/दुनिया\u0085थैंक\u001cयू'),'https://example.com/दुनिया\u0085thank\u001cyou');
});
test('unknown neural results must be a complete safe ASCII word',()=>{
 const plan=planText('क़िला');
 assert.equal(plan.unknownWords.length,1);
 for(const result of ['', 'two words', 'किला', 'qilaa\n', 'qilaa!', '123'])assert.throws(()=>finishText(plan,new Map([[plan.unknownWords[0],result]])));
 assert.equal(finishText(plan,new Map([[plan.unknownWords[0],'QiLaa']])),'QiLaa');
});
