#!/usr/bin/env python3
"""Export a trusted IndicXlit style checkpoint as stateless browser ONNX graphs.

Run in the documented Fairseq/PyTorch 1.13 environment with onnx==1.16.2 and
onnxruntime==1.18.1. Loading pickle checkpoints is allowed only after the supplied
SHA-256 matches. This copies learned projections without changing the checkpoint.
The fixed parity words are engineering probes, not a spelling-quality evaluation.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import shutil
import json
from pathlib import Path
import sys
import time
import unicodedata

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training.train_romanizer_indicxlit import WordModel
from fairseq.modules.sinusoidal_positional_embedding import SinusoidalPositionalEmbedding

PARITY_WORDS = ['नमस्ते', 'कंप्यूटर', 'फ़ैज़', 'पुस्तकालय', 'छतरी', 'असंभव', 'गणेश', 'बैठक']
FORMAT_FIXTURES = [
    'कोई बात नहीं भाई, होता रहता है',
    'दुनिया ऐसी चलती है, दुनिया में डिक्टेशन पर रखा है',
    'थैंक\tयू। यू\nआर फ़ाइल  सेव\tकरो!',
    'WhatsApp Instagram C++ abcथैंक यू थैंक यूxyz',
    'https://example.com/दुनिया?q=मैं me+दुनिया@example.com १२३।',
    'नमस्ते, कंप्यूटर और पुस्तकालय!\r\n छतरी फ़ैज़ बैठक।',
    'थैं\u200dक यू, फ़ा\u200cइल सेव करो।',
]


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True)+'\n', encoding='utf8')


class Attention(nn.Module):
    def __init__(self, old, causal=False):
        super().__init__()
        if old.bias_k is not None or old.bias_v is not None or old.add_zero_attn:
            raise ValueError('Unsupported attention additions; refusing approximate export')
        self.q_proj, self.k_proj, self.v_proj, self.out_proj = old.q_proj, old.k_proj, old.v_proj, old.out_proj
        self.heads, self.head_dim, self.scaling = old.num_heads, old.head_dim, old.scaling
        self.causal = causal

    def forward(self, query, key, padding):
        b,t,_=query.shape
        s=key.shape[1]
        q=self.q_proj(query).reshape(b,t,self.heads,self.head_dim).transpose(1,2)*self.scaling
        k=self.k_proj(key).reshape(b,s,self.heads,self.head_dim).transpose(1,2)
        v=self.v_proj(key).reshape(b,s,self.heads,self.head_dim).transpose(1,2)
        scores=torch.matmul(q,k.transpose(-2,-1))
        scores=scores.masked_fill(padding[:,None,None,:], float('-inf'))
        if self.causal:
            positions=torch.arange(t,device=query.device)
            mask=positions[None,:]>positions[:,None]
            scores=scores.masked_fill(mask[None,None,:,:],float('-inf'))
        weights=F.softmax(scores,dim=-1)
        x=torch.matmul(weights,v).transpose(1,2).reshape(b,t,self.heads*self.head_dim)
        return self.out_proj(x)


class EncoderLayer(nn.Module):
    def __init__(self, old):
        super().__init__()
        self.attention=Attention(old.self_attn)
        self.self_norm,self.final_norm=old.self_attn_layer_norm,old.final_layer_norm
        self.fc1,self.fc2=old.fc1,old.fc2
        self.activation=old.activation_fn
        self.pre=old.normalize_before
    def forward(self,x,mask):
        residual=x
        x=self.self_norm(x) if self.pre else x
        x=residual+self.attention(x,x,mask)
        if not self.pre:x=self.self_norm(x)
        residual=x
        x=self.final_norm(x) if self.pre else x
        x=residual+self.fc2(self.activation(self.fc1(x)))
        return x if self.pre else self.final_norm(x)


class DecoderLayer(nn.Module):
    def __init__(self,old):
        super().__init__()
        if old.cross_self_attention or any(getattr(old,k,None) is not None for k in ('c_attn','attn_ln','ffn_layernorm','w_resid')):
            raise ValueError('Unsupported decoder extension; refusing approximate export')
        self.self_attention=Attention(old.self_attn,causal=True)
        self.cross_attention=Attention(old.encoder_attn)
        self.self_norm,self.cross_norm,self.final_norm=old.self_attn_layer_norm,old.encoder_attn_layer_norm,old.final_layer_norm
        self.fc1,self.fc2,self.activation=old.fc1,old.fc2,old.activation_fn
        self.pre=old.normalize_before
    def forward(self,x,memory,self_mask,source_mask):
        residual=x
        x=self.self_norm(x) if self.pre else x
        x=residual+self.self_attention(x,x,self_mask)
        if not self.pre:x=self.self_norm(x)
        residual=x
        x=self.cross_norm(x) if self.pre else x
        x=residual+self.cross_attention(x,memory,source_mask)
        if not self.pre:x=self.cross_norm(x)
        residual=x
        x=self.final_norm(x) if self.pre else x
        x=residual+self.fc2(self.activation(self.fc1(x)))
        return x if self.pre else self.final_norm(x)


class Embedding(nn.Module):
    def __init__(self,old):
        super().__init__()
        self.tokens=old.embed_tokens
        self.pad,self.scale=old.padding_idx,old.embed_scale
        if not isinstance(old.embed_positions,SinusoidalPositionalEmbedding):
            raise ValueError('Expected official sinusoidal position embeddings')
        self.register_buffer('positions',SinusoidalPositionalEmbedding.get_embedding(old.max_positions()+self.pad+1,old.embed_tokens.embedding_dim,self.pad))
        self.norm=old.layernorm_embedding
    def forward(self,tokens):
        mask=tokens.ne(self.pad).long()
        positions=torch.cumsum(mask,dim=1)*mask+self.pad
        x=self.scale*self.tokens(tokens)+F.embedding(positions,self.positions)
        return self.norm(x) if self.norm is not None else x


class Encoder(nn.Module):
    def __init__(self,old):
        super().__init__()
        self.embedding=Embedding(old)
        self.layers=nn.ModuleList([EncoderLayer(layer) for layer in old.layers])
        self.norm=old.layer_norm
        self.pad=old.padding_idx
    def forward(self,source_tokens):
        mask=source_tokens.eq(self.pad)
        x=self.embedding(source_tokens)*(~mask).unsqueeze(-1).float()
        for layer in self.layers:x=layer(x,mask)
        return self.norm(x) if self.norm is not None else x


class Decoder(nn.Module):
    def __init__(self,old):
        super().__init__()
        if old.project_in_dim is not None or old.project_out_dim is not None or old.adaptive_softmax is not None:
            raise ValueError('Unsupported decoder projection; refusing approximate export')
        self.embedding=Embedding(old)
        self.layers=nn.ModuleList([DecoderLayer(layer) for layer in old.layers])
        self.norm,self.output=old.layer_norm,old.output_projection
        self.pad=old.padding_idx
    def forward(self,previous_tokens,encoder_memory,source_padding_mask):
        x=self.embedding(previous_tokens)
        mask=previous_tokens.eq(self.pad)
        for layer in self.layers:x=layer(x,encoder_memory,mask,source_padding_mask)
        if self.norm is not None:x=self.norm(x)
        return self.output(x[:,-1,:])


def beam_decode(run,source,memory,symbols,beam=4,max_len=200):
    # Fairseq beam-search convention: EOS is also the decoder's first token.
    active=[([2],0.0)]
    finalized=[]
    steps=[]
    for step in range(max_len+1):
        prefixes=np.asarray([row[0] for row in active],dtype=np.int64)
        logits=run(prefixes,np.repeat(memory,len(active),axis=0),np.repeat(source==1,len(active),axis=0))
        steps.append({'tokens':prefixes.tolist(),'logits':logits.tolist()})
        logp=logits-logits.max(axis=1,keepdims=True)
        logp=logp-np.log(np.exp(logp).sum(axis=1,keepdims=True))
        logp[:,1]=-np.inf
        if step<1:logp[:,2]=-np.inf
        if step==max_len:
            eos=logp[:,2].copy();logp[:]=-np.inf;logp[:,2]=eos
        candidates=[]
        for i,(tokens,score) in enumerate(active):
            for token,p in enumerate(logp[i]):
                candidates.append((score+float(p),i,token))
        candidates.sort(key=lambda item:(-item[0],item[1],item[2]))
        candidates=candidates[:2*beam]
        for rank,(score,i,token) in enumerate(candidates):
            if token==2 and rank<beam and len(finalized)<beam:
                finalized.append((score/(step+1),active[i][0][1:]+[2],step<max_len))
        if len(finalized)>=beam or step==max_len:break
        active=[(active[i][0]+[token],score) for score,i,token in candidates if token!=2][:beam]
        if not active:break
    if not finalized:raise RuntimeError('No EOS-terminated hypothesis')
    finalized.sort(key=lambda item:-item[0])
    best=finalized[0]
    text=''.join(symbols[i] for i in best[1] if i!=2)
    return {'prediction':text,'token_ids':best[1],'score':best[0],'natural_eos':best[2]},steps


def session(path):
    config=ort.SessionOptions();config.intra_op_num_threads=1;config.inter_op_num_threads=1
    return ort.InferenceSession(str(path),sess_options=config,providers=['CPUExecutionProvider'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--checkpoint-sha256',required=True)
    p.add_argument('--data-dir',type=Path,required=True)
    p.add_argument('--lang-list',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--model-id',default='sara-indicxlit-roman-style-v1')
    p.add_argument('--quantize',action='store_true')
    a=p.parse_args()
    if digest(a.checkpoint)!=a.checkpoint_sha256:raise ValueError('Checkpoint hash mismatch')
    if a.output_dir.exists() and any(a.output_dir.iterdir()):raise ValueError('Use an empty export directory')
    a.output_dir.mkdir(parents=True,exist_ok=True)
    write_json(a.output_dir/'parity_protocol.json',{'scope':'Engineering parity only; not spelling quality or heldout evaluation','words':PARITY_WORDS,'format_fixtures':FORMAT_FIXTURES,'beam':4,'max_len_b':200,'opset':17,'checkpoint_sha256':a.checkpoint_sha256})
    torch.set_num_threads(2)
    started=time.perf_counter()
    wm=WordModel(a.checkpoint,a.data_dir,a.lang_list,beam=4,batch_size=1)
    wm.model.eval()
    enc,dec=Encoder(wm.model.encoder).eval(),Decoder(wm.model.decoder).eval()
    src=wm.source(PARITY_WORDS[0])[None,:]
    prev=torch.tensor([[wm.tgt.eos(),wm.tgt.index('n'),wm.tgt.index('a')]])
    with torch.no_grad():memory=enc(src)
    common={'opset_version':17,'do_constant_folding':True}
    torch.onnx.export(enc,(src,),a.output_dir/'encoder.onnx',input_names=['source_tokens'],output_names=['encoder_memory'],dynamic_axes={'source_tokens':{0:'batch',1:'source_length'},'encoder_memory':{0:'batch',1:'source_length'}},**common)
    torch.onnx.export(dec,(prev,memory,src.eq(wm.src.pad())),a.output_dir/'decoder.onnx',input_names=['previous_tokens','encoder_memory','source_padding_mask'],output_names=['logits'],dynamic_axes={'previous_tokens':{0:'batch',1:'target_length'},'encoder_memory':{0:'batch',1:'source_length'},'source_padding_mask':{0:'batch',1:'source_length'},'logits':{0:'batch'}},**common)
    for name in ['encoder','decoder']:onnx.checker.check_model(str(a.output_dir/f'{name}.onnx'))
    es,ds=session(a.output_dir/'encoder.onnx'),session(a.output_dir/'decoder.onnx')
    if a.quantize:
        for name in ['encoder','decoder']:
            quantize_dynamic(str(a.output_dir/f'{name}.onnx'),str(a.output_dir/f'{name}.int8.onnx'),weight_type=QuantType.QInt8,per_channel=True,op_types_to_quantize=['MatMul','Gemm'])
        qe,qd=session(a.output_dir/'encoder.int8.onnx'),session(a.output_dir/'decoder.int8.onnx')
    fairseq_predictions=wm.predict(PARITY_WORDS)
    rows=[]
    for word,fs in zip(PARITY_WORDS,fairseq_predictions):
        source=wm.source(word)[None,:]
        with torch.no_grad():
            original_encoder=wm.model.encoder(source,src_lengths=torch.tensor([source.shape[1]]))
            original_memory=original_encoder['encoder_out'][0].transpose(0,1)
            wrapped=enc(source)
        export_memory=es.run(None,{'source_tokens':source.numpy()})[0]
        encoder_errors={'wrapper_vs_fairseq':float((wrapped-original_memory).abs().max()),'onnx_vs_fairseq':float(np.max(np.abs(export_memory-original_memory.numpy())))}
        def original_run(tokens,mem,mask):
            with torch.no_grad():
                value=wm.model.decoder(torch.from_numpy(tokens),encoder_out={'encoder_out':[torch.from_numpy(mem).transpose(0,1)],'encoder_padding_mask':[torch.from_numpy(mask)]})[0][:,-1,:]
            return value.numpy()
        original,trace=beam_decode(original_run,source.numpy(),original_memory.numpy(),wm.tgt.symbols)
        onnx_result,onnx_trace=beam_decode(lambda t,m,p:ds.run(None,{'previous_tokens':t,'encoder_memory':m,'source_padding_mask':p})[0],source.numpy(),export_memory,wm.tgt.symbols)
        logit_max=0.0
        for step in trace:
            tokens=np.asarray(step['tokens'],dtype=np.int64)
            n=tokens.shape[0]
            out=ds.run(None,{'previous_tokens':tokens,'encoder_memory':np.repeat(export_memory,n,axis=0),'source_padding_mask':np.repeat(source.numpy()==1,n,axis=0)})[0]
            logit_max=max(logit_max,float(np.max(np.abs(out-np.asarray(step['logits'])))))
        row={'native':word,'source_tokens':source.tolist()[0],'fairseq_beam4':fs['prediction'],'pytorch_stateless':original,'onnx_fp32':onnx_result,'encoder_max_abs_error':encoder_errors,'decoder_max_abs_error':logit_max,'first_step_logits':trace[0]['logits'][0]}
        if a.quantize:
            qmem=qe.run(None,{'source_tokens':source.numpy()})[0]
            quantized,_=beam_decode(lambda t,m,p:qd.run(None,{'previous_tokens':t,'encoder_memory':m,'source_padding_mask':p})[0],source.numpy(),qmem,wm.tgt.symbols)
            row['onnx_int8']=quantized
        rows.append(row)
        print(json.dumps({k:row[k] for k in ('native','fairseq_beam4','pytorch_stateless','onnx_fp32','decoder_max_abs_error')},ensure_ascii=False),flush=True)
    fp32_pass=all(r['fairseq_beam4']==r['pytorch_stateless']['prediction']==r['onnx_fp32']['prediction'] and r['decoder_max_abs_error']<0.001 and max(r['encoder_max_abs_error'].values())<0.001 for r in rows)
    int8_pass=a.quantize and all(r['onnx_int8']['prediction']==r['fairseq_beam4'] and r['onnx_int8']['natural_eos'] for r in rows)
    selected='int8' if int8_pass else 'fp32'
    write_json(a.output_dir/'parity_reference.json',{'fp32_pass':fp32_pass,'int8_exact_output_pass':bool(int8_pass),'selected_precision':selected,'rows':rows,'elapsed_seconds':time.perf_counter()-started})
    if not fp32_pass:raise RuntimeError('FP32 export parity failed; models must not ship')
    root=Path(__file__).resolve().parents[1]
    for name in ('roman_hinglish_words.json','roman_hinglish_phrases.json'):
        if digest(root/'stt'/name)!=digest(root/'web/src/romanizer'/name):
            raise ValueError('Sync the browser formatter asset from stt before exporting: '+name)
    from stt.romanize import romanize_text
    fixtures=[]
    # Decode only unknown words needed by the fixed text-preservation probes.
    cache={}
    def fallback(word):
        if word not in cache:cache[word]=wm.predict([word])[0]['prediction']
        return cache[word]
    for text in FORMAT_FIXTURES:fixtures.append({'input':text,'expected':romanize_text(text,word_fallback=fallback)})
    write_json(a.output_dir/'formatter_parity.json',{'fixtures':fixtures,'neural_predictions':cache})
    vocab={'source_symbols':wm.src.symbols,'target_symbols':wm.tgt.symbols,'source_hindi_id':wm.src.index('__hi__'),'source_pad_id':wm.src.pad(),'source_eos_id':wm.src.eos(),'source_unk_id':wm.src.unk(),'target_pad_id':wm.tgt.pad(),'target_eos_id':wm.tgt.eos(),'target_bos_id':wm.tgt.bos(),'target_unk_id':wm.tgt.unk()}
    write_json(a.output_dir/'vocabulary.json',vocab)
    files={}
    suffix='.int8.onnx' if selected=='int8' else '.onnx'
    for name in ['encoder','decoder']:
        path=a.output_dir/(name+suffix)
        files[name]={'filename':path.name,'sha256':digest(path),'bytes':path.stat().st_size}
    files['vocabulary']={'filename':'vocabulary.json','sha256':digest(a.output_dir/'vocabulary.json'),'bytes':(a.output_dir/'vocabulary.json').stat().st_size}
    manifest={'schema':'sara.browser_romanizer.v1','model_id':a.model_id,'checkpoint_sha256':a.checkpoint_sha256,'base_model':'AI4Bharat IndicXlit Indic-to-Roman','upstream_checkpoint_sha256':'45ffecef88d990ae12f915939b91267a3fc8f69f26331baa59f7932005976f28','precision':selected,'opset':17,'runtime':'onnxruntime-web','runtime_version':'1.22.0-dev.20250409-89f8206ba4','files':files,'generation':{'beam':4,'min_len':1,'max_len_b':200,'length_penalty':1.0,'max_source_positions':1024,'cache':'disabled; full-prefix stateless decoder'},'formatter_assets_sha256':{p.name:digest(p) for p in [root/'stt/roman_hinglish_words.json',root/'stt/roman_hinglish_phrases.json']},'export_parity':{'scope':'Eight predeclared engineering probes, not recognition or style accuracy','fp32_pass':fp32_pass,'int8_exact_output_pass':bool(int8_pass),'javascript_verified':False},'limitations':['Word transliteration only; not audio recognition or translation.','Spelling alternatives and proper names can be wrong.','Client performs real neural inference; configured preferences take priority.']}
    license_source=root/'web/src/romanizer/LICENSE.IndicXlit.txt'
    shutil.copyfile(license_source,a.output_dir/'LICENSE.IndicXlit.txt')
    manifest['license']={'spdx':'MIT','filename':'LICENSE.IndicXlit.txt','sha256':digest(license_source),'source':'https://github.com/AI4Bharat/IndicXlit/blob/master/LICENSE'}
    manifest['formatter']={'word_preference_entries':len(json.loads((root/'stt/roman_hinglish_words.json').read_text())), 'phrase_rules':len(json.loads((root/'stt/roman_hinglish_phrases.json').read_text()))}
    manifest['upstream_release']='https://github.com/AI4Bharat/IndicXlit/releases/tag/v1.0'
    manifest['original_learned_parameter_count']=sum(p.numel() for name,p in wm.model.named_parameters() if name in set(wm.original_keys))
    manifest['export_packages']={name:importlib.metadata.version(name) for name in ('torch','fairseq','numpy','onnx','onnxruntime')}
    manifest['export_script_sha256']=digest(Path(__file__))
    manifest['checkpoint_unchanged_after_export']=digest(a.checkpoint)==a.checkpoint_sha256
    if not manifest['checkpoint_unchanged_after_export']:raise RuntimeError('Source checkpoint changed during export')
    write_json(a.output_dir/'manifest.json',manifest)
    print(json.dumps({'complete':True,'selected_precision':selected,'output_dir':str(a.output_dir),'seconds':time.perf_counter()-started}),flush=True)

if __name__=='__main__':main()
