import { useEffect, useRef } from 'react';
import { Icon } from './Icon';
import { SPEECH_MODEL, ENGLISH_SPEECH_MODEL } from '../speech/types';
import type { SpeechLanguage } from '../speech/types';
import type { ModelMetadata } from '../romanizer/types';

export function ModelDialog({ open, onClose, onLoad, busy, speechReady, language, romanMetadata }: {
  open: boolean; onClose: () => void; onLoad: () => void; busy: boolean;
  speechReady: boolean; language: SpeechLanguage; romanMetadata?: ModelMetadata;
}) {
  const model = language === 'hindi' ? SPEECH_MODEL : ENGLISH_SPEECH_MODEL;
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const dialog = ref.current;
    if (open && dialog && !dialog.open) dialog.showModal();
    if (!open && dialog?.open) dialog.close();
  }, [open]);
  return <dialog ref={ref} className="model-dialog" onClose={onClose} onClick={(event) => { if (event.target === event.currentTarget) onClose(); }} aria-labelledby="model-dialog-title">
    <header className="dialog-header"><div><span className="eyebrow">UNDER THE HOOD</span><h2 id="model-dialog-title">Two models. Your device.</h2></div><button className="icon-button" onClick={onClose} aria-label="Close model details" autoFocus><Icon name="close" /></button></header>
    <p className="dialog-intro">The first run downloads the models it needs. Your text and audio stay in this browser; no inference API is used.</p>
    <section className="model-card"><div className="model-icon"><Icon name="headphones" /></div><div className="model-card-body"><div className="model-title-row"><h3>{model.label}</h3><span className={`mini-status ${speechReady ? 'is-ready' : ''}`}>{speechReady ? 'Loaded' : 'On demand'}</span></div><p>{language === 'hindi' ? 'Specialized speech recognition for Hindi-English code-switching. Produces Roman Hinglish directly.' : 'Pretrained English speech recognition.'}</p><div className="model-tags"><span>~{Math.round(model.approximateBytes / 1e6)} MB download</span><span>CPU · {language === 'hindi' ? 'FP32 + Q8' : '8-bit'}</span><span>{language === 'hindi' ? 'Hindi + English' : 'English'}</span></div><a href={model.source} target="_blank" rel="noreferrer">View speech model <Icon name="external" size={13} /></a></div></section>
    <section className="model-card"><div className="model-icon copper"><Icon name="type" /></div><div className="model-card-body"><div className="model-title-row"><h3>SARA Roman · v1</h3><span className={`mini-status ${romanMetadata ? 'is-ready' : ''}`}>{romanMetadata ? 'Loaded' : 'On demand'}</span></div><p>Our fine-tuned IndicXlit word model, with reviewed spelling and phrase preferences. It writes Hindi in English letters and keeps existing English intact.</p><div className="model-tags"><span>{romanMetadata ? `${(romanMetadata.modelBytes / 1_000_000).toFixed(1)} MB` : '~14.8 MB'} download</span><span>100 training updates</span><span>Experimental</span></div><a href="https://github.com/sudhanshu-mishr/sara.ai/blob/feat/hinglish-stt-training/ROMANIZER_TRAINING.md" target="_blank" rel="noreferrer">View model notes <Icon name="external" size={13} /></a></div></section>
    <div className="model-note"><Icon name="help" size={18} /><p>Speech recognition can miss words, and Roman spellings can vary. Hinglish Swift uses the pinned pretrained checkpoint; the experimental Kaggle adapter is not deployed. These are test results to review, not guaranteed transcripts.</p></div>
    <p className="runtime-note">Roman v1 is deployed here. An additional v2 training trial was evaluated and did not pass its selection check. A shared browser runtime is also downloaded. First use can take a minute or more; later runs may use cached files. Reload the page to release model memory.</p>
    <footer className="dialog-footer"><button className="secondary-button" onClick={onClose}>Back to studio</button><button className="primary-button" disabled={busy || (speechReady && Boolean(romanMetadata))} onClick={() => { onClose(); onLoad(); }}><Icon name="download" size={17} />{speechReady && romanMetadata ? 'Both models loaded' : 'Load both models'}</button></footer>
  </dialog>;
}
