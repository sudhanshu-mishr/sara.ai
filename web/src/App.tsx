import { useEffect, useRef, useState } from 'react';
import { Icon, SaraMark } from './components/Icon';
import { Waveform } from './components/Waveform';
import { ModelDialog } from './components/ModelDialog';
import { FlooLandingScroll } from './components/ui/floo-landing-scroll';
import { decodeAudio, microphoneError } from './lib/audio';
import { MAX_AUDIO_SECONDS, MAX_TEXT_CHARACTERS, formatDuration, speechReviewNote, repetitionNote, validateAudioFile } from './lib/validation';
import { isSpeechReady, loadSpeech, transcribe } from './speech';
import type { SpeechLanguage, SpeechProgress, SpeechResult } from './speech/types';
import type { ModelMetadata, Progress as RomanProgress, RomanizeMetadata } from './romanizer/types';

type Mode = 'record' | 'upload' | 'text';
type AudioSelection = { file: File; url: string; from: 'recording' | 'upload' };
type StudioResult = { text: string; original: string; kind: 'text' | 'audio'; elapsedMs: number; roman?: RomanizeMetadata; speech?: SpeechResult['metadata']; note?: string | null };
type WorkProgress = { title: string; detail: string; percent?: number; stage: 'download' | 'speech' | 'roman' | 'prepare' };
const EXAMPLES = [
  { title: 'Everyday', text: 'कोई बात नहीं भाई, होता रहता है। दुनिया ऐसी चलती है।' },
  { title: 'College life', text: 'मेरा Python project ready है, बस presentation बाकी है।' },
  { title: 'A quick command', text: 'Wi-Fi connect करो और कमरे की लाइट बंद कर दो।' },
];

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : 'Something interrupted the test. Please try again.';
}
function percentage(completed?: number, total?: number): number | undefined {
  return total && total > 0 && completed !== undefined ? Math.min(100, Math.max(0, (completed / total) * 100)) : undefined;
}
function downloadText(text: string, name: string, type = 'text/plain;charset=utf-8') {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const link = document.createElement('a'); link.href = url; link.download = name; link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export default function App() {
  const [mode, setMode] = useState<Mode>('record');
  const [text, setText] = useState('');
  const [audio, setAudio] = useState<AudioSelection | null>(null);
  const [language, setLanguage] = useState<SpeechLanguage>('hindi');
  const [recording, setRecording] = useState(false);
  const [micStarting, setMicStarting] = useState(false);
  const [stream, setStream] = useState<MediaStream | null>(null);
  const [recordedSeconds, setRecordedSeconds] = useState(0);
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState<WorkProgress | null>(null);
  const [result, setResult] = useState<StudioResult | null>(null);
  const [originalDraft, setOriginalDraft] = useState<string | null>(null);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [copied, setCopied] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [modelOpen, setModelOpen] = useState(false);
  const [speechReady, setSpeechReady] = useState(false);
  const [romanMetadata, setRomanMetadata] = useState<ModelMetadata>();
  const controller = useRef<AbortController | null>(null);
  const recorder = useRef<MediaRecorder | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const recordingStart = useRef(0);
  const audioUrl = useRef<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const textRef = useRef<HTMLTextAreaElement>(null);
  const resultRef = useRef<HTMLElement>(null);
  const mounted = useRef(true);

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false; controller.current?.abort();
      if (recorder.current?.state === 'recording') recorder.current.stop();
      streamRef.current?.getTracks().forEach((track) => track.stop());
      if (audioUrl.current) URL.revokeObjectURL(audioUrl.current);
    };
  }, []);
  useEffect(() => {
    if (!recording) return;
    const timer = window.setInterval(() => {
      const seconds = Math.min(MAX_AUDIO_SECONDS, (performance.now() - recordingStart.current) / 1000);
      setRecordedSeconds(seconds);
      if (seconds >= MAX_AUDIO_SECONDS - 0.3 && recorder.current?.state === 'recording') recorder.current.stop();
    }, 150);
    return () => window.clearInterval(timer);
  }, [recording]);
  useEffect(() => {
    if (!copied) return;
    const timer = window.setTimeout(() => setCopied(false), 2200);
    return () => clearTimeout(timer);
  }, [copied]);

  function resetOutput() { setResult(null); setOriginalDraft(null); setError(''); setNotice(''); setCopied(false); }
  function changeMode(next: Mode) { if (!busy && !recording && !micStarting) { setMode(next); resetOutput(); } }
  function selectAudio(file: File, from: 'recording' | 'upload') {
    try {
      validateAudioFile(file);
      if (audioUrl.current) URL.revokeObjectURL(audioUrl.current);
      const url = URL.createObjectURL(file); audioUrl.current = url;
      setAudio({ file, url, from }); resetOutput();
    } catch (caught) { setError(errorMessage(caught)); }
  }
  function removeAudio() {
    if (audioUrl.current) URL.revokeObjectURL(audioUrl.current);
    audioUrl.current = null; setAudio(null); setRecordedSeconds(0); resetOutput();
    if (inputRef.current) inputRef.current.value = '';
  }
  async function startRecording() {
    resetOutput();
    if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
      setError('Recording is not available in this browser. Try uploading audio, or open this page over HTTPS in a current browser.'); return;
    }
    setMicStarting(true);
    try {
      const microphone = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true }, video: false });
      if (!mounted.current) { microphone.getTracks().forEach((track) => track.stop()); return; }
      streamRef.current = microphone;
      const mimeType = ['audio/webm;codecs=opus', 'audio/mp4', 'audio/ogg;codecs=opus'].find((type) => MediaRecorder.isTypeSupported(type));
      const media = new MediaRecorder(microphone, mimeType ? { mimeType } : undefined);
      recorder.current = media;
      const chunks: BlobPart[] = [];
      let failed = false;
      media.ondataavailable = (event) => { if (event.data.size > 0) chunks.push(event.data); };
      media.onerror = () => { failed = true; if (mounted.current) setError('Recording was interrupted. Please try again.'); microphone.getTracks().forEach((track) => track.stop()); if (mounted.current) { setRecording(false); setStream(null); } };
      media.onstop = () => {
        microphone.getTracks().forEach((track) => track.stop()); streamRef.current = null;
        if (!mounted.current) return;
        setRecording(false); setStream(null);
        if (failed) return;
        const type = media.mimeType || 'audio/webm';
        const extension = type.includes('mp4') ? 'm4a' : type.includes('ogg') ? 'ogg' : 'webm';
        selectAudio(new File(chunks, `My recording.${extension}`, { type }), 'recording');
      };
      removeAudio(); recordingStart.current = performance.now();
      media.start(500); setStream(microphone); setRecording(true); setRecordedSeconds(0);
    } catch (caught) {
      streamRef.current?.getTracks().forEach((track) => track.stop()); streamRef.current = null;
      setError(microphoneError(caught));
    } finally { if (mounted.current) setMicStarting(false); }
  }
  function stopRecording() { if (recorder.current?.state === 'recording') recorder.current.stop(); }
  function onSpeechProgress(value: SpeechProgress) {
    if (value.stage === 'ready') setSpeechReady(true);
    setProgress({ title: value.message, detail: value.stage === 'transcribing' ? 'Pretrained speech recognition · everything stays in this tab.' : 'The first download takes longer. Your browser may cache it for next time.', percent: percentage(value.completed, value.total), stage: value.stage === 'transcribing' ? 'speech' : 'download' });
  }
  function onRomanProgress(value: RomanProgress) {
    const titles = { downloading: 'Downloading the Roman model…', loading: 'Opening the Roman model…', transliterating: 'Writing your Roman Hinglish…', ready: 'Roman model ready.' };
    setProgress({ title: titles[value.stage], detail: value.stage === 'transliterating' ? 'Keeping your English words, numbers, and punctuation intact.' : 'The trained model runs here, on your device.', percent: percentage(value.completed, value.total), stage: value.stage === 'transliterating' ? 'roman' : 'download' });
  }
  async function runTest() {
    if (busy || recording || micStarting || (mode === 'text' ? !text.trim() : !audio)) return;
    const abort = new AbortController(); controller.current = abort;
    setBusy(true); resetOutput();
    const started = performance.now();
    try {
      let original = text;
      let speech: SpeechResult['metadata'] | undefined;
      if (mode !== 'text' && audio) {
        setProgress({ title: 'Preparing your recording…', detail: 'Decoding audio locally, without uploading it.', stage: 'prepare' });
        const decoded = await decodeAudio(audio.file, abort.signal);
        const recognized = await transcribe(decoded.samples, { signal: abort.signal, language, onProgress: onSpeechProgress });
        original = recognized.text; speech = recognized.metadata; setSpeechReady(true); setOriginalDraft(original);
      }
      abort.signal.throwIfAborted();
      if (speech?.outputFormat === 'roman') {
        if (/\p{Script=Devanagari}/u.test(original)) throw new Error('The Swift model returned unexpected native script. Review the original transcript.');
        setResult({ text: original, original, kind: 'audio', speech, elapsedMs: performance.now() - started, note: repetitionNote(original) });
        setNotice('Your result is ready. Review it below.');
        window.setTimeout(() => resultRef.current?.focus({ preventScroll: true }), 0);
        return;
      }
      setProgress({ title: 'Making your words Roman…', detail: 'Loading the trained spelling model only when needed.', stage: 'roman' });
      const engine = await import('./romanizer');
      const converted = await engine.romanize(original, { signal: abort.signal, onProgress: onRomanProgress });
      abort.signal.throwIfAborted();
      setRomanMetadata(converted.metadata);
      setResult({ text: converted.text, original, kind: speech ? 'audio' : 'text', speech, roman: converted.metadata, elapsedMs: performance.now() - started, note: speech ? speechReviewNote(original, speech.language) : null });
      setNotice('Your result is ready. Review it below.');
      window.setTimeout(() => resultRef.current?.focus({ preventScroll: true }), 0);
    } catch (caught) {
      if (caught instanceof DOMException && caught.name === 'AbortError') setNotice('Canceled. Your input is still here when you are ready.');
      else setError(errorMessage(caught));
    } finally {
      setBusy(false); setProgress(null); controller.current = null;
      setSpeechReady(isSpeechReady(language));
      try {
        const engine = await import('./romanizer');
        setRomanMetadata(engine.getModelStatus().metadata);
      } catch { setRomanMetadata(undefined); }
    }
  }
  async function preloadModels() {
    if (busy || recording || micStarting) return;
    const abort = new AbortController(); controller.current = abort;
    setBusy(true); setError(''); setNotice('');
    try {
      const engine = await import('./romanizer');
      setRomanMetadata(await engine.loadModel({ signal: abort.signal, onProgress: onRomanProgress }));
      await loadSpeech({ signal: abort.signal, language, onProgress: onSpeechProgress });
      setSpeechReady(true); setNotice('Both models are ready. Try some text or a short recording.');
    } catch (caught) {
      if (caught instanceof DOMException && caught.name === 'AbortError') setNotice('Model loading canceled. You can try again whenever you like.');
      else setError(errorMessage(caught));
    } finally { setBusy(false); setProgress(null); controller.current = null; setSpeechReady(isSpeechReady(language)); }
  }
  async function copyResult() {
    if (!result) return;
    try { await navigator.clipboard.writeText(result.text); setCopied(true); setNotice('Roman Hinglish copied to clipboard.'); }
    catch { setNotice('Clipboard access is unavailable. Select the text or use Download instead.'); }
  }
  function tryExample(value: string) { setMode('text'); setText(value); resetOutput(); window.setTimeout(() => textRef.current?.focus(), 0); }
  const canRun = !busy && !recording && !micStarting && (mode === 'text' ? Boolean(text.trim()) : Boolean(audio));
  const locked = busy || recording || micStarting;
  const anyReady = speechReady || Boolean(romanMetadata);

  return <div className="app-shell sara-editorial" id="top">
    <a className="skip-link" href="#workspace">Skip to testing studio</a>
    <header className="editorial-nav">
      <a className="editorial-brand" href="#top" aria-label="SARA AI home"><span className="brand-tile"><SaraMark /></span><strong>sara<span>.ai</span></strong></a>
      <nav className="editorial-nav-pills" aria-label="Main navigation">
        <a href="#top" aria-label="Home" title="Home"><Icon name="grid" size={19}/><span>Home</span></a>
        <a href="#workspace" aria-label="Studio" title="Studio"><Icon name="mic" size={18}/><span>Studio</span></a>
        <a href="#how-it-works" aria-label="How it works" title="How it works"><Icon name="help" size={18}/><span>How it works</span></a>
        <button type="button" onClick={() => setModelOpen(true)} aria-label="Model details" title="Model details"><Icon name="sliders" size={18}/><span>Models</span></button>
      </nav>
      <div className="editorial-nav-actions"><a className="editorial-open" href="#workspace">Get started <Icon name="arrow" size={15}/></a></div>
    </header>
    <main className="main-content" id="studio">
      <FlooLandingScroll />
      <section className="editorial-studio" aria-labelledby="studio-heading">
        <div className="editorial-studio-heading">
          <div><p className="editorial-kicker"><span/> THE STUDIO / 01</p><h2 id="studio-heading">Say it.<br/><em>See it.</em></h2><p>Record, upload, or write. SARA turns Hindi and English into readable Roman Hinglish, while keeping the original words beside it.</p></div>
          <div className="editorial-studio-meta"><span className="privacy-pill"><Icon name="shield" size={16}/> Audio &amp; text stay on your device</span><button className="model-status-button" onClick={() => setModelOpen(true)}><span className={`status-dot ${anyReady ? 'loaded' : ''}`}/>{anyReady ? 'Model ready' : 'Models on demand'}<Icon name="chevron" size={14}/></button></div>
        </div>
      <section className="workspace-grid" id="workspace" aria-label="Hinglish testing workspace">
        <section className="studio-panel input-panel" aria-labelledby="input-heading">
          <header className="panel-header"><div className="panel-heading"><span className="step-label">01</span><h2 id="input-heading">Your input</h2></div><span className="panel-tag">Hindi + English</span></header>
          <div className="input-tabs" role="tablist" aria-label="Input type" onKeyDown={(event) => {
            const modes: Mode[] = ['record', 'upload', 'text'];
            const index = modes.indexOf(mode);
            const next = event.key === 'ArrowRight' ? modes[(index + 1) % modes.length] : event.key === 'ArrowLeft' ? modes[(index + modes.length - 1) % modes.length] : event.key === 'Home' ? 'record' : event.key === 'End' ? 'text' : null;
            if (next && !locked) { event.preventDefault(); changeMode(next); document.getElementById(`tab-${next}`)?.focus(); }
          }}>
            {([{ id: 'record', label: 'Record', icon: 'mic' }, { id: 'upload', label: 'Upload', icon: 'upload' }, { id: 'text', label: 'Text', icon: 'type' }] as const).map((tab) => <button key={tab.id} type="button" role="tab" id={`tab-${tab.id}`} tabIndex={mode === tab.id ? 0 : -1} aria-selected={mode === tab.id} aria-controls="input-tab-panel" disabled={locked} onClick={() => changeMode(tab.id)} className={mode === tab.id ? 'selected' : ''}><Icon name={tab.icon} size={17} />{tab.label}</button>)}
          </div>
          <div id="input-tab-panel" role="tabpanel" aria-labelledby={`tab-${mode}`} className={`input-tab-panel mode-${mode}`}>
            {mode === 'text' ? <div className="text-input-wrap"><label className="sr-only" htmlFor="native-text">Hindi or mixed Hindi and English text</label><textarea ref={textRef} id="native-text" value={text} maxLength={MAX_TEXT_CHARACTERS} disabled={busy} onChange={(event) => { setText(event.target.value); resetOutput(); }} placeholder={'जो मन में है, यहाँ लिखो…\n\nYou can mix Hindi and English.'} spellCheck={false} /><div className="text-count"><span>Devanagari + English</span><span>{text.length.toLocaleString()} / {MAX_TEXT_CHARACTERS.toLocaleString()}</span></div></div> : <>
              {mode === 'record' && !audio && <div className={`record-stage ${recording ? 'is-recording' : ''}`}><button className="record-orb" aria-label={recording ? 'Stop recording' : 'Start microphone recording'} disabled={busy || micStarting} onClick={recording ? stopRecording : startRecording}><Icon name={recording ? 'stop' : 'mic'} size={31} /></button><h3>{recording ? 'Go on, we’re listening.' : micStarting ? 'Allow your microphone…' : 'Ready when you are.'}</h3><p>{recording ? 'Speak naturally. Hindi and English are welcome.' : 'A thought, a question, a little everyday Hinglish.'}</p><Waveform stream={stream} /><div className="record-time"><span className={recording ? 'recording-dot' : 'time-dot'} />{formatDuration(recordedSeconds)}<span className="duration-divider">/</span><span>01:00</span></div><button className={`record-action ${recording ? 'stop-action' : ''}`} disabled={busy || micStarting} onClick={recording ? stopRecording : startRecording}>{recording ? 'Stop recording' : micStarting ? 'Waiting for permission…' : 'Start recording'}{!recording && <Icon name="arrow" size={15} />}</button></div>}
              {mode === 'upload' && !audio && <div className={`drop-zone ${dragging ? 'dragging' : ''}`} onDragOver={(event) => { event.preventDefault(); if (!busy) setDragging(true); }} onDragLeave={() => setDragging(false)} onDrop={(event) => { event.preventDefault(); setDragging(false); if (!busy && event.dataTransfer.files[0]) selectAudio(event.dataTransfer.files[0], 'upload'); }}><div className="upload-symbol"><Icon name="upload" size={29} /></div><h3>Bring a little conversation.</h3><p>Drop an audio file here, or choose one<br />from your device.</p><button className="secondary-button" onClick={() => inputRef.current?.click()} disabled={busy}>Choose audio <Icon name="arrow" size={15} /></button><span className="file-limits">WAV, MP3, M4A & more · up to 60 seconds · 25 MB</span></div>}
              {audio && <div className="selected-audio"><div className="selected-file-heading"><span className="audio-file-icon"><Icon name="headphones" size={26} /></span><div><span className="eyebrow">{audio.from === 'recording' ? 'YOUR RECORDING' : 'READY TO TRANSCRIBE'}</span><h3>{audio.file.name}</h3><p>{(audio.file.size / 1024).toFixed(0)} KB · stays on your device</p></div><button className="icon-button" onClick={removeAudio} disabled={busy} aria-label="Remove audio"><Icon name="close" size={18} /></button></div><audio controls src={audio.url} preload="metadata" aria-label="Preview your audio recording" /><div className="audio-ready-note"><Icon name="check" size={17} /><span>Give it a listen, then start your test.</span></div><button className="text-button" onClick={removeAudio} disabled={busy}><Icon name="refresh" size={14} />{mode === 'record' ? 'Record again' : 'Choose another file'}</button></div>}
              <input ref={inputRef} className="sr-only" type="file" accept="audio/*,.wav,.mp3,.m4a,.ogg,.webm,.flac,.aac" aria-label="Choose an audio file" onChange={(event) => { const file = event.target.files?.[0]; if (file) selectAudio(file, 'upload'); }} tabIndex={-1} />
            </>}
          </div>
          <div className="input-bottom"><div className="input-settings">{mode === 'text' ? <span><Icon name="type" size={15} /> Trained Roman model</span> : <><span><Icon name="headphones" size={15} /> {language === 'hindi' ? 'Hinglish Swift' : 'Whisper Base'}</span><label className="language-select"><span className="sr-only">Speech language</span><select value={language} disabled={locked} onChange={(event) => { const next = event.target.value as SpeechLanguage; setLanguage(next); setSpeechReady(isSpeechReady(next)); resetOutput(); }}><option value="hindi">Hinglish / Hindi</option><option value="english">English</option></select><Icon name="chevron" size={12} /></label></>}</div><button className="primary-button run-button" disabled={!canRun} onClick={runTest}><Icon name="spark" size={18} />{busy ? 'Working on your words…' : mode === 'text' ? 'Make it Roman' : 'Transcribe & convert'}{!busy && <Icon name="arrow" size={18} />}</button><p className="download-hint">{mode === 'text' ? 'First use downloads ~15 MB + browser runtime.' : language === 'hindi' ? 'First use downloads ~140 MB + browser runtime.' : 'First use downloads ~95 MB + browser runtime.'} <button onClick={() => setModelOpen(true)}>Details</button></p></div>
        </section>

        <section className={`studio-panel output-panel ${result ? 'has-result' : ''}`} aria-labelledby="output-heading" ref={resultRef} tabIndex={-1}>
          <header className="panel-header"><div className="panel-heading"><span className="step-label">02</span><h2 id="output-heading">Roman Hinglish</h2></div><div className="output-actions"><button className="icon-button" disabled={!result || busy} onClick={copyResult} aria-label={copied ? 'Copied Roman text' : 'Copy Roman text'} title="Copy text"><Icon name={copied ? 'check' : 'copy'} size={17} /></button><button className="icon-button" disabled={!result || busy} onClick={() => result && downloadText(result.text, 'sara-roman-hinglish.txt')} aria-label="Download Roman text" title="Download text"><Icon name="download" size={18} /></button></div></header>
          {result ? <div className="result-content"><div className="result-topline"><span className="result-badge"><Icon name={result.note ? 'warning' : 'check'} size={12} /> {result.note ? 'Review required' : 'Ready to read'}</span><span>{(result.elapsedMs / 1000).toFixed(1)}s total</span></div><div className="roman-output" lang="hi-Latn">{result.text}</div>{result.note && <div className="quality-note"><Icon name="warning" size={16} /><p>{result.note}</p></div>}<details className="original-transcript" open><summary>Original {result.kind === 'audio' ? 'transcript' : 'text'}<Icon name="chevron" size={15} /></summary><p lang="hi">{result.original}</p><button className="text-button" disabled={busy} onClick={() => tryExample(result.original)}>Edit this text & try again <Icon name="arrow" size={13} /></button></details><div className="result-footer"><span><Icon name="laptop" size={14} /> Processed in your browser</span><button className="text-button" onClick={() => downloadText(JSON.stringify(result, null, 2), 'sara-test-result.json', 'application/json')}>Save test details <Icon name="download" size={13} /></button></div></div> : originalDraft && !busy ? <div className="result-content partial-result"><span className="eyebrow">ORIGINAL TRANSCRIPT SAVED</span><h3>Your words are still here.</h3><p className="partial-explanation">Speech recognition finished. The Roman conversion did not finish, but you can copy or edit the original transcript.</p><div className="partial-transcript">{originalDraft}</div><button className="secondary-button" onClick={() => tryExample(originalDraft)}>Use this in Text mode <Icon name="arrow" size={15} /></button><button className="text-button" onClick={() => downloadText(originalDraft, 'sara-original-transcript.txt')}>Download original transcript <Icon name="download" size={14} /></button></div> : <div className="empty-output"><div className={`output-emblem ${busy ? 'is-working' : ''}`}><SaraMark /></div><span className="eyebrow">YOUR WORDS, MADE READABLE</span><h3>{busy ? 'Finding the words…' : 'Your Hinglish,\nin English letters.'}</h3><p>{busy ? 'Your result will appear when the real models finish.' : 'Run a test to see your result here.\nYour original words stay alongside it.'}</p><div className="empty-output-line" /><span className="empty-model-label"><span className="tiny-dot" /> SARA ROMAN MODEL · EXPERIMENTAL</span></div>}
          <div className="output-bottom"><Icon name="shield" size={15} /><span>{result?.kind === 'audio' ? 'Review the transcript — speech models can miss words.' : 'English words and numbers stay as you wrote them.'}</span></div>
        </section>
      </section>

      {busy && progress && <section className="progress-panel" aria-label="Processing status"><div className="progress-spinner" /><div className="progress-text"><strong aria-live="polite">{progress.title}</strong><p>{progress.detail}</p><progress aria-label={progress.title} max={100} value={progress.percent} /></div>{progress.percent !== undefined && <span className="progress-percent">{Math.floor(progress.percent)}%</span>}<button className="secondary-button cancel-button" onClick={() => controller.current?.abort()}>Cancel</button></section>}
      {error && <section className="error-panel" role="alert"><Icon name="warning" size={20} /><div><strong>This test couldn’t finish.</strong><p>{error}</p><span>Your input has been kept. You can try again or switch to Text.</span></div><button className="icon-button" aria-label="Dismiss error" onClick={() => setError('')}><Icon name="close" size={16} /></button></section>}
      <div className="notice" role="status" aria-live="polite">{notice}</div>

      <section className="examples-row" aria-label="Example inputs"><span className="examples-label"><Icon name="spark" size={15} /> Need a starting point?</span>{EXAMPLES.map((example) => <button className="example-chip" key={example.title} onClick={() => tryExample(example.text)} disabled={locked}>{example.title}<Icon name="arrow" size={13} /></button>)}<span className="examples-caption">Examples fill the input. You run the model.</span></section>
      </section>
      <section className="how-it-works" id="how-it-works" aria-labelledby="how-heading"><div className="section-heading"><span className="eyebrow">SIMPLE ON PURPOSE</span><h2 id="how-heading">A familiar voice. A readable result.</h2></div><div className="principles"><div><span className="principle-icon"><Icon name="mic" size={21} /></span><h3>Talk naturally</h3><p>Hindi, English, and the space between. Record a short thought or start with text.</p></div><div><span className="principle-icon"><Icon name="type" size={21} /></span><h3>Keep your words</h3><p>Hindi becomes Roman Hinglish. Existing English, numbers, and links stay intact.</p></div><div><span className="principle-icon"><Icon name="shield" size={21} /></span><h3>Stay in control</h3><p>Processing happens in this tab. Review the original, copy the result, and take it with you.</p></div></div></section>
      <footer className="page-footer"><span><SaraMark /> SARA AI · Built for Hinglish.</span><small className="analytics-note">Page traffic analytics only. Audio and transcripts remain local.</small><button className="text-button" onClick={() => setModelOpen(true)}>About these models <Icon name="external" size={13} /></button></footer>
    </main>
    <ModelDialog open={modelOpen} onClose={() => setModelOpen(false)} onLoad={preloadModels} busy={locked} speechReady={speechReady} language={language} romanMetadata={romanMetadata} />
  </div>;
}
