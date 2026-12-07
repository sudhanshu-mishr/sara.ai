import { useEffect, useRef, useState } from 'react';
import { Icon, SaraMark } from './Icon';

const BARS = Array.from({ length: 39 }, (_, i) => 8 + Math.round(72 * Math.abs(Math.sin(i * .49) * Math.cos(i * .13 + .3))));
const STEPS = [
  { number: '01', title: 'It starts with your voice.', caption: 'Capture', detail: 'Record a thought or upload a short clip. Audio is decoded in your browser.' },
  { number: '02', title: 'Find the words in the signal.', caption: 'Recognize', detail: 'The local speech model recognizes the audio. Hindi and English can share a sentence.' },
  { number: '03', title: 'Your language. Your alphabet.', caption: 'Romanize', detail: 'Hindi script becomes Roman Hinglish. Review the result against the original transcription.' },
] as const;

function SignalBars({ className = '' }: { className?: string }) {
  return <div className={'signal-bars ' + className} aria-hidden="true">{BARS.map((height, i) =>
    <i key={i} style={{ height: height + '%', animationDelay: (-i * .071) + 's' }} />
  )}</div>;
}

export function MotionControl() {
  const [paused, setPaused] = useState(() => {
    try { return localStorage.getItem('sara-motion-paused') === 'true'; } catch { return false; }
  });
  const [reduced, setReduced] = useState(() => window.matchMedia('(prefers-reduced-motion: reduce)').matches);
  useEffect(() => {
    const media = window.matchMedia('(prefers-reduced-motion: reduce)');
    const change = () => setReduced(media.matches);
    media.addEventListener('change', change);
    return () => media.removeEventListener('change', change);
  }, []);
  useEffect(() => {
    const root = document.documentElement;
    root.classList.toggle('sara-motion-paused', paused || reduced);
    try { localStorage.setItem('sara-motion-paused', String(paused)); } catch { /* optional */ }
    return () => root.classList.remove('sara-motion-paused');
  }, [paused, reduced]);
  useEffect(() => {
    if (!('IntersectionObserver' in window)) return;
    const visible = new IntersectionObserver(entries => {
      for (const entry of entries) {
        entry.target.classList.toggle('signal-in-view', entry.isIntersecting);
        if (entry.isIntersecting) entry.target.classList.add('signal-seen');
      }
    }, { rootMargin: '40px' });
    document.querySelectorAll('.signal-visual, .signal-journey, .how-it-works, .principles > div, .examples-row').forEach(el => visible.observe(el));
    return () => visible.disconnect();
  }, []);
  return <button type="button" className="motion-toggle" aria-pressed={paused || reduced} disabled={reduced} onClick={() => setPaused(p => !p)} title={reduced ? 'Your device prefers reduced motion' : paused ? 'Enable animations' : 'Pause animations'} aria-label={reduced ? 'Reduced motion enabled' : paused ? 'Enable animations' : 'Pause animations'}>
    <span aria-hidden="true">{paused || reduced ? '▶' : 'Ⅱ'}</span><span className="motion-label">Motion</span>
  </button>;
}

export function SignalHero() {
  return <section className="hero signal-hero" aria-labelledby="studio-heading">
    <div className="signal-copy">
      <div className="eyebrow hero-eyebrow"><span className="short-line" /> SARA / SPEECH LAB <span className="signal-version">01</span></div>
      <h1 id="studio-heading"><span>Human voice.</span><br /><em>Native rhythm.</em></h1>
      <p className="signal-intro">Hindi, English, and everything in between. Turn the way you actually speak into Roman Hinglish, right on your device.</p>
      <div className="signal-hero-actions"><a className="hero-cta" href="#workspace">Open the studio <Icon name="arrow" size={17} /></a><span className="hero-local"><span className="tiny-dot" /> Runs locally</span></div>
    </div>
    <div className="signal-visual" aria-label="Illustration of sound becoming Roman Hinglish">
      <div className="visual-grid" aria-hidden="true" />
      <div className="visual-meta"><span><span className="tiny-dot" /> SIGNAL / 01</span><span>ILLUSTRATION</span></div>
      <div className="signal-orbit" aria-hidden="true">
        <div className="orbit orbit-outer" /><div className="orbit orbit-middle" /><div className="orbit orbit-inner" />
        <div className="signal-core"><SaraMark /></div>
        <span className="orbit-label orbit-a">VOICE</span><span className="orbit-label orbit-b">TEXT</span>
      </div>
      <SignalBars />
      <div className="signal-caption"><span lang="hi">कोई बात नहीं भाई</span><Icon name="arrow" size={16}/><strong lang="hi-Latn">Koi baat nahi bhai.</strong></div>
    </div>
  </section>;
}

export function SignalJourney() {
  const root = useRef<HTMLElement>(null);
  const [step, setStep] = useState(0);
  const manualUntil = useRef(0);
  useEffect(() => {
    const el = root.current;
    if (!el) return;
    let frame = 0;
    const draw = () => {
      frame = 0;
      if (document.documentElement.classList.contains('sara-motion-paused') || window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
      const rect = el.getBoundingClientRect();
      if (rect.bottom < 0 || rect.top > innerHeight) return;
      const progress = Math.max(0, Math.min(1, (innerHeight * .7 - rect.top) / Math.max(1, rect.height - innerHeight * .2)));
      el.style.setProperty('--journey-progress', String(progress));
      if (performance.now() > manualUntil.current && innerWidth > 760) setStep(Math.min(2, Math.floor(progress * 3)));
    };
    const schedule = () => { if (!frame) frame = requestAnimationFrame(draw); };
    window.addEventListener('scroll', schedule, { passive: true });
    window.addEventListener('resize', schedule, { passive: true });
    schedule();
    return () => { cancelAnimationFrame(frame); window.removeEventListener('scroll', schedule); window.removeEventListener('resize', schedule); };
  }, []);
  return <section ref={root} className="signal-journey" aria-labelledby="journey-heading">
    <div className="journey-heading"><span className="eyebrow">THE SIGNAL PATH / 01—03</span><h2 id="journey-heading">From sound<br/>to something <em>human.</em></h2><p>A closer look at what happens inside SARA. This is an illustrated sequence, not a live model trace.</p></div>
    <div className="journey-layout">
      <div className="journey-stage" data-step={step}>
        <div className="visual-grid" aria-hidden="true"/>
        <span className="journey-index">0{step + 1} / 03</span>
        <div className="journey-art" aria-hidden="true">
          <div className="journey-wave"><SignalBars /></div>
          <div className="journey-chip"><i/><i/><i/><i/><SaraMark/></div>
          <div className="journey-words"><span>नमस्ते</span><strong>Namaste.</strong><i/></div>
          <div className="journey-line"/>
        </div>
        <div className="journey-caption"><span>{STEPS[step].caption.toUpperCase()}</span><strong>{STEPS[step].title}</strong><p>{STEPS[step].detail}</p></div>
      </div>
      <div className="journey-steps" aria-label="Explore the three processing stages">
        {STEPS.map((s, i) => <button type="button" className={step === i ? 'journey-step active' : 'journey-step'} aria-pressed={step === i} key={s.number} onClick={() => { manualUntil.current = performance.now() + 8000; setStep(i); }}>
          <span>{s.number}</span><div><strong>{s.caption}</strong><small>{s.detail}</small></div><Icon name="arrow" size={17}/>
        </button>)}
      </div>
    </div>
  </section>;
}
