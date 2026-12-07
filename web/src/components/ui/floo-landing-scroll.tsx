import { useEffect, useRef, useState } from 'react';
import { Icon, SaraMark } from '../Icon';
import type { IconName } from '../Icon';

const CHAPTERS: { label: string; subtitle: string; icon: IconName; heading: string; copy: string; sample: string }[] = [
  { label: 'Speak', subtitle: 'Record or upload', icon: 'mic', heading: 'Start with your voice.', copy: 'No need to switch languages mid-sentence. Bring a short recording, or use your microphone in the studio.', sample: 'A thought, a question, a little Hinglish.' },
  { label: 'Recognize', subtitle: 'Hindi + English', icon: 'headphones', heading: 'Find the words.', copy: 'The speech recognizer works in your browser. Review its original transcript before relying on it.', sample: 'कोई बात नहीं भाई, होता रहता है।' },
  { label: 'Romanize', subtitle: 'English letters', icon: 'type', heading: 'Keep the rhythm.', copy: 'Hindi words become Roman Hinglish. Existing English words, numbers and punctuation stay intact.', sample: 'Koi baat nahi bhai, hota rehta hai.' }
];
const BARS = Array.from({ length: 42 }, (_, i) => 9 + Math.abs(Math.sin(i * .61) * Math.cos(i * .17 + .4)) * 80);
const clamp = (n: number) => Math.max(0, Math.min(1, n));
const phase = (s: number, a: number, b: number) => clamp((s - a) / (b - a));
const ease = (n: number) => n < .5 ? 4 * n ** 3 : 1 - (-2 * n + 2) ** 3 / 2;

function Wave({ className = '' }: { className?: string }) {
  return <div className={'editorial-wave ' + className} aria-hidden="true">{BARS.map((h, i) => <i key={i} style={{ height: h + '%', animationDelay: (-i * .08) + 's' }}/>)}</div>;
}
function Landscape({ kind }: { kind: 'sky' | 'rock' }) {
  return <div className={'editorial-landscape landscape-' + kind} aria-hidden="true">
    <svg className="landscape-fallback" viewBox="0 0 1200 750" preserveAspectRatio="xMidYMid slice" aria-hidden="true">
      <defs>
        <linearGradient id={'land-sky-' + kind} x2=".12" y2="1"><stop stopColor="#a4c7db"/><stop offset=".58" stopColor="#dce9e4"/><stop offset="1" stopColor="#f1e7bc"/></linearGradient>
        <linearGradient id={'land-hill-' + kind} x2=".4" y2="1"><stop stopColor="#a1ac7a"/><stop offset="1" stopColor="#526445"/></linearGradient>
        <linearGradient id={'land-front-' + kind} x2=".2" y2="1"><stop stopColor="#849461"/><stop offset="1" stopColor="#30472e"/></linearGradient>
        <radialGradient id={'land-light-' + kind}><stop stopColor="#fffcdf" stopOpacity=".9"/><stop offset="1" stopColor="#fff8cf" stopOpacity="0"/></radialGradient>
      </defs>
      <rect width="1200" height="750" fill={'url(#land-sky-' + kind + ')'}/>
      <ellipse cx="885" cy="205" rx="410" ry="250" fill={'url(#land-light-' + kind + ')'}/>
      <g fill="#fff" opacity=".30"><ellipse cx="150" cy="165" rx="205" ry="24"/><ellipse cx="905" cy="115" rx="260" ry="21"/><ellipse cx="760" cy="247" rx="140" ry="12"/></g>
      <path d="M0 490 145 340 224 419 385 305 520 417 665 337 815 458 965 319 1200 467V750H0Z" fill="#aebdc0" opacity=".68"/>
      <path d="M0 524Q100 432 255 474T530 495Q694 397 823 449T1200 455V750H0Z" fill={'url(#land-hill-' + kind + ')'}/>
      {kind === 'rock' && <path d="M650 750 695 510 774 390 900 347 990 437 1050 533 1200 576V750Z" fill="#777f70"/>}
      <path d="M0 590Q130 532 284 604T611 597Q820 505 980 575T1200 562V750H0Z" fill={'url(#land-front-' + kind + ')'}/>
      <g stroke="#b9c28a" strokeWidth="1.4" opacity=".55">{Array.from({length:92},(_,i)=>{const x=(i*137)%1200,y=640+(i*43)%125;return <path key={i} d={`M${x} ${y}q-7 -16 -2 -${12+(i%5)*7}m2 ${12+(i%5)*7}q6 -11 12 -17`}/>})}</g>
    </svg>
    <div className="landscape-photo"/>
  </div>;
}
function HeroCard() {
  return <div className="editorial-demo" aria-hidden="true">
    <div className="demo-top"><span className="demo-brand"><span className="brand-tile"><SaraMark/></span><span><b>SARA Studio</b><small>Speech workspace</small></span></span><span className="demo-pill">ILLUSTRATION</span></div>
    <div className="demo-body"><div className="demo-source"><span className="demo-label">01 / Your voice</span><Wave/><div className="demo-record"><span><Icon name="mic" size={16}/></span><b>Hinglish recording</b><small>Example audio</small></div></div>
      <div className="demo-output"><span className="demo-label">02 / Roman Hinglish</span><p className="demo-native">कोई बात नहीं भाई, होता रहता है।</p><span className="demo-output-line"/><p className="demo-roman">Koi baat nahi bhai,<br/>hota rehta hai.</p><span className="demo-done"><Icon name="check" size={12}/> Example transcription</span></div></div>
  </div>;
}
export function FlooLandingScroll() {
  const root = useRef<HTMLElement>(null);
  const stage = useRef<HTMLDivElement>(null);
  const manualUntil = useRef(0);
  const [step, setStep] = useState(0);
  useEffect(() => {
    const el = root.current, frameEl = stage.current;
    if (!el || !frameEl) return;
    let raf = 0;
    const motion = matchMedia('(prefers-reduced-motion: reduce)');
    const compact = matchMedia('(max-width: 899px), (max-height: 660px)');
    const draw = () => {
      raf = 0;
      const still = motion.matches || compact.matches || document.documentElement.classList.contains('sara-motion-paused');
      el.dataset.still = String(still);
      const rect = el.getBoundingClientRect();
      if (!still && (rect.bottom < 0 || rect.top > innerHeight)) return;
      const span = Math.max(1, rect.height - frameEl.offsetHeight);
      // Sticky position itself is independent of scroll; use the fixed header height as the offset.
      const p = still ? 0 : clamp((76 - rect.top) / span);
      const fold = ease(phase(p, .19, .46));
      const vanish = ease(phase(p, .06, .28));
      const panels = ease(phase(p, .40, .60));
      const lift = ease(phase(p, .01, .21));
      const sink = ease(phase(p, .26, .43));
      frameEl.style.setProperty('--fold', String(fold));
      frameEl.style.setProperty('--hero-out', String(vanish));
      frameEl.style.setProperty('--panels', String(panels));
      frameEl.style.setProperty('--card-y', String(-105 * lift + 150 * sink) + 'px');
      frameEl.style.setProperty('--card-opacity', String(1 - phase(p,.29,.43)));
      frameEl.style.setProperty('--parallax-y', String(-30 * lift) + 'px');
      frameEl.dataset.folded = String(vanish > .97);
      frameEl.dataset.features = String(panels > .03);
      frameEl.style.setProperty('--story-progress', String(p));
      if (!still && performance.now() > manualUntil.current) setStep(p < .70 ? 0 : p < .87 ? 1 : 2);
    };
    const schedule = () => { if (!raf && !document.hidden) raf = requestAnimationFrame(draw); };
    const observer = new MutationObserver(schedule);
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ['class'] });
    motion.addEventListener('change', schedule); compact.addEventListener('change', schedule);
    window.addEventListener('scroll', schedule, { passive: true }); window.addEventListener('resize', schedule, { passive: true });
    document.addEventListener('visibilitychange', schedule);
    draw();
    return () => { cancelAnimationFrame(raf); observer.disconnect(); motion.removeEventListener('change', schedule); compact.removeEventListener('change', schedule); window.removeEventListener('scroll', schedule); window.removeEventListener('resize', schedule); document.removeEventListener('visibilitychange', schedule); };
  }, []);
  const chapter = CHAPTERS[step];
  function choose(i: number) { manualUntil.current = performance.now() + 12000; setStep(i); }
  return <section className="editorial-story" ref={root} aria-label="Discover SARA AI">
    <div className="editorial-story-stage" ref={stage} data-folded="false" data-features="false">
      <div className="editorial-hero">
        <Landscape kind="sky"/>
        <div className="editorial-hero-copy">
          <div className="editorial-hero-badge"><span className="brand-tile"><SaraMark/></span> Built for Hindi + English <span className="badge-divider"/> Experimental</div>
          <h1 className="editorial-hero-title"><span>Language, the way</span><span>we actually <em>speak.</em></span></h1>
          <p className="editorial-hero-sub">A more natural way to turn your voice into Roman Hinglish.</p>
          <a className="editorial-cta" href="#workspace">Start speaking <Icon name="arrow" size={17}/></a>
        </div>
        <div className="editorial-demo-position"><HeroCard/></div>
        <div className="editorial-foreground" aria-hidden="true"/>
        <div className="editorial-hero-fold"><span>THE SARA EXPERIENCE</span><h2>From your voice.<br/><em>To your words.</em></h2></div>
        <span className="editorial-scroll-hint" aria-hidden="true"><i/> SCROLL TO EXPLORE</span>
      </div>
      <div className="editorial-feature">
        <div className="feature-copy">
          <div className="feature-tabs" role="group" aria-label="Explore how SARA works">{CHAPTERS.map((c,i)=><button key={c.label} type="button" aria-pressed={step === i} onClick={()=>choose(i)}><strong>{c.label}</strong><small>{c.subtitle}</small></button>)}</div>
          <div key={chapter.label} className="feature-description"><span className="editorial-kicker"><span/> 0{step+1} / 03</span><h2>{chapter.heading}</h2><p>{chapter.copy}</p><a href="#workspace" className="editorial-cta">Try the studio <Icon name="arrow" size={17}/></a></div>
        </div>
        <div className="feature-visual">
          <Landscape kind="rock"/>
          <div key={chapter.label} className="feature-glass"><div className="feature-glass-top"><span className="brand-tile"><Icon name={chapter.icon} size={18}/></span><span><b>{chapter.label}</b><small>Illustrative sequence</small></span><span className="demo-pill">SARA / 0{step+1}</span></div>{step===0 ? <Wave/> : <div className="feature-document"><span>{step===1?'Original transcript':'Roman Hinglish'}</span><p>{chapter.sample}</p></div>}{step===0 && <p className="feature-sample">{chapter.sample}</p>}<div className="feature-glass-foot"><Icon name="shield" size={14}/> Local processing · no inference API</div></div>
          <div className="feature-foreground" aria-hidden="true"/>
        </div>
      </div>
      <div className="editorial-story-meter" aria-hidden="true"><i/></div>
    </div>
  </section>;
}
export default FlooLandingScroll;
