import { lazy, Suspense, useEffect, useRef, useState } from 'react';
import './fluid-lab.css';

const StickerFlood = lazy(() => import('./ui/sticker-flood'));
const STICKERS = ['smiley', 'wink', 'bolt', 'planet', 'sparkle', 'star', 'eyes', 'ghost', 'heart', 'rainbow'];
type Look = 'shapes' | 'stickers';

function StaticField() {
  return <div className="fluid-static" aria-hidden="true">{Array.from({ length: 18 }, (_, i) => <i key={i} style={{ left: ((i * 37 + 7) % 92) + '%', bottom: (7 + (i * 17 % 24)) + '%', rotate: ((i * 53) % 90 - 45) + 'deg' }} />)}</div>;
}

export function FluidLab({ suspended }: { suspended: boolean }) {
  const root = useRef<HTMLElement>(null);
  const [look, setLook] = useState<Look>('shapes');
  const [visible, setVisible] = useState(false);
  const [paused, setPaused] = useState(true);
  const [revision, setRevision] = useState(0);
  useEffect(() => {
    const host = root.current;
    if (!host) return;
    const media = matchMedia('(prefers-reduced-motion: reduce)');
    const sync = () => setPaused(media.matches || document.hidden || document.documentElement.classList.contains('sara-motion-paused'));
    const mutation = new MutationObserver(sync);
    mutation.observe(document.documentElement, { attributes: true, attributeFilter: ['class'] });
    media.addEventListener('change', sync);
    document.addEventListener('visibilitychange', sync);
    sync();
    const observer = 'IntersectionObserver' in window ? new IntersectionObserver(([entry]) => setVisible(entry.isIntersecting), { threshold: 0.15 }) : null;
    if (observer) observer.observe(host); else setVisible(true);
    return () => {
      mutation.disconnect();
      observer?.disconnect();
      media.removeEventListener('change', sync);
      document.removeEventListener('visibilitychange', sync);
    };
  }, []);
  const active = visible && !paused && !suspended;
  return <section ref={root} className="fluid-lab" id="motion-lab" aria-labelledby="fluid-title">
    <header className="fluid-heading">
      <div><p className="fluid-kicker"><span /> SARA / INTERACTION LAB &nbsp; 02</p><h2 id="fluid-title">Language in <em>motion.</em></h2><p className="fluid-intro">A playful, physics-driven field of sound-inspired particles. Move through the signal, or press and hold to make it flow again.</p></div>
      <div className="fluid-controls" role="group" aria-label="Particle appearance">
        <button type="button" aria-pressed={look === 'shapes'} onClick={() => setLook('shapes')}>Signal</button>
        <button type="button" aria-pressed={look === 'stickers'} onClick={() => setLook('stickers')}>Stickers</button>
        <button type="button" className="fluid-reset" onClick={() => setRevision(v => v + 1)} aria-label="Reset particle animation" disabled={!active}>Reset ↗</button>
      </div>
    </header>
    <div className={`fluid-stage fluid-${look}`} data-active={active}>
      <div className="fluid-grid" aria-hidden="true" />
      <div className="fluid-stage-meta"><span>● &nbsp; INTERACTIVE FIELD</span><span>{suspended ? 'PAUSED FOR SPEECH' : paused ? 'MOTION OFF' : '01 / 02'}</span></div>
      <div className="fluid-display" aria-hidden="true">Speak.<br/><em>Be understood.</em></div>
      <StaticField />
      {active && <Suspense fallback={null}><StickerFlood key={`${look}-${revision}`} look={look} stickers={STICKERS} fill={look === 'shapes' ? .31 : .33} size={.115} color="#bdff69" /></Suspense>}
      <div className="fluid-stage-footer"><span>MOVE / PRESS / HOLD</span><span>VISUAL PLAYGROUND · NOT LIVE AUDIO</span></div>
    </div>
    <p className="fluid-footnote">Animation runs only in view and pauses during recording, model processing, or reduced-motion mode. Without WebGL, the static artwork stays visible.</p>
  </section>;
}
