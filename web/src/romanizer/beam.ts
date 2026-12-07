/** Deterministic full-prefix beam search; EOS also initializes decoder input. */
export interface DecodeResult {text: string; tokens: number[]; score: number; naturalEos: boolean; steps: number;}
export interface DecoderSettings {beam: number; maxLength: number; pad: number; eos: number; minLength: number;}
export async function decodeBeam(
  run: (prefixes: number[][]) => Promise<Float32Array>,
  symbols: string[], settings: DecoderSettings,
  checkAbort: () => void = () => {},
): Promise<DecodeResult> {
  const {beam, maxLength, pad, eos, minLength} = settings;
  let active = [{tokens: [eos], score: 0}];
  const completed: DecodeResult[] = [];
  for (let step = 0; step <= maxLength; step++) {
    checkAbort();
    const logits = await run(active.map(row => row.tokens));
    checkAbort();
    const candidates: {score: number; parent: number; token: number}[] = [];
    for (let i = 0; i < active.length; i++) {
      const begin = i * symbols.length;
      let maximum = -Infinity;
      for (let token = 0; token < symbols.length; token++) maximum = Math.max(maximum, logits[begin + token]);
      let exponentials = 0;
      for (let token = 0; token < symbols.length; token++) exponentials += Math.exp(logits[begin + token] - maximum);
      const normalizer = maximum + Math.log(exponentials);
      for (let token = 0; token < symbols.length; token++) {
        if (token === pad || (step < minLength && token === eos) || (step === maxLength && token !== eos)) continue;
        const score = active[i].score + logits[begin + token] - normalizer;
        if (Number.isFinite(score)) candidates.push({score, parent: i, token});
      }
    }
    candidates.sort((a, b) => b.score - a.score || a.parent - b.parent || a.token - b.token);
    const top = candidates.slice(0, 2 * beam);
    for (let rank = 0; rank < Math.min(beam, top.length); rank++) {
      const candidate = top[rank];
      if (candidate.token === eos && completed.length < beam) {
        const tokens = [...active[candidate.parent].tokens.slice(1), eos];
        completed.push({text: tokens.filter(t => t !== eos).map(t => symbols[t]).join(''), tokens, score: candidate.score / (step + 1), naturalEos: step < maxLength, steps: step + 1});
      }
    }
    if (completed.length >= beam || step === maxLength) break;
    active = top.filter(c => c.token !== eos).slice(0, beam).map(c => ({tokens: [...active[c.parent].tokens, c.token], score: c.score}));
    if (active.length === 0) break;
  }
  completed.sort((a, b) => b.score - a.score);
  if (completed.length === 0) throw new Error('The neural decoder did not finish a word.');
  const best = completed[0];
  if (!best.naturalEos || !/^[A-Za-z]+$(?![\s\S])/.test(best.text)) throw new Error('The neural decoder could not safely finish this word; no partial output was used.');
  return best;
}
