/** Text-preserving port of stt.romanize, with an asynchronous neural word hook. */
import rawWords from './roman_hinglish_words.json';
import rawPhrases from './roman_hinglish_phrases.json';

const asciiWord = /^[A-Za-z]+$(?![\s\S])/;
const joiners = new Set(['\u200c', '\u200d']);
const protectedPattern = /(?:[A-Za-z][A-Za-z0-9+.-]*:\/\/|www\.)[^\u0009-\u000d\u001c-\u0020\u0085\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000<>"']+|[^\u0009-\u000d\u001c-\u0020\u0085\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000<>"'@]+@[^\u0009-\u000d\u001c-\u0020\u0085\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000<>"'@]+\.[^\u0009-\u000d\u001c-\u0020\u0085\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000<>"'@]+/giu;
const letterOrMark = /^[\p{L}\p{M}]$/u;
const identifier = /^[\p{L}\p{M}\p{N}_\u200c\u200d]$/u;
// Python str.isspace includes four C0 separators excluded by JavaScript \s,
// and does not treat the BOM as whitespace. Match the formatter exactly.
const space = /^[\u0009-\u000d\u001c-\u0020\u0085\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]$/u;

export class RomanizationError extends Error {
  constructor(message: string) { super(message); this.name = 'RomanizationError'; }
}
export function canonicalWord(word: string): string {
  return [...word].filter(c => !joiners.has(c)).join('').normalize('NFC');
}
function devanagari(c: string | undefined): boolean {
  if (!c) return false;
  const n = c.codePointAt(0)!;
  return ((n >= 0x0900 && n <= 0x097f) || (n >= 0xa8e0 && n <= 0xa8ff)) && letterOrMark.test(c);
}
function wordEnd(chars: string[], start: number): number {
  let end = start + 1;
  while (end < chars.length) {
    if (devanagari(chars[end])) end++;
    else if (joiners.has(chars[end])) {
      let after = end;
      while (after < chars.length && joiners.has(chars[after])) after++;
      if (after < chars.length && devanagari(chars[after])) end = after;
      else break;
    } else break;
  }
  return end;
}
const words = new Map<string, string>();
for (const [source, target] of Object.entries(rawWords)) {
  if (!source || ![...source].every(devanagari) || !asciiWord.test(target)) throw new RomanizationError('Invalid bundled word preference.');
  const canonical = canonicalWord(source);
  if (words.has(canonical) && words.get(canonical) !== target) throw new RomanizationError('Conflicting canonical word preferences.');
  words.set(canonical, target);
}
const seenPhrases = new Set<string>();
const phrases = Object.entries(rawPhrases).map(([source, target]) => {
  const parts = source.split(' '), outputs = target.split(' ');
  if (parts.length < 2 || parts.length !== outputs.length || !outputs.every(x => asciiWord.test(x))) throw new RomanizationError('Invalid bundled phrase preference.');
  if (!parts.every(x => x && [...x].every(c => devanagari(c) || joiners.has(c)) && !joiners.has(x[0]) && !joiners.has(x[x.length - 1]))) throw new RomanizationError('Invalid Devanagari phrase source.');
  const canonical = parts.map(canonicalWord);
  const key = canonical.join(' ');
  if (seenPhrases.has(key)) throw new RomanizationError('Duplicate canonical phrase preference.');
  seenPhrases.add(key);
  return {source: canonical, target: outputs};
}).sort((a, b) => b.source.length - a.source.length || a.source.join(' ').localeCompare(b.source.join(' ')));

export type TextPiece = {literal: string} | {native: string};
export interface FormatPlan {
  pieces: TextPiece[];
  unknownWords: string[];
  preferenceWords: number;
  phraseMatches: number;
  protectedSpans: number;
  devanagariWords: number;
}
function appendSegment(text: string, plan: FormatPlan): void {
  const chars = [...text];
  let literal = '';
  const flush = () => {if (literal) {plan.pieces.push({literal}); literal = '';}};
  for (let i = 0; i < chars.length;) {
    const c = chars[i];
    if (devanagari(c)) {
      const end = wordEnd(chars, i);
      const first = canonicalWord(chars.slice(i, end).join(''));
      let matched = false;
      if (i === 0 || !identifier.test(chars[i - 1])) {
        for (const rule of phrases) {
          if (rule.source[0] !== first) continue;
          let cursor = end, valid = true;
          const separators: string[] = [];
          for (const expected of rule.source.slice(1)) {
            const start = cursor;
            while (cursor < chars.length && space.test(chars[cursor])) cursor++;
            if (cursor === start || !devanagari(chars[cursor])) {valid = false; break;}
            separators.push(chars.slice(start, cursor).join(''));
            const nextEnd = wordEnd(chars, cursor);
            if (canonicalWord(chars.slice(cursor, nextEnd).join('')) !== expected) {valid = false; break;}
            cursor = nextEnd;
          }
          if (valid && (cursor === chars.length || !identifier.test(chars[cursor]))) {
            literal += rule.target[0] + separators.map((s, n) => s + rule.target[n + 1]).join('');
            plan.phraseMatches++; plan.preferenceWords += rule.source.length; plan.devanagariWords += rule.source.length;
            i = cursor; matched = true; break;
          }
        }
      }
      if (matched) continue;
      plan.devanagariWords++;
      const preferred = words.get(first);
      if (preferred !== undefined) {literal += preferred; plan.preferenceWords++;}
      else {flush(); plan.pieces.push({native: first}); if (!plan.unknownWords.includes(first)) plan.unknownWords.push(first);}
      i = end; continue;
    }
    const n = c.codePointAt(0)!;
    if (n >= 0x0966 && n <= 0x096f) literal += String(n - 0x0966);
    else literal += c === '\u0964' || c === '\u0965' ? '.' : c;
    i++;
  }
  flush();
}
export function planText(text: string): FormatPlan {
  if (typeof text !== 'string') throw new TypeError('romanize expects a string.');
  const plan: FormatPlan = {pieces: [], unknownWords: [], preferenceWords: 0, phraseMatches: 0, protectedSpans: 0, devanagariWords: 0};
  let start = 0;
  for (const match of text.matchAll(protectedPattern)) {
    appendSegment(text.slice(start, match.index!), plan);
    plan.pieces.push({literal: match[0]}); plan.protectedSpans++;
    start = match.index! + match[0].length;
  }
  appendSegment(text.slice(start), plan);
  return plan;
}
export function finishText(plan: FormatPlan, predictions: ReadonlyMap<string, string>): string {
  return plan.pieces.map(piece => {
    if ('literal' in piece) return piece.literal;
    const converted = predictions.get(piece.native);
    if (typeof converted !== 'string' || !asciiWord.test(converted)) throw new RomanizationError('The neural model did not return a safe single Roman word. Original text is retained for review.');
    return converted;
  }).join('');
}
