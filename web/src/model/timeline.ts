// Ход матча: счёт и накопленный xG на выбранной минуте.
import type { Match, Shot } from "./data";

/** Место удара на оси минут. Компенсированное время прижато к концу тайма, чтобы ось шла по порядку ударов. */
export const matchMinute = (sh: Shot) => Math.min(sh.m + 0.5, [0, 45, 90, 105, 120][sh.p] ?? 120);
export const matchEnd = (shots: Shot[]) => (shots.some(sh => sh.p >= 3) ? 120 : 90);

export interface MatchState { score: [number, number]; xg: [number, number]; sb: [number, number]; last: Shot | null }

/** Состояние на минуте t. Минут автоголов в данных нет, поэтому они входят в счёт только в конце матча.
 *  last — последний удар; если в ту же минуту был гол, то он. */
export function stateAt(m: Match, shots: Shot[], t: number): MatchState {
  const past = shots.filter(sh => matchMinute(sh) <= t);
  const same = past.filter(sh => matchMinute(sh) === matchMinute(past.at(-1)!));
  const last = same.filter(sh => sh.g).at(-1) ?? past.at(-1) ?? null;
  if (t >= matchEnd(shots)) return { score: m.score, xg: m.xg, sb: m.sb, last };
  const sum = (f: (sh: Shot) => number) => [0, 1].map(side => past.reduce((a, sh) => a + (sh.t === side ? f(sh) : 0), 0)) as [number, number];
  return { score: sum(sh => (sh.g ? 1 : 0)), xg: sum(sh => sh.xg), sb: sum(sh => sh.sb), last };
}
