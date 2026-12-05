// Розыгрыш матча по xG: каждый удар — независимое испытание с вероятностью гола xG.

export type Rng = () => number;

/** Детерминированный генератор (mulberry32): тесты и одинаковый первый розыгрыш матча. */
export function mulberry32(seed: number): Rng {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Точное распределение числа голов (распределение Пуассона — Бернулли). */
export function goalDistribution(xgs: number[]): number[] {
  let dist = [1];
  for (const p of xgs) {
    const next = new Array<number>(dist.length + 1).fill(0);
    dist.forEach((q, k) => { next[k] += q * (1 - p); next[k + 1] += q * p; });
    dist = next;
  }
  return dist;
}

export interface Outcome { home: number; draw: number; away: number }

/** Точные вероятности исхода по двум независимым распределениям голов. */
export function exactOutcome(home: number[], away: number[]): Outcome {
  const h = goalDistribution(home), a = goalDistribution(away);
  const out = { home: 0, draw: 0, away: 0 };
  h.forEach((ph, i) => a.forEach((pa, j) => {
    const q = ph * pa;
    if (i > j) out.home += q; else if (i === j) out.draw += q; else out.away += q;
  }));
  return out;
}

/** Накопитель Монте-Карло: счёт каждого розыгрыша и частоты исходов. */
export class Simulation {
  readonly scores = new Map<string, number>();
  runs = 0;
  wins = { home: 0, draw: 0, away: 0 };

  constructor(private readonly home: number[], private readonly away: number[], private readonly rng: Rng = Math.random) {}

  run(n: number): void {
    for (let r = 0; r < n; r++) {
      let h = 0, a = 0;
      for (const p of this.home) if (this.rng() < p) h++;
      for (const p of this.away) if (this.rng() < p) a++;
      const key = `${h}:${a}`;
      this.scores.set(key, (this.scores.get(key) ?? 0) + 1);
      if (h > a) this.wins.home++; else if (h === a) this.wins.draw++; else this.wins.away++;
    }
    this.runs += n;
  }

  outcome(): Outcome {
    const n = Math.max(this.runs, 1);
    return { home: this.wins.home / n, draw: this.wins.draw / n, away: this.wins.away / n };
  }

  /** Самые частые счета по убыванию частоты. */
  topScores(k: number): { score: string; share: number }[] {
    return [...this.scores.entries()].sort((x, y) => y[1] - x[1]).slice(0, k)
      .map(([score, c]) => ({ score, share: c / Math.max(this.runs, 1) }));
  }
}
