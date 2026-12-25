import { describe, expect, it } from "vitest";
import type { Match, Shot } from "../src/model/data";
import { matchEnd, matchMinute, stateAt } from "../src/model/timeline";

const shot = (t: 0 | 1, m: number, p: number, xg: number, g = 0) => ({ t, m, p, xg, sb: xg / 2, g, pl: `${m}` }) as Shot;
const shots = [shot(0, 10, 1, 0.2), shot(1, 46, 1, 0.5, 1), shot(0, 45, 2, 0.1), shot(0, 92, 2, 0.3, 1), shot(1, 94, 2, 0.1)];
const match = { score: [2, 1], own: [1, 0], xg: [0.6, 0.6], sb: [0.3, 0.3] } as unknown as Match; // первый гол хозяев — автогол

describe("ход матча", () => {
  it("компенсированное время первого тайма идёт раньше начала второго", () => {
    expect(shots.map(matchMinute)).toEqual([10.5, 45, 45.5, 90, 90]);
    expect(matchEnd(shots)).toBe(90);
    expect(matchEnd([...shots, shot(0, 100, 3, 0.1)])).toBe(120);
  });

  it("счёт и xG копятся по минутам, автогол добавляется только в конце", () => {
    expect(stateAt(match, shots, 0)).toEqual({ score: [0, 0], xg: [0, 0], sb: [0, 0], last: null });
    const half = stateAt(match, shots, 45);
    expect(half.score).toEqual([0, 1]);
    expect(half.xg).toEqual([0.2, 0.5]);
    expect(stateAt(match, shots, 89).score).toEqual([0, 1]);
    expect(stateAt(match, shots, 90).score).toEqual([2, 1]);
  });

  it("среди ударов одной минуты показывается гол", () => {
    expect(stateAt(match, shots, 90).last).toBe(shots[3]);
    expect(stateAt(match, shots, 50).last).toBe(shots[2]);
  });
});
