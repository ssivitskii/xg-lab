import { describe, expect, it } from "vitest";
import { Simulation, exactOutcome, goalDistribution, mulberry32 } from "../src/model/sim";

describe("розыгрыш матча", () => {
  it("точное распределение голов: два удара по 0.5", () => {
    expect(goalDistribution([0.5, 0.5])).toEqual([0.25, 0.5, 0.25]);
    expect(goalDistribution([]).length).toBe(1);
  });

  it("Монте-Карло сходится к точному расчёту в пределах 1%", () => {
    const home = [0.76, 0.31, 0.12, 0.08, 0.05, 0.05, 0.04, 0.3];
    const away = [0.22, 0.09, 0.07, 0.04, 0.4];
    const sim = new Simulation(home, away, mulberry32(7));
    sim.run(10_000);
    const mc = sim.outcome(), exact = exactOutcome(home, away);
    for (const k of ["home", "draw", "away"] as const) expect(Math.abs(mc[k] - exact[k])).toBeLessThan(0.01);
    expect(exact.home + exact.draw + exact.away).toBeCloseTo(1, 12);
    expect(sim.topScores(3)[0].share).toBeGreaterThan(sim.topScores(3)[2].share);
  });
});
