import { describe, expect, it } from "vitest";
import { camera, VIEW_H, VIEW_W } from "../src/ui/eyes";

describe("вид глазами бьющего", () => {
  it("по центру ворота симметричны, левая штанга слева, перекладина выше земли", () => {
    const cam = camera([102, 40]), l = cam.project(120, 36)!, r = cam.project(120, 44)!;
    expect(l.u).toBeLessThan(r.u);
    expect((l.u + r.u) / 2).toBeCloseTo(VIEW_W / 2, 9);
    expect(l.v).toBeCloseTo(r.v, 9);
    expect(cam.project(120, 36, 2.67)!.v).toBeLessThan(l.v);
  });

  it("защитник на линии «бьющий — штанга» закрывает именно штангу", () => {
    const s: [number, number] = [104, 25], cam = camera(s);
    expect(cam.project((s[0] + 120) / 2, (s[1] + 44) / 2)!.u).toBeCloseTo(cam.project(120, 44)!.u, 9);
  });

  it("чем дальше, тем меньше; за спиной не видно", () => {
    expect(camera([90, 40]).project(120, 40)!.scale).toBeLessThan(camera([105, 40]).project(120, 40)!.scale);
    expect(camera([104, 40]).project(100, 40)).toBeNull();
    expect(camera([104, 40]).ground([[90, 0], [90, 80]])).toBe("");
  });

  it("ворота помещаются в рисунок с 4 ярдов и дальше, в том числе под острым углом", () => {
    for (let x = 84; x <= 116; x += 2) for (let y = 2; y <= 78; y += 2) {
      const cam = camera([x, y]);
      for (const [py, z] of [[36, 0], [44, 0], [36, 2.67], [44, 2.67]]) {
        const [u, v] = cam.goal(120, py, z);
        expect(u).toBeGreaterThan(0); expect(u).toBeLessThan(VIEW_W);
        expect(v).toBeGreaterThan(0); expect(v).toBeLessThan(VIEW_H);
      }
    }
  });

  it("удар с самой линии ворот не ломает рисунок", () => {
    for (const x of [119.5, 119.9, 120]) for (const y of [0, 36, 38, 40, 44, 80])
      for (const py of [36, 44]) expect(camera([x, y]).goal(120, py, 2.67).every(Number.isFinite)).toBe(true);
  });
});
