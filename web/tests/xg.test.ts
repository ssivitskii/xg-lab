import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { shotScene, type Shot } from "../src/model/data";
import { attentionXg, influence, type Model } from "../src/model/xg";

const read = <T>(path: string): T => JSON.parse(readFileSync(new URL(`../public/data/${path}`, import.meta.url), "utf8"));
const model = read<Model>("model.json");

describe("attention-сеть на TypeScript", () => {
  it("совпадает с PyTorch на всех ударах Копа Америка 2024", () => {
    const shots = Object.values(read<Record<string, Shot[]>>("shots/copa2024.json")).flat().filter(s => !s.pen);
    expect(shots.length).toBeGreaterThan(700);
    const worst = Math.max(...shots.map(s => Math.abs(attentionXg(model, shotScene(model, s)) - s.xg)));
    expect(worst).toBeLessThan(1e-6);
  });

  it("число над игроком равно xG той же сцены без этого игрока минус исходный xG", () => {
    const scene = model.examples[0], base = attentionXg(model, scene);
    expect(base).toBeGreaterThan(0);
    expect(base).toBeLessThan(1);
    influence(model, scene, base).forEach((d, i) => {
      const without = { ...scene, players: scene.players.filter((_, j) => j !== i) };
      expect(d).toBeCloseTo(attentionXg(model, without) - base, 9);
    });
  });
});
