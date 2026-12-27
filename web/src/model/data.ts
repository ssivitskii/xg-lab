// Данные из public/data (src/export_web.py) и их загрузка.
import { L } from "../i18n";
import { named, stageName } from "../ui/names";
import type { Model, Scene } from "./xg";

export interface Match {
  id: number; date: string; stage: string; home: string; away: string;
  score: [number, number]; pens: [number, number] | null; own: [number, number];
  xg: [number, number]; sb: [number, number]; n: number;
}
export interface Tournament { key: string; title: string; women: boolean; matches: Match[] }

/** Удар: t — 0 хозяева / 1 гости, m — минута, p — тайм, xg — модель (у пенальти — StatsBomb), sb — StatsBomb,
 *  c — категориальные признаки, f — флаги, fr — расстановка [x, y, код: 1 партнёр, 2 вратарь]. */
export interface Shot {
  t: 0 | 1; m: number; p: number; x: number; y: number; xg: number; sb: number; g: number; pl: string; pen: number;
  c: string[]; f: number[]; fr: [number, number, number][];
}

/** Вратарь (src/psxg.py): удары в створ против него, пропущенные голы, сумма PSxG, полоса случая ±1,96·√Σp(1−p);
 *  s — удары [y на линии ворот, высота, PSxG, гол], ярды StatsBomb, штанги в y = 36 и 44. */
export interface Keeper {
  name: string; team: string; matches: number; shots: number; goals: number; psxg: number; band: number;
  s: [number, number, number, number][];
}
export interface KeeperGroup { key: string; title: string; minShots: number; goals: number; psxg: number; keepers: Keeper[] }
/** Повторяемость остатка удара: τ² — дисперсия навыка на удар (с 95% интервалом), noise — случая. */
export interface SkillMetric { key: string; title: string; onTarget: boolean; tau2: number; tau2Lo: number; tau2Hi: number; noise: number }
export interface Skill { metrics: SkillMetric[]; season: { keeper: number; shooter: number } }

const cache = new Map<string, Promise<unknown>>();
export function load<T>(path: string): Promise<T> {
  if (!cache.has(path)) {
    cache.set(path, fetch(`data/${path}?v=${__DATA_VERSION__}`).then(r => {
      if (!r.ok) throw new Error(L(`could not load ${path} (${r.status})`, `Не удалось загрузить ${path}: ${r.status}`));
      return r.json();
    }));
  }
  return cache.get(path) as Promise<T>;
}

// названия команд, турниров и стадий — на языке интерфейса
export const loadModel = () => load<Model>("model.json").then(m => (
  { ...m, examples: m.examples.map(e => ({ ...e, name: named(e.name), team: named(e.team) })) }));
export const loadTournaments = () => load<Tournament[]>("matches.json").then(ts => ts.map(t => ({
  ...t, title: named(t.title), matches: t.matches.map(m => ({ ...m, home: named(m.home), away: named(m.away), stage: stageName(m.stage) })) })));
export const loadKeepers = () => load<KeeperGroup[]>("keepers.json").then(gs => gs.map(g => (
  { ...g, title: named(g.title), keepers: g.keepers.map(k => ({ ...k, team: named(k.team) })) })));
export const loadSkill = () => load<Skill>("skill.json").then(s => (
  { ...s, metrics: s.metrics.map(m => ({ ...m, title: named(m.title) })) }));
export const loadShots = (key: string) => load<Record<string, Shot[]>>(`shots/${key}.json`);

/** Сцена для модели из записи удара. */
export function shotScene(model: Model, s: Shot): Scene {
  const catNames = Object.keys(model.onehot), flagNames = model.numeric.slice(2);
  return {
    shooter: [s.x, s.y],
    players: s.fr.map(([x, y, code]) => ({ x, y, mate: (code & 1) === 1, gk: (code & 2) === 2 })),
    cat: Object.fromEntries(catNames.map((n, i) => [n, s.c[i]])),
    flags: Object.fromEntries(flagNames.map((n, i) => [n, s.f[i]])),
  };
}

/** Минута как в трансляции: 45+2, 90+4. */
export function minuteLabel(m: number, period: number): string {
  const end = [0, 45, 90, 105, 120][period] ?? 120;
  return m >= end ? `${end}+${m - end + 1}` : `${m + 1}`;
}
