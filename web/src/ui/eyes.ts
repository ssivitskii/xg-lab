// Вид на ворота глазами бьющего: перспектива из точки удара на высоте глаз.
import { L } from "../i18n";
import { distance, GOAL_X, inCone, POST_HIGH, POST_LOW, type Player, type Scene } from "../model/xg";
import { fmt, s } from "./dom";

export const VIEW_W = 86, VIEW_H = 30;
const HORIZON = 12;            // линия горизонта на рисунке
const EYE = 1.9, BAR = 2.67;   // высота глаз и перекладины, ярды
const FOCAL = 90;              // угол зрения ~51°: чем дальше бьющий, тем меньше ворота
const FOCAL_MIN = 28, FIT = 8.4; // вблизи угол шире, чтобы ворота помещались целиком
const NEAR = 0.5;              // ближе этого к глазам не рисуем
const SCALE_MAX = 32;          // игрок вплотную — не крупнее, иначе вместо фигуры видно пятно

type Flat = [number, number]; // глубина вдоль взгляда и смещение вправо, ярды

export function camera([x, y]: [number, number]) {
  const low = Math.atan2(POST_LOW - y, GOAL_X - x), high = Math.atan2(POST_HIGH - y, GOAL_X - x);
  const dir = (low + high) / 2, cos = Math.cos(dir), sin = Math.sin(dir); // взгляд — в середину створа
  const flat = (px: number, py: number): Flat => [(px - x) * cos + (py - y) * sin, (py - y) * cos - (px - x) * sin];
  const f = Math.max(FOCAL_MIN, Math.min(FOCAL, FIT * Math.min(flat(GOAL_X, POST_LOW)[0], flat(GOAL_X, POST_HIGH)[0])));
  const toView = ([depth, side]: Flat, z = 0): [number, number] => [VIEW_W / 2 + f * side / depth, HORIZON + f * (EYE - z) / depth];
  /** Точка поля на высоте z: место на рисунке и масштаб (единиц рисунка в ярде); null — за спиной. */
  const project = (px: number, py: number, z = 0) => {
    const p = flat(px, py);
    if (p[0] < NEAR) return null;
    const [u, v] = toView(p, z);
    return { u, v, scale: f / p[0], depth: p[0] };
  };
  /** Точка ворот: они всегда впереди, но при ударе с самой линии ближе NEAR. */
  const goal = (px: number, py: number, z: number) => {
    const [depth, side] = flat(px, py);
    return toView([Math.max(depth, 0.05), side], z);
  };
  /** Линия по газону; часть за спиной отрезается. */
  const ground = (pts: [number, number][], closed = false): string => {
    const src = pts.map(p => flat(...p)), out: Flat[][] = [[]];
    const n = closed ? src.length : src.length - 1;
    if (src[0][0] >= NEAR) out[0].push(src[0]);
    for (let i = 0; i < n; i++) {
      const a = src[i], b = src[(i + 1) % src.length], ina = a[0] >= NEAR, inb = b[0] >= NEAR;
      if (ina !== inb) {
        const t = (NEAR - a[0]) / (b[0] - a[0]);
        if (inb && !closed) out.push([]);
        out.at(-1)!.push([NEAR, a[1] + t * (b[1] - a[1])]);
      }
      if (inb) out.at(-1)!.push(b);
    }
    return out.filter(l => l.length > 1).map(l => `M ${l.map(p => toView(p).map(v => v.toFixed(2)).join(" ")).join(" L ")}${closed ? " Z" : ""}`).join(" ");
  };
  return { project, goal, ground };
}

// Фигуры в ярдах, ноги в нуле, вверх — минус. Рост и поза условные: в данных только точки на поле.
const FIELD_PLAYER = { head: 1.8, limbs: [["M -.24 -1.5 L -.31 -1.2 L -.27 -.92 M .24 -1.5 L .31 -1.2 L .27 -.92", 0.11], ["M -.09 -.95 L -.12 -.5 L -.12 -.08 M .09 -.95 L .12 -.5 L .12 -.08", 0.17]] } as const;
const KEEPER = { head: 1.76, limbs: [["M -.22 -1.46 L -.5 -1.22 L -.74 -1.44 M .22 -1.46 L .5 -1.22 L .74 -1.44", 0.12], ["M -.1 -.95 L -.27 -.52 L -.25 -.08 M .1 -.95 L .27 -.52 L .25 -.08", 0.18]] } as const;

function figure(p: Player, parent: Element): SVGGElement {
  const shape = p.gk ? KEEPER : FIELD_PLAYER, color = p.gk ? "var(--ink)" : p.mate ? "var(--blue)" : "var(--red)";
  const g = s("g", { class: "man", fill: color, stroke: color, "stroke-linecap": "round", "stroke-linejoin": "round" }, parent);
  s("circle", { cx: 0, cy: -shape.head, r: 0.14, stroke: "none" }, g);
  s("path", { d: "M -.18 -1.5 L .18 -1.5 L .11 -.98 L -.11 -.98 Z", "stroke-width": 0.14 }, g);
  for (const [d, width] of shape.limbs) s("path", { d, fill: "none", "stroke-width": width }, g);
  return g;
}

const rect = (x0: number, y0: number, x1: number, y1: number): [number, number][] => [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
const ARC = Array.from({ length: 17 }, (_, i): [number, number] => { // дуга у штрафной: 10 ярдов от точки пенальти
  const a = Math.acos(0.6) * (1 - i / 8);
  return [108 - 10 * Math.cos(a), 40 + 10 * Math.sin(a)];
});

export function eyesView(svg: SVGSVGElement) {
  svg.setAttribute("viewBox", `0 0 ${VIEW_W} ${VIEW_H}`);
  s("rect", { width: VIEW_W, height: VIEW_H, fill: "var(--paper-2)" }, svg);
  s("rect", { y: HORIZON, width: VIEW_W, height: VIEW_H - HORIZON, fill: "var(--field-2)" }, svg);
  const back = s("g", {}, svg), men = s("g", {}, svg);
  const ballDot = s("circle", { fill: "#fff", stroke: "var(--ink)", "stroke-width": 0.3, opacity: 0 }, men);
  let cam = camera([104, 40]), mouth: SVGPathElement, drawn: { g: SVGGElement; depth: number }[] = [];

  function render(scene: Scene, selected: number) {
    cam = camera(scene.shooter);
    back.replaceChildren();
    for (let x = 60; x < GOAL_X; x += 12) s("path", { d: cam.ground(rect(x, 0, x + 6, 80), true), fill: "var(--field)" }, back);
    const line = { fill: "none", stroke: "var(--field-line)", "stroke-width": 0.3, "stroke-linejoin": "round" };
    for (const pts of [[[120, 0], [120, 80]], [[120, 18], [102, 18], [102, 62], [120, 62]], [[120, 30], [114, 30], [114, 50], [120, 50]], ARC] as [number, number][][])
      s("path", { d: cam.ground(pts), ...line }, back);
    // ворота: сетка, створ того же цвета, что на поле, штанги
    const at = (x: number, y: number, z: number) => cam.goal(x, y, z).map(v => v.toFixed(2)).join(" ");
    let net = "";
    for (let y = POST_LOW; y <= POST_HIGH; y++) net += `M ${at(GOAL_X, y, BAR)} L ${at(GOAL_X + 2, y, BAR)} L ${at(GOAL_X + 2, y, 0)} `;
    for (const z of [0, 0.67, 1.33, 2, BAR]) net += `M ${at(GOAL_X, POST_LOW, z)} L ${at(GOAL_X + 2, POST_LOW, z)} L ${at(GOAL_X + 2, POST_HIGH, z)} L ${at(GOAL_X, POST_HIGH, z)} `;
    s("path", { d: net, fill: "none", stroke: "var(--hair-2)", "stroke-width": 0.15 }, back);
    const frame = `M ${at(GOAL_X, POST_LOW, 0)} L ${at(GOAL_X, POST_LOW, BAR)} L ${at(GOAL_X, POST_HIGH, BAR)} L ${at(GOAL_X, POST_HIGH, 0)}`;
    mouth = s("path", { d: `${frame} Z`, fill: "var(--model)", "fill-opacity": 0.2 }, back);
    s("path", { d: frame, fill: "none", stroke: "var(--ink)", "stroke-width": 0.55, "stroke-linejoin": "round" }, back);

    // игроки: дальние снизу, ближние их закрывают
    men.replaceChildren();
    drawn = scene.players.map((p, i) => ({ p, i, at: cam.project(p.x, p.y) })).filter(m => m.at)
      .sort((a, b) => b.at!.depth - a.at!.depth).map(({ p, i, at }) => {
        const { u, depth } = at!, scale = Math.min(at!.scale, SCALE_MAX), v = HORIZON + EYE * scale;
        const g = figure(p, men);
        g.setAttribute("transform", `translate(${u.toFixed(2)} ${v.toFixed(2)}) scale(${scale.toFixed(3)})`);
        if (i === selected) s("path", { d: "M 0 -2.08 L -.13 -2.3 L .13 -2.3 Z", fill: "var(--ink)", stroke: "none" }, g); // метка над головой
        return { g, depth };
      });
    const opp = scene.players.filter(p => !p.mate), gk = opp.find(p => p.gk), inside = opp.filter(p => !p.gk && inCone([p.x, p.y], scene.shooter)).length;
    const far = fmt(distance(...scene.shooter), 1), ahead = gk && cam.project(gk.x, gk.y);
    svg.setAttribute("aria-label", L(
      `The goal as the shooter sees it: ${far} yards away, defenders in the way: ${inside}, ${!gk ? "no goalkeeper" : ahead ? "goalkeeper in front" : "goalkeeper behind"}`,
      `Ворота глазами бьющего: до них ${far} ярда, защитников в створе: ${inside}, ${!gk ? "вратаря нет" : ahead ? "вратарь впереди" : "вратарь за спиной"}`));
  }

  /** Мяч в точке поля на высоте z; игроки ближе него его закрывают. */
  function ball(x: number, y: number, z: number) {
    const p = cam.project(x, y, z);
    ballDot.setAttribute("opacity", p ? "1" : "0");
    if (!p) return;
    ballDot.setAttribute("cx", p.u.toFixed(2)); ballDot.setAttribute("cy", p.v.toFixed(2)); ballDot.setAttribute("r", (0.13 * p.scale).toFixed(2));
    men.insertBefore(ballDot, drawn.find(m => m.depth < p.depth)?.g ?? null);
  }
  const flash = () => mouth.animate([{ fillOpacity: 0.75 }, { fillOpacity: 0.2 }], { duration: 700 });
  return { render, ball, ballDot, flash };
}
