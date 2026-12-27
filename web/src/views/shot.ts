// Режим «Удар»: расстановка на половине поля, xG сети, розыгрыш удара.
import { L, versus } from "../i18n";
import { loadModel, loadShots, loadTournaments, minuteLabel, shotScene } from "../model/data";
import { angle, attentionXg, distance, geoXg, inCone, influence, POST_HIGH, POST_LOW, type Model, type Scene } from "../model/xg";
import { $, fmt, fmtDelta, h, pct, reducedMotion, s } from "../ui/dom";
import { eyesView } from "../ui/eyes";
import { CATS, COMPETITIONS, FLAGS } from "../ui/labels";

interface Preset extends Scene {
  name: string;
  info?: { player: string; team: string; where: string; minute: string; goal: boolean; sb: number };
}

const DEFAULT: Preset = {
  name: L("Your own scene", "Своя сцена"), shooter: [104, 33],
  players: [
    { x: 118.6, y: 38.5, mate: false, gk: true }, { x: 109, y: 36, mate: false, gk: false },
    { x: 106.5, y: 42, mate: false, gk: false }, { x: 112, y: 30, mate: false, gk: false },
    { x: 100, y: 38, mate: false, gk: false }, { x: 110, y: 45, mate: true, gk: false }, { x: 98, y: 27, mate: true, gk: false },
  ],
  cat: { body_part: "Right Foot", technique: "Normal", assist_type: "pass", pass_height: "Ground Pass", shot_type: "Open Play", play_pattern: "Regular Play" },
  flags: { under_pressure: 0, first_time: 1, one_on_one: 0, open_goal: 0, follows_dribble: 0, aerial_won: 0 },
};
const MIN_X = 84; // видно 36 ярдов от линии ворот (дальше бьют 1,4% ударов), игроки дальше рисуются у края
const DEPTH = 120 - MIN_X;
// карта опасности: клетки 2×2 ярда, центры x = 119…85, y = 1…79; цвет от газона к оранжевому до xG 0,4,
// корень растягивает малые значения: большая часть поля — xG меньше 0,1
const HEAT_COLS = 40, HEAT_ROWS = DEPTH / 2, HEAT_MAX = 0.4;
const HEAT_LOW = [241, 246, 238], HEAT_HIGH = [232, 113, 10];
const heatColor = (v: number) => {
  const t = Math.min(1, v / HEAT_MAX) ** 0.5;
  return HEAT_LOW.map((c, i) => Math.round(c + (HEAT_HIGH[i] - c) * t));
};
const WAFFLE = 100;
const toSvg = (x: number, y: number): [number, number] => [y, 120 - x];
const clone = <T>(o: T): T => JSON.parse(JSON.stringify(o));
type Sel = number | "s" | -1;

async function presetFromMatch(model: Model, key: string, matchId: string, idx: number): Promise<Preset | null> {
  const t = (await loadTournaments()).find(t => t.key === key);
  if (!t) return null; // неизвестный турнир в ссылке — открываем обычную сцену
  const shot = (await loadShots(key))[matchId]?.[idx];
  const match = t.matches.find(m => String(m.id) === matchId);
  if (!shot || !match || shot.pen) return null;
  return {
    name: L("Shot from a match", "Удар из матча"), ...shotScene(model, shot),
    info: {
      player: shot.pl, team: shot.t ? match.away : match.home, where: `${t.title}, ${versus(match.home, match.away)}`,
      minute: minuteLabel(shot.m, shot.p), goal: !!shot.g, sb: shot.sb,
    },
  };
}

export function shotView(root: HTMLElement, args: string[]): () => void {
  let alive = true;
  const disposers: (() => void)[] = [];
  root.replaceChildren(h("p", { class: "loading", text: L("Loading the model…", "Загружаем веса модели…") }));
  (async () => {
    const model = await loadModel();
    const presets: Preset[] = [DEFAULT, ...model.examples.map(e => ({
      ...e, info: {
        player: e.player, team: e.team, where: COMPETITIONS[e.competition] ?? e.competition,
        minute: minuteLabel(e.minute, e.period), goal: !!e.goal, sb: e.statsbomb_xg,
      },
    }))];
    let start = 0;
    if (args.length === 3) {
      const p = await presetFromMatch(model, args[0], args[1], Number(args[2]));
      if (p) { presets.splice(1, 0, p); start = 1; }
    }
    if (alive) disposers.push(build(root, model, presets, start));
  })().catch(err => {
    if (alive) root.replaceChildren(h("p", { class: "error", text: L(`The model did not load: ${err.message}. Refresh the page.`, `Не удалось загрузить модель: ${err.message}. Обновите страницу.`) }));
  });
  return () => { alive = false; disposers.forEach(f => f()); };
}

function build(root: HTMLElement, model: Model, presets: Preset[], start: number): () => void {
  root.replaceChildren();
  root.insertAdjacentHTML("beforeend", `
    <h1>${L("How likely is a goal from here?", "Каков шанс забить отсюда?")}</h1>
    <p class="lede">${L("Move the shooter, the goalkeeper and the defenders. The neural network looks at where every player stands and instantly updates the probability of a goal, xG.",
            "Двигайте бьющего, вратаря и защитников. Нейросеть смотрит на координаты всех игроков и сразу пересчитывает вероятность гола — xG.")}</p>
    <div class="presets" role="group" aria-label="${L("Scenes", "Сцены")}"></div>
    <div class="mini" aria-hidden="true"><span class="digits" data-id="miniXg"></span><span data-id="miniGeo"></span></div>
    <div class="shot-layout">
      <div class="field">
        <figure>
          <svg class="pitch" viewBox="-3 -4.5 86 ${DEPTH + 6}" role="application"
            aria-label="${L("Half of the pitch, goal at the top. Drag a player, or select one with Tab and move it with the arrow keys; Delete removes the player.",
            "Половина поля, ворота сверху. Перетащите игрока или выберите его клавишей Tab и двигайте стрелками; Delete убирает игрока.")}"></svg>
          <figcaption class="legend">
            <span><i style="background:var(--model)"></i>${L("shooter", "бьющий")}</span>
            <span><i style="background:var(--ink)"></i>${L("goalkeeper", "вратарь")}</span>
            <span><i style="background:var(--red)"></i>${L("opponents", "соперники")}</span>
            <span><i style="background:var(--blue)"></i>${L("team-mates", "партнёры")}</span>
            <span>${L("the number by a player shows how xG changes without them", "число над игроком — как изменится xG, если его убрать")}</span>
          </figcaption>
        </figure>
        <figure>
          <svg class="eyes" role="img"></svg>
          <figcaption>${L("The goal as the shooter sees it. Orange is the goal mouth, and the figures cover part of it. Heights and poses are illustrative: the data only has points on the pitch.",
            "Ворота глазами бьющего. Оранжевый — створ, фигуры закрывают его часть. Рост и позы условные: в данных есть только точки на поле.")}</figcaption>
        </figure>
        <div class="tools">
          <button class="btn" data-id="addOpp">${L("Add opponent", "Добавить соперника")}</button>
          <button class="btn" data-id="addMate">${L("Add team-mate", "Добавить партнёра")}</button>
          <button class="btn" data-id="addGk">${L("Bring back goalkeeper", "Вернуть вратаря")}</button>
          <button class="btn" data-id="del" disabled>${L("Remove selected", "Убрать выбранного")}</button>
          <button class="btn" data-id="undo" disabled>${L("Undo", "Отменить")}</button>
          <button class="btn" data-id="reset">${L("Reset scene", "Сбросить сцену")}</button>
          <button class="btn" data-id="heat" aria-pressed="false">${L("Danger map", "Карта опасности")}</button>
        </div>
        <div class="heat-legend" data-id="heatLegend" hidden>
          <p>${L("What xG would be if the shooter stood at this point and everyone else stayed put. Move the defenders and the goalkeeper and the map redraws.",
            "Каким был бы xG, если бы бьющий стоял в этой точке при той же расстановке. Двигайте защитников и вратаря — карта перестроится.")}</p>
          <div class="heat-scale"><i data-id="heatBar"></i><span>0</span><span>${fmt(0.2, 1)}</span><span>${L("0.4 and above", "0,4 и выше")}</span></div>
        </div>
      </div>
      <div class="side">
        <section class="board" aria-live="polite">
          <div class="xg-big"><div class="digits" data-id="xg"></div><span>xG<br>${L("goal probability", "вероятность гола")}</span></div>
          <div class="compare" data-id="meters"></div>
          <p class="status" data-id="status"></p>
        </section>
        <p class="card" data-id="card" hidden></p>
        <section class="shoot">
          <div class="shoot-actions">
            <button class="btn primary" data-id="shoot">${L("Shoot", "Пробить")}</button>
            <button class="btn" data-id="shoot100">${L("Shoot 100 times", "Пробить 100 раз")}</button>
          </div>
          <div class="waffle" data-id="waffle" aria-hidden="true"></div>
          <p class="tally" data-id="tally" aria-live="polite"></p>
        </section>
        <div class="facts" data-id="facts"></div>
        <p class="note" data-id="note"></p>
        <p class="warn" data-id="warn" hidden>${L("There is no goalkeeper. The model saw almost no such shots in training, so do not trust this estimate.",
            "Вратаря нет: таких расстановок в обучении почти не было, оценке доверять нельзя.")}</p>
        <section class="controls">
          <h2>${L("Situation", "Ситуация")}</h2>
          <div class="grid2" data-id="cats"></div>
          <div class="flags" data-id="flags"></div>
        </section>
      </div>
    </div>`);
  const q = <T extends Element = HTMLElement>(id: string) => $<T>(root, `[data-id="${id}"]`);
  const svg = $<SVGSVGElement>(root, ".pitch");
  const eyes = eyesView($<SVGSVGElement>(root, ".eyes"));
  const waffle = q("waffle");
  for (let i = 0; i < WAFFLE; i++) waffle.appendChild(h("i"));

  let preset = start, scene: Preset = clone(presets[start]), selected: Sel = -1, history: Preset[] = [];
  let edited = false, raf = 0, base = 0;
  let results: boolean[] = [], tries = 0, goals = 0, busy = false, epoch = 0, disposed = false;
  const ac = new AbortController(), on = { signal: ac.signal }; // обработчики на общем #app снимаются при уходе

  // ---------- поле ----------
  const lines = s("g", {}, svg);
  for (let i = 0; i < DEPTH / 6; i++) s("rect", { x: 0, y: i * 6, width: 80, height: 6, fill: i % 2 ? "var(--field)" : "var(--field-2)" }, lines);
  const pitchLine = { fill: "none", stroke: "var(--field-line)", "stroke-width": 0.3 };
  s("path", { d: `M 0 ${DEPTH} V 0 H 80 V ${DEPTH}`, ...pitchLine }, lines);
  s("rect", { x: 18, y: 0, width: 44, height: 18, ...pitchLine }, lines);
  s("rect", { x: 30, y: 0, width: 20, height: 6, ...pitchLine }, lines);
  s("path", { d: "M 32.7 18 A 10 10 0 0 0 47.3 18", ...pitchLine }, lines);
  s("circle", { cx: 40, cy: 12, r: 0.35, fill: "var(--field-line)" }, lines);
  const net = s("rect", { x: 36, y: -2.4, width: 8, height: 2.4, fill: "#fff", stroke: "var(--ink)", "stroke-width": 0.45 }, lines);
  const heat = s("image", { class: "heat", x: 0, y: 0, width: 80, height: DEPTH, preserveAspectRatio: "none",
    "aria-hidden": "true" });
  lines.insertBefore(heat, lines.children[DEPTH / 6]); // над полосами газона, под разметкой
  const cone = s("polygon", { fill: "var(--model)", opacity: 0.12 }, svg);
  const layer = s("g", {}, svg);
  const ball = s("circle", { r: 0.8, fill: "#fff", stroke: "var(--ink)", "stroke-width": 0.3, opacity: 0 }, svg);

  // ---------- управление ----------
  q("cats").innerHTML = Object.entries(CATS).map(([f, [label, opts]]) =>
    `<label class="sel">${label}<select data-cat="${f}">${Object.entries(opts).map(([v, t]) => `<option value="${v}">${t}</option>`).join("")}</select></label>`).join("");
  q("flags").innerHTML = Object.entries(FLAGS).map(([f, t]) => `<label><input type="checkbox" data-flag="${f}"><span>${t}</span></label>`).join("");

  function syncControls() {
    root.querySelectorAll<HTMLSelectElement>("[data-cat]").forEach(e => { e.value = scene.cat[e.dataset.cat!]; });
    root.querySelectorAll<HTMLInputElement>("[data-flag]").forEach(e => { e.checked = !!scene.flags[e.dataset.flag!]; });
  }
  function showPresets() {
    const strip = $(root, ".presets");
    strip.replaceChildren(...presets.map((p, i) => h("button", { class: "chip", "data-p": i, "aria-pressed": String(i === preset) }, p.name)));
    const info = presets[preset].info, card = q("card");
    card.hidden = !info;
    if (info) {
      card.replaceChildren(h("b", { text: `${info.player} (${info.team})` }),
        `, ${info.where}, ${info.minute}′${L(":", " —")} ${info.goal ? L("goal", "гол") : L("no goal", "не гол")}. ` +
        (edited ? L("The scene has changed, so the StatsBomb comparison is hidden.", "Сцена изменена, сравнение со StatsBomb скрыто.") : L(`StatsBomb xG ${fmt(info.sb)}.`, `xG StatsBomb ${fmt(info.sb)}.`)));
    }
  }
  function resetTally() {
    epoch++; // результат розыгрыша прежней сцены отбрасывается
    results = []; tries = 0; goals = 0;
    waffle.querySelectorAll("i").forEach(i => { i.className = ""; });
    q("tally").textContent = L("Press Shoot: the ball goes in with a probability equal to xG.", "Нажмите «Пробить» — исход разыграется с вероятностью xG.");
    q("status").textContent = ""; // «Гол!» относился к прежней сцене
  }
  function changed() {
    if (!edited) { edited = true; showPresets(); }
    resetTally();
  }
  function push() { history.push(clone(scene)); if (history.length > 100) history.shift(); }
  function load(i: number) {
    preset = i; scene = clone(presets[i]); selected = -1; history = []; edited = false;
    syncControls(); showPresets(); resetTally(); render();
  }

  // ---------- отрисовка ----------
  // ---------- карта опасности ----------
  const canvas = Object.assign(document.createElement("canvas"), { width: HEAT_COLS, height: HEAT_ROWS });
  const ctx = canvas.getContext("2d")!, pixels = ctx.createImageData(HEAT_COLS, HEAT_ROWS);
  let heatOn = false, heatKey = "", heatJob = 0;
  q("heatBar").style.background = `linear-gradient(to right, ${Array.from({ length: 11 }, (_, i) =>
    `rgb(${heatColor(i / 10 * HEAT_MAX).join(",")}) ${i * 10}%`).join(", ")})`;
  /** Пересчёт по клеткам кусками по ~8 мс, от ворот к центру поля: прежняя карта перекрашивается волной. */
  function updateHeat() {
    const key = JSON.stringify([scene.players, scene.cat, scene.flags]); // бьющий карту не меняет
    if (!heatOn || key === heatKey) return;
    heatKey = key;
    const job = ++heatJob, probe: Scene = clone(scene);
    let cell = 0;
    const step = () => {
      if (job !== heatJob || disposed) return;
      const t0 = performance.now();
      for (; cell < HEAT_COLS * HEAT_ROWS && performance.now() - t0 < 8; cell++) {
        const r = Math.floor(cell / HEAT_COLS), c = cell % HEAT_COLS;
        probe.shooter = [119 - 2 * r, 1 + 2 * c];
        pixels.data.set([...heatColor(attentionXg(model, probe)), 235], cell * 4); // сквозь карту чуть видны полосы газона
      }
      ctx.putImageData(pixels, 0, 0);
      heat.setAttribute("href", canvas.toDataURL());
      if (cell < HEAT_COLS * HEAT_ROWS) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }
  function toggleHeat() {
    heatOn = !heatOn;
    q("heat").setAttribute("aria-pressed", String(heatOn));
    q("heatLegend").hidden = !heatOn;
    heat.style.opacity = heatOn ? "1" : "0";
    cone.style.display = heatOn ? "none" : ""; // створ того же цвета мешал бы читать карту
    svg.classList.toggle("heat-on", heatOn); // фишкам — тёмная обводка, иначе бьющий и вратарь сливаются с картой
    if (!heatOn) heatJob++; // незаконченный пересчёт больше не нужен
    heatKey = "";
    updateHeat();
  }

  function render() {
    updateHeat();
    const [sx, sy] = toSvg(Math.max(scene.shooter[0], MIN_X), scene.shooter[1]);
    cone.setAttribute("points", `${sx},${sy} ${POST_LOW},0 ${POST_HIGH},0`);
    layer.replaceChildren();
    const leaders = s("g", { "aria-hidden": "true" }, layer); // выносные линии — под фишками
    const k = Math.max(1, 7 / (svg.clientWidth / 86 || 7)); // на узком экране фишки и подписи крупнее
    svg.style.setProperty("--fs", `${2.1 * k}px`);
    base = attentionXg(model, scene);
    const infl = influence(model, scene, base);
    const top = new Set(infl.map((v, i) => [Math.abs(v), i]).filter(([v]) => v >= 0.01)
      .sort((u, w) => w[0] - u[0]).slice(0, 4).map(([, i]) => i));
    // занятые места на рисунке: фишки и подписи, чтобы подписи не ложились на них и на ворота
    type Box = [number, number, number, number]; // x0, y0, x1, y1
    // у каждой занятой рамки вес: накрыть фишку можно (у текста белая обводка), подпись — почти никогда, край — никогда
    const taken: [Box, number][] = [[[POST_LOW - 1, -3, POST_HIGH + 1, 0.6], 2]];
    const discs = scene.players.map(p => toSvg(Math.max(p.x, MIN_X), p.y));
    discs.forEach(([cx, cy]) => taken.push([[cx - 1.6 * k, cy - 1.6 * k, cx + 1.6 * k, cy + 1.6 * k], 2]));
    taken.push([[sx - 2 * k, sy - 2 * k, sx + 2 * k, sy + 2 * k], 3]);
    const hits = (b: Box) => taken.reduce((n, [t, wt]) => n + (b[0] < t[2] && b[2] > t[0] && b[1] < t[3] && b[3] > t[1] ? wt : 0), 0)
      + (b[0] < 0 || b[2] > 80 || b[1] < -4.5 || b[3] > DEPTH + 1.5 ? 50 : 0);
    /** Лучшее из мест-кандидатов: [x, y базовой линии, привязка, рамка]. */
    const place = (cands: [number, number, string, Box][]) => {
      const best = cands.reduce((a, c) => (hits(c[3]) < hits(a[3]) ? c : a));
      taken.push([best[3], 20]);
      return best;
    };
    scene.players.forEach((p, i) => {
      const [cx, cy] = discs[i];
      const g = s("g", {
        class: `p${i === selected ? " sel" : ""}`, tabindex: 0, "data-i": i, role: "button",
        "aria-label": `${p.gk ? L("goalkeeper", "вратарь") : p.mate ? L("team-mate", "партнёр") : L("opponent", "соперник")}; ${L("without them, xG", "если убрать, xG")} ${fmtDelta(infl[i])}`,
      }, layer);
      s("circle", { cx, cy, r: 3.4 * k, fill: "transparent" }, g);
      s("circle", {
        class: "disc", cx, cy, r: 1.3 * k, fill: p.gk ? "var(--ink)" : p.mate ? "var(--blue)" : "var(--red)",
        stroke: "#fff", "stroke-width": 0.4,
      }, g);
    });
    // подпись на рисунке: xG у самого бьющего, там, где она ничего не закрывает; ставится первой — главная
    const nw = 10.5 * k, nf = 2.7 * k;
    const sides: [number, number, string, Box][] = [
      [sx + 2.6 * k, sy + 0.9 * k, "start", [sx + 2.6 * k, sy - nf * 0.6, sx + 2.6 * k + nw, sy + nf * 0.4]],
      [sx - 2.6 * k, sy + 0.9 * k, "end", [sx - 2.6 * k - nw, sy - nf * 0.6, sx - 2.6 * k, sy + nf * 0.4]],
    ];
    if (sx >= 52) sides.reverse(); // при равенстве — сторона, где больше места
    const [nx, ny, na] = place([
      ...sides,
      [sx, sy + 2.6 * k + nf * 0.75, "middle", [sx - nw / 2, sy + 2.6 * k, sx + nw / 2, sy + 2.6 * k + nf]],
      [sx, sy - 2.6 * k, "middle", [sx - nw / 2, sy - 2.6 * k - nf, sx + nw / 2, sy - 2.6 * k]],
    ]);
    // подписи вклада — после всех фишек: над игроком, а если там ворота или другая фишка — под ним или сбоку;
    // если рядом всё занято — дальше от фишки, с выносной линией
    const spots = (cx: number, cy: number, d: number, side: number, w: number, f: number): [number, number, string, Box][] => [
      [cx, cy - d, "middle", [cx - w, cy - d - f, cx + w, cy - d]],
      [cx, cy + d + f * 0.75, "middle", [cx - w, cy + d, cx + w, cy + d + f]],
      [cx + side, cy + f * 0.35, "start", [cx + side, cy - f * 0.6, cx + side + 2 * w, cy + f * 0.4]],
      [cx - side, cy + f * 0.35, "end", [cx - side - 2 * w, cy - f * 0.6, cx - side, cy + f * 0.4]],
    ];
    const near = (px: number, py: number, b: Box): [number, number] => [Math.min(Math.max(px, b[0]), b[2]), Math.min(Math.max(py, b[1]), b[3])];
    const dist = (px: number, py: number, b: Box) => { const [ex, ey] = near(px, py, b); return Math.hypot(px - ex, py - ey); };
    const toSeg = (px: number, py: number, x1: number, y1: number, x2: number, y2: number) => {
      const dx = x2 - x1, dy = y2 - y1, t = Math.max(0, Math.min(1, ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy || 1)));
      return Math.hypot(px - x1 - t * dx, py - y1 - t * dy);
    };
    const others = [...discs, [sx, sy]];
    scene.players.forEach((_, i) => {
      if (!top.has(i)) return;
      const [cx, cy] = discs[i], w = 3.2 * k, f = 2.1 * k;
      const diag = (d: number): [number, number, string, Box][] => [-1, 1].flatMap(sx_ => [-1, 1].map(sy_ => {
        const x0 = cx + sx_ * d, y0 = cy + sy_ * d, b: Box = sx_ > 0 ? [x0, y0 - f * 0.6, x0 + 2 * w, y0 + f * 0.4] : [x0 - 2 * w, y0 - f * 0.6, x0, y0 + f * 0.4];
        return [x0, y0 + f * 0.35, sx_ > 0 ? "start" : "end", b];
      }));
      const far = [...spots(cx, cy, 4.6 * k, 4.4 * k, w, f), ...diag(4 * k), ...spots(cx, cy, 7.5 * k, 7.5 * k, w, f), ...diag(6.5 * k)];
      // кроме наложений: подпись без линии не должна быть ближе к чужой фишке, чем к своей, подпись с линией —
      // вплотную к чужой фишке, а сама линия — идти через фишки; эти штрафы меньше, чем за наложение и выход за край
      const cost = ([, , , b]: [number, number, string, Box], leader: boolean) => {
        const own = leader ? 2.5 * k : dist(cx, cy, b) + 0.5 * k, [ex, ey] = near(cx, cy, b);
        const rest = others.filter((_, j) => j !== i);
        return hits(b) + (rest.some(([ox, oy]) => dist(ox, oy, b) < own) ? 3 : 0)
          + (leader && rest.some(([ox, oy]) => toSeg(ox, oy, cx, cy, ex, ey) < 1.4 * k) ? 2 : 0);
      };
      const scored = [...spots(cx, cy, 2.1 * k, 1.9 * k, w, f).map(c => ({ c, n: cost(c, false) })), ...far.map(c => ({ c, n: cost(c, true) }))];
      const best = scored.reduce((a, c) => (c.n < a.n ? c : a)).c;
      taken.push([best[3], 20]);
      const [x, y, anchor, b] = best;
      if (far.includes(best)) {
        const [ex, ey] = near(cx, cy, b);
        const len = Math.hypot(ex - cx, ey - cy), r = 1.6 * k;
        s("line", { x1: cx + (ex - cx) / len * r, y1: cy + (ey - cy) / len * r, x2: ex, y2: ey,
          stroke: "var(--muted)", "stroke-width": 0.35 }, leaders);
      }
      s("text", { x, y, "text-anchor": anchor, fill: infl[i] > 0 ? "var(--red)" : "var(--blue)", "aria-hidden": "true" }, layer)
        .textContent = fmtDelta(infl[i]);
    });
    const g = s("g", { class: `p${selected === "s" ? " sel" : ""}`, tabindex: 0, "data-i": "s", role: "button", "aria-label": L("shooter", "бьющий") }, layer);
    s("circle", { cx: sx, cy: sy, r: 3.4 * k, fill: "transparent" }, g);
    s("circle", { class: "disc", cx: sx, cy: sy, r: 1.7 * k, fill: "var(--model)", stroke: "#fff", "stroke-width": 0.45 }, g);
    s("text", { class: "xgnote", x: nx, y: ny, "text-anchor": na, "aria-hidden": "true" }, layer).textContent = `xG ${fmt(base)}`;
    eyes.render(scene, typeof selected === "number" ? selected : -1);
    readout();
  }

  function readout() {
    const geo = geoXg(model, scene), [x, y] = scene.shooter, info = presets[preset].info;
    q("xg").textContent = fmt(base);
    q("miniXg").textContent = fmt(base);
    q("miniGeo").textContent = L(`geometry only ${fmt(geo)}`, `только геометрия ${fmt(geo)}`);
    const rows: [string, number, string][] = [[L("Neural network", "Нейросеть"), base, "var(--model)"], [L("Geometry only", "Только геометрия"), geo, "var(--grey)"]];
    if (info && !edited) rows.push([L("StatsBomb xG", "xG StatsBomb"), info.sb, "var(--blue)"]);
    q("meters").innerHTML = rows.map(([n, v, c]) =>
      `<div class="meter"><span>${n}</span><div class="track"><i style="width:${(v * 100).toFixed(1)}%;background:${c}"></i></div><b>${fmt(v)}</b></div>`).join("");
    const opp = scene.players.filter(p => !p.mate), gk = opp.find(p => p.gk);
    const near = opp.length ? Math.min(...opp.map(p => Math.hypot(p.x - x, p.y - y))) : null;
    const facts: [string, string][] = [
      [L("yards to goal", "до ворот, ярдов"), fmt(distance(x, y), 1)], [L("view of the goal", "угол обзора"), `${Math.round(angle(x, y) * 180 / Math.PI)}°`],
      [L("defenders in the way", "защитников в створе"), String(opp.filter(p => !p.gk && inCone([p.x, p.y], scene.shooter)).length)],
      [L("yards to an opponent", "до соперника, ярдов"), near == null ? "—" : fmt(near, 1)],
      [L("yards to goalkeeper", "вратарь до бьющего"), gk ? fmt(Math.hypot(gk.x - x, gk.y - y), 1) : "—"],
      [L("players on the pitch", "игроков в расстановке"), String(scene.players.length)],
    ];
    q("facts").innerHTML = facts.map(([n, v]) => `<div><b>${v}</b>${n}</div>`).join("");
    const diff = base - geo;
    q("note").textContent = Math.abs(diff) < 0.01 ? L("Player positions and the situation barely change the estimate compared with geometry alone.",
      "Расстановка и ситуация почти не меняют оценку по сравнению с одной геометрией.")
      : L(`Player positions and the situation ${diff > 0 ? "raise" : "lower"} the estimate by ${fmt(Math.abs(diff))} compared with geometry alone.`,
        `Расстановка и ситуация ${diff > 0 ? "повышают" : "снижают"} оценку на ${fmt(Math.abs(diff))} по сравнению с одной геометрией.`);
    q("warn").hidden = !!gk;
    q<HTMLButtonElement>("del").disabled = typeof selected !== "number" || selected < 0;
    q<HTMLButtonElement>("undo").disabled = !history.length;
    q<HTMLButtonElement>("addGk").disabled = !!gk;
  }

  // ---------- розыгрыш удара ----------
  function record(goal: boolean) {
    tries++; if (goal) goals++;
    results.push(goal);
    if (results.length > WAFFLE) results = [goal];
    const cells = waffle.querySelectorAll("i");
    if (results.length === 1) cells.forEach(i => { i.className = ""; });
    cells[results.length - 1].className = goal ? "goal" : "miss";
    q("tally").replaceChildren(L("Shots: ", "Пробито "), h("b", { text: String(tries) }), L(", goals: ", ", забито "), h("b", { text: String(goals) }),
      `${L(", or", " —")} ${pct(goals / tries)}. ${L("The model expects", "Модель ждёт")} ${pct(base)}.`);
  }
  let fades: Animation[] = [];
  function flight(goal: boolean): Promise<void> {
    const [sx, sy] = toSvg(Math.max(scene.shooter[0], MIN_X), scene.shooter[1]);
    const blockers = scene.players.filter(p => !p.mate && !p.gk && inCone([p.x, p.y], scene.shooter));
    const gk = scene.players.find(p => p.gk && !p.mate);
    let tx: number, ty: number;
    if (goal) { tx = POST_LOW + 0.8 + Math.random() * (POST_HIGH - POST_LOW - 1.6); ty = -1.6; }
    else if (blockers.length && Math.random() < 0.4) { [tx, ty] = toSvg(Math.max(blockers[0].x, MIN_X), blockers[0].y); }
    else if (gk && Math.random() < 0.5) { [tx, ty] = toSvg(gk.x, gk.y); }
    else { tx = Math.random() < 0.5 ? POST_LOW - 1.5 - Math.random() * 3 : POST_HIGH + 1.5 + Math.random() * 3; ty = -2; }
    if (reducedMotion()) return Promise.resolve();
    fades.forEach(f => f.cancel()); // иначе прозрачность от прошлого удара прячет мяч
    const [fromX, fromY] = scene.shooter, high = 0.3 + Math.random() * 2; // высота условная: модель её не знает
    const cx = (sx + tx) / 2, cy = Math.min(sy, ty) - 3; // небольшая дуга
    return new Promise(resolve => {
      const t0 = performance.now(), dur = 520;
      ball.setAttribute("opacity", "1");
      const step = (now: number) => {
        const t = Math.min(1, (now - t0) / dur), e = 1 - (1 - t) ** 2;
        const bx = (1 - e) ** 2 * sx + 2 * (1 - e) * e * cx + e * e * tx, by = (1 - e) ** 2 * sy + 2 * (1 - e) * e * cy + e * e * ty;
        ball.setAttribute("cx", String(bx)); ball.setAttribute("cy", String(by));
        eyes.ball(fromX + (120 - ty - fromX) * e, fromY + (tx - fromY) * e, high * e);
        if (t < 1) requestAnimationFrame(step);
        else {
          if (goal) { net.animate([{ fill: "rgba(232,113,10,.45)" }, { fill: "#fff" }], { duration: 700 }); eyes.flash(); }
          fades = [ball, eyes.ballDot].map(b => b.animate([{ opacity: 1 }, { opacity: 0 }], { duration: 500, delay: 250, fill: "forwards" }));
          resolve();
        }
      };
      requestAnimationFrame(step);
    });
  }
  async function shootOnce() {
    if (busy) return;
    busy = true;
    const goal = Math.random() < base, status = q("status"), my = epoch;
    status.textContent = ""; status.className = "status";
    await flight(goal);
    if (disposed) return;
    busy = false;
    if (my !== epoch) return;
    status.textContent = goal ? L("Goal!", "Гол!") : L("No goal", "Не забил");
    status.className = `status${goal ? " goal" : ""}`;
    record(goal);
  }
  async function shootMany() {
    if (busy) return;
    busy = true;
    if (results.length) { results = []; waffle.querySelectorAll("i").forEach(i => { i.className = ""; }); }
    const fast = reducedMotion(), my = epoch;
    for (let i = 0; i < WAFFLE && !disposed && my === epoch; i++) {
      record(Math.random() < base);
      if (!fast && i % 4 === 3) await new Promise(r => setTimeout(r, 16));
    }
    if (disposed) return;
    q("status").textContent = "";
    busy = false;
  }

  // ---------- перетаскивание и клавиатура ----------
  const point = (e: PointerEvent): [number, number] => {
    const pt = svg.createSVGPoint(); pt.x = e.clientX; pt.y = e.clientY;
    const p = pt.matrixTransform(svg.getScreenCTM()!.inverse());
    return [Math.min(120, Math.max(MIN_X, 120 - p.y)), Math.min(80, Math.max(0, p.x))];
  };
  const moveTo = (i: Sel, x: number, y: number) => {
    if (i === "s") scene.shooter = [Math.min(x, 119.5), y];
    else if (i >= 0) { scene.players[i].x = x; scene.players[i].y = y; }
  };
  const focusSel = () => svg.querySelector<SVGGElement>(`.p[data-i="${selected}"]`)?.focus({ preventScroll: true });
  const selOf = (g: Element): Sel => ((g as SVGGElement).dataset.i === "s" ? "s" : Number((g as SVGGElement).dataset.i));
  let drag: Sel | null = null, moved = false;
  svg.addEventListener("pointerdown", e => {
    const g = (e.target as Element).closest(".p");
    if (!g) { selected = -1; render(); return; }
    drag = selected = selOf(g); moved = false;
    svg.setPointerCapture(e.pointerId); e.preventDefault(); render(); focusSel();
  });
  svg.addEventListener("pointermove", e => {
    if (drag === null) return;
    if (!moved) { push(); moved = true; } // шаг истории — только если игрока сдвинули
    moveTo(drag, ...point(e)); changed();
    if (!raf) raf = requestAnimationFrame(() => { raf = 0; render(); });
  });
  const end = () => { if (drag !== null) { drag = null; render(); focusSel(); } };
  svg.addEventListener("pointerup", end);
  svg.addEventListener("pointercancel", end);
  svg.addEventListener("keydown", e => {
    const g = (e.target as Element).closest(".p");
    if (!g) return;
    const i = selOf(g), step = e.shiftKey ? 2 : 0.5;
    const d = ({ ArrowUp: [step, 0], ArrowDown: [-step, 0], ArrowLeft: [0, -step], ArrowRight: [0, step] } as Record<string, number[]>)[e.key];
    if (d) {
      e.preventDefault(); push(); selected = i;
      const [x, y] = i === "s" ? scene.shooter : [scene.players[i as number].x, scene.players[i as number].y];
      moveTo(i, Math.min(120, Math.max(Math.min(x, MIN_X), x + d[0])), Math.min(80, Math.max(0, y + d[1]))); changed(); render(); focusSel();
    } else if ((e.key === "Delete" || e.key === "Backspace") && i !== "s") { e.preventDefault(); selected = i; remove();
      svg.querySelector<SVGGElement>('.p[data-i="s"]')?.focus({ preventScroll: true });
    }
  });
  function remove() {
    if (typeof selected !== "number" || selected < 0) return;
    push(); scene.players.splice(selected, 1); selected = -1; changed(); render();
  }
  function add(kind: "opp" | "mate" | "gk") {
    if (scene.players.length >= 22) return;
    push();
    const n = scene.players.length;
    scene.players.push(kind === "gk" ? { x: 118.5, y: 40, mate: false, gk: true }
      : { x: 102 + (n % 4) * 2, y: 30 + (n * 7) % 20, mate: kind === "mate", gk: false });
    selected = scene.players.length - 1; changed(); render();
  }

  // ---------- события ----------
  root.addEventListener("change", e => {
    const t = e.target as HTMLSelectElement & HTMLInputElement;
    if (t.dataset.cat) {
      const f = t.dataset.cat;
      push(); scene.cat[f] = t.value;
      if (f === "assist_type") scene.cat.pass_height = t.value === "none" ? "none" : scene.cat.pass_height === "none" ? "Ground Pass" : scene.cat.pass_height;
      if (f === "pass_height") scene.cat.assist_type = t.value === "none" ? "none" : scene.cat.assist_type === "none" ? "pass" : scene.cat.assist_type;
      changed(); syncControls(); render();
    } else if (t.dataset.flag) { push(); scene.flags[t.dataset.flag] = t.checked ? 1 : 0; changed(); render(); }
  }, on);
  root.addEventListener("click", e => {
    const t = e.target as Element;
    const chip = t.closest<HTMLElement>("[data-p]");
    if (chip) { load(Number(chip.dataset.p)); return; }
    const id = t.closest<HTMLElement>("[data-id]")?.dataset.id;
    if (id === "addOpp") add("opp");
    else if (id === "addMate") add("mate");
    else if (id === "addGk") add("gk");
    else if (id === "del") remove();
    else if (id === "undo" && history.length) { scene = history.pop()!; selected = -1; syncControls(); resetTally(); render(); }
    else if (id === "reset") load(preset);
    else if (id === "shoot") shootOnce();
    else if (id === "shoot100") shootMany();
    else if (id === "heat") toggleHeat();
  }, on);
  const onKey = (e: KeyboardEvent) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "z" && !(e.target as Element).closest("select, input")) {
      e.preventDefault(); q<HTMLButtonElement>("undo").click();
    }
  };
  document.addEventListener("keydown", onKey, on);
  const ro = new ResizeObserver(() => render());
  ro.observe(svg);

  load(start);
  return () => { disposed = true; ac.abort(); ro.disconnect(); };
}
