// Режим «Матч»: реальный матч из тестовых турниров, карта ударов, накопленный xG и розыгрыш 10 000 раз.
import { int, L, longDate, pair, score as asScore, versus } from "../i18n";
import { loadShots, loadTournaments, minuteLabel, type Match, type Shot, type Tournament } from "../model/data";
import { Simulation, mulberry32 } from "../model/sim";
import { matchEnd, matchMinute, stateAt } from "../model/timeline";
import { $, fmt, h, pct, reducedMotion, s, tooltip } from "../ui/dom";

const RUNS = 10_000;
const DEFAULT = ["euro2024", "3943043"]; // финал Евро-2024
const TEAM = ["var(--home)", "var(--away)"];
const MS_PER_MINUTE = 90, GOAL_PAUSE = 600; // 90 минут за ~8 с и остановка на каждом голе

const result = (m: Match) => asScore(m.score.join(":"));

interface ShotMap { svg: SVGSVGElement; marks: SVGGElement[]; pulse(i: number): void }
interface RaceChart { node: HTMLElement; show(t: number): void }

export function matchView(root: HTMLElement, args: string[]): () => void {
  let alive = true;
  const tip = tooltip();
  let stopSim = () => {}, stopPlay = () => {};
  root.replaceChildren(h("p", { class: "loading", text: L("Loading matches…", "Загружаем матчи…") }));
  (async () => {
    const tournaments = await loadTournaments();
    const t = tournaments.find(x => x.key === args[0]) ?? tournaments.find(x => x.key === DEFAULT[0])!;
    const match = t.matches.find(m => String(m.id) === args[1]) ?? t.matches.find(m => String(m.id) === DEFAULT[1]) ?? t.matches.at(-1)!;
    const shots = (await loadShots(t.key))[String(match.id)] ?? [];
    if (!alive) return;
    root.replaceChildren();
    const layout = h("div", { class: "match-layout" });
    root.append(
      h("h1", { text: L("Who deserved to win?", "Кто заслуживал победы?") }),
      h("p", { class: "lede", text: L("Real matches from international tournaments, 2021–2025: where the shots came from, how dangerous they were, and how the match would end if you played it again 10,000 times.",
        "Реальные матчи турниров сборных 2021–2025: где били, насколько опасно и чем закончился бы матч, если сыграть его заново 10 000 раз.") }),
      layout,
    );
    layout.append(picker(tournaments, t, match), detail(t, match, shots));
    const list = $(layout, ".mlist"), row = $(list, '.mrow[aria-current="true"]');
    if (row) list.scrollTop = row.offsetTop - (list.clientHeight - row.offsetHeight) / 2; // без прокрутки окна
  })().catch(err => {
    if (alive) root.replaceChildren(h("p", { class: "error", text: L(`The matches did not load: ${err.message}. Refresh the page.`, `Не удалось загрузить матчи: ${err.message}. Обновите страницу.`) }));
  });

  // ---------- список матчей ----------
  function picker(tournaments: Tournament[], t: Tournament, current: Match): HTMLElement {
    const select = h("select", { "aria-label": L("Tournament", "Турнир") },
      ...tournaments.map(x => h("option", { value: x.key, ...(x.key === t.key ? { selected: "" } : {}) }, x.title)));
    const search = h("input", { type: "search", placeholder: L("Team", "Команда"), "aria-label": L("Find a match by team", "Найти матч по команде") });
    const list = h("div", { class: "mlist" });
    const fill = () => {
      const q = search.value.trim().toLowerCase();
      list.replaceChildren();
      let stage = "";
      for (const m of t.matches) {
        if (q && !`${m.home} ${m.away}`.toLowerCase().includes(q)) continue;
        const st = m.stage.split(",")[0];
        if (st !== stage) { stage = st; list.append(h("h3", { text: st })); }
        list.append(h("a", { class: "mrow", href: `#/match/${t.key}/${m.id}`, "aria-current": String(m.id === current.id) },
          h("span", { text: versus(m.home, m.away) }),
          h("span", { class: "sc", text: `${result(m)}${m.pens ? "*" : ""}` }),
          h("small", { text: `xG ${pair(fmt(m.xg[0], 1), fmt(m.xg[1], 1))}` })));
      }
      if (!list.children.length) list.append(h("p", { class: "muted", text: L("No such matches in this tournament.", "Таких матчей в турнире нет.") }));
    };
    select.addEventListener("change", () => {
      const next = tournaments.find(x => x.key === select.value)!;
      location.hash = `#/match/${next.key}/${next.matches.at(-1)!.id}`;
    });
    search.addEventListener("input", fill);
    fill();
    return h("aside", { class: "picker" }, select, search, list);
  }

  // ---------- матч ----------
  function detail(t: Tournament, m: Match, shots: Shot[]): HTMLElement {
    const box = h("div");
    const notes: string[] = [];
    if (m.pens) notes.push(L(`${m.pens[0]}–${m.pens[1]} on penalties`, `по пенальти ${m.pens[0]}:${m.pens[1]}`));
    if (m.own[0] || m.own[1]) notes.push(`${L("own goals", "автоголы")}: ${[m.own[0] && `${m.own[0]} ${L("in favour of", "в пользу")} ${m.home}`, m.own[1] && `${m.own[1]} ${L("in favour of", "в пользу")} ${m.away}`].filter(Boolean).join(", ")}`);
    box.append(h("section", { class: "board scorebar", "aria-label": L("Score and xG", "Счёт и xG") },
      h("div", { class: "team h" }, h("span", { class: "swatch", style: `background:${TEAM[0]}` }), m.home),
      h("div", { class: "digits", text: result(m) }),
      h("div", { class: "team a" }, m.away, h("span", { class: "swatch", style: `background:${TEAM[1]}` })),
      h("div", { class: "xgline" }, L("Model xG ", "xG модели "), h("b", { text: pair(fmt(m.xg[0]), fmt(m.xg[1])) }),
        h("span", { class: "sbline" })),
      h("div", { class: "meta", text: [t.title, m.stage, longDate(m.date), ...notes].join(", ") })));

    const map = shotMap(t, m, shots), race = raceChart(m, shots);
    const panels = h("div", { class: "panels" });
    panels.append(
      h("figure", {}, map.svg, h("figcaption", { text: L(
        `Each circle is a shot, its area is xG, and a filled one is a goal. ${m.home} attack to the right, ${m.away} to the left. Click a shot to open it in the Shot section.`,
        `Каждый круг — удар, площадь — xG, заливка — гол. ${m.home} атакует вправо, ${m.away} — влево. Нажмите на удар, чтобы открыть его в «Ударе».`) })),
      h("figure", {}, race.node, h("figcaption", { text: L("Cumulative xG over the match; dots are goals. Penalties use StatsBomb xG.",
        "Накопленный xG по ходу матча; точки — голы. Пенальти посчитаны по xG StatsBomb.") })),
    );
    box.append(playback(m, shots, $(box, ".scorebar"), map, race), panels, simulation(m, shots), shotTable(t, m, shots));
    return box;
  }

  /** Ход матча: кнопка и ползунок минут управляют счётом, картой ударов и графиком. Сразу показан конец матча. */
  function playback(m: Match, shots: Shot[], board: HTMLElement, map: ShotMap, race: RaceChart): HTMLElement {
    const end = matchEnd(shots), minutes = shots.map(matchMinute);
    const digits = $(board, ".digits"), xg = $(board, ".xgline b"), sb = $(board, ".sbline");
    const button = h("button", { class: "btn", type: "button" });
    const slider = h("input", { type: "range", min: 0, max: end, step: 1, value: end, "aria-label": L("Match minute", "Минута матча") });
    const clock = h("span", { class: "clock", "aria-hidden": "true" });
    const event = h("p", { class: "note" });
    let t = end, playing = false, raf = 0, before = 0, hold = 0;

    /** Показывает минуту t; true — если с прошлого показа забит гол. */
    const show = (live = false): boolean => {
      const st = stateAt(m, shots, t);
      let goal = false;
      minutes.forEach((minute, i) => {
        const appeared = map.marks[i].classList.contains("later") && minute <= t;
        map.marks[i].classList.toggle("later", minute > t);
        if (live && appeared && shots[i].g) { goal = true; map.pulse(i); }
      });
      race.show(t);
      const score = asScore(st.score.join(":"));
      if (live && digits.textContent !== score) digits.animate([{ transform: "scale(1.12)" }, { transform: "none" }], { duration: 300, easing: "ease-out" });
      digits.textContent = score;
      xg.textContent = pair(fmt(st.xg[0]), fmt(st.xg[1]));
      sb.textContent = `${L("StatsBomb xG", "xG StatsBomb")} ${pair(fmt(st.sb[0]), fmt(st.sb[1]))}`;
      slider.value = String(t);
      slider.style.setProperty("--pos", `${t / end * 100}%`);
      slider.setAttribute("aria-valuetext", L(`minute ${Math.ceil(t)}, score ${score}`, `${Math.ceil(t)}-я минута, счёт ${score}`));
      clock.textContent = `${Math.ceil(t)}′`; // как в трансляции: 46:30 — это 47-я минута
      const sh = st.last;
      event.textContent = t >= end && !playing ? L("The match minute by minute.", "Ход матча по минутам.")
          + (m.own[0] || m.own[1] ? L(" The data has no times for own goals, so they are added at the end.", " Минут автоголов в данных нет: они добавятся в конце.") : "")
        : sh ? `${minuteLabel(sh.m, sh.p)}′ ${sh.pl} (${sh.t ? m.away : m.home}): ${sh.g ? L("goal", "гол") : L("no goal", "не гол")}, xG ${fmt(sh.xg)}` : L("The match has started, no shots yet.", "Матч начался, ударов ещё не было.");
      return goal;
    };
    const setPlaying = (on: boolean) => {
      playing = on;
      cancelAnimationFrame(raf);
      slider.step = on ? "any" : "1"; // при проигрыше ползунок идёт плавно, с клавиатуры — по минуте
      button.textContent = on ? L("Pause", "Пауза") : t < end ? L("Resume", "Продолжить") : L("Play the match", "Проиграть матч");
    };
    const frame = (now: number) => {
      const dt = Math.min(100, now - before); // вкладка была скрыта — продолжаем с того же места
      before = now;
      if (hold > 0) hold -= dt;
      else {
        t = Math.min(end, t + dt / MS_PER_MINUTE);
        if (show(true)) hold = GOAL_PAUSE;
      }
      if (t >= end && hold <= 0) { setPlaying(false); show(); } else raf = requestAnimationFrame(frame);
    };
    button.addEventListener("click", () => {
      if (playing) { setPlaying(false); return; }
      if (t >= end) { t = 0; hold = 0; show(); }
      setPlaying(true);
      before = performance.now();
      raf = requestAnimationFrame(frame);
    });
    slider.addEventListener("input", () => { t = Number(slider.value); hold = 0; setPlaying(false); show(); });
    stopPlay = () => cancelAnimationFrame(raf);
    button.hidden = reducedMotion(); // без анимаций остаётся ползунок
    setPlaying(false);
    show();
    return h("section", { class: "playback", "aria-label": L("Match playback", "Ход матча") }, button, slider, clock, event);
  }

  function shotMap(t: Tournament, m: Match, shots: Shot[]): ShotMap {
    const svg = s("svg", { class: "chart", viewBox: "-2 -2 124 84", role: "img", "aria-label": L(`Shot map, shots: ${shots.length}`, `Карта ударов: ${shots.length}`) });
    for (let i = 0; i < 12; i++) s("rect", { x: i * 10, y: 0, width: 10, height: 80, fill: i % 2 ? "var(--field)" : "var(--field-2)" }, svg);
    const pitchLine = { fill: "none", stroke: "var(--field-line)", "stroke-width": 0.35 };
    s("rect", { x: 0, y: 0, width: 120, height: 80, ...pitchLine }, svg);
    s("path", { d: "M 60 0 V 80", ...pitchLine }, svg);
    s("circle", { cx: 60, cy: 40, r: 10, ...pitchLine }, svg);
    for (const [x, w] of [[0, 18], [102, 18], [0, 6], [114, 6]]) s("rect", { x, y: w === 18 ? 18 : 30, width: w, height: w === 18 ? 44 : 20, ...pitchLine }, svg);
    s("rect", { x: -1.6, y: 36, width: 1.6, height: 8, ...pitchLine }, svg);
    s("rect", { x: 120, y: 36, width: 1.6, height: 8, ...pitchLine }, svg);
    const marks: SVGGElement[] = [];
    const order = shots.map((sh, i) => ({ sh, i })).sort((a, b) => b.sh.xg - a.sh.xg); // крупные снизу
    for (const { sh, i } of order) {
      const [x, y] = sh.t ? [120 - sh.x, 80 - sh.y] : [sh.x, sh.y];
      const r = 0.9 + 3.4 * Math.sqrt(sh.xg), team = sh.t ? m.away : m.home;
      const label = `${minuteLabel(sh.m, sh.p)}′, ${sh.pl} (${team}): xG ${fmt(sh.xg)}${sh.pen ? L(", penalty", ", пенальти") : ""}${L(",", " —")} ${sh.g ? L("goal", "гол") : L("no goal", "не гол")}`;
      const g = s("g", { tabindex: sh.pen ? -1 : 0, role: sh.pen ? "img" : "link", "aria-label": label, class: "shot", style: sh.pen ? "" : "cursor:pointer" }, svg);
      marks[i] = g;
      s("circle", { cx: x, cy: y, r: Math.max(r, 2.4), fill: "transparent" }, g);
      s("circle", {
        class: "dot", cx: x, cy: y, r, fill: TEAM[sh.t], "fill-opacity": sh.g ? 1 : 0.28, stroke: sh.g ? "#fff" : TEAM[sh.t],
        "stroke-width": sh.g ? 0.5 : 0.35,
      }, g);
      const open = () => { if (!sh.pen) location.hash = `#/udar/${t.key}/${m.id}/${i}`; };
      g.addEventListener("click", open);
      g.addEventListener("keydown", e => { if (e.key === "Enter") open(); });
      g.addEventListener("pointerenter", e => tip.show([
        h("b", { text: `${sh.pl}` }), h("br"), `${team}, ${minuteLabel(sh.m, sh.p)}′${sh.pen ? L(", penalty", ", пенальти") : ""}`, h("br"),
        L(`Model xG ${fmt(sh.xg)}, StatsBomb ${fmt(sh.sb)}`, `xG модели ${fmt(sh.xg)}, StatsBomb ${fmt(sh.sb)}`), h("br"), sh.g ? L("Goal", "Гол") : L("No goal", "Не гол"),
      ], e.clientX, e.clientY));
      g.addEventListener("pointerleave", () => tip.hide());
    }
    /** Круг, расходящийся от гола. */
    const pulse = (i: number) => {
      const dot = $<SVGCircleElement>(marks[i], ".dot");
      const ring = s("circle", { class: "ring", cx: dot.getAttribute("cx")!, cy: dot.getAttribute("cy")!, r: dot.getAttribute("r")!,
        fill: "none", stroke: TEAM[shots[i].t], "stroke-width": 0.5 }, svg);
      ring.animate([{ transform: "scale(1)", opacity: 0.9 }, { transform: "scale(4)", opacity: 0 }], { duration: 700, easing: "ease-out" })
        .onfinish = () => ring.remove();
    };
    return { svg, marks, pulse };
  }

  function raceChart(m: Match, shots: Shot[]): RaceChart {
    // узкий viewBox — подписи крупнее на экране; на телефоне ещё уже, чтобы текст не мельчал
    const W = matchMedia("(max-width: 640px)").matches ? 360 : 460, H = 300, pad = { l: 34, r: 132, t: 12, b: 28 };
    const end = matchEnd(shots);
    const series = [0, 1].map(side => {
      let acc = 0;
      const pts = [{ m: 0, v: 0, goal: false }];
      for (const sh of shots.filter(x => x.t === side)) { acc += sh.xg; pts.push({ m: matchMinute(sh), v: acc, goal: !!sh.g }); }
      return pts;
    });
    const top = Math.max(0.5, Math.ceil(Math.max(...series.map(p => p.at(-1)!.v)) * 2) / 2);
    const X = (mm: number) => pad.l + (mm / end) * (W - pad.l - pad.r), Y = (v: number) => H - pad.b - (v / top) * (H - pad.t - pad.b);
    const svg = s("svg", { class: "chart", viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `${L("Cumulative xG", "Накопленный xG")}: ${m.home} ${fmt(m.xg[0])}, ${m.away} ${fmt(m.xg[1])}` });
    for (let v = 0; v <= top + 1e-9; v += top > 2 ? 1 : 0.5) {
      s("line", { x1: pad.l, x2: W - pad.r, y1: Y(v), y2: Y(v), stroke: "var(--hair)" }, svg);
      s("text", { x: pad.l - 8, y: Y(v) + 4, "text-anchor": "end" }, svg).textContent = fmt(v, 1);
    }
    for (let mm = 0; mm <= end; mm += W < 400 && end > 90 ? 30 : 15) s("text", { x: X(mm), y: H - 8, "text-anchor": "middle" }, svg).textContent = String(mm);
    const labels: { y: number; side: number }[] = [];
    // линии открываются до текущей минуты прямоугольником отсечения
    const shown = s("rect", { x: 0, y: -10, height: H + 20 }, s("clipPath", { id: "race-shown" }, svg));
    const goals: { m: number; dot: SVGElement }[] = [];
    series.forEach((pts, side) => {
      let d = `M ${X(0)} ${Y(0)}`;
      for (const p of pts.slice(1)) d += ` H ${X(p.m)} V ${Y(p.v)}`;
      d += ` H ${X(end)}`;
      s("path", { d, fill: "none", stroke: TEAM[side], "stroke-width": 2, "stroke-linejoin": "round", "clip-path": "url(#race-shown)" }, svg);
      for (const p of pts.filter(p => p.goal)) goals.push({ m: p.m, dot: s("circle", { cx: X(p.m), cy: Y(p.v), r: 5, fill: TEAM[side], stroke: "var(--paper)", "stroke-width": 2 }, svg) });
      labels.push({ y: Y(pts.at(-1)!.v), side });
    });
    // подписи у концов линий, разведённые по вертикали; длинное название переносится, иначе вылезает за край
    // в поле подписи помещается ~14 знаков: перенос по пробелу или после дефиса, иначе xG — второй строкой
    const rows = (side: number) => {
      const name = side ? m.away : m.home, xg = fmt(m.xg[side]);
      if (name.length + xg.length < 14) return [`${name} ${xg}`];
      const cut = Math.max(name.lastIndexOf(" "), name.lastIndexOf("-") + 1);
      const head = name.slice(0, cut).trim(), tail = `${name.slice(cut).trim()} ${xg}`;
      return cut > 0 && tail.length <= 14 ? [head, tail] : [name, xg];
    };
    labels.sort((a, b) => a.y - b.y);
    const gap = 9 * (rows(labels[0].side).length + rows(labels[1].side).length);
    if (labels[1].y - labels[0].y < gap) { const mid = (labels[0].y + labels[1].y) / 2; labels[0].y = mid - gap / 2; labels[1].y = mid + gap / 2; }
    // верхняя подпись в две строки не должна уходить выше графика
    labels[0].y = Math.max(labels[0].y, 11 + (rows(labels[0].side).length - 1) * 8);
    labels[1].y = Math.max(labels[1].y, labels[0].y + gap);
    const finals = s("g", {}, svg); // итог у концов линий виден только в конце матча
    for (const { y, side } of labels) {
      const lines = rows(side), t = s("text", { class: "lbl", x: W - pad.r + 10, y: y + 4 - (lines.length - 1) * 8 }, finals);
      lines.forEach((line, i) => { s("tspan", { x: W - pad.r + 10, dy: i ? 16 : 0 }, t).textContent = line; });
    }
    const playhead = s("line", { y1: pad.t, y2: H - pad.b, stroke: "var(--ink)", "stroke-width": 1 }, svg);
    let now = end;
    const show = (t: number) => {
      now = t;
      shown.setAttribute("width", String(t < end ? X(t) : W));
      for (const g of goals) g.dot.setAttribute("visibility", g.m <= t ? "visible" : "hidden");
      finals.setAttribute("visibility", t < end ? "hidden" : "visible");
      playhead.setAttribute("visibility", t < end ? "visible" : "hidden");
      playhead.setAttribute("x1", String(X(t))); playhead.setAttribute("x2", String(X(t)));
    };
    // подсказка с перекрестием
    const cross = s("line", { y1: pad.t, y2: H - pad.b, stroke: "var(--muted)", "stroke-dasharray": "3 3", opacity: 0 }, svg);
    const hit = s("rect", { x: pad.l, y: pad.t, width: W - pad.l - pad.r, height: H - pad.t - pad.b, fill: "transparent" }, svg);
    const at = (pts: { m: number; v: number }[], mm: number) => pts.filter(p => p.m <= mm).at(-1)!.v;
    hit.addEventListener("pointermove", e => {
      const box = svg.getBoundingClientRect(), mm = Math.max(0, Math.min(now, ((e.clientX - box.left) / box.width * W - pad.l) / (W - pad.l - pad.r) * end));
      cross.setAttribute("x1", String(X(mm))); cross.setAttribute("x2", String(X(mm))); cross.setAttribute("opacity", "1");
      tip.show([h("b", { text: L(`Minute ${Math.ceil(mm)}`, `${Math.ceil(mm)}-я минута`) }), h("br"), `${m.home}: xG ${fmt(at(series[0], mm))}`, h("br"), `${m.away}: xG ${fmt(at(series[1], mm))}`], e.clientX, e.clientY);
    });
    hit.addEventListener("pointerleave", () => { cross.setAttribute("opacity", "0"); tip.hide(); });
    const legend = h("div", { class: "chart-legend" },
      h("span", {}, h("span", { class: "swatch", style: `background:${TEAM[0]};margin-left:0` }), m.home),
      h("span", {}, h("span", { class: "swatch", style: `background:${TEAM[1]};margin-left:0` }), m.away));
    return { node: h("div", {}, legend, svg as unknown as Node), show };
  }

  function simulation(m: Match, shots: Shot[]): HTMLElement {
    const home = shots.filter(x => x.t === 0).map(x => x.xg), away = shots.filter(x => x.t === 1).map(x => x.xg);
    const real = `${m.score[0] - m.own[0]}:${m.score[1] - m.own[1]}`;
    const button = h("button", { class: "btn primary", text: L(`Play it ${int(RUNS)} times`, `Сыграть ${int(RUNS)} раз`) });
    const counter = h("span", { class: "muted", "aria-live": "polite" });
    const bar = h("div", { class: "outcome", role: "img" });
    const legend = h("div", { class: "outcome-legend" });
    const scores = h("div", { class: "scores", "aria-hidden": "true" });
    const verdict = h("p", { class: "note" });
    const section = h("section", { class: "simulate" },
      h("div", { class: "sim-head" }, h("h2", { text: L(`If you played this match ${int(RUNS)} times`, `Если сыграть этот матч ${int(RUNS)} раз`) }), button, counter),
      h("p", { class: "note", text: L("Every shot is taken again and goes in with the probability of its xG. This shows who created more and how lucky the finishing was. Own goals and penalty shoot-outs are left out.",
        "Каждый удар заново забивается с вероятностью своего xG. Так видно, кто создал больше и насколько повезло с реализацией. Автоголы и серия пенальти в розыгрыш не входят.") }),
      bar, legend, scores, verdict);

    const draw = (sim: Simulation) => {
      const o = sim.outcome();
      bar.replaceChildren(...([["home", TEAM[0]], ["draw", "var(--draw)"], ["away", TEAM[1]]] as const)
        .map(([k, c]) => h("div", { style: `flex:0 0 calc(${(o[k] * 100).toFixed(2)}% - 2px);background:${c}` })));
      bar.setAttribute("aria-label", L(`${m.home} win ${pct(o.home)}, draw ${pct(o.draw)}, ${m.away} win ${pct(o.away)}`,
        `Победа ${m.home} ${pct(o.home)}, ничья ${pct(o.draw)}, победа ${m.away} ${pct(o.away)}`));
      legend.replaceChildren(
        h("span", {}, h("span", { class: "swatch", style: `background:${TEAM[0]};margin-left:0` }), L(`${m.home} win: ${pct(o.home)}`, `Победа: ${m.home} — ${pct(o.home)}`)),
        h("span", {}, h("span", { class: "swatch", style: "background:var(--draw);margin-left:0" }), L(`Draw: ${pct(o.draw)}`, `Ничья — ${pct(o.draw)}`)),
        h("span", {}, h("span", { class: "swatch", style: `background:${TEAM[1]};margin-left:0` }), L(`${m.away} win: ${pct(o.away)}`, `Победа: ${m.away} — ${pct(o.away)}`)));
      const top = sim.topScores(8);
      if (!top.some(x => x.score === real)) top[top.length - 1] = { score: real, share: (sim.scores.get(real) ?? 0) / Math.max(sim.runs, 1) };
      const max = Math.max(...top.map(x => x.share), 0.01);
      scores.replaceChildren(...top.map(x => h("div", { class: x.score === real ? "real" : "" },
        h("b", { text: pct(x.share) }), h("i", { style: `height:${(x.share / max) * 100}px` }), h("span", { text: asScore(x.score) }))));
      counter.textContent = L(`${int(sim.runs)} of ${int(RUNS)}`, `${int(sim.runs)} из ${int(RUNS)}`);
      const share = (sim.scores.get(real) ?? 0) / Math.max(sim.runs, 1);
      const fav = o.home > o.away ? m.home : m.away, favP = Math.max(o.home, o.away);
      const even = Math.abs(o.home - o.away) < 0.1;
      verdict.textContent = L(
        `The real score without own goals, ${asScore(real)}, came up in ${pct(share)} of replays. ${even ? "On chances, the match was even." : `On chances, ${fav} were the stronger side: they win ${pct(favP)} of replays.`}`,
        `Счёт без автоголов ${real} выпал в ${pct(share)} розыгрышей. ${even ? "По моментам матч был равным." : `По моментам сильнее была команда ${fav}: она побеждает в ${pct(favP)} розыгрышей.`}`);
    };

    const run = () => {
      stopSim();
      const sim = new Simulation(home, away);
      let stopped = false;
      stopSim = () => { stopped = true; };
      button.disabled = true;
      if (reducedMotion()) { sim.run(RUNS); draw(sim); button.disabled = false; return; }
      const tick = () => {
        if (stopped) return;
        sim.run(250); draw(sim);
        if (sim.runs < RUNS) requestAnimationFrame(tick); else { button.disabled = false; button.textContent = L("Play again", "Сыграть ещё раз"); }
      };
      requestAnimationFrame(tick);
    };
    button.addEventListener("click", run);
    // сразу показываем итог, повторный запуск анимирует розыгрыш
    const first = new Simulation(home, away, mulberry32(m.id)); // одинаковый итог при каждой загрузке
    first.run(RUNS);
    draw(first);
    return section;
  }

  function shotTable(t: Tournament, m: Match, shots: Shot[]): HTMLElement {
    const rows = shots.map((sh, i) => h("tr", { class: sh.g ? "goal" : "" },
      h("td", { class: "n", text: `${minuteLabel(sh.m, sh.p)}′` }),
      h("td", {}, h("span", { class: "swatch", style: `background:${TEAM[sh.t]};margin-left:0` }), sh.t ? m.away : m.home),
      h("td", { text: sh.pl + (sh.pen ? L(" (penalty)", " (пенальти)") : "") }),
      h("td", { class: "n", text: fmt(sh.xg) }),
      h("td", { class: "n", text: fmt(sh.sb) }),
      h("td", { text: sh.g ? L("goal", "гол") : "—" }),
      h("td", {}, sh.pen ? "" : h("a", { href: `#/udar/${t.key}/${m.id}/${i}`, text: L("Open", "Открыть") }))));
    return h("details", { class: "all-shots" },
      h("summary", { text: L(`All shots of the match: ${shots.length}`, `Все удары матча: ${shots.length}`) }),
      h("div", { class: "scroll-x" }, h("table", { class: "shots-table" },
        h("thead", {}, h("tr", {}, ...[L("Minute", "Минута"), L("Team", "Команда"), L("Player", "Игрок"), "xG", "StatsBomb", L("Outcome", "Исход"), ""].map((c, i) => h("th", { class: i === 0 || i === 3 || i === 4 ? "n" : "", text: c })))),
        h("tbody", {}, ...rows))));
  }

  return () => { alive = false; stopSim(); stopPlay(); tip.remove(); };
}
