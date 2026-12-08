// Режим «Вратари»: post-shot xG и сколько голов вратарь спас сверх среднего. Данные — src/psxg.py.
import { loadKeepers, loadSkill, type Keeper, type KeeperGroup, type Skill, type SkillMetric } from "../model/data";
import { fmt, h, pct, reducedMotion, s, tooltip } from "../ui/dom";

// качество на ударах в створ турниров, которых модель не видела (src/psxg.py)
const QUALITY: [string, string, string, string, string][] = [
  ["Мужские турниры, 1864 удара", "0,385", "0,882", "0,600", "0,763"],
  ["Женские турниры, 784 удара", "0,419", "0,856", "0,622", "0,766"],
];

const signed = (v: number) => (v >= 0.05 ? "+" : v <= -0.05 ? "−" : "") + fmt(Math.abs(v), 1);
const saved = (k: Keeper) => k.psxg - k.goals;
const side = (k: Keeper) => (saved(k) > k.band ? "above" : saved(k) < -k.band ? "below" : "inside");
const VERDICT = {
  above: "Выше полосы: спас больше, чем объясняет удача.",
  below: "Ниже полосы: пропустил больше, чем объясняет невезение.",
  inside: "В пределах полосы: от среднего вратаря не отличить, такой результат мог дать и случай.",
};
// навык или удача: короткие подписи и цвета линий; xG за удар — проверка метода, поэтому пунктиром
const SKILL_LOOK: Record<string, [string, string, string?]> = {
  keeper: ["вратарь", "var(--model)"], finishing: ["голы − xG", "var(--blue)"],
  execution: ["PSxG − xG", "var(--ink)"], selection: ["xG за удар", "var(--grey)", "5 4"],
};
const share = (m: SkillMetric, n: number, tau2 = m.tau2) => (tau2 > 0 ? n * tau2 / (n * tau2 + m.noise) : 0);
const halfAt = (m: SkillMetric, tau2: number) => (tau2 > 0 ? m.noise / tau2 : Infinity); // ударов до доли навыка 1/2
const round2 = (v: number) => (v === Infinity ? v : v < 10 ? Math.round(v) : Number(v.toPrecision(2)));
const shown = (v: number) => (v === Infinity ? "∞" : round2(v).toLocaleString("ru-RU"));

const plural = (n: number, one: string, few: string, many: string) =>
  n % 10 === 1 && n % 100 !== 11 ? one : [2, 3, 4].includes(n % 10) && ![12, 13, 14].includes(n % 100) ? few : many;
const shotsWord = (n: number) => plural(n, "удар", "удара", "ударов");
const onShots = (n: number) => `на ${n} ${plural(n, "ударе", "ударах", "ударах")}`;

function zeroNote(skill: Skill): string {
  const zero = skill.metrics.filter(m => m.tau2Lo <= 0).map(m => `«${m.title}»`);
  if (!zero.length) return "Интервал — бутстрэп по игрокам; ни у одной метрики он не включает нулевой навык.";
  const list = zero.length > 1 ? `${zero.slice(0, -1).join(", ")} и ${zero.at(-1)}` : zero[0];
  return `Интервал — бутстрэп по игрокам. У ${zero.length > 1 ? "метрик" : "метрики"} ${list} он включает нулевой навык: одного сезона мало, чтобы доказать, что навык вообще есть.`;
}

function skillSection(skill: Skill, tip: ReturnType<typeof tooltip>): HTMLElement {
  const by = Object.fromEntries(skill.metrics.map(m => [m.key, m]));
  const seasonOf = (m: SkillMetric) => (m.key === "keeper" ? skill.season.keeper : skill.season.shooter);
  const narrow = matchMedia("(max-width: 600px)").matches; // на телефоне уже, чтобы подписи не мельчали
  const W = narrow ? 420 : 640, H = narrow ? 300 : 270, pad = { l: 44, r: 92, t: 10, b: 38 }, N0 = 10, N1 = 3000;
  const X = (n: number) => pad.l + (W - pad.l - pad.r) * Math.log(n / N0) / Math.log(N1 / N0);
  const Y = (r: number) => H - pad.b - (H - pad.t - pad.b) * r;
  const svg = s("svg", { class: "chart skill", viewBox: `0 0 ${W} ${H}`, role: "img",
    "aria-label": `Доля навыка в рейтинге в зависимости от числа ударов. На сезоне: ${skill.metrics.map(m => `${SKILL_LOOK[m.key][0]} ${pct(share(m, seasonOf(m)))}`).join(", ")}` });
  const [s0, s1] = [skill.season.shooter, skill.season.keeper].sort((a, b) => a - b);
  s("rect", { x: X(s0) - 2, y: pad.t, width: X(s1) - X(s0) + 4, height: H - pad.t - pad.b, fill: "var(--paper-2)" }, svg);
  s("text", { x: X(s1) + 6, y: Y(0.6) }, svg).textContent = "один сезон";
  for (const r of [0, 0.25, 0.5, 0.75, 1]) {
    s("path", { d: `M ${pad.l} ${Y(r)} H ${W - pad.r}`, stroke: "var(--hair)", "stroke-width": r === 0.5 ? 1.2 : 0.8 }, svg);
    s("text", { x: pad.l - 8, y: Y(r) + 4, "text-anchor": "end" }, svg).textContent = pct(r);
  }
  for (const n of [10, 30, 100, 300, 1000, 3000]) s("text", { x: X(n), y: H - pad.b + 18, "text-anchor": "middle" }, svg).textContent = n.toLocaleString("ru-RU");
  s("text", { x: (pad.l + W - pad.r) / 2, y: H - 4, "text-anchor": "middle" }, svg).textContent = "ударов в рейтинге (у вратаря — в створ)";
  const grid = Array.from({ length: 81 }, (_, i) => N0 * (N1 / N0) ** (i / 80));
  for (const m of skill.metrics) {
    const [label, color, dash] = SKILL_LOOK[m.key];
    s("path", { d: grid.map((n, i) => `${i ? "L" : "M"} ${X(n).toFixed(1)} ${Y(share(m, n)).toFixed(1)}`).join(" "), fill: "none",
      stroke: color, "stroke-width": 2, "stroke-dasharray": dash ?? "none", "stroke-linejoin": "round" }, svg);
    s("text", { class: "lbl", x: W - pad.r + 6, y: Y(share(m, N1)) + 4 }, svg).textContent = label; // текст — чернилами, цвет несёт линия
  }
  const cross = s("line", { y1: pad.t, y2: H - pad.b, stroke: "var(--muted)", "stroke-width": 1, opacity: 0 }, svg);
  const hit = s("rect", { x: pad.l, y: pad.t, width: W - pad.l - pad.r, height: H - pad.t - pad.b, fill: "transparent" }, svg);
  hit.addEventListener("pointermove", e => {
    const box = svg.getBoundingClientRect(), x = (e.clientX - box.left) / box.width * W;
    const n = Math.round(N0 * (N1 / N0) ** Math.min(1, Math.max(0, (x - pad.l) / (W - pad.l - pad.r))));
    cross.setAttribute("x1", String(X(n))); cross.setAttribute("x2", String(X(n))); cross.setAttribute("opacity", "1");
    tip.show([h("b", { text: `${n.toLocaleString("ru-RU")} ${shotsWord(n)}: доля навыка` }),
      ...skill.metrics.flatMap(m => [h("br"), `${SKILL_LOOK[m.key][0]}: ${pct(share(m, n))}`])], e.clientX, e.clientY);
  });
  hit.addEventListener("pointerleave", () => { cross.setAttribute("opacity", "0"); tip.hide(); });
  const legend = h("div", { class: "chart-legend" }, ...skill.metrics.map(m =>
    h("span", {}, h("span", { class: "swatch", style: `background:${SKILL_LOOK[m.key][1]};margin-left:0` }), m.title)));

  const table = h("table", { class: "qtable" },
    h("thead", {}, h("tr", {}, ...["", "Доля навыка за сезон", "Навык — половина рейтинга с", "95% интервал"].map(c => h("th", { text: c })))),
    h("tbody", {}, ...skill.metrics.map(m => h("tr", { class: m.key === "selection" ? "ref" : "" },
      h("td", { text: m.title }),
      h("td", { text: `${pct(share(m, seasonOf(m)))} ${onShots(seasonOf(m))}` }),
      h("td", { text: `${shown(halfAt(m, m.tau2))} ${shotsWord(round2(halfAt(m, m.tau2)))}` }),
      h("td", { text: `${shown(halfAt(m, m.tau2Hi))}–${shown(halfAt(m, m.tau2Lo))}` })))));
  const k = by.keeper, f = by.finishing, x = by.execution, sel = by.selection;
  return h("section", { class: "about skill-block" },
    h("h2", { text: "Навык или удача" }),
    h("p", { class: "muted", text: "Матчи каждого игрока лиг 2015/16 делим на две случайные половины. Если рейтинг измеряет умение, то кто хорош в одной половине, хорош и в другой. Случай в разных матчах независим, поэтому сходство половин показывает долю навыка, а по ней видно, сколько ударов нужно, чтобы рейтингу верить." }),
    h("figure", { class: "chart-figure" }, legend, svg as unknown as Node,
      h("figcaption", { text: "Доля навыка в рейтинге в зависимости от числа ударов." })),
    h("p", { text: `Основной вратарь видит за сезон около ${skill.season.keeper} ударов в створ, и его рейтинг на ${pct(share(k, skill.season.keeper))} навык, а на остальное — случай. Половиной навыка рейтинг станет примерно к ${shown(halfAt(k, k.tau2))} ударам, то есть примерно за ${Math.round(halfAt(k, k.tau2) / skill.season.keeper)} ${plural(Math.round(halfAt(k, k.tau2) / skill.season.keeper), "сезон", "сезона", "сезонов")}, а то, что навыка нет вовсе, один сезон не исключает. Поэтому вратари выше полосы — скорее удачный сезон, чем доказанный класс.` }),
    h("p", { text: `У бьющих то же: голы минус xG за сезон — около ${pct(share(f, skill.season.shooter))} навыка даже у самых бьющих игроков. Устойчивее исполнение — PSxG минус xG, то есть насколько удачно игрок направляет мяч: ${pct(share(x, skill.season.shooter))}. Проверка метода — xG за удар, из каких позиций игрок бьёт: это видно уже по ${shown(halfAt(sel, sel.tau2))} ударам.` }),
    h("div", { class: "scroll-x" }, table),
    h("ul", { class: "limits" },
      h("li", { text: "Уровень лиги вычтен, но команда перед вратарём и партнёры бьющего постоянны внутри сезона. Сходство половин включает и их, так что это верхняя оценка личного навыка." }),
      h("li", { text: zeroNote(skill) })));
}

export function keepersView(root: HTMLElement, args: string[]): () => void {
  let alive = true;
  const tip = tooltip();
  root.replaceChildren(h("p", { class: "loading", text: "Загружаем вратарей…" }));
  (async () => {
    const [groups, skill] = await Promise.all([loadKeepers(), loadSkill()]);
    if (!alive) return;
    let group = groups.find(g => g.key === args[0]) ?? groups[0];
    let keeper = group.keepers[0];

    const chips = h("div", { class: "presets", role: "group", "aria-label": "Соревнование" });
    const summary = h("p", { class: "note" });
    const list = h("div", { class: "klist" });
    const detail = h("section", { class: "kdetail" });
    const remember = () => history.replaceState(null, "", `#/vratari/${group.key}/${encodeURIComponent(keeper.name)}`);

    const selectGroup = (g: KeeperGroup, k = g.keepers[0]) => {
      group = g;
      keeper = k;
      chips.querySelectorAll("button").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.key === g.key)));
      summary.replaceChildren(...groupSummary(g));
      fillList();
      fillDetail();
      list.scrollTop = 0;
      remember();
    };
    for (const g of groups) {
      const b = h("button", { class: "chip", type: "button", "data-key": g.key, "aria-pressed": String(g === group), text: g.title });
      b.addEventListener("click", () => selectGroup(g));
      chips.append(b);
    }

    function fillList() {
      const range = Math.max(...group.keepers.map(k => Math.max(Math.abs(saved(k)), k.band))) * 1.08;
      const pos = (v: number) => `${50 + 50 * v / range}%`;
      list.replaceChildren(h("div", { class: "khead", "aria-hidden": "true" },
        h("span", { text: "Вратарь" }), h("span", { class: "axis" }, h("i", { text: "пропустил больше" }), h("i", { text: "спас больше" })),
        h("span", { text: "голов" })));
      for (const k of group.keepers) {
        const d = saved(k);
        const row = h("button", {
          class: `krow ${side(k)}`, type: "button", "aria-pressed": String(k === keeper),
          "aria-label": `${k.name}, ${k.team}: ${signed(d)} гола, полоса случая ±${fmt(k.band, 1)}`,
        },
          h("span", { class: "who" }, h("b", { text: k.name, title: k.name }), h("small", { text: `${k.team}, ${k.shots} ${shotsWord(k.shots)} в створ` })),
          h("span", { class: "track" },
            h("i", { class: "band", style: `left:${pos(-k.band)};width:${50 * k.band / range * 2}%` }),
            h("i", { class: "zero" }),
            h("i", { class: "dot", style: `left:${pos(d)}` })),
          h("span", { class: "val", text: signed(d) }));
        row.addEventListener("click", () => {
          keeper = k;
          list.querySelectorAll(".krow").forEach(r => r.setAttribute("aria-pressed", String(r === row)));
          fillDetail();
          remember();
          if (matchMedia("(max-width: 1000px)").matches) detail.scrollIntoView({ behavior: reducedMotion() ? "auto" : "smooth", block: "start" });
        });
        list.append(row);
      }
    }

    function fillDetail() {
      const k = keeper, d = saved(k);
      detail.replaceChildren(
        h("h2", { text: k.name }),
        h("p", { class: "muted kteam", text: `${k.team}, матчей: ${k.matches}` }),
        h("div", { class: `board ksaved ${side(k)}` },
          h("span", { class: "digits", text: signed(d) }),
          h("span", {}, "голов спас сверх среднего вратаря", h("br"), `полоса случая ±${fmt(k.band, 1)}`)),
        h("p", { class: "kverdict", text: VERDICT[side(k)] }),
        h("div", { class: "facts" },
          h("div", {}, h("b", { text: String(k.shots) }), "ударов в створ"),
          h("div", {}, h("b", { text: String(k.goals) }), "пропущено"),
          h("div", {}, h("b", { text: fmt(k.psxg, 1) }), "сумма PSxG")),
        h("figure", { class: "kgoal" }, goalMouth(k),
          h("figcaption", { text: "Куда летели удары, вид от бьющего. Заливка — гол, контур — сейв, площадь — PSxG. Сейвы за штангами — те, что взяты далеко от ворот: там продление удара до линии неточно." })),
      );
    }

    function goalMouth(k: Keeper): SVGSVGElement {
      // ярды ×10: штанги в 360 и 440, земля на уровне 30, перекладина на высоте 2,67 ярда
      const svg = s("svg", { class: "chart goal", viewBox: "344 -6 112 40", role: "img",
        "aria-label": `Удары в створ против ${k.name}: ${k.shots}, голов ${k.goals}` });
      for (let x = 364; x < 440; x += 8) s("path", { d: `M ${x} 3.3 V 30`, stroke: "var(--hair)", "stroke-width": 0.3 }, svg);
      for (let y = 7; y < 30; y += 6) s("path", { d: `M 360 ${y} H 440`, stroke: "var(--hair)", "stroke-width": 0.3 }, svg);
      s("path", { d: "M 344 30 H 456", stroke: "var(--grey)", "stroke-width": 0.4 }, svg);
      s("path", { d: "M 360 30 V 3.3 H 440 V 30", fill: "none", stroke: "var(--ink)", "stroke-width": 1.2, "stroke-linejoin": "round" }, svg);
      const order = [...k.s].sort((a, b) => b[2] - a[2]); // крупные снизу
      for (const [y, z, p, g] of order) {
        const cx = y * 10, cy = 30 - z * 10, r = 0.5 + 1.7 * Math.sqrt(p);
        const c = s("circle", {
          cx, cy, r, fill: g ? "var(--model)" : "transparent", stroke: g ? "var(--paper)" : "var(--ink)",
          "stroke-width": g ? 0.3 : 0.35, "stroke-opacity": g ? 1 : 0.75,
        }, svg);
        c.addEventListener("pointerenter", e => tip.show([h("b", { text: g ? "Гол" : "Сейв" }), h("br"), `PSxG ${fmt(p)}`], e.clientX, e.clientY));
        c.addEventListener("pointerleave", () => tip.hide());
      }
      return svg;
    }

    function groupSummary(g: KeeperGroup): (Node | string)[] {
      const out = g.keepers.filter(k => side(k) !== "inside").length, n = g.keepers.length;
      const parts: (Node | string)[] = [
        `Вратари от ${g.minShots} ударов в створ. За полосой `, h("b", { text: `${out} из ${n}` }),
        `, а один случай дал бы около ${fmt(0.05 * n, 1)}.`,
      ];
      const gap = g.psxg - g.goals;
      if (Math.abs(gap) > 0.03 * g.goals) parts.push(` Всего пропущено ${g.goals} при PSxG ${fmt(g.psxg, 0)}: здесь забивают ${gap > 0 ? "реже" : "чаще"}, чем в среднем по четырём лигам, на которых обучена модель, поэтому у большинства вратарей ${gap > 0 ? "плюс" : "минус"}. Сравнивайте их между собой.`);
      return parts;
    }

    root.replaceChildren(
      h("h1", { text: "Сколько голов спас вратарь" }),
      h("p", { class: "lede", text: "PSxG — вероятность гола, когда уже известно, куда летит мяч. Сумма PSxG ударов в створ минус пропущенные — сколько голов вратарь спас сверх среднего. Серая полоса — разброс, который дал бы средний вратарь на тех же ударах только из-за случая." }),
      chips, summary,
      h("div", { class: "keepers-layout" }, list, detail),
      skillSection(skill, tip),
      h("section", { class: "about" },
        h("h2", { text: "Насколько точна PSxG" }),
        h("p", { class: "muted", text: "Удары в створ турниров, которых модели не видели. Меньше log loss и больше ROC-AUC — лучше." }),
        h("div", { class: "scroll-x" }, h("table", { class: "qtable" },
          h("thead", {}, h("tr", {}, ...["", "PSxG: log loss", "ROC-AUC", "xG до удара: log loss", "ROC-AUC"].map(c => h("th", { text: c })))),
          h("tbody", {}, ...QUALITY.map(([name, ...cells]) => h("tr", {}, h("td", { text: name }),
            ...cells.map((c, j) => h("td", { class: j < 2 ? "ours" : "", text: c }))))))),
        h("p", { text: "Знание о том, куда полетел мяч, объясняет исход намного лучше, чем ситуация до удара. Модель — CatBoost на ударах в створ лиг 2015/16; для самих лиг прогноз сделан моделью, которая не видела этих матчей (5 фолдов по матчам)." }),
        h("ul", { class: "limits" },
          h("li", { text: "Положение вратаря в PSxG не входит: выбор позиции засчитывается вратарю." }),
          h("li", { text: "У сейва StatsBomb записывает точку, где мяч взял вратарь. Её продлеваем по прямой до линии ворот, а высоту берём как записана." }),
          h("li", { text: "Точка округлена до шага разметки 0,1 ярда. Без этого модель узнавала сейвы по лишним знакам после запятой и завышала точность: ROC-AUC 0,97 вместо 0,88." }),
          h("li", { text: "ЧМ-2018 не входит: там точка удара размечена по-старому, и PSxG на нём заметно хуже." }),
          h("li", { text: "Сила удара, отскоки и помехи обзору не размечены. Полоса учитывает случайность исходов, но не ошибку самой модели." }),
          h("li", { text: "Пенальти не учтены. Добивание после сейва — отдельный удар." }))),
    );
    selectGroup(group, group.keepers.find(k => k.name === args[1])); // вратарь из адреса, иначе первый
  })().catch(err => {
    if (alive) root.replaceChildren(h("p", { class: "error", text: `Не удалось загрузить вратарей: ${err.message}. Обновите страницу.` }));
  });
  return () => { alive = false; tip.remove(); };
}
