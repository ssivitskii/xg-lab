// Режим «Вратари»: post-shot xG и сколько голов вратарь спас сверх среднего. Данные — src/psxg.py.
import { dec, int, L } from "../i18n";
import { loadKeepers, loadSkill, type Keeper, type KeeperGroup, type Skill, type SkillMetric } from "../model/data";
import { fmt, h, pct, reducedMotion, s, tooltip } from "../ui/dom";

// качество на ударах в створ турниров, которых модель не видела (src/psxg.py)
const QUALITY: [string, string, string, string, string][] = [
  [L("Men's tournaments, 1,864 shots", "Мужские турниры, 1864 удара"), "0.385", "0.882", "0.600", "0.763"],
  [L("Women's tournaments, 784 shots", "Женские турниры, 784 удара"), "0.419", "0.856", "0.622", "0.766"],
];

const signed = (v: number) => (v >= 0.05 ? "+" : v <= -0.05 ? "−" : "") + fmt(Math.abs(v), 1);
const saved = (k: Keeper) => k.psxg - k.goals;
const side = (k: Keeper) => (saved(k) > k.band ? "above" : saved(k) < -k.band ? "below" : "inside");
const VERDICT = {
  above: L("Above the band: saved more than luck explains.", "Выше полосы: спас больше, чем объясняет удача."),
  below: L("Below the band: conceded more than bad luck explains.", "Ниже полосы: пропустил больше, чем объясняет невезение."),
  inside: L("Inside the band: cannot be told apart from an average goalkeeper, chance alone could give this result.",
    "В пределах полосы: от среднего вратаря не отличить, такой результат мог дать и случай."),
};
// навык или удача: короткие подписи и цвета линий; xG за удар — проверка метода, поэтому пунктиром
const SKILL_LOOK: Record<string, [string, string, string?]> = {
  keeper: [L("goalkeeper", "вратарь"), "var(--model)"], finishing: [L("goals − xG", "голы − xG"), "var(--blue)"],
  execution: ["PSxG − xG", "var(--ink)"], selection: [L("xG per shot", "xG за удар"), "var(--grey)", "5 4"],
};
const share = (m: SkillMetric, n: number, tau2 = m.tau2) => (tau2 > 0 ? n * tau2 / (n * tau2 + m.noise) : 0);
const halfAt = (m: SkillMetric, tau2: number) => (tau2 > 0 ? m.noise / tau2 : Infinity); // ударов до доли навыка 1/2
const round2 = (v: number) => (v === Infinity ? v : v < 10 ? Math.round(v) : Number(v.toPrecision(2)));
const shown = (v: number) => (v === Infinity ? "∞" : int(round2(v)));

const plural = (n: number, one: string, few: string, many: string) =>
  n % 10 === 1 && n % 100 !== 11 ? one : [2, 3, 4].includes(n % 10) && ![12, 13, 14].includes(n % 100) ? few : many;
const shotsWord = (n: number) => L(n === 1 ? "shot" : "shots", plural(n, "удар", "удара", "ударов"));
const onShots = (n: number) => L(`over ${n} shots`, `на ${n} ${plural(n, "ударе", "ударах", "ударах")}`);

function zeroNote(skill: Skill): string {
  const zero = skill.metrics.filter(m => m.tau2Lo <= 0).map(m => L(m.title, `«${m.title}»`));
  if (!zero.length) return L("The interval is a bootstrap over players; for no metric does it include zero skill.",
    "Интервал — бутстрэп по игрокам; ни у одной метрики он не включает нулевой навык.");
  const list = zero.length > 1 ? `${zero.slice(0, -1).join(", ")}${L(" and ", " и ")}${zero.at(-1)}` : zero[0];
  return L(
    `The interval is a bootstrap over players. For these metrics it includes zero skill: ${list}. One season is not enough to prove that the skill exists at all.`,
    `Интервал — бутстрэп по игрокам. У ${zero.length > 1 ? "метрик" : "метрики"} ${list} он включает нулевой навык: одного сезона мало, чтобы доказать, что навык вообще есть.`);
}

function skillSection(skill: Skill, tip: ReturnType<typeof tooltip>): HTMLElement {
  const by = Object.fromEntries(skill.metrics.map(m => [m.key, m]));
  const seasonOf = (m: SkillMetric) => (m.key === "keeper" ? skill.season.keeper : skill.season.shooter);
  const narrow = matchMedia("(max-width: 600px)").matches; // на телефоне уже, чтобы подписи не мельчали
  const W = narrow ? 420 : 640, H = narrow ? 300 : 270, pad = { l: 44, r: 92, t: 10, b: 38 }, N0 = 10, N1 = 3000;
  const X = (n: number) => pad.l + (W - pad.l - pad.r) * Math.log(n / N0) / Math.log(N1 / N0);
  const Y = (r: number) => H - pad.b - (H - pad.t - pad.b) * r;
  const svg = s("svg", { class: "chart skill", viewBox: `0 0 ${W} ${H}`, role: "img",
    "aria-label": `${L("Share of skill in a ranking by number of shots. Over a season", "Доля навыка в рейтинге в зависимости от числа ударов. На сезоне")}: ${skill.metrics.map(m => `${SKILL_LOOK[m.key][0]} ${pct(share(m, seasonOf(m)))}`).join(", ")}` });
  const [s0, s1] = [skill.season.shooter, skill.season.keeper].sort((a, b) => a - b);
  s("rect", { x: X(s0) - 2, y: pad.t, width: X(s1) - X(s0) + 4, height: H - pad.t - pad.b, fill: "var(--paper-2)" }, svg);
  s("text", { x: X(s1) + 6, y: Y(0.6) }, svg).textContent = L("one season", "один сезон");
  for (const r of [0, 0.25, 0.5, 0.75, 1]) {
    s("path", { d: `M ${pad.l} ${Y(r)} H ${W - pad.r}`, stroke: "var(--hair)", "stroke-width": r === 0.5 ? 1.2 : 0.8 }, svg);
    s("text", { x: pad.l - 8, y: Y(r) + 4, "text-anchor": "end" }, svg).textContent = pct(r);
  }
  for (const n of [10, 30, 100, 300, 1000, 3000]) s("text", { x: X(n), y: H - pad.b + 18, "text-anchor": "middle" }, svg).textContent = int(n);
  s("text", { x: (pad.l + W - pad.r) / 2, y: H - 4, "text-anchor": "middle" }, svg).textContent = L("shots in the ranking (on target for goalkeepers)", "ударов в рейтинге (у вратаря — в створ)");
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
    tip.show([h("b", { text: `${int(n)} ${shotsWord(n)}: ${L("share of skill", "доля навыка")}` }),
      ...skill.metrics.flatMap(m => [h("br"), `${SKILL_LOOK[m.key][0]}: ${pct(share(m, n))}`])], e.clientX, e.clientY);
  });
  hit.addEventListener("pointerleave", () => { cross.setAttribute("opacity", "0"); tip.hide(); });
  const legend = h("div", { class: "chart-legend" }, ...skill.metrics.map(m =>
    h("span", {}, h("span", { class: "swatch", style: `background:${SKILL_LOOK[m.key][1]};margin-left:0` }), m.title)));

  const table = h("table", { class: "qtable" },
    h("thead", {}, h("tr", {}, ...["", L("Share of skill over a season", "Доля навыка за сезон"), L("Skill is half the ranking from", "Навык — половина рейтинга с"), L("95% interval", "95% интервал")].map(c => h("th", { text: c })))),
    h("tbody", {}, ...skill.metrics.map(m => h("tr", { class: m.key === "selection" ? "ref" : "" },
      h("td", { text: m.title }),
      h("td", { text: `${pct(share(m, seasonOf(m)))} ${onShots(seasonOf(m))}` }),
      h("td", { text: `${shown(halfAt(m, m.tau2))} ${shotsWord(round2(halfAt(m, m.tau2)))}` }),
      h("td", { text: `${shown(halfAt(m, m.tau2Hi))}–${shown(halfAt(m, m.tau2Lo))}` })))));
  const k = by.keeper, f = by.finishing, x = by.execution, sel = by.selection;
  return h("section", { class: "about skill-block" },
    h("h2", { text: L("Skill or luck",
        "Навык или удача") }),
    h("p", { class: "muted", text: L("We split each player's 2015/16 league matches into two random halves. If a ranking measures ability, whoever does well in one half also does well in the other. Chance in different matches is independent, so the likeness of the halves gives the share of skill, and that tells us how many shots it takes before a ranking can be trusted.",
        "Матчи каждого игрока лиг 2015/16 делим на две случайные половины. Если рейтинг измеряет умение, то кто хорош в одной половине, хорош и в другой. Случай в разных матчах независим, поэтому сходство половин показывает долю навыка, а по ней видно, сколько ударов нужно, чтобы рейтингу верить.") }),
    h("figure", { class: "chart-figure" }, legend, svg as unknown as Node,
      h("figcaption", { text: L("Share of skill in a ranking by number of shots.",
        "Доля навыка в рейтинге в зависимости от числа ударов.") })),
    h("p", { text: L(
      `A first-choice goalkeeper faces about ${skill.season.keeper} shots on target in a season, and their ranking is ${pct(share(k, skill.season.keeper))} skill and the rest chance. It becomes half skill at about ${shown(halfAt(k, k.tau2))} shots, or about ${Math.round(halfAt(k, k.tau2) / skill.season.keeper)} seasons, and one season does not rule out zero skill. So goalkeepers above the band have more likely had a good season than proven their class.`,
      `Основной вратарь видит за сезон около ${skill.season.keeper} ударов в створ, и его рейтинг на ${pct(share(k, skill.season.keeper))} навык, а на остальное — случай. Половиной навыка рейтинг станет примерно к ${shown(halfAt(k, k.tau2))} ударам, то есть примерно за ${Math.round(halfAt(k, k.tau2) / skill.season.keeper)} ${plural(Math.round(halfAt(k, k.tau2) / skill.season.keeper), "сезон", "сезона", "сезонов")}, а то, что навыка нет вовсе, один сезон не исключает. Поэтому вратари выше полосы — скорее удачный сезон, чем доказанный класс.`) }),
    h("p", { text: L(
      `Shooters are no different: goals minus xG over a season is about ${pct(share(f, skill.season.shooter))} skill, even for the players who shoot most. Execution is more persistent: PSxG minus xG, or how well a player places the ball, is ${pct(share(x, skill.season.shooter))}. The method is checked on xG per shot, the positions a player shoots from: that shows after just ${shown(halfAt(sel, sel.tau2))} shots.`,
      `У бьющих то же: голы минус xG за сезон — около ${pct(share(f, skill.season.shooter))} навыка даже у самых бьющих игроков. Устойчивее исполнение — PSxG минус xG, то есть насколько удачно игрок направляет мяч: ${pct(share(x, skill.season.shooter))}. Проверка метода — xG за удар, из каких позиций игрок бьёт: это видно уже по ${shown(halfAt(sel, sel.tau2))} ударам.`) }),
    h("div", { class: "scroll-x" }, table),
    h("ul", { class: "limits" },
      h("li", { text: L("The league average is subtracted, but the team in front of a goalkeeper and a shooter's team-mates stay the same within a season. The likeness of the halves includes them too, so this is an upper bound on personal skill.",
        "Уровень лиги вычтен, но команда перед вратарём и партнёры бьющего постоянны внутри сезона. Сходство половин включает и их, так что это верхняя оценка личного навыка.") }),
      h("li", { text: zeroNote(skill) })));
}

export function keepersView(root: HTMLElement, args: string[]): () => void {
  let alive = true;
  const tip = tooltip();
  root.replaceChildren(h("p", { class: "loading", text: L("Loading goalkeepers…", "Загружаем вратарей…") }));
  (async () => {
    const [groups, skill] = await Promise.all([loadKeepers(), loadSkill()]);
    if (!alive) return;
    let group = groups.find(g => g.key === args[0]) ?? groups[0];
    let keeper = group.keepers[0];

    const chips = h("div", { class: "presets", role: "group", "aria-label": L("Competition", "Соревнование") });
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
        h("span", { text: L("Goalkeeper", "Вратарь") }), h("span", { class: "axis" }, h("i", { text: L("conceded more", "пропустил больше") }), h("i", { text: L("saved more", "спас больше") })),
        h("span", { text: L("goals", "голов") })));
      for (const k of group.keepers) {
        const d = saved(k);
        const row = h("button", {
          class: `krow ${side(k)}`, type: "button", "aria-pressed": String(k === keeper),
          "aria-label": `${k.name}, ${k.team}: ${signed(d)} ${L("goals, chance band", "гола, полоса случая")} ±${fmt(k.band, 1)}`,
        },
          h("span", { class: "who" }, h("b", { text: k.name, title: k.name }), h("small", { text: `${k.team}, ${k.shots} ${shotsWord(k.shots)}${L("", " в створ")}` })),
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
        h("p", { class: "muted kteam", text: `${k.team}, ${L("matches", "матчей")}: ${k.matches}` }),
        h("div", { class: `board ksaved ${side(k)}` },
          h("span", { class: "digits", text: signed(d) }),
          h("span", {}, L("goals saved above an average goalkeeper", "голов спас сверх среднего вратаря"), h("br"), `${L("chance band", "полоса случая")} ±${fmt(k.band, 1)}`)),
        h("p", { class: "kverdict", text: VERDICT[side(k)] }),
        h("div", { class: "facts" },
          h("div", {}, h("b", { text: String(k.shots) }), L("shots on target", "ударов в створ")),
          h("div", {}, h("b", { text: String(k.goals) }), L("conceded", "пропущено")),
          h("div", {}, h("b", { text: fmt(k.psxg, 1) }), L("total PSxG", "сумма PSxG"))),
        h("figure", { class: "kgoal" }, goalMouth(k),
          h("figcaption", { text: L("Where the shots went, seen by the shooter. Filled is a goal, outline is a save, area is PSxG. Saves outside the posts were made far from goal, where extending the shot to the line is imprecise.",
        "Куда летели удары, вид от бьющего. Заливка — гол, контур — сейв, площадь — PSxG. Сейвы за штангами — те, что взяты далеко от ворот: там продление удара до линии неточно.") })),
      );
    }

    function goalMouth(k: Keeper): SVGSVGElement {
      // ярды ×10: штанги в 360 и 440, земля на уровне 30, перекладина на высоте 2,67 ярда
      const svg = s("svg", { class: "chart goal", viewBox: "344 -6 112 40", role: "img",
        "aria-label": L(`Shots on target against ${k.name}: ${k.shots}, goals: ${k.goals}`, `Удары в створ против ${k.name}: ${k.shots}, голов ${k.goals}`) });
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
        c.addEventListener("pointerenter", e => tip.show([h("b", { text: g ? L("Goal", "Гол") : L("Save", "Сейв") }), h("br"), `PSxG ${fmt(p)}`], e.clientX, e.clientY));
        c.addEventListener("pointerleave", () => tip.hide());
      }
      return svg;
    }

    function groupSummary(g: KeeperGroup): (Node | string)[] {
      const out = g.keepers.filter(k => side(k) !== "inside").length, n = g.keepers.length;
      const parts: (Node | string)[] = [
        L(`Goalkeepers with at least ${g.minShots} shots on target. Outside the band: `, `Вратари от ${g.minShots} ударов в створ. За полосой `), h("b", { text: L(`${out} of ${n}`, `${out} из ${n}`) }),
        L(`; chance alone would give about ${fmt(0.05 * n, 1)}.`, `, а один случай дал бы около ${fmt(0.05 * n, 1)}.`),
      ];
      const gap = g.psxg - g.goals;
      if (Math.abs(gap) > 0.03 * g.goals) parts.push(L(
        ` In all, ${g.goals} goals were conceded against a PSxG of ${fmt(g.psxg, 0)}. Shots go in ${gap > 0 ? "less" : "more"} often here than on average in the four leagues the model was trained on, so most goalkeepers have a ${gap > 0 ? "plus" : "minus"}. Compare them with each other.`,
        ` Всего пропущено ${g.goals} при PSxG ${fmt(g.psxg, 0)}: здесь забивают ${gap > 0 ? "реже" : "чаще"}, чем в среднем по четырём лигам, на которых обучена модель, поэтому у большинства вратарей ${gap > 0 ? "плюс" : "минус"}. Сравнивайте их между собой.`));
      return parts;
    }

    root.replaceChildren(
      h("h1", { text: L("How many goals did the goalkeeper save?",
        "Сколько голов спас вратарь") }),
      h("p", { class: "lede", text: L("PSxG is the probability of a goal once it is known where the ball is going. Total PSxG of shots on target minus goals conceded is how many goals a goalkeeper saved above average. The grey band is the spread an average goalkeeper would show on the same shots by chance alone.",
        "PSxG — вероятность гола, когда уже известно, куда летит мяч. Сумма PSxG ударов в створ минус пропущенные — сколько голов вратарь спас сверх среднего. Серая полоса — разброс, который дал бы средний вратарь на тех же ударах только из-за случая.") }),
      chips, summary,
      h("div", { class: "keepers-layout" }, list, detail),
      skillSection(skill, tip),
      h("section", { class: "about" },
        h("h2", { text: L("How accurate is PSxG?",
        "Насколько точна PSxG") }),
        h("p", { class: "muted", text: L("Shots on target from tournaments the models never saw. Lower log loss and higher ROC-AUC are better.",
        "Удары в створ турниров, которых модели не видели. Меньше log loss и больше ROC-AUC — лучше.") }),
        h("div", { class: "scroll-x" }, h("table", { class: "qtable" },
          h("thead", {}, h("tr", {}, ...["", "PSxG: log loss", "ROC-AUC", L("Pre-shot xG: log loss", "xG до удара: log loss"), "ROC-AUC"].map(c => h("th", { text: c })))),
          h("tbody", {}, ...QUALITY.map(([name, ...cells]) => h("tr", {}, h("td", { text: name }),
            ...cells.map((c, j) => h("td", { class: j < 2 ? "ours" : "", text: dec(c) }))))))),
        h("p", { text: L("Knowing where the ball went explains the outcome far better than the situation before the shot. The model is CatBoost on shots on target from the 2015/16 leagues; for those leagues themselves the predictions come from models that did not see these matches (5 folds by match).",
        "Знание о том, куда полетел мяч, объясняет исход намного лучше, чем ситуация до удара. Модель — CatBoost на ударах в створ лиг 2015/16; для самих лиг прогноз сделан моделью, которая не видела этих матчей (5 фолдов по матчам).") }),
        h("ul", { class: "limits" },
          h("li", { text: L("The goalkeeper's position is not part of PSxG: choosing a position counts towards the goalkeeper.",
        "Положение вратаря в PSxG не входит: выбор позиции засчитывается вратарю.") }),
          h("li", { text: L("For a save StatsBomb records the point where the goalkeeper took the ball. We extend it in a straight line to the goal line and use the height as recorded.",
        "У сейва StatsBomb записывает точку, где мяч взял вратарь. Её продлеваем по прямой до линии ворот, а высоту берём как записана.") }),
          h("li", { text: L("The point is rounded to the 0.1-yard annotation grid. Without this the model recognised saves by their extra decimals and looked too accurate: ROC-AUC 0.97 instead of 0.88.",
        "Точка округлена до шага разметки 0,1 ярда. Без этого модель узнавала сейвы по лишним знакам после запятой и завышала точность: ROC-AUC 0,97 вместо 0,88.") }),
          h("li", { text: L("The World Cup 2018 is left out: its shot points were annotated the old way, and PSxG is clearly worse there.",
        "ЧМ-2018 не входит: там точка удара размечена по-старому, и PSxG на нём заметно хуже.") }),
          h("li", { text: L("Shot power, deflections and blocked views are not annotated. The band covers the randomness of outcomes but not the model's own error.",
        "Сила удара, отскоки и помехи обзору не размечены. Полоса учитывает случайность исходов, но не ошибку самой модели.") }),
          h("li", { text: L("Penalties are not included. A rebound after a save counts as a separate shot.",
        "Пенальти не учтены. Добивание после сейва — отдельный удар.") }))),
    );
    selectGroup(group, group.keepers.find(k => k.name === args[1])); // вратарь из адреса, иначе первый
  })().catch(err => {
    if (alive) root.replaceChildren(h("p", { class: "error", text: L(`The goalkeepers did not load: ${err.message}. Refresh the page.`, `Не удалось загрузить вратарей: ${err.message}. Обновите страницу.`) }));
  });
  return () => { alive = false; tip.remove(); };
}
