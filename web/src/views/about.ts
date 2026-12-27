// Режим «Модель»: как устроена сеть и насколько она точна. Числа — из отчёта (src/improve.py, src/nets.py, src/trees.py).
import { dec, L } from "../i18n";
import { h, s } from "../ui/dom";

const QUALITY: [string, string, string, string, string, string][] = [
  ["", L("Distance and angle only", "Только расстояние и угол"), "0.277", "0.730", "0.285", "0.712"],
  ["", L("CatBoost on hand-made features", "CatBoost на ручных признаках"), "0.246", "0.803", "0.255", "0.787"],
  ["ours", L("Neural network on player positions", "Нейросеть по расстановке"), "0.243", "0.808", "0.249", "0.798"],
  ["ref", L("StatsBomb xG, a commercial model", "xG StatsBomb, коммерческая модель"), "0.246", "0.801", "0.253", "0.793"],
];

/** Схема сети: широкая — слева направо, узкая (для телефона) — сверху вниз. */
function architecture(tall: boolean): SVGSVGElement {
  const svg = s("svg", { class: `arch ${tall ? "tall" : "wide"}`, viewBox: tall ? "0 0 360 572" : "0 0 940 300", role: "img",
    "aria-label": L("Network diagram: shot features and 22 players, self-attention between players, pooling with a query from the shot, goal probability",
      "Схема сети: признаки удара и 22 игрока, самовнимание между игроками, пулинг с запросом от удара, вероятность гола") });
  const defs = s("defs", {}, svg);
  const marker = s("marker", { id: `arrow-${tall ? "tall" : "wide"}`, viewBox: "0 0 8 8", refX: 7, refY: 4, markerWidth: 8, markerHeight: 8, orient: "auto" }, defs);
  s("path", { d: "M0 0 L8 4 L0 8 z", fill: "var(--muted)" }, marker);
  const box = (x: number, y: number, w: number, hgt: number, title: string, sub: string, accent = false) => {
    s("rect", { x, y, width: w, height: hgt, rx: 6, fill: accent ? "rgba(232,113,10,.08)" : "var(--paper-2)", stroke: accent ? "var(--model)" : "var(--hair-2)" }, svg);
    s("text", { x: x + 14, y: y + 26 }, svg).textContent = title;
    sub.split("\n").forEach((line, i) => { s("text", { class: "sub", x: x + 14, y: y + 46 + i * 17 }, svg).textContent = line; });
  };
  const arrow = (d: string) => s("path", { d, fill: "none", stroke: "var(--muted)", "stroke-width": 1.5, "marker-end": `url(#arrow-${tall ? "tall" : "wide"})` }, svg);
  const SHOT = L("distance and angle,\nbody part, pass, phase\nof attack, flags", "расстояние и угол,\nчасть тела, передача,\nфаза атаки, флаги");
  const PLAYERS = L("offset from shooter and\ngoal, team-mate or not,\ngoalkeeper, in the way", "смещение от бьющего\nи от ворот, свой или\nчужой, вратарь, в створе");
  const SHOT_T = L("Shot", "Удар"), PLAYERS_T = L("Up to 22 players", "До 22 игроков");
  const LOOK_T = L("Players look\nat each other", "Игроки смотрят\nдруг на друга"), LOOK = L("\na self-attention layer:\nwho is blocking whom", "\nслой self-attention:\nкто кого перекрывает");
  const PICK_T = L("The shot picks\nwhom to look at", "Удар выбирает,\nна кого смотреть"), PICK = L("\nattention pooling\nwith the shot's query", "\nattention-пулинг\nс запросом от удара");
  const OUT = L("goal probability,\naverage of three\ncalibrated networks", "вероятность гола,\nсреднее трёх сетей\nс калибровкой");
  if (tall) {
    box(0, 0, 172, 110, SHOT_T, SHOT);
    box(188, 0, 172, 110, PLAYERS_T, PLAYERS);
    box(188, 150, 172, 110, LOOK_T, LOOK);
    box(70, 306, 220, 110, PICK_T, PICK);
    box(70, 462, 220, 110, "xG", OUT, true);
    arrow("M 86 110 V 304");
    arrow("M 274 110 V 148");
    arrow("M 274 260 V 304");
    arrow("M 180 416 V 460");
  } else {
    box(0, 20, 200, 104, SHOT_T, SHOT);
    box(0, 170, 200, 110, PLAYERS_T, PLAYERS);
    box(250, 170, 190, 110, LOOK_T, LOOK);
    box(490, 95, 200, 110, PICK_T, PICK);
    box(740, 95, 200, 110, "xG", OUT, true);
    arrow("M 200 72 H 470 Q 482 72 482 110 V 120 H 488");
    arrow("M 200 225 H 248");
    arrow("M 440 225 H 462 Q 474 225 474 190 V 180 H 488");
    arrow("M 690 150 H 738");
  }
  // многострочные заголовки: второй ряд текста
  svg.querySelectorAll("text").forEach(t => {
    if (!t.textContent?.includes("\n")) return;
    const [a, b] = t.textContent.split("\n"), x = t.getAttribute("x")!, y = Number(t.getAttribute("y"));
    t.textContent = a;
    s("text", { x, y: y + 18 }, svg).textContent = b;
  });
  return svg;
}

export function aboutView(root: HTMLElement): void {
  const table = h("table", { class: "qtable" },
    h("thead", {}, h("tr", {}, ...[L("Model", "Модель"), L("Men: log loss", "Мужчины: log loss"), "ROC-AUC", L("Women: log loss", "Женщины: log loss"), "ROC-AUC"].map(c => h("th", { text: c })))),
    h("tbody", {}, ...QUALITY.map(([cls, ...cells]) => h("tr", { class: cls }, ...cells.map(c => h("td", { text: dec(c) }))))));
  root.replaceChildren(h("div", { class: "about" },
    h("div", { class: "about-hero" },
      h("div", {},
        h("h1", { text: L("How the model sees a shot", "Как модель видит удар") }),
        h("p", { class: "lede", text: L("xG is the probability that a shot from this situation becomes a goal. Most models look at distance, angle and a few features. This neural network gets the coordinates of every player at the moment of the shot and works out for itself who is in the way.",
        "xG — вероятность, что удар из такой ситуации станет голом. Обычные модели смотрят на расстояние, угол и несколько признаков. Эта нейросеть получает координаты всех игроков в момент удара и сама решает, кто мешает забить.") })),
      h("div", { class: "stat-line" },
        h("div", {}, h("span", { class: "digits", text: L("47,663", "47 663") }), L("shots in training", "ударов в обучении")),
        h("div", {}, h("span", { class: "digits", text: L("8,341", "8 341") }), L("shots in the test", "ударов в проверке")))),
    h("section", {},
      h("h2", { text: L("How it is built", "Устройство") }),
      h("p", { class: "muted", text: L("Each player is a separate token, like a word in a sentence. A learned empty token lets the network score a shot with no recorded positions. Every shot is scored twice, as it is and mirrored across the pitch, and the two answers are averaged. This makes the network symmetric, and in training it also sees mirror images of each situation.",
        "Каждый игрок — отдельный токен, как слово в предложении. Пустой обучаемый токен позволяет оценить и удар без расстановки. Каждый удар сеть считает дважды — как есть и отражённым по ширине поля — и усредняет ответы: так она симметрична, а при обучении видит и зеркальные копии ситуаций.") }),
      h("figure", { class: "chart-figure" }, architecture(false) as unknown as Node, architecture(true) as unknown as Node,
        h("figcaption", { text: L("The network, from shot features and player positions to goal probability.",
        "Схема сети: от признаков удара и расстановки игроков к вероятности гола.") }))),
    h("section", {},
      h("h2", { text: L("Accuracy on tournaments the model never saw", "Точность на турнирах, которых модель не видела") }),
      h("p", { class: "muted", text: L("Training: the 2015/16 Premier League, La Liga, Serie A and Ligue 1; the network also saw 34 Bundesliga matches from that season and 386 Barcelona and Arsenal matches from 2003–2017. Test: Euro 2020 and 2024, World Cup 2022, AFCON 2023, Copa América 2024 (5,871 shots), the Women's World Cup 2023 and Women's Euro 2025 (2,470 shots). Lower log loss and higher ROC-AUC are better.",
        "Обучение — АПЛ, Ла Лига, Серия А и Лига 1 сезона 2015/16; нейросеть видела ещё 34 матча Бундеслиги того же сезона и 386 матчей Барселоны и Арсенала 2003–2017. Проверка — Евро-2020 и 2024, ЧМ-2022, Кубок африканских наций 2023, Копа Америка 2024 (5871 удар), женские ЧМ-2023 и Евро-2025 (2470 ударов). Меньше log loss и больше ROC-AUC — лучше.") }),
      h("div", { class: "scroll-x" }, table),
      h("p", { text: L("For both men and women the network is ahead of StatsBomb xG, but after correcting for multiple comparisons the difference is not significant. Add the World Cup 2018, the Women's World Cup 2019 and Women's Euro 2022, 12,131 shots in all, and the network is better: log loss 0.2412 against 0.2462, a difference outside the margin of error. A caveat: I chose this check when I had already seen the results for the separate tournaments. On club seasons that I held out until the very end, the network is level with StatsBomb xG: 0.2851 against 0.2864 on recent men's seasons, 2020–2024 (6,446 shots), and 0.2930 against 0.2973 on La Liga 2017–2020 (2,583 shots), within the margin of error.",
        "И у мужчин, и у женщин нейросеть впереди xG StatsBomb, но с поправкой на множественные сравнения разница не значима. Если сложить эти турниры с ЧМ-2018, женскими ЧМ-2019 и Евро-2022 — 12 131 удар, — нейросеть лучше: log loss 0,2412 против 0,2462, разница вне погрешности. Оговорка: такую проверку я выбрал, уже видя результаты по отдельным турнирам. На клубных сезонах, которые я отложил до самого конца, сеть на уровне xG StatsBomb: 0,2851 против 0,2864 на свежих мужских сезонах 2020–2024 (6446 ударов) и 0,2930 против 0,2973 на Ла Лиге 2017–2020 (2583 удара), в пределах погрешности.") }),
      h("p", { text: L("The network's total xG is 557 against 533 goals for men and 236 against 231 for women. The logits are calibrated with a temperature fitted on validation data. The rest of the gap is a shift: at international tournaments the same situations are converted less often than in the 2015/16 leagues.",
        "Сумма xG сети — 557 при 533 голах у мужчин и 236 при 231 у женщин. Логиты откалиброваны температурой на валидации; остаток разрыва — сдвиг: на турнирах сборных из тех же ситуаций забивают реже, чем в лигах 2015/16.") })),
    h("section", {},
      h("h2", { text: L("What the model does not know", "Чего модель не знает") }),
      h("ul", { class: "limits" },
        h("li", { text: L("Where the ball is going and how hard it was struck: this is the chance before the shot, not the quality of the strike. PSxG in the Goalkeepers section takes the ball's direction into account.",
        "Куда и как сильно пробит мяч: это оценка шанса до удара, а не качества исполнения. Куда полетел мяч, учитывает PSxG в разделе «Вратари».") }),
        h("li", { text: L("Men's club football after 2015/16: the open data has no complete recent seasons.",
        "Мужской клубный футбол после 2015/16: полных свежих сезонов в открытых данных нет.") }),
        h("li", { text: L("There were almost no shots without a goalkeeper in training, so such estimates are unreliable.",
        "Расстановок без вратаря в обучении почти не было — такие оценки ненадёжны.") }),
        h("li", { text: L("The one on one and under pressure flags are set by StatsBomb annotators, not by sensors.",
        "Флаги «один на один» и «под давлением» ставят разметчики StatsBomb, а не датчики.") }),
        h("li", { text: L("The network does not score penalties: matches use StatsBomb xG for them. In match replays shots are independent, although a rebound only happens after a missed shot.",
        "Пенальти сеть не оценивает: в матчах для них взят xG StatsBomb. В розыгрыше матча удары независимы, хотя добивание бывает только после неудачного удара.") }))),
    h("section", {},
      h("h2", { text: L("Data and code", "Данные и код") }),
      h("p", {}, L("Shots and player positions: ", "Удары и расстановки — "),
        h("a", { href: "https://github.com/statsbomb/open-data", rel: "noopener", text: "StatsBomb Open Data" }),
        L(". The network was trained in PyTorch; here its forward pass is rewritten in TypeScript and runs right in your browser. On real shots it differs from PyTorch by less than 10⁻⁶.",
          ". Сеть обучена на PyTorch, а здесь её прямой проход переписан на TypeScript и считается прямо в браузере; расхождение с PyTorch на реальных ударах меньше 10⁻⁶.")))));
}
