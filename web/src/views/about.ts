// Режим «Модель»: как устроена сеть и насколько она точна. Числа — из отчёта (src/improve.py, src/nets.py, src/trees.py).
import { h, s } from "../ui/dom";

const QUALITY: [string, string, string, string, string, string][] = [
  ["", "Только расстояние и угол", "0,277", "0,730", "0,285", "0,712"],
  ["", "CatBoost на ручных признаках", "0,246", "0,803", "0,255", "0,787"],
  ["ours", "Нейросеть по расстановке", "0,244", "0,807", "0,249", "0,799"],
  ["ref", "xG StatsBomb, коммерческая модель", "0,246", "0,801", "0,253", "0,793"],
];

/** Схема сети: широкая — слева направо, узкая (для телефона) — сверху вниз. */
function architecture(tall: boolean): SVGSVGElement {
  const svg = s("svg", { class: `arch ${tall ? "tall" : "wide"}`, viewBox: tall ? "0 0 360 572" : "0 0 940 300", role: "img",
    "aria-label": "Схема сети: признаки удара и 22 игрока, самовнимание между игроками, пулинг с запросом от удара, вероятность гола" });
  const defs = s("defs", {}, svg);
  const marker = s("marker", { id: `arrow-${tall ? "tall" : "wide"}`, viewBox: "0 0 8 8", refX: 7, refY: 4, markerWidth: 8, markerHeight: 8, orient: "auto" }, defs);
  s("path", { d: "M0 0 L8 4 L0 8 z", fill: "var(--muted)" }, marker);
  const box = (x: number, y: number, w: number, hgt: number, title: string, sub: string, accent = false) => {
    s("rect", { x, y, width: w, height: hgt, rx: 6, fill: accent ? "rgba(232,113,10,.08)" : "var(--paper-2)", stroke: accent ? "var(--model)" : "var(--hair-2)" }, svg);
    s("text", { x: x + 14, y: y + 26 }, svg).textContent = title;
    sub.split("\n").forEach((line, i) => { s("text", { class: "sub", x: x + 14, y: y + 46 + i * 17 }, svg).textContent = line; });
  };
  const arrow = (d: string) => s("path", { d, fill: "none", stroke: "var(--muted)", "stroke-width": 1.5, "marker-end": `url(#arrow-${tall ? "tall" : "wide"})` }, svg);
  const SHOT = "расстояние и угол,\nчасть тела, передача,\nфаза атаки, флаги";
  const PLAYERS = "смещение от бьющего\nи от ворот, свой или\nчужой, вратарь, в створе";
  if (tall) {
    box(0, 0, 172, 110, "Удар", SHOT);
    box(188, 0, 172, 110, "До 22 игроков", PLAYERS);
    box(188, 150, 172, 110, "Игроки смотрят\nдруг на друга", "\nслой self-attention:\nкто кого перекрывает");
    box(70, 306, 220, 110, "Удар выбирает,\nна кого смотреть", "\nattention-пулинг\nс запросом от удара");
    box(70, 462, 220, 110, "xG", "вероятность гола,\nсреднее трёх сетей\nс калибровкой", true);
    arrow("M 86 110 V 304");
    arrow("M 274 110 V 148");
    arrow("M 274 260 V 304");
    arrow("M 180 416 V 460");
  } else {
    box(0, 20, 200, 104, "Удар", SHOT);
    box(0, 170, 200, 110, "До 22 игроков", PLAYERS);
    box(250, 170, 190, 110, "Игроки смотрят\nдруг на друга", "\nслой self-attention:\nкто кого перекрывает");
    box(490, 95, 200, 110, "Удар выбирает,\nна кого смотреть", "\nattention-пулинг\nс запросом от удара");
    box(740, 95, 200, 110, "xG", "вероятность гола,\nсреднее трёх сетей\nс калибровкой", true);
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
    h("thead", {}, h("tr", {}, ...["Модель", "Мужчины: log loss", "ROC-AUC", "Женщины: log loss", "ROC-AUC"].map(c => h("th", { text: c })))),
    h("tbody", {}, ...QUALITY.map(([cls, ...cells]) => h("tr", { class: cls }, ...cells.map(c => h("td", { text: c }))))));
  root.replaceChildren(h("div", { class: "about" },
    h("div", { class: "about-hero" },
      h("div", {},
        h("h1", { text: "Как модель видит удар" }),
        h("p", { class: "lede", text: "xG — вероятность, что удар из такой ситуации станет голом. Обычные модели смотрят на расстояние, угол и несколько признаков. Эта нейросеть получает координаты всех игроков в момент удара и сама решает, кто мешает забить." })),
      h("div", { class: "stat-line" },
        h("div", {}, h("span", { class: "digits", text: "38 318" }), "ударов в обучении"),
        h("div", {}, h("span", { class: "digits", text: "8 341" }), "ударов в проверке"))),
    h("section", {},
      h("h2", { text: "Устройство" }),
      h("p", { class: "muted", text: "Каждый игрок — отдельный токен, как слово в предложении. Пустой обучаемый токен позволяет оценить и удар без расстановки. Каждый удар сеть считает дважды — как есть и отражённым по ширине поля — и усредняет ответы: так она симметрична, а при обучении видит и зеркальные копии ситуаций." }),
      h("figure", { class: "chart-figure" }, architecture(false) as unknown as Node, architecture(true) as unknown as Node,
        h("figcaption", { text: "Схема сети: от признаков удара и расстановки игроков к вероятности гола." }))),
    h("section", {},
      h("h2", { text: "Точность на турнирах, которых модель не видела" }),
      h("p", { class: "muted", text: "Обучение — АПЛ, Ла Лига, Серия А и Лига 1 сезона 2015/16; нейросеть видела ещё 34 матча Бундеслиги того же сезона. Проверка — Евро-2020 и 2024, ЧМ-2022, Кубок африканских наций 2023, Копа Америка 2024 (5871 удар), женские ЧМ-2023 и Евро-2025 (2470 ударов). Меньше log loss и больше ROC-AUC — лучше." }),
      h("div", { class: "scroll-x" }, table),
      h("p", { text: "И у мужчин, и у женщин нейросеть впереди xG StatsBomb, но в пределах погрешности. Если сложить эти турниры с ЧМ-2018, женскими ЧМ-2019 и Евро-2022 — 12 131 удар, — нейросеть лучше: log loss 0,2416 против 0,2462, разница значима и после поправки на множественные сравнения. Оговорка: такую проверку я выбрал, уже видя результаты по отдельным турнирам." }),
      h("p", { text: "Сумма xG сети — 571 при 533 голах у мужчин и 239 при 231 у женщин. Логиты откалиброваны температурой на валидации; остаток разрыва — сдвиг: на турнирах сборных из тех же ситуаций забивают реже, чем в лигах 2015/16." })),
    h("section", {},
      h("h2", { text: "Чего модель не знает" }),
      h("ul", { class: "limits" },
        h("li", { text: "Куда и как сильно пробит мяч: это оценка шанса до удара, а не качества исполнения. Куда полетел мяч, учитывает PSxG в разделе «Вратари»." }),
        h("li", { text: "Мужской клубный футбол после 2015/16: полных свежих сезонов в открытых данных нет." }),
        h("li", { text: "Расстановок без вратаря в обучении почти не было — такие оценки ненадёжны." }),
        h("li", { text: "Флаги «один на один» и «под давлением» ставят разметчики StatsBomb, а не датчики." }),
        h("li", { text: "Пенальти сеть не оценивает: в матчах для них взят xG StatsBomb. В розыгрыше матча удары независимы, хотя добивание бывает только после неудачного удара." }))),
    h("section", {},
      h("h2", { text: "Данные и код" }),
      h("p", {}, "Удары и расстановки — ",
        h("a", { href: "https://github.com/statsbomb/open-data", rel: "noopener", text: "StatsBomb Open Data" }),
        ". Сеть обучена на PyTorch, а здесь её прямой проход переписан на TypeScript и считается прямо в браузере; расхождение с PyTorch на реальных ударах меньше 10⁻⁶."))));
}
