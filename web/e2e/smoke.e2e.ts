import { expect, test, type Page } from "@playwright/test";

/** Ошибки страницы и консоли за время теста. */
function collectErrors(page: Page): string[] {
  const errors: string[] = [];
  page.on("pageerror", e => errors.push(e.message));
  page.on("console", m => { if (m.type() === "error") errors.push(m.text()); });
  return errors;
}

async function noHorizontalScroll(page: Page) {
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
  expect(overflow).toBeLessThanOrEqual(0);
}

/** Доля посчитанных клеток карты опасности: непосчитанные прозрачны. */
const heatDone = (page: Page) => page.locator(".pitch image.heat").evaluate(async (img: SVGImageElement) => {
  const href = img.getAttribute("href");
  if (!href) return 0;
  const im = new Image();
  im.src = href;
  await im.decode();
  const c = Object.assign(document.createElement("canvas"), { width: im.width, height: im.height });
  const ctx = c.getContext("2d")!;
  ctx.drawImage(im, 0, 0);
  const a = ctx.getImageData(0, 0, im.width, im.height).data;
  let done = 0;
  for (let i = 3; i < a.length; i += 4) if (a[i] > 0) done++;
  return done / (a.length / 4);
});

test("Удар: сдвиг вратаря меняет xG, карта опасности строится целиком", async ({ page }) => {
  const errors = collectErrors(page);
  await page.goto("#/udar");
  const xg = page.locator('[data-id="xg"]');
  await expect(xg).toHaveText(/^\d\.\d\d$/);
  const before = await xg.textContent();
  const keeper = page.locator('.pitch .p[aria-label^="goalkeeper"]');
  await keeper.focus();
  for (let i = 0; i < 4; i++) await keeper.press("Shift+ArrowLeft"); // вратарь уходит от ближней штанги
  await expect(xg).not.toHaveText(before!);

  await page.getByRole("button", { name: "Danger map" }).click();
  await expect(page.getByRole("button", { name: "Danger map" })).toHaveAttribute("aria-pressed", "true");
  await expect.poll(() => heatDone(page), { timeout: 15_000 }).toBe(1);
  await noHorizontalScroll(page);
  expect(errors).toEqual([]);
});

test("Удар: ворота глазами бьющего следуют за сценой, мяч виден при каждом ударе", async ({ page }) => {
  const errors = collectErrors(page);
  await page.goto("#/udar");
  const men = page.locator(".eyes .man"), keeper = page.locator('.pitch .p[aria-label^="goalkeeper"]');
  await expect(men).toHaveCount(5); // двое из семи стоят за спиной бьющего
  const before = await men.first().getAttribute("transform"); // дальний — вратарь
  await keeper.focus();
  await keeper.press("Shift+ArrowRight");
  await expect(men.first()).not.toHaveAttribute("transform", before!);

  const ball = page.locator(".pitch > circle"), shoot = page.getByRole("button", { name: "Shoot", exact: true });
  for (let i = 1; i <= 2; i++) {
    await shoot.click();
    await expect.poll(() => ball.evaluate(b => getComputedStyle(b).opacity), { intervals: [50] }).toBe("1");
    await expect(page.locator('[data-id="tally"]')).toContainText(`Shots: ${i}`);
  }
  const status = page.locator('[data-id="status"]');
  await expect(status).toHaveText(/^(Goal!|No goal)$/);
  await keeper.press("Shift+ArrowLeft"); // исход относился к прежней расстановке
  await expect(status).toBeEmpty();
  // все готовые сцены, в том числе удар почти с линии ворот
  const chips = page.locator(".presets .chip");
  for (let i = 0; i < await chips.count(); i++) {
    await chips.nth(i).click();
    await expect(page.locator(".pitch .xgnote")).toHaveText(`xG ${await page.locator('[data-id="xg"]').textContent()}`);
    await expect(page.locator(".eyes")).toHaveAttribute("aria-label", /^The goal as the shooter sees it/);
  }
  await noHorizontalScroll(page);
  expect(errors).toEqual([]);
});

test("Матч: финал Евро-2024 со счётом, картой ударов и розыгрышем", async ({ page }) => {
  const errors = collectErrors(page);
  await page.goto("#/match");
  await expect(page.locator(".scorebar .digits")).toHaveText("2–1");
  await expect(page.locator(".panels .chart").first().locator("circle")).not.toHaveCount(0);
  await expect(page.locator(".outcome")).toHaveAttribute("aria-label", /^Spain win \d+%, draw \d+%/);
  await page.getByRole("button", { name: /^Play it/ }).click();
  await expect(page.locator(".sim-head .muted")).toHaveText("10,000 of 10,000", { timeout: 15_000 });
  await noHorizontalScroll(page);
  expect(errors).toEqual([]);
});

test("Матч: проигрыш по минутам меняет счёт, карту и график", async ({ page }) => {
  const errors = collectErrors(page);
  await page.goto("#/match");
  const score = page.locator(".scorebar .digits"), slider = page.getByRole("slider", { name: "Match minute" });
  await expect(score).toHaveText("2–1");
  await slider.fill("60"); // голы финала: 47′, 73′, 86′
  await expect(score).toHaveText("1–0");
  await expect(page.locator(".shot.later")).not.toHaveCount(0);
  await slider.fill("84");
  await expect(score).toHaveText("1–1");
  await page.getByRole("button", { name: "Resume" }).click();
  await expect(page.getByRole("button", { name: "Pause" })).toBeVisible();
  await expect(score).toHaveText("2–1");
  await expect(page.getByRole("button", { name: "Play the match" })).toBeVisible();
  await expect(page.locator(".shot.later")).toHaveCount(0);
  await expect(page.locator(".xgline b")).toHaveText("1.94 – 0.79");
  await noHorizontalScroll(page);
  expect(errors).toEqual([]);
});

test("Матч: без анимаций остаётся ползунок минут", async ({ page }) => {
  await page.emulateMedia({ reducedMotion: "reduce" });
  await page.goto("#/match");
  await expect(page.getByRole("slider", { name: "Match minute" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Play the match" })).toBeHidden();
});

test("Вратари: выбор вратаря обновляет карточку и адрес", async ({ page }) => {
  const errors = collectErrors(page);
  await page.goto("#/vratari/seriea");
  await expect(page.locator(".kdetail h2")).toHaveText("Samir Handanovič");
  const second = page.locator(".krow").nth(1);
  const name = (await second.locator(".who b").textContent())!;
  await second.click();
  await expect(page.locator(".kdetail h2")).toHaveText(name);
  await expect(page).toHaveURL(new RegExp(`#/vratari/seriea/${encodeURIComponent(name)}$`));
  await expect(page.locator(".kgoal circle")).not.toHaveCount(0);
  await page.reload(); // ссылка на вратаря открывает его же
  await expect(page.locator(".kdetail h2")).toHaveText(name);
  // навык или удача: четыре кривые и таблица с теми же метриками
  await expect(page.locator(".skill-block svg.skill path[stroke-width='2']")).toHaveCount(4);
  await expect(page.locator(".skill-block .qtable tbody tr")).toHaveCount(4);
  await noHorizontalScroll(page);
  expect(errors).toEqual([]);
});

test("Модель: таблица качества и схема сети", async ({ page }) => {
  const errors = collectErrors(page);
  await page.goto("#/model");
  await expect(page.locator(".qtable tbody tr")).toHaveCount(4);
  await expect(page.locator("svg.arch").filter({ visible: true })).toHaveCount(1); // широкая или узкая — по ширине экрана
  await noHorizontalScroll(page);
  expect(errors).toEqual([]);
});

test("Язык: по умолчанию английский, русский включается ссылкой и запоминается", async ({ page }) => {
  const errors = collectErrors(page);
  const cyrillic = () => page.evaluate(() => {
    const labels = [...document.querySelectorAll("[aria-label], [placeholder]")].flatMap(e => [e.getAttribute("aria-label"), e.getAttribute("placeholder")]);
    const text = [document.title, document.body.textContent, ...labels].join("\n").replaceAll("Русский", ""); // сама ссылка на русскую версию
    return [...new Set(text.match(/[а-яё]+/gi) ?? [])];
  });
  const ready: Record<string, string> = { "#/udar": ".eyes .man", "#/match": ".outcome", "#/match/wc2022": ".outcome", "#/vratari": ".kdetail h2", "#/vratari/women": ".kdetail h2", "#/model": ".qtable" };
  for (const [route, selector] of Object.entries(ready)) {
    await page.goto(route);
    await expect(page.locator(selector).first()).toBeAttached();
    expect(await cyrillic(), route).toEqual([]);
  }
  await page.goto("#/match");
  await page.getByRole("link", { name: "Русский" }).click();
  await expect(page.locator("h1")).toHaveText("Кто заслуживал победы?"); // тот же экран
  await expect(page.locator("html")).toHaveAttribute("lang", "ru");
  await expect(page.locator(".xgline b")).toHaveText("1,94 — 0,79");
  await expect(page.locator(".scorebar .team").first()).toHaveText("Испания");
  await expect(page.getByRole("link", { name: "Вратари" })).toBeVisible();
  await noHorizontalScroll(page);
  await page.goto("./"); // без параметра в адресе — прошлый выбор
  await expect(page.locator("h1")).toHaveText("Каков шанс забить отсюда?");
  await page.getByRole("link", { name: "English" }).click();
  await expect(page.locator("h1")).toHaveText("How likely is a goal from here?");
  expect(errors).toEqual([]);
});
