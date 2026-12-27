import "@fontsource-variable/golos-text";
import "@fontsource-variable/source-serif-4/opsz.css";
import "./styles.css";
import { L, lang } from "./i18n";
import { aboutView } from "./views/about";
import { keepersView } from "./views/keepers";
import { matchView } from "./views/match";
import { shotView } from "./views/shot";

type View = (root: HTMLElement, args: string[]) => (() => void) | void;
const ROUTES: Record<string, [View, string]> = {
  udar: [shotView, L("Shot", "Удар")],
  match: [matchView, L("Match", "Матч")],
  vratari: [keepersView, L("Goalkeepers", "Вратари")],
  model: [aboutView, L("Model", "Модель")],
};

// страница свёрстана на английском, русские тексты лежат рядом в data-ru и data-ru-label
document.documentElement.lang = lang;
if (lang === "ru") {
  document.querySelectorAll<HTMLElement>("[data-ru]").forEach(e => { e.textContent = e.dataset.ru!; });
  document.querySelectorAll<HTMLElement>("[data-ru-label]").forEach(e => { e.setAttribute("aria-label", e.dataset.ruLabel!); });
}
const other = L("ru", "en"), toggle = document.querySelector<HTMLAnchorElement>(".lang")!;
toggle.lang = toggle.hreflang = other;
toggle.textContent = L("Русский", "English");

const root = document.getElementById("app")!;
let cleanup: (() => void) | void;
let current = "";

const decode = (a: string) => { try { return decodeURIComponent(a); } catch { return a; } };

function route() {
  const [name, ...args] = location.hash.replace(/^#\/?/, "").split("/").filter(Boolean);
  const key = name && Object.hasOwn(ROUTES, name) ? name : "udar";
  const [view, title] = ROUTES[key];
  cleanup?.();
  cleanup = view(root, args.map(decode));
  document.querySelectorAll<HTMLAnchorElement>("nav a").forEach(a => {
    if (a.dataset.route === key) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
  });
  toggle.href = `?lang=${other}${location.hash}`; // тот же экран на другом языке
  document.title = `${title} — xG Lab`;
  if (key !== current) window.scrollTo(0, 0);
  if (current) root.focus({ preventScroll: true }); // ссылка, по которой перешли, исчезает при перерисовке
  current = key;
}

addEventListener("hashchange", route);
route();
