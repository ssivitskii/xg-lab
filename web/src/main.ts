import "@fontsource-variable/golos-text";
import "@fontsource-variable/source-serif-4/opsz.css";
import "./styles.css";
import { aboutView } from "./views/about";
import { keepersView } from "./views/keepers";
import { matchView } from "./views/match";
import { shotView } from "./views/shot";

type View = (root: HTMLElement, args: string[]) => (() => void) | void;
const ROUTES: Record<string, [View, string]> = {
  udar: [shotView, "Удар"],
  match: [matchView, "Матч"],
  vratari: [keepersView, "Вратари"],
  model: [aboutView, "Модель"],
};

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
  document.title = `${title} — xG Lab`;
  if (key !== current) window.scrollTo(0, 0);
  if (current) root.focus({ preventScroll: true }); // ссылка, по которой перешли, исчезает при перерисовке
  current = key;
}

addEventListener("hashchange", route);
route();
