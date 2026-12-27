// Небольшие помощники для DOM и SVG.
import { dec } from "../i18n";

const NS = "http://www.w3.org/2000/svg";
type Attrs = Record<string, string | number>;

export function s<K extends keyof SVGElementTagNameMap>(tag: K, attrs: Attrs = {}, parent?: Element): SVGElementTagNameMap[K] {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, String(attrs[k]));
  parent?.appendChild(e);
  return e;
}

export function h<K extends keyof HTMLElementTagNameMap>(tag: K, attrs: Attrs = {}, ...children: (Node | string)[]): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  for (const k in attrs) {
    if (k === "text") e.textContent = String(attrs[k]);
    else e.setAttribute(k, String(attrs[k]));
  }
  e.append(...children);
  return e;
}

export const $ = <T extends Element = HTMLElement>(root: ParentNode, sel: string) => root.querySelector(sel) as T;

/** Число с десятичным знаком языка интерфейса: 0.14 или 0,14. */
export const fmt = (v: number, digits = 2) => dec(v.toFixed(digits));
export const fmtDelta = (v: number) => (v > 0 ? "+" : v < 0 ? "−" : "±") + fmt(Math.abs(v));
export const pct = (v: number) => `${Math.round(v * 100)}%`;

/** Всплывающая подсказка у указателя. */
export function tooltip() {
  const tip = h("div", { class: "tip", role: "tooltip", hidden: "" });
  document.body.appendChild(tip);
  return {
    show(html: (Node | string)[], x: number, y: number) {
      tip.replaceChildren(...html);
      tip.hidden = false;
      const r = tip.getBoundingClientRect();
      tip.style.left = `${Math.min(x + 14, innerWidth - r.width - 8)}px`;
      tip.style.top = `${Math.max(8, y - r.height - 12)}px`;
    },
    hide() { tip.hidden = true; },
    remove() { tip.remove(); },
  };
}

export const reducedMotion = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
