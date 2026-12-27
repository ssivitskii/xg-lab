// Язык интерфейса: английский по умолчанию, русский — по ?lang=ru в адресе или по прошлому выбору.

function detect(): "en" | "ru" {
  if (typeof document === "undefined") return "en"; // тесты без браузера
  const asked = new URLSearchParams(location.search).get("lang");
  try {
    if (asked === "en" || asked === "ru") localStorage.setItem("lang", asked);
    return (asked ?? localStorage.getItem("lang")) === "ru" ? "ru" : "en";
  } catch {
    return asked === "ru" ? "ru" : "en"; // хранилище запрещено настройками браузера
  }
}

export const lang = detect();
export const L = <T>(en: T, ru: T): T => (lang === "ru" ? ru : en);

const LOCALE = L("en-GB", "ru-RU");
/** Целое с разделителем тысяч: 10,000 или 10 000. */
export const int = (n: number) => n.toLocaleString(LOCALE);
/** Десятичная дробь, записанная с точкой: 0.14 или 0,14. */
export const dec = (s: string) => L(s, s.replace(".", ","));
export const longDate = (d: string) => new Date(`${d}T12:00:00`).toLocaleDateString(LOCALE, { day: "numeric", month: "long", year: "numeric" });
/** Счёт из записи «2:1»: 2–1 или 2:1. */
export const score = (s: string) => L(s.replace(":", "–"), s);
export const versus = (home: string, away: string) => L(`${home} v ${away}`, `${home} — ${away}`);
export const pair = (a: string, b: string) => L(`${a} – ${b}`, `${a} — ${b}`);
