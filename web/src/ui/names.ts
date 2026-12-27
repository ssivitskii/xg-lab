// Названия из данных: в public/data они на русском (src/export_web.py, src/psxg.py), здесь — перевод для английской версии.
import { L } from "../i18n";

const EN: Record<string, string> = {
  "Евро-2020": "Euro 2020", "ЧМ-2022": "World Cup 2022", "Кубок африканских наций 2023": "AFCON 2023",
  "Евро-2024": "Euro 2024", "Копа Америка 2024": "Copa América 2024", "Женский ЧМ-2023": "Women's World Cup 2023",
  "Женский Евро-2025": "Women's Euro 2025", "Групповой этап": "Group stage", "1/8 финала": "Round of 16",
  "1/4 финала": "Quarter-finals", "1/2 финала": "Semi-finals", "Матч за 3-е место": "Third-place match",
  "Финал": "Final", "АПЛ 2015/16": "Premier League 2015/16", "Ла Лига 2015/16": "La Liga 2015/16",
  "Серия А 2015/16": "Serie A 2015/16", "Лига 1 2015/16": "Ligue 1 2015/16",
  "Сборные, мужчины: 2021–2024": "National teams, men: 2021–2024",
  "Сборные, женщины: 2019–2025": "National teams, women: 2019–2025", "Один на один": "One on one",
  "Голова после навеса": "Header from a cross", "Издалека": "From distance", "Штрафной": "Free kick",
  "Защитник на линии удара": "Defender in the way", "Острый угол": "Tight angle",
  "Вратарь: спасённые голы": "Goalkeeper: goals prevented", "Бьющий: голы минус xG": "Shooter: goals minus xG",
  "Бьющий: PSxG минус xG": "Shooter: PSxG minus xG", "Бьющий: xG за удар": "Shooter: xG per shot",
  "Албания": "Albania", "Алжир": "Algeria", "Ангола": "Angola", "Аргентина": "Argentina", "Австралия": "Australia",
  "Австрия": "Austria", "Бельгия": "Belgium", "Боливия": "Bolivia", "Бразилия": "Brazil",
  "Буркина-Фасо": "Burkina Faso", "Камерун": "Cameroon", "Канада": "Canada", "Кабо-Верде": "Cape Verde",
  "Чили": "Chile", "Китай": "China", "Колумбия": "Colombia", "ДР Конго": "DR Congo", "Коста-Рика": "Costa Rica",
  "Хорватия": "Croatia", "Чехия": "Czech Republic", "Кот-д'Ивуар": "Côte d'Ivoire", "Дания": "Denmark",
  "Эквадор": "Ecuador", "Египет": "Egypt", "Англия": "England", "Экваториальная Гвинея": "Equatorial Guinea",
  "Финляндия": "Finland", "Франция": "France", "Гамбия": "Gambia", "Грузия": "Georgia", "Германия": "Germany",
  "Гана": "Ghana", "Гвинея": "Guinea", "Гвинея-Бисау": "Guinea-Bissau", "Гаити": "Haiti", "Венгрия": "Hungary",
  "Исландия": "Iceland", "Иран": "Iran", "Италия": "Italy", "Ямайка": "Jamaica", "Япония": "Japan",
  "Южная Корея": "South Korea", "Мали": "Mali", "Мавритания": "Mauritania", "Мексика": "Mexico", "Марокко": "Morocco",
  "Мозамбик": "Mozambique", "Намибия": "Namibia", "Нидерланды": "Netherlands", "Новая Зеландия": "New Zealand",
  "Нигерия": "Nigeria", "Северная Македония": "North Macedonia", "Северная Ирландия": "Northern Ireland",
  "Норвегия": "Norway", "Панама": "Panama", "Парагвай": "Paraguay", "Перу": "Peru", "Филиппины": "Philippines",
  "Польша": "Poland", "Португалия": "Portugal", "Катар": "Qatar", "Ирландия": "Ireland", "Румыния": "Romania",
  "Россия": "Russia", "Саудовская Аравия": "Saudi Arabia", "Шотландия": "Scotland", "Сенегал": "Senegal",
  "Сербия": "Serbia", "Словакия": "Slovakia", "Словения": "Slovenia", "ЮАР": "South Africa", "Испания": "Spain",
  "Швеция": "Sweden", "Швейцария": "Switzerland", "Танзания": "Tanzania", "Таиланд": "Thailand", "Тунис": "Tunisia",
  "Турция": "Turkey", "Украина": "Ukraine", "США": "United States", "Уругвай": "Uruguay", "Венесуэла": "Venezuela",
  "Вьетнам": "Vietnam", "Уэльс": "Wales", "Замбия": "Zambia",
};

/** Название на языке интерфейса; клубы и игроки в данных уже латиницей. */
export const named = (ru: string) => L(EN[ru] ?? ru, ru);
/** Стадия матча: «Групповой этап, группа A». */
export const stageName = (ru: string) => ru.split(", ").map(p => L(p.replace(/^группа /, "Group "), p)).map(named).join(", ");
