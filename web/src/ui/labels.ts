// Подписи признаков удара для интерфейса.

export const CATS: Record<string, [string, Record<string, string>]> = {
  body_part: ["Часть тела", { "Right Foot": "Правая нога", "Left Foot": "Левая нога", Head: "Голова", Other: "Другое" }],
  technique: ["Техника", {
    Normal: "Обычный", "Half Volley": "С полулёта", Volley: "С лёта", Lob: "Парашютом",
    "Overhead Kick": "Через себя", Backheel: "Пяткой", "Diving Header": "Головой в падении",
  }],
  assist_type: ["Передача", { pass: "Обычный пас", cross: "Навес", through_ball: "Пас на ход", cut_back: "Откат", none: "Без передачи" }],
  pass_height: ["Высота передачи", { "Ground Pass": "По земле", "Low Pass": "Невысоко", "High Pass": "Верхом", none: "Нет передачи" }],
  shot_type: ["Тип удара", { "Open Play": "С игры", "Free Kick": "Штрафной", Corner: "С углового" }],
  play_pattern: ["Фаза атаки", {
    "Regular Play": "Позиционная", "From Counter": "Контратака", "From Corner": "После углового",
    "From Free Kick": "После штрафного", "From Throw In": "После аута", "From Goal Kick": "После удара от ворот",
    "From Keeper": "От вратаря", "From Kick Off": "С центра", Other: "Другое",
  }],
};

export const FLAGS: Record<string, string> = {
  under_pressure: "Под давлением", first_time: "С первого касания", one_on_one: "Один на один",
  open_goal: "Пустые ворота", follows_dribble: "После обводки", aerial_won: "После борьбы в воздухе",
};

export const COMPETITIONS: Record<string, string> = {
  "Euro 2020": "Евро-2020", "Euro 2024": "Евро-2024", "World Cup 2022": "ЧМ-2022", "AFCON 2023": "Кубок африканских наций 2023",
  "Copa America 2024": "Копа Америка 2024", "Women's World Cup 2023": "Женский ЧМ-2023", "Women's Euro 2025": "Женский Евро-2025",
};
