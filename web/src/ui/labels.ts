// Подписи признаков удара для интерфейса.
import { L } from "../i18n";

export const CATS: Record<string, [string, Record<string, string>]> = {
  body_part: [L("Body part", "Часть тела"), {
    "Right Foot": L("Right foot", "Правая нога"), "Left Foot": L("Left foot", "Левая нога"), Head: L("Head", "Голова"), Other: L("Other", "Другое"),
  }],
  technique: [L("Technique", "Техника"), {
    Normal: L("Normal", "Обычный"), "Half Volley": L("Half-volley", "С полулёта"), Volley: L("Volley", "С лёта"), Lob: L("Lob", "Парашютом"),
    "Overhead Kick": L("Overhead kick", "Через себя"), Backheel: L("Backheel", "Пяткой"), "Diving Header": L("Diving header", "Головой в падении"),
  }],
  assist_type: [L("Pass before the shot", "Передача"), {
    pass: L("Ordinary pass", "Обычный пас"), cross: L("Cross", "Навес"), through_ball: L("Through ball", "Пас на ход"),
    cut_back: L("Cut-back", "Откат"), none: L("No pass", "Без передачи"),
  }],
  pass_height: [L("Pass height", "Высота передачи"), {
    "Ground Pass": L("Along the ground", "По земле"), "Low Pass": L("Low", "Невысоко"), "High Pass": L("High", "Верхом"), none: L("No pass", "Нет передачи"),
  }],
  shot_type: [L("Shot type", "Тип удара"), {
    "Open Play": L("Open play", "С игры"), "Free Kick": L("Free kick", "Штрафной"), Corner: L("Straight from a corner", "С углового"),
  }],
  play_pattern: [L("How the attack began", "Фаза атаки"), {
    "Regular Play": L("Regular play", "Позиционная"), "From Counter": L("Counter-attack", "Контратака"), "From Corner": L("Corner", "После углового"),
    "From Free Kick": L("Free kick", "После штрафного"), "From Throw In": L("Throw-in", "После аута"), "From Goal Kick": L("Goal kick", "После удара от ворот"),
    "From Keeper": L("From the goalkeeper", "От вратаря"), "From Kick Off": L("Kick-off", "С центра"), Other: L("Other", "Другое"),
  }],
};

export const FLAGS: Record<string, string> = {
  under_pressure: L("Under pressure", "Под давлением"), first_time: L("First-time shot", "С первого касания"), one_on_one: L("One on one", "Один на один"),
  open_goal: L("Open goal", "Пустые ворота"), follows_dribble: L("After a dribble", "После обводки"), aerial_won: L("After an aerial duel", "После борьбы в воздухе"),
};

export const COMPETITIONS: Record<string, string> = {
  "Euro 2020": L("Euro 2020", "Евро-2020"), "Euro 2024": L("Euro 2024", "Евро-2024"), "World Cup 2022": L("World Cup 2022", "ЧМ-2022"),
  "AFCON 2023": L("AFCON 2023", "Кубок африканских наций 2023"), "Copa America 2024": L("Copa América 2024", "Копа Америка 2024"),
  "Women's World Cup 2023": L("Women's World Cup 2023", "Женский ЧМ-2023"), "Women's Euro 2025": L("Women's Euro 2025", "Женский Евро-2025"),
};
