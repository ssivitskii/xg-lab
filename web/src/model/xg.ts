// xG в браузере: прямой проход attention-сети из src/nets.py (вариант C из src/improve.py: 3 сида с температурой,
// у каждого — среднее логитов удара и его отражения по ширине поля) и логрег на геометрии.
// Веса и предобработка — public/data/model.json из src/export_web.py.

export const GOAL_X = 120;
export const GOAL_Y = 40;
export const POST_LOW = 36;
export const POST_HIGH = 44;
const MAX_PLAYERS = 22;
const HEADS = 4;

export interface Player { x: number; y: number; mate: boolean; gk: boolean }
export interface Scene {
  shooter: [number, number];
  players: Player[];
  cat: Record<string, string>;
  flags: Record<string, number>;
}
export interface Example extends Scene {
  name: string; player: string; team: string; minute: number; period: number; competition: string; goal: number; statsbomb_xg: number;
}
type Vec = number[];
type Mat = number[][];
type Net = Record<string, Vec | Mat | number[][][]>;
export interface Model {
  numeric: string[];
  median: Vec; mean: Vec; scale: Vec;
  onehot: Record<string, Record<string, number>>;
  n_shot: number;
  nets: Net[];
  temperatures: number[];
  geo: { mean: Vec; scale: Vec; coef: Vec; intercept: number };
  examples: Example[];
}

export const distance = (x: number, y: number) => Math.hypot(GOAL_X - x, GOAL_Y - y);
export const angle = (x: number, y: number) =>
  Math.abs(Math.atan2(POST_HIGH - y, GOAL_X - x) - Math.atan2(POST_LOW - y, GOAL_X - x));

/** Точка в треугольнике «бьющий — две штанги» (створ удара). */
export function inCone(p: [number, number], s: [number, number]): boolean {
  const a = s, b: [number, number] = [GOAL_X, POST_LOW], c: [number, number] = [GOAL_X, POST_HIGH];
  const cross = (o: number[], u: number[], v: number[]) => (u[0] - o[0]) * (v[1] - o[1]) - (u[1] - o[1]) * (v[0] - o[0]);
  const d = [cross(a, b, p), cross(b, c, p), cross(c, a, p)];
  return !(d.some(v => v < 0) && d.some(v => v > 0));
}

// ---- линейная алгебра ----
const linear = (W: Mat, b: Vec, x: Vec): Vec => W.map((row, i) => row.reduce((s, w, j) => s + w * x[j], b[i]));
const relu = (v: Vec): Vec => v.map(a => (a > 0 ? a : 0));
const add = (a: Vec, b: Vec): Vec => a.map((v, i) => v + b[i]);
const mat = (net: Net, k: string) => net[k] as Mat;
const vec = (net: Net, k: string) => net[k] as Vec;

function layerNorm(x: Vec, g: Vec, b: Vec): Vec {
  const m = x.reduce((s, v) => s + v, 0) / x.length;
  const v = x.reduce((s, a) => s + (a - m) ** 2, 0) / x.length;
  const k = 1 / Math.sqrt(v + 1e-5);
  return x.map((a, i) => (a - m) * k * g[i] + b[i]);
}
const mlp = (net: Net, name: string, x: Vec) =>
  linear(mat(net, `${name}.2.weight`), vec(net, `${name}.2.bias`),
    relu(linear(mat(net, `${name}.0.weight`), vec(net, `${name}.0.bias`), x)));

/** nn.MultiheadAttention без паддинга: запросы qs, ключи и значения kv. */
function attention(W: Mat, B: Vec, Wo: Mat, Bo: Vec, qs: Vec[], kv: Vec[]): Vec[] {
  const d = Wo.length, hd = d / HEADS;
  const Wq = W.slice(0, d), Wk = W.slice(d, 2 * d), Wv = W.slice(2 * d);
  const Bq = B.slice(0, d), Bk = B.slice(d, 2 * d), Bv = B.slice(2 * d);
  const Q = qs.map(q => linear(Wq, Bq, q)), K = kv.map(k => linear(Wk, Bk, k)), V = kv.map(v => linear(Wv, Bv, v));
  return Q.map(q => {
    const out = new Array<number>(d).fill(0);
    for (let h = 0; h < HEADS; h++) {
      const o = h * hd;
      const s = K.map(k => { let t = 0; for (let j = 0; j < hd; j++) t += q[o + j] * k[o + j]; return t / Math.sqrt(hd); });
      const mx = Math.max(...s), e = s.map(v => Math.exp(v - mx)), z = e.reduce((a, v) => a + v, 0);
      e.forEach((w, n) => { for (let j = 0; j < hd; j++) out[o + j] += (w / z) * V[n][o + j]; });
    }
    return linear(Wo, Bo, out);
  });
}

function forward(net: Net, x: Vec, tokens: Vec[]): number {
  const q = mlp(net, "shot", x);
  let p: Vec[] = [(net["null"] as number[][][])[0][0], ...tokens.map(t => mlp(net, "player", t))];
  // TransformerEncoderLayer, norm_first=True: x + SA(LN1(x)), затем x + FF(LN2(x))
  const h = p.map(v => layerNorm(v, vec(net, "encoder.norm1.weight"), vec(net, "encoder.norm1.bias")));
  const sa = attention(mat(net, "encoder.self_attn.in_proj_weight"), vec(net, "encoder.self_attn.in_proj_bias"),
    mat(net, "encoder.self_attn.out_proj.weight"), vec(net, "encoder.self_attn.out_proj.bias"), h, h);
  p = p.map((v, i) => add(v, sa[i]));
  p = p.map(v => {
    const n = layerNorm(v, vec(net, "encoder.norm2.weight"), vec(net, "encoder.norm2.bias"));
    return add(v, linear(mat(net, "encoder.linear2.weight"), vec(net, "encoder.linear2.bias"),
      relu(linear(mat(net, "encoder.linear1.weight"), vec(net, "encoder.linear1.bias"), n))));
  });
  const pooled = attention(mat(net, "pool.in_proj_weight"), vec(net, "pool.in_proj_bias"),
    mat(net, "pool.out_proj.weight"), vec(net, "pool.out_proj.bias"), [q], p)[0];
  const hid = relu(linear(mat(net, "head.0.weight"), vec(net, "head.0.bias"), [...q, ...pooled]));
  return linear(mat(net, "head.3.weight"), vec(net, "head.3.bias"), hid)[0];
}

const sigmoid = (z: number) => 1 / (1 + Math.exp(-z));

function shotVector(model: Model, s: Scene): Vec {
  const [x, y] = s.shooter;
  const raw: Record<string, number> = { distance: distance(x, y), angle: angle(x, y), ...s.flags };
  const v = new Array<number>(model.n_shot).fill(0);
  model.numeric.forEach((f, i) => {
    const value = raw[f] == null || Number.isNaN(raw[f]) ? model.median[i] : raw[f];
    v[i] = (value - model.mean[i]) / model.scale[i];
  });
  for (const [f, cols] of Object.entries(model.onehot)) if (s.cat[f] in cols) v[cols[s.cat[f]]] = 1;
  return v;
}

function tokens(s: Scene): Vec[] {
  const [sx, sy] = s.shooter;
  return s.players.slice(0, MAX_PLAYERS).map(p => [
    (p.x - sx) / 10, (p.y - sy) / 10, (p.x - GOAL_X) / 20, (p.y - GOAL_Y) / 20,
    Math.hypot(p.x - sx, p.y - sy) / 10, p.mate ? 1 : 0, p.gk ? 1 : 0, inCone([p.x, p.y], s.shooter) ? 1 : 0,
  ]);
}

const MIRROR_FOOT: Record<string, string> = { "Left Foot": "Right Foot", "Right Foot": "Left Foot" };

/** xG attention-сети; skip — индекс игрока, которого убрать из расстановки. */
export function attentionXg(model: Model, s: Scene, skip = -1): number {
  const x = shotVector(model, s), t = tokens(s).filter((_, i) => i !== skip);
  // отражение по ширине поля: другая нога, у игроков меняют знак смещения по ширине от бьющего и от ворот
  const foot = s.cat.body_part;
  const xm = shotVector(model, { ...s, cat: { ...s.cat, body_part: MIRROR_FOOT[foot] ?? foot } });
  const tm = t.map(v => v.map((a, j) => (j === 1 || j === 3 ? -a : a)));
  return model.nets.reduce((a, net, i) =>
    a + sigmoid((forward(net, x, t) + forward(net, xm, tm)) / 2 / model.temperatures[i]), 0) / model.nets.length;
}

/** Логрег только на расстоянии и угле — для сравнения. */
export function geoXg(model: Model, s: Scene): number {
  const g = model.geo, [x, y] = s.shooter, f = [distance(x, y), angle(x, y)];
  return sigmoid(f.reduce((z, v, i) => z + g.coef[i] * (v - g.mean[i]) / g.scale[i], g.intercept));
}

/** На сколько изменится xG, если убрать каждого игрока. */
export function influence(model: Model, s: Scene, base = attentionXg(model, s)): number[] {
  return s.players.slice(0, MAX_PLAYERS).map((_, i) => attentionXg(model, s, i) - base);
}
