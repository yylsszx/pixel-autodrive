// 神经涌现城市：一个 CPPN（复合模式生成网络）在环面坐标上定义连续场。
//   隐层 24 个神经元分四组：三组正弦神经元分别以“大道 / 主路 / 支路”的特征波长振荡，
//   线性输出层把它们组合成三个道路势场 gA / gMain / gMinor，其零等值线就是道路中心线；
//   另一组混合激活神经元产生掩码场（控制支路/主路的疏密）、密度场（市中心↔郊区）与水域场。
//   三组等值线取并集 → 自然形成有等级交叉的路网。
// 城市是一个 PERIOD×PERIOD 的无缝环面；区块按需惰性生成（见 world.ts）。
// 种子经统计筛选（路网连通性、道路占比、各等级占比、路口数量），不合格则换用派生种子。

import { Rng, hash32 } from './rng.ts';
import type { CppnAct } from './nn.ts';

export const PERIOD = 2048;
export const CITY_NIN = 17;
export const N_HIDDEN = 24;
export const N_ROAD_NEURONS = 6;
export const N_GENERAL = 6;
export const N_OUT = 5;
export const OUT = { G_AVENUE: 0, G_MAIN: 1, G_MINOR: 2, DENSITY: 3, WATER: 4 } as const;

export interface CityStats {
  seed: number;
  derived: number;
  attempt: number;
  roadFraction: number;
  avenueFraction: number;
  mainFraction: number;
  minorFraction: number;
  waterFraction: number;
  largestComponent: number;
  junctionCells: number;
  parkFraction: number;
  ok: boolean;
  reasons: string[];
}

export const ROAD_CLASS = { MINOR: 0, MAIN: 1, AVENUE: 2 } as const;
export type RoadClass = 0 | 1 | 2;

/** 每个等级的半宽（米）：支路 7m / 主路 9m / 大道 14m */
export const HALF_WIDTH = [3.5, 4.5, 7.0] as const;
/** 每个等级每方向的车道数 */
export const LANES_PER_DIR = [1, 1, 2] as const;
/** 每个等级的限速（m/s） */
export const SPEED_LIMIT = [11, 15, 20] as const;

/** 环面坐标 → 周期性输入特征（保证世界在 PERIOD 处无缝衔接） */
export function cityInputs(x: number, y: number, out: Float32Array): Float32Array {
  const k = (2 * Math.PI) / PERIOD;
  const u = x * k;
  const v = y * k;
  out[0] = 1;
  out[1] = Math.sin(u); out[2] = Math.cos(u);
  out[3] = Math.sin(v); out[4] = Math.cos(v);
  out[5] = Math.sin(2 * u); out[6] = Math.cos(2 * u);
  out[7] = Math.sin(2 * v); out[8] = Math.cos(2 * v);
  out[9] = Math.sin(3 * u); out[10] = Math.cos(3 * u);
  out[11] = Math.sin(3 * v); out[12] = Math.cos(3 * v);
  out[13] = Math.sin(u + v); out[14] = Math.cos(u + v);
  out[15] = Math.sin(u - v); out[16] = Math.cos(u - v);
  return out;
}

function generalAct(a: CppnAct, z: number): number {
  switch (a) {
    case 'sin': return Math.sin(z);
    case 'cos': return Math.cos(z);
    case 'gauss': return Math.exp(-z * z * 0.5) * 2 - 1;
    case 'tanh': return Math.tanh(z);
    case 'softsign': return z / (1 + Math.abs(z));
    case 'abs': return Math.abs(z) * 2 - 1;
    default: return z * z * 0.5 - 0.5;
  }
}

/** 道路神经元的权重尺度：让 |∇z| ≈ 2π/λ（λ 为该等级的特征波长） */
function roadScale(lambda: number): number {
  // |∇z| ≈ k·σ·sqrt(Σ h_i²)，Σ h_i² = 64 → σ = (P/λ)/8
  return PERIOD / lambda / 8;
}

export class CityNet {
  readonly W1: Float32Array; // N_HIDDEN × CITY_NIN
  readonly b1: Float32Array;
  readonly W2: Float32Array; // N_OUT × N_HIDDEN
  readonly b2: Float32Array;
  readonly acts: CppnAct[];
  private inBuf = new Float32Array(CITY_NIN);
  private hidBuf = new Float32Array(N_HIDDEN);
  private outBuf = new Float32Array(N_OUT);

  constructor(rng: Rng) {
    this.W1 = new Float32Array(N_HIDDEN * CITY_NIN);
    this.b1 = new Float32Array(N_HIDDEN);
    this.W2 = new Float32Array(N_OUT * N_HIDDEN);
    this.b2 = new Float32Array(N_OUT);
    this.acts = [];
    const scales = [roadScale(520), roadScale(300), roadScale(170)];
    const generalPool: CppnAct[] = ['gauss', 'sin', 'tanh', 'softsign', 'gauss', 'sin'];
    for (let h = 0; h < N_HIDDEN; h++) {
      let scale: number;
      if (h < 3 * N_ROAD_NEURONS) {
        this.acts.push('sin');
        scale = scales[Math.floor(h / N_ROAD_NEURONS)];
      } else {
        this.acts.push(generalPool[h - 3 * N_ROAD_NEURONS]);
        scale = 1.3;
      }
      void scale;
      for (let i = 0; i < CITY_NIN; i++) this.W1[h * CITY_NIN + i] = rng.gaussian() * scale;
      this.b1[h] = rng.gaussian() * 1.5;
    }
    // 输出层：块状稀疏连接
    for (let o = 0; o < N_OUT; o++) for (let h = 0; h < N_HIDDEN; h++) this.W2[o * N_HIDDEN + h] = 0;
    const block = (o: number, h0: number, n: number, scale: number): void => {
      for (let h = h0; h < h0 + n; h++) this.W2[o * N_HIDDEN + h] = rng.gaussian() * scale;
    };
    block(OUT.G_AVENUE, 0, N_ROAD_NEURONS, 0.6);
    block(OUT.G_MAIN, N_ROAD_NEURONS, N_ROAD_NEURONS, 0.6);
    block(OUT.G_MINOR, 2 * N_ROAD_NEURONS, N_ROAD_NEURONS, 0.6);
    const g0 = 3 * N_ROAD_NEURONS;
    block(OUT.DENSITY, g0, N_GENERAL, 0.9);
    block(OUT.WATER, g0, N_GENERAL, 0.7);
    this.b2[OUT.G_AVENUE] = rng.gaussian() * 0.2;
    this.b2[OUT.G_MAIN] = rng.gaussian() * 0.2;
    this.b2[OUT.G_MINOR] = rng.gaussian() * 0.2;
    this.b2[OUT.DENSITY] = rng.gaussian() * 0.4;
    this.b2[OUT.WATER] = rng.gaussian() * 0.4 + 0.9;
  }

  /** 五个原始场：[gA, gMain, gMinor, density, water] */
  forward(x: number, y: number, out: Float32Array = this.outBuf): Float32Array {
    cityInputs(x, y, this.inBuf);
    const hid = this.hidBuf;
    for (let h = 0; h < N_HIDDEN; h++) {
      let s = this.b1[h];
      const row = h * CITY_NIN;
      for (let i = 0; i < CITY_NIN; i++) s += this.W1[row + i] * this.inBuf[i];
      hid[h] = h < 3 * N_ROAD_NEURONS ? Math.sin(s) : generalAct(this.acts[h], s);
    }
    for (let o = 0; o < N_OUT; o++) {
      let s = this.b2[o];
      const row = o * N_HIDDEN;
      for (let h = 0; h < N_HIDDEN; h++) s += this.W2[row + h] * hid[h];
      out[o] = s;
    }
    return out;
  }
}

export class City {
  readonly seed: number;
  readonly derived: number;
  readonly attempt: number;
  readonly net: CityNet;
  readonly stats: CityStats;

  constructor(seed: number, maxAttempts = 60, log?: (s: CityStats) => void) {
    this.seed = seed >>> 0;
    let attempt = 0;
    let net: CityNet | null = null;
    let stats: CityStats | null = null;
    for (; attempt < maxAttempts; attempt++) {
      const derived = hash32(this.seed, 0x9d2c5680, attempt);
      const c = new CityNet(new Rng(derived));
      const s = screenCity(c, this.seed, derived, attempt);
      log?.(s);
      if (s.ok) { net = c; stats = s; break; }
    }
    if (!net || !stats) {
      // 极端情况：筛选全部失败时退回 attempt 0，保证引擎仍可运行
      const derived = hash32(this.seed, 0x9d2c5680, 0);
      net = new CityNet(new Rng(derived));
      stats = screenCity(net, this.seed, derived, 0);
    }
    this.net = net;
    this.stats = stats;
    this.derived = stats.derived;
    this.attempt = stats.attempt;
  }

  rawAt(x: number, y: number, out?: Float32Array): Float32Array {
    return this.net.forward(x, y, out);
  }

  densityAt(x: number, y: number): number {
    return 1 / (1 + Math.exp(-this.net.forward(x, y)[OUT.DENSITY] * 1.2));
  }

  isWaterAt(x: number, y: number): boolean {
    return this.net.forward(x, y)[OUT.WATER] > 0.9;
  }
}

/** 在 4m 粗网格上对整个环面做统计筛选 */
export function screenCity(net: CityNet, seed: number, derived: number, attempt: number): CityStats {
  // 只筛选环面中央 1024×1024 m（主车活动区域），速度是全域的 4 倍
  const res = 4;
  const n = PERIOD / 2 / res;
  const o0 = PERIOD / 4;
  const gA = new Float32Array(n * n);
  const gM = new Float32Array(n * n);
  const gL = new Float32Array(n * n);
  const keepL = new Uint8Array(n * n);
  const water = new Uint8Array(n * n);
  const lowDensity = new Uint8Array(n * n);
  const out = new Float32Array(N_OUT);
  let waterCount = 0;
  let parkCount = 0;
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) {
      net.forward(o0 + i * res, o0 + j * res, out);
      const k = j * n + i;
      gA[k] = out[OUT.G_AVENUE];
      gM[k] = out[OUT.G_MAIN];
      gL[k] = out[OUT.G_MINOR];
      keepL[k] = out[OUT.DENSITY] > -0.9 ? 1 : 0;
      if (out[OUT.WATER] > 0.9) { water[k] = 1; waterCount++; }
      if (out[OUT.DENSITY] < -0.6) { lowDensity[k] = 1; parkCount++; }
    }
  }
  const road = new Uint8Array(n * n);
  const rank = new Uint8Array(n * n);
  let roadCount = 0; let cA = 0; let cM = 0; let cL = 0;
  const phi = (g: Float32Array, i: number, j: number): number => {
    const gx = (g[j * n + ((i + 1) % n)] - g[j * n + ((i - 1 + n) % n)]) / (2 * res);
    const gy = (g[((j + 1) % n) * n + i] - g[((j - 1 + n) % n) * n + i]) / (2 * res);
    return Math.abs(g[j * n + i]) / Math.max(Math.sqrt(gx * gx + gy * gy), 0.002);
  };
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) {
      const k = j * n + i;
      if (water[k]) continue;
      if (phi(gA, i, j) < 7.0) { road[k] = 1; rank[k] = 2; cA++; continue; }
      if (phi(gM, i, j) < 4.5) { road[k] = 1; rank[k] = 1; cM++; continue; }
      if (keepL[k] && phi(gL, i, j) < 3.5) { road[k] = 1; rank[k] = 0; cL++; }
    }
  }
  roadCount = cA + cM + cL;
  // 连通性：4 邻域 BFS（筛选区域不回绕）
  const comp = new Int32Array(n * n).fill(-1);
  let largest = 0;
  let compId = 0;
  const stack: number[] = [];
  for (let k0 = 0; k0 < n * n; k0++) {
    if (!road[k0] || comp[k0] >= 0) continue;
    let size = 0;
    stack.length = 0;
    stack.push(k0);
    comp[k0] = compId;
    while (stack.length) {
      const k = stack.pop() as number;
      size++;
      const i = k % n;
      const j = (k - i) / n;
      if (i + 1 < n && road[k + 1] && comp[k + 1] < 0) { comp[k + 1] = compId; stack.push(k + 1); }
      if (i > 0 && road[k - 1] && comp[k - 1] < 0) { comp[k - 1] = compId; stack.push(k - 1); }
      if (j + 1 < n && road[k + n] && comp[k + n] < 0) { comp[k + n] = compId; stack.push(k + n); }
      if (j > 0 && road[k - n] && comp[k - n] < 0) { comp[k - n] = compId; stack.push(k - n); }
    }
    if (size > largest) largest = size;
    compId++;
  }
  // 路口代理：道路格在 12m 外有相差 ≥67.5° 的开放轴向
  // 路口代理：以 8m 为半径的圆穿过路面的弧段数 ≥ 3
  let junctionCells = 0;
  const NS = 16;
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) {
      if (!road[j * n + i]) continue;
      let arcs = 0;
      let prev = false;
      let first = false;
      for (let a = 0; a <= NS; a++) {
        const ang = (a % NS) * 2 * Math.PI / NS;
        const ii = i + Math.round(Math.cos(ang) * 2);
        const jj = j + Math.round(Math.sin(ang) * 2);
        const on = ii >= 0 && jj >= 0 && ii < n && jj < n && road[jj * n + ii] === 1;
        if (a === 0) first = on;
        if (on && !prev) arcs++;
        prev = on;
      }
      if (first && prev) arcs--;
      if (arcs >= 3) junctionCells++;
    }
  }
  const total = n * n;
  const stats: CityStats = {
    seed, derived, attempt,
    roadFraction: roadCount / total,
    avenueFraction: cA / total,
    mainFraction: cM / total,
    minorFraction: cL / total,
    waterFraction: waterCount / total,
    largestComponent: roadCount > 0 ? largest / roadCount : 0,
    junctionCells,
    parkFraction: parkCount / total,
    ok: false,
    reasons: [],
  };
  if (stats.roadFraction < 0.10) stats.reasons.push('路网太稀');
  if (stats.roadFraction > 0.30) stats.reasons.push('路网太密');
  if (stats.avenueFraction < 0.004) stats.reasons.push('大道太少');
  if (stats.mainFraction < 0.02) stats.reasons.push('主路太少');
  if (stats.minorFraction < 0.025) stats.reasons.push('支路太少');
  if (stats.largestComponent < 0.9) stats.reasons.push('路网不连通');
  if (stats.junctionCells < 60) stats.reasons.push('路口太少');
  if (stats.waterFraction > 0.3) stats.reasons.push('水域太多');
  stats.ok = stats.reasons.length === 0;
  return stats;
}
