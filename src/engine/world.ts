// 分块世界：把城市场在 64×64 m 的区块（外加 16 m 光晕）里实例化为可查询的几何：
//   1. 2m 网格采样 NN 场 → 2. Marching-Squares 提取 g=0 等值线（道路中心线折线）
//   3. 沿中心线按等级宽度光栅化路面 → 4. 水域 / 人行道 / 公园 / 建筑 / 树木 / 路灯
//   5. 路口检测（开放轴向法）与聚类；路口记录（进口道、信号灯）按需惰性构建
// 区块按需生成并缓存，世界在 PERIOD 处无缝回绕。

import { hash32, hash01 } from './rng.ts';
import { City, PERIOD, HALF_WIDTH, ROAD_CLASS, OUT, N_OUT, type RoadClass } from './citynn.ts';
import type { Vec2 } from './math.ts';

export const CHUNK = 64;
export const HALO = 16;
export const P = CHUNK + 2 * HALO;
export const F_RES = 2;
export const FP = P / F_RES + 1;
export const CHUNKS_PER_SIDE = PERIOD / CHUNK;

export const SURF = {
  GRASS: 0, ROAD: 1, SIDEWALK: 2, WATER: 3, BUILDING: 4, PARK: 5, SAND: 6, TREE: 7, YARD: 8,
} as const;

export interface Building {
  x0: number; y0: number; x1: number; y1: number;
  h: number; floors: number; style: number; seed: number;
}
export interface Tree { x: number; y: number; variant: number; size: number; }
export interface Lamp { x: number; y: number; }
export interface Centerline {
  pts: Float32Array; // x0,y0,x1,y1,...
  cls: Uint8Array;   // 每个顶点处的道路等级
}

export interface Chunk {
  cx: number; cy: number;
  x0: number; y0: number; // 光晕区域的世界原点
  g: Float32Array;
  dens: Uint8Array;
  surf: Uint8Array;
  cls: Uint8Array;
  dist: Uint8Array;
  junction: Int32Array;
  lines: Centerline[];
  buildings: Building[];
  trees: Tree[];
  lamps: Lamp[];
  // 中心线线段 + 空间索引（8m 格）
  segAx: Float32Array; segAy: Float32Array; segBx: Float32Array; segBy: Float32Array;
  segCls: Uint8Array; segLine: Uint16Array; segVtx: Uint16Array;
  segGrid: number[][];
  ground: unknown | null;
}

export interface JunctionEntry {
  x: number; y: number;       // 进口道边界点
  dx: number; dy: number;     // 由路口中心指向外部的单位方向
  cls: RoadClass;
  halfWidth: number;
  group: number;              // 信号灯相位组（0 … phases-1）
}
export interface Junction {
  id: number;
  x: number; y: number;       // 质心
  radius: number;             // 质心到最远进口道的距离
  entries: JunctionEntry[];
  signalized: boolean;
  /** 信号相位数（= 进口道配对的对数，2 或 3；每相位 8 s 绿 + 2 s 黄 + 1 s 全红） */
  phases: number;
}

/** 单个相位：绿 8 s / 黄 2 s / 全红 1 s */
export const SIGNAL_PHASE = [8, 2, 2] as const;   // 绿 8 s + 黄 2 s + 全红 2 s：全红要够上一个相位没走完的慢速左转车清空路口
export const SIGNAL_PHASE_LEN = 12;
/** 两相位路口的周期（兼容旧接口） */
export const SIGNAL_PERIOD = SIGNAL_PHASE_LEN * 2;
/** 相位偏移按路口 id 伪随机。曾试过两种协调方案并做了 48 回合对比：沿东 / 北方向的绿波偏移、以及相邻路口同相位的网格偏移，
 *  两者都让主车行程车速下降（反方向车流一路红灯 / 相邻路口同时放行互相顶死），因此保留随机偏移；路口内不排队靠"不堵在路口里"规则解决。 */
export function signalOffset(j: { id: number; phases?: number }): number {
  const phases = Math.max(1, Math.min(3, j.phases ?? 2));
  return (j.id % (SIGNAL_PHASE_LEN * phases * 10)) / 10;
}

export interface CenterHit {
  x: number; y: number;   // 中心线上最近点
  tx: number; ty: number; // 单位切向（方向由调用方按航向决定）
  lateral: number;        // 有符号横向偏移（切向右侧为正）
  cls: RoadClass;
  lineIdx: number;
  vtxIdx: number;         // 最近顶点索引（用于沿折线前进）
}

export interface Path {
  xs: number[];
  ys: number[];
  cum: number[];
  total: number;
  cls: RoadClass;          // 所在车道等级
  endsAtBoundary: boolean; // 折线因区块光晕边界被截断（并非尽头）
  clsOut: RoadClass;       // 路口规划：出口道路等级
}

export function newPath(): Path {
  return { xs: [], ys: [], cum: [], total: 0, cls: 0, endsAtBoundary: false, clsOut: 0 };
}
export function pathClear(p: Path): void {
  p.xs.length = 0; p.ys.length = 0; p.cum.length = 0; p.total = 0;
}
export function pathPush(p: Path, x: number, y: number): void {
  const n = p.xs.length;
  p.xs.push(x);
  p.ys.push(y);
  if (n === 0) {
    p.cum.push(0);
  } else {
    const d = Math.hypot(x - p.xs[n - 1], y - p.ys[n - 1]);
    p.cum.push(p.cum[n - 1] + d);
    p.total = p.cum[n];
  }
}
export function pathPointAt(p: Path, s: number, out: Vec2): Vec2 {
  const n = p.xs.length;
  if (n === 0) { out.x = 0; out.y = 0; return out; }
  if (s <= 0 || n === 1) { out.x = p.xs[0]; out.y = p.ys[0]; return out; }
  if (s >= p.total) { out.x = p.xs[n - 1]; out.y = p.ys[n - 1]; return out; }
  let lo = 0;
  let hi = n - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (p.cum[mid] <= s) lo = mid; else hi = mid;
  }
  const seg = p.cum[hi] - p.cum[lo];
  const t = seg > 0 ? (s - p.cum[lo]) / seg : 0;
  out.x = p.xs[lo] + (p.xs[hi] - p.xs[lo]) * t;
  out.y = p.ys[lo] + (p.ys[hi] - p.ys[lo]) * t;
  return out;
}
/** 点到折线的最近弧长位置（只考虑 [fromS, toS] 内的段） */
export function pathNearestS(p: Path, x: number, y: number, fromS = 0, toS = Infinity): number {
  let best = Infinity;
  let bestS = fromS;
  for (let i = 0; i + 1 < p.xs.length; i++) {
    if (p.cum[i + 1] < fromS) continue;
    if (p.cum[i] > toS) break;
    const ax = p.xs[i]; const ay = p.ys[i];
    const ex = p.xs[i + 1] - ax; const ey = p.ys[i + 1] - ay;
    const l2 = ex * ex + ey * ey;
    let t = l2 > 0 ? ((x - ax) * ex + (y - ay) * ey) / l2 : 0;
    t = t < 0 ? 0 : t > 1 ? 1 : t;
    const dx = x - (ax + ex * t);
    const dy = y - (ay + ey * t);
    const d = dx * dx + dy * dy;
    if (d < best) { best = d; bestS = p.cum[i] + (p.cum[i + 1] - p.cum[i]) * t; }
  }
  return bestS;
}

// ---------------------------------------------------------------------------
// Marching Squares：提取 g=0 等值线并连接成折线
// ---------------------------------------------------------------------------

interface Seg { ax: number; ay: number; bx: number; by: number; }

function extractCenterlines(g: Float32Array, x0: number, y0: number): Seg[] {
  const segs: Seg[] = [];
  const pt = (fi: number, fj: number, e: number, t: number): [number, number] => {
    switch (e) {
      case 0: return [x0 + (fi + t) * F_RES, y0 + fj * F_RES];
      case 1: return [x0 + (fi + 1) * F_RES, y0 + (fj + t) * F_RES];
      case 2: return [x0 + (fi + 1 - t) * F_RES, y0 + (fj + 1) * F_RES];
      default: return [x0 + fi * F_RES, y0 + (fj + 1 - t) * F_RES];
    }
  };
  for (let fj = 0; fj < FP - 1; fj++) {
    for (let fi = 0; fi < FP - 1; fi++) {
      const v00 = g[fj * FP + fi];
      const v10 = g[fj * FP + fi + 1];
      const v11 = g[(fj + 1) * FP + fi + 1];
      const v01 = g[(fj + 1) * FP + fi];
      const b0 = v00 < 0 ? 1 : 0;
      const b1 = v10 < 0 ? 1 : 0;
      const b2 = v11 < 0 ? 1 : 0;
      const b3 = v01 < 0 ? 1 : 0;
      const mask = b0 | (b1 << 1) | (b2 << 2) | (b3 << 3);
      if (mask === 0 || mask === 15) continue;
      const has = [b0 !== b1, b1 !== b2, b2 !== b3, b3 !== b0];
      const P0 = has[0] ? pt(fi, fj, 0, v00 / (v00 - v10)) : null;
      const P1 = has[1] ? pt(fi, fj, 1, v10 / (v10 - v11)) : null;
      const P2 = has[2] ? pt(fi, fj, 2, v11 / (v11 - v01)) : null;
      const P3 = has[3] ? pt(fi, fj, 3, v01 / (v01 - v00)) : null;
      if (P0 && P1 && P2 && P3) {
        // 鞍点：按中心值符号决定配对
        const m = (v00 + v10 + v11 + v01) / 4;
        if ((m < 0) === (v00 < 0)) {
          segs.push({ ax: P3[0], ay: P3[1], bx: P0[0], by: P0[1] });
          segs.push({ ax: P1[0], ay: P1[1], bx: P2[0], by: P2[1] });
        } else {
          segs.push({ ax: P0[0], ay: P0[1], bx: P1[0], by: P1[1] });
          segs.push({ ax: P2[0], ay: P2[1], bx: P3[0], by: P3[1] });
        }
        continue;
      }
      const pts = [P0, P1, P2, P3].filter((q): q is [number, number] => q !== null);
      if (pts.length === 2) segs.push({ ax: pts[0][0], ay: pts[0][1], bx: pts[1][0], by: pts[1][1] });
    }
  }
  return segs;
}

function keyOf(x: number, y: number): string {
  return `${Math.round(x * 50)},${Math.round(y * 50)}`;
}

function linkSegments(segs: Seg[]): Centerline[] {
  const n = segs.length;
  const adj = new Map<string, number[]>();
  for (let i = 0; i < n; i++) {
    const s = segs[i];
    let l = adj.get(keyOf(s.ax, s.ay));
    if (!l) { l = []; adj.set(keyOf(s.ax, s.ay), l); }
    l.push(i * 2);
    l = adj.get(keyOf(s.bx, s.by));
    if (!l) { l = []; adj.set(keyOf(s.bx, s.by), l); }
    l.push(i * 2 + 1);
  }
  const used = new Uint8Array(n);
  const lines: Centerline[] = [];
  const xs: number[] = [];
  const ys: number[] = [];
  const otherEnd = (ref: number): [number, number] => {
    const s = segs[ref >> 1];
    return (ref & 1) === 1 ? [s.ax, s.ay] : [s.bx, s.by];
  };
  for (let i = 0; i < n; i++) {
    if (used[i]) continue;
    used[i] = 1;
    xs.length = 0;
    ys.length = 0;
    xs.push(segs[i].ax, segs[i].bx);
    ys.push(segs[i].ay, segs[i].by);
    for (let dir = 0; dir < 2; dir++) {
      for (;;) {
        const tailX = dir === 0 ? xs[xs.length - 1] : xs[0];
        const tailY = dir === 0 ? ys[ys.length - 1] : ys[0];
        const prevX = dir === 0 ? xs[xs.length - 2] : xs[1];
        const prevY = dir === 0 ? ys[ys.length - 2] : ys[1];
        const cands = adj.get(keyOf(tailX, tailY));
        if (!cands) break;
        let best = -1;
        let bestDot = -2;
        const hx = tailX - prevX;
        const hy = tailY - prevY;
        const hl = Math.hypot(hx, hy) || 1;
        for (const ref of cands) {
          if (used[ref >> 1]) continue;
          const [ox, oy] = otherEnd(ref);
          const ex = ox - tailX;
          const ey = oy - tailY;
          const d = (ex * hx + ey * hy) / ((Math.hypot(ex, ey) || 1) * hl);
          if (d > bestDot) { bestDot = d; best = ref; }
        }
        if (best < 0) break;
        used[best >> 1] = 1;
        const [ox, oy] = otherEnd(best);
        if (dir === 0) { xs.push(ox); ys.push(oy); }
        else { xs.unshift(ox); ys.unshift(oy); }
      }
    }
    const flat = new Float32Array(xs.length * 2);
    for (let k = 0; k < xs.length; k++) { flat[2 * k] = xs[k]; flat[2 * k + 1] = ys[k]; }
    lines.push({ pts: flat, cls: new Uint8Array(xs.length) });
  }
  return lines;
}

// ---------------------------------------------------------------------------

export class World {
  readonly city: City;
  readonly chunks = new Map<number, Chunk>();
  readonly order: number[] = [];
  readonly maxChunks: number;
  readonly junctions = new Map<number, Junction>();
  readonly junctionCentroids = new Map<number, [number, number]>();
  readonly lanePathBuf: Path = newPath();
  private hitBuf: CenterHit = { x: 0, y: 0, tx: 1, ty: 0, lateral: 0, cls: 0, lineIdx: 0, vtxIdx: 0 };

  constructor(city: City, maxChunks = 360) {
    this.city = city;
    this.maxChunks = maxChunks;
  }

  static wrap(v: number): number {
    v %= PERIOD;
    return v < 0 ? v + PERIOD : v;
  }

  static chunkKey(cx: number, cy: number): number {
    cx = ((cx % CHUNKS_PER_SIDE) + CHUNKS_PER_SIDE) % CHUNKS_PER_SIDE;
    cy = ((cy % CHUNKS_PER_SIDE) + CHUNKS_PER_SIDE) % CHUNKS_PER_SIDE;
    return cy * CHUNKS_PER_SIDE + cx;
  }

  chunkAt(cx: number, cy: number): Chunk {
    const key = World.chunkKey(cx, cy);
    let c = this.chunks.get(key);
    if (c) return c;
    cx = key % CHUNKS_PER_SIDE;
    cy = (key - cx) / CHUNKS_PER_SIDE;
    c = generateChunk(this.city, cx, cy);
    this.chunks.set(key, c);
    this.order.push(key);
    if (this.chunks.size > this.maxChunks) {
      const old = this.order.shift();
      if (old !== undefined) this.chunks.delete(old);
    }
    return c;
  }

  chunkOf(x: number, y: number): Chunk {
    x = World.wrap(x);
    y = World.wrap(y);
    return this.chunkAt(Math.floor(x / CHUNK), Math.floor(y / CHUNK));
  }

  surfAt(x: number, y: number): number {
    x = World.wrap(x);
    y = World.wrap(y);
    const c = this.chunkOf(x, y);
    const i = Math.floor(x) - c.x0;
    const j = Math.floor(y) - c.y0;
    return c.surf[j * P + i];
  }

  isRoad(x: number, y: number): boolean {
    return this.surfAt(x, y) === SURF.ROAD;
  }

  /** 车辆无法进入的格：建筑、水、树 */
  isSolid(x: number, y: number): boolean {
    const s = this.surfAt(x, y);
    return s === SURF.BUILDING || s === SURF.WATER || s === SURF.TREE;
  }

  classAt(x: number, y: number): RoadClass {
    x = World.wrap(x);
    y = World.wrap(y);
    const c = this.chunkOf(x, y);
    const i = Math.floor(x) - c.x0;
    const j = Math.floor(y) - c.y0;
    return c.cls[j * P + i] as RoadClass;
  }

  private cellVal(x: number, y: number): number {
    const c = this.chunkOf(x, y);
    const i = Math.floor(x) - c.x0;
    const j = Math.floor(y) - c.y0;
    return c.junction[j * P + i];
  }

  junctionIdAt(x: number, y: number): number {
    x = World.wrap(x);
    y = World.wrap(y);
    const v = this.cellVal(x, y);
    if (v === -2) return this.clusterJunction(Math.floor(x), Math.floor(y));
    return v;
  }

  /** 世界级路口聚类：从某个未聚类的路口格出发做 4 邻域 BFS（跨区块），得到规范质心与 id 并回写到所有格子 */
  private clusterJunction(x0: number, y0: number): number {
    const cells: number[] = [];
    const visited = new Set<number>();
    const stack: [number, number][] = [[x0, y0]];
    let adopt = -1;
    while (stack.length && cells.length < 1600) {
      const [x, y] = stack.pop() as [number, number];
      const wx = World.wrap(x); const wy = World.wrap(y);
      const key = wy * PERIOD + wx;
      if (visited.has(key)) continue;
      visited.add(key);
      const v = this.cellVal(wx, wy);
      if (v === -1) continue;
      if (v >= 0) { if (adopt < 0) adopt = v; continue; }
      cells.push(key);
      stack.push([x + 1, y], [x - 1, y], [x, y + 1], [x, y - 1]);
    }
    let id = adopt;
    if (id < 0) {
      let sx = 0; let sy = 0;
      for (const k of cells) { sx += k % PERIOD; sy += Math.floor(k / PERIOD); }
      const cx = sx / cells.length + 0.5; const cy = sy / cells.length + 0.5;
      id = hash32(Math.round(cx * 4), Math.round(cy * 4), 0x51ed270b) & 0x7fffffff;
      this.junctionCentroids.set(id, [cx, cy]);
    }
    for (const k of cells) {
      const wx = k % PERIOD; const wy = Math.floor(k / PERIOD);
      const c = this.chunkOf(wx, wy);
      c.junction[(wy - c.y0) * P + (wx - c.x0)] = id;
    }
    return id;
  }

  /** 到最近路面的距离（米，倒角近似） */
  roadDistance(x: number, y: number): number {
    x = World.wrap(x);
    y = World.wrap(y);
    const c = this.chunkOf(x, y);
    const i = Math.floor(x) - c.x0;
    const j = Math.floor(y) - c.y0;
    return c.dist[j * P + i] / 3;
  }

  /** 最近的中心线信息；给出 heading 时对方向不一致的线段加罚分（避免在路口附近吸到横穿道路） */
  nearestCenterline(x: number, y: number, out: CenterHit, heading?: number): boolean {
    const c = this.chunkOf(x, y);
    const lx = x - c.x0;
    const ly = y - c.y0;
    const gc = 8;
    const n = P / gc;
    const gx = Math.floor(lx / gc);
    const gy = Math.floor(ly / gc);
    let best = Infinity;
    let bi = -1;
    let bt = 0;
    const hx = heading !== undefined ? Math.cos(heading) : 0;
    const hy = heading !== undefined ? Math.sin(heading) : 0;
    for (let jj = gy - 1; jj <= gy + 1; jj++) {
      for (let ii = gx - 1; ii <= gx + 1; ii++) {
        if (ii < 0 || jj < 0 || ii >= n || jj >= n) continue;
        const list = c.segGrid[jj * n + ii];
        for (let q = 0; q < list.length; q++) {
          const si = list[q];
          // 线段相对查询点的位置（全部用世界坐标）
          const ax = c.segAx[si] - x;
          const ay = c.segAy[si] - y;
          const ex = c.segBx[si] - x - ax;
          const ey = c.segBy[si] - y - ay;
          const l2 = ex * ex + ey * ey;
          let t = l2 > 0 ? -(ax * ex + ay * ey) / l2 : 0;
          t = t < 0 ? 0 : t > 1 ? 1 : t;
          const dx = ax + ex * t;
          const dy = ay + ey * t;
          let d = dx * dx + dy * dy;
          d += 1.5 * (2 - c.segCls[si]); // 浅角度汇入处优先高等级道路的中心线
          if (heading !== undefined) {
            const l = Math.sqrt(l2) || 1;
            const cross = Math.abs((ex * hy - ey * hx) / l);
            d += 10 * cross * cross;
          }
          if (d < best) { best = d; bi = si; bt = t; }
        }
      }
    }
    if (bi < 0) return false;
    const ax = c.segAx[bi];
    const ay = c.segAy[bi];
    const ex = c.segBx[bi] - ax;
    const ey = c.segBy[bi] - ay;
    const l = Math.hypot(ex, ey) || 1;
    out.x = ax + ex * bt;
    out.y = ay + ey * bt;
    out.tx = ex / l;
    out.ty = ey / l;
    out.lateral = (x - out.x) * -out.ty + (y - out.y) * out.tx;
    out.cls = c.segCls[bi] as RoadClass;
    out.lineIdx = c.segLine[bi];
    out.vtxIdx = c.segVtx[bi] + (bt > 0.5 ? 1 : 0);
    return true;
  }

  /** 沿车道中心线生成前瞻路径（朝向决定方向），每点施加横向偏移 laneOff（右正）。
   *  折线在光晕边界被截断时标记 endsAtBoundary；折线在别处中断时会尝试续接到 4 m 内方向兼容的线段。 */
  lanePath(x: number, y: number, heading: number, laneOff: number, length: number, out: Path): boolean {
    const hit = this.hitBuf;
    if (!this.nearestCenterline(x, y, hit, heading)) return false;
    const c = this.chunkOf(x, y);
    if (c.lines[hit.lineIdx].pts.length < 4) return false;
    pathClear(out);
    out.cls = hit.cls;
    out.endsAtBoundary = false;
    const sx = hit.tx * Math.cos(heading) + hit.ty * Math.sin(heading) >= 0 ? 1 : -1;
    // 当前所在线段的有向切向与右向
    let tx = hit.tx * sx; let ty = hit.ty * sx;
    pathPush(out, hit.x + -ty * laneOff, hit.y + tx * laneOff);
    let acc = Math.hypot(x - hit.x, y - hit.y);
    let prevX = hit.x; let prevY = hit.y;
    let line = c.lines[hit.lineIdx];
    let n = line.pts.length / 2;
    let k = hit.vtxIdx;
    for (let steps = 0; steps < 80 && acc < length; steps++) {
      const kNext = k + sx;
      if (kNext < 0 || kNext >= n) {
        // 折线在此中断：寻找 4 m 内方向兼容的续接段
        const lastX = line.pts[2 * k]; const lastY = line.pts[2 * k + 1];
        const prevX2 = line.pts[2 * (k - sx)]; const prevY2 = line.pts[2 * (k - sx) + 1];
        const th = Math.atan2(lastY - prevY2, lastX - prevX2);
        let bestJ = -1; let bestD = 25; let bestSx = 1;
        const gcx = Math.floor((lastX - c.x0) / 8); const gcy = Math.floor((lastY - c.y0) / 8);
        for (let jj = gcy - 1; jj <= gcy + 1; jj++) for (let ii = gcx - 1; ii <= gcx + 1; ii++) {
          if (ii < 0 || jj < 0 || ii >= 12 || jj >= 12) continue;
          for (const sj of c.segGrid[jj * 12 + ii]) {
            if (c.segLine[sj] === hit.lineIdx && Math.abs(c.segVtx[sj] - k) <= 1) continue;
            const ax = c.segAx[sj]; const ay = c.segAy[sj];
            const bx = c.segBx[sj]; const by = c.segBy[sj];
            // 线段两端任一端靠近折线末端，且线段方向与前进方向一致
            const dA = (ax - lastX) * (ax - lastX) + (ay - lastY) * (ay - lastY);
            const dB = (bx - lastX) * (bx - lastX) + (by - lastY) * (by - lastY);
            const segT = Math.atan2(by - ay, bx - ax);
            if (dA < bestD && Math.cos(segT - th) > 0.6) { bestD = dA; bestJ = sj; bestSx = 1; }
            else if (dB < bestD && Math.cos(segT - th) < -0.6) { bestD = dB; bestJ = sj; bestSx = -1; }
          }
        }
        if (bestJ < 0) break;
        line = c.lines[c.segLine[bestJ]];
        n = line.pts.length / 2;
        k = bestSx > 0 ? c.segVtx[bestJ] : c.segVtx[bestJ] + 1;
        // 以续接段上离末端最近的顶点为起点继续
        acc += Math.sqrt(bestD);
      }
      const kNext2 = k + sx;
      if (kNext2 < 0 || kNext2 >= n) break;
      const vx = line.pts[2 * kNext2];
      const vy = line.pts[2 * kNext2 + 1];
      const tx2 = vx - line.pts[2 * k]; const ty2 = vy - line.pts[2 * k + 1];
      const tl = Math.hypot(tx2, ty2) || 1;
      tx = tx2 / tl; ty = ty2 / tl;
      pathPush(out, vx + (-ty) * laneOff, vy + tx * laneOff);
      acc += Math.hypot(vx - prevX, vy - prevY);
      prevX = vx; prevY = vy;
      k = kNext2;
      if (vx <= c.x0 + 1.5 || vy <= c.y0 + 1.5 || vx >= c.x0 + P - 1.5 || vy >= c.y0 + P - 1.5) { out.endsAtBoundary = true; break; }
    }
    return out.xs.length >= 2;
  }

  /** 从某点沿车道前进 maxDist，判断是否在到达 maxDist 前走到断头（可跨区块逐步拼接） */
  isDeadEnd(x: number, y: number, heading: number, maxDist = 150): boolean {
    let cx = x; let cy = y; let h = heading; let acc = 0;
    const buf = this.deadEndBuf;
    for (let iter = 0; iter < 16; iter++) {
      const len = Math.min(70, maxDist - acc + 10);
      if (!this.lanePath(cx, cy, h, 0, len, buf)) return true;
      if (buf.xs.length < 2) return true;
      acc += buf.total;
      if (!buf.endsAtBoundary && buf.total >= len - 1) return false; // 已达到要求的探测距离
      if (!buf.endsAtBoundary) {
        // 中心线在此到头：若尽头落在路口区域内（T 形接驳）则不算断头
        const n = buf.xs.length;
        const ex = buf.xs[n - 1]; const ey = buf.ys[n - 1];
        if (this.junctionIdAt(ex, ey) >= 0) return false;
        return true;
      }
      if (acc >= maxDist) return false;
      const n = buf.xs.length;
      cx = buf.xs[n - 1]; cy = buf.ys[n - 1];
      h = Math.atan2(cy - buf.ys[n - 2], cx - buf.xs[n - 2]);
    }
    return false;
  }
  private deadEndBuf: Path = newPath();

  /** 路口记录（惰性构建并缓存） */
  junction(id: number): Junction | null {
    if (id < 0) return null;
    const cached = this.junctions.get(id);
    if (cached) return cached;
    const cen = this.junctionCentroids.get(id);
    if (!cen) return null;
    const j = buildJunction(this, id, cen[0], cen[1]);
    this.junctions.set(id, j);
    if (this.junctions.size > 1024) {
      const first = this.junctions.keys().next().value;
      if (first !== undefined) this.junctions.delete(first);
    }
    return j;
  }

  /** 信号灯状态：0 绿 / 1 黄 / 2 红 */
  signalState(j: Junction, entry: JunctionEntry, t: number): number {
    const offset = signalOffset(j);
    const phases = Math.max(1, Math.min(3, j.phases || 2));
    const tt = (t + offset) % (SIGNAL_PHASE_LEN * phases);
    const phase = Math.floor(tt / SIGNAL_PHASE_LEN); // 当前放行的相位组
    const u = tt - phase * SIGNAL_PHASE_LEN;
    if (u < SIGNAL_PHASE[0]) return entry.group === phase ? 0 : 2; // 绿
    if (u < SIGNAL_PHASE[0] + SIGNAL_PHASE[1]) return entry.group === phase ? 1 : 2; // 黄
    return 2; // 全红
  }
}

function buildJunction(world: World, id: number, cx: number, cy: number): Junction {
  // 进口道 = 中心线穿过路口区域边界的点：遍历附近区块的中心线线段，一端在区域内、一端在外 → 边界交点
  const entries: JunctionEntry[] = [];
  const isJ = (x: number, y: number): boolean => world.junctionIdAt(x, y) === id;
  const seenChunks = new Set<number>();
  const ccx = Math.floor(cx / CHUNK); const ccy = Math.floor(cy / CHUNK);
  for (let dj = -1; dj <= 1; dj++) {
    for (let di = -1; di <= 1; di++) {
      const key = World.chunkKey(ccx + di, ccy + dj);
      if (seenChunks.has(key)) continue;
      seenChunks.add(key);
      const c = world.chunkAt(ccx + di, ccy + dj);
      for (let si = 0; si < c.segCls.length; si++) {
        const ax = c.segAx[si]; const ay = c.segAy[si]; const bx = c.segBx[si]; const by = c.segBy[si];
        if (Math.hypot(ax - cx, ay - cy) > 48 || Math.hypot(bx - cx, by - cy) > 48) continue;
        const inA = isJ(ax, ay); const inB = isJ(bx, by);
        if (inA === inB) continue;
        // 二分求边界交点
        let ix0 = inA ? ax : bx; let iy0 = inA ? ay : by; // 内端
        let ox0 = inA ? bx : ax; let oy0 = inA ? by : ay; // 外端
        for (let it = 0; it < 4; it++) {
          const mx = (ix0 + ox0) / 2; const my = (iy0 + oy0) / 2;
          if (isJ(mx, my)) { ix0 = mx; iy0 = my; } else { ox0 = mx; oy0 = my; }
        }
        const l = Math.hypot(ox0 - ix0, oy0 - iy0) || 1;
        const dx = (ox0 - ix0) / l; const dy = (oy0 - iy0) / l;
        // 进口道边界点取外端再向外 0.5 m
        const px = ox0 + dx * 0.5; const py = oy0 + dy * 0.5;
        const cls = c.segCls[si] as RoadClass;
        const entry: JunctionEntry = { x: px, y: py, dx, dy, cls, halfWidth: HALF_WIDTH[cls], group: 0 };
        let dup = -1;
        for (let e = 0; e < entries.length; e++) {
          const o = entries[e];
          if (o.dx * dx + o.dy * dy > 0.96 && Math.hypot(o.x - px, o.y - py) < 3.5) { dup = e; break; }
        }
        if (dup >= 0) {
          // 同一进口道：取更靠近路口中心的那个边界点（平均）
          entries[dup].x = (entries[dup].x + px) / 2; entries[dup].y = (entries[dup].y + py) / 2;
        } else entries.push(entry);
      }
    }
  }
  // 信号相位分组：把“位置上最对向”的两个进口道配成一对（互相为对方的最对向者），同一对同一相位，不同对不同相位；
  // 没配上的进口道归到与其方向共线的那一对，否则归另一相。
  // 不能按进口道切线的绝对方向分组：涌现城市里有 Y 形浅角路口，次路在路口内急转，两端的切向会分到不同相位组，
  // 而斜穿的直行车流与主路直行会在同一相位里冲突。
  let phases = 1;
  if (entries.length > 0) {
    let mx = 0; let my = 0;
    for (const e of entries) { mx += e.x; my += e.y; }
    mx /= entries.length; my /= entries.length;
    const ux = new Float64Array(entries.length); const uy = new Float64Array(entries.length);
    for (let e = 0; e < entries.length; e++) { const dx = entries[e].x - mx; const dy = entries[e].y - my; const l = Math.hypot(dx, dy) || 1; ux[e] = dx / l; uy[e] = dy / l; }
    const opp = new Int32Array(entries.length).fill(-1);
    for (let e = 0; e < entries.length; e++) {
      let best = -1; let bestDot = 1;
      for (let o = 0; o < entries.length; o++) { if (o === e) continue; const d = ux[o] * ux[e] + uy[o] * uy[e]; if (d < bestDot) { bestDot = d; best = o; } }
      opp[e] = best;
    }
    const group = new Int8Array(entries.length).fill(-1);
    const pairDir: number[][] = [];
    let g = 0;
    for (let e = 0; e < entries.length; e++) {
      if (group[e] >= 0 || opp[e] < 0 || opp[opp[e]] !== e) continue;
      const o = opp[e];
      // 前 3 对各自一相；更多对时循环复用相位（极罕见）
      group[e] = g % 3; group[o] = g % 3;
      const dx = entries[o].x - entries[e].x; const dy = entries[o].y - entries[e].y; const l = Math.hypot(dx, dy) || 1;
      pairDir.push([dx / l, dy / l, g % 3]);
      g++;
    }
    for (let e = 0; e < entries.length; e++) {
      if (group[e] >= 0) continue;
      let assigned = -1;
      for (const [px, py, pg] of pairDir) { if (Math.abs(px * ux[e] + py * uy[e]) > Math.SQRT1_2) { assigned = pg; break; } }
      // 没有共线的对：归到另一相（没有配对时退回按位置的绝对方向分组）
      // 对数为 1 时“另一相”只能是 1；对数 ≥ 2 时取一个不与任何对共线的相位（1 或 2，取最小未用的）
      const other = pairDir.length === 1 ? 1 : pairDir.length === 2 ? 2 : 0;
      group[e] = assigned >= 0 ? assigned : (pairDir.length > 0 ? other : (Math.abs(ux[e]) >= Math.abs(uy[e]) ? 0 : 1));
    }
    for (let e = 0; e < entries.length; e++) entries[e].group = group[e];
    // 相位数 = 实际用到的最大组号 + 1（上限 3，与 signalState 的 clamp 一致）。
    // 之前用"配对数"当相位数：未配对的进口道分到"另一相"时会越界（1 对时给组 1、2 对时给组 2），
    // 那条进口道永远红灯，排队车辆无限堆积直到整片路网锁死。
    let maxG = 0;
    for (let e = 0; e < entries.length; e++) if (group[e] > maxG) maxG = group[e];
    phases = Math.min(3, maxG + 1);
  }
  let radius = 8;
  for (const e of entries) radius = Math.max(radius, Math.hypot(e.x - cx, e.y - cy));
  const signalized = entries.length >= 3 && entries.some((e) => e.cls >= ROAD_CLASS.MAIN);
  return { id, x: cx, y: cy, radius, entries, signalized, phases };
}

// ---------------------------------------------------------------------------
// 区块生成
// ---------------------------------------------------------------------------

function generateChunk(city: City, cx: number, cy: number): Chunk {
  const x0 = cx * CHUNK - HALO;
  const y0 = cy * CHUNK - HALO;
  const gA = new Float32Array(FP * FP);
  const gM = new Float32Array(FP * FP);
  const gL = new Float32Array(FP * FP);
  const keepL = new Uint8Array(FP * FP);
  const dens = new Uint8Array(FP * FP);
  const waterF = new Uint8Array(FP * FP);
  const raw = new Float32Array(N_OUT);
  for (let fj = 0; fj < FP; fj++) {
    for (let fi = 0; fi < FP; fi++) {
      const k = fj * FP + fi;
      city.rawAt(x0 + fi * F_RES, y0 + fj * F_RES, raw);
      gA[k] = raw[OUT.G_AVENUE];
      gM[k] = raw[OUT.G_MAIN];
      gL[k] = raw[OUT.G_MINOR];
      keepL[k] = raw[OUT.DENSITY] > -0.9 ? 1 : 0;
      dens[k] = Math.max(0, Math.min(255, Math.round((1 / (1 + Math.exp(-raw[OUT.DENSITY] * 1.2))) * 255)));
      waterF[k] = raw[OUT.WATER] > 0.9 ? 1 : 0;
    }
  }
  const fieldAt = (arr: Uint8Array, x: number, y: number): number => {
    const fx = (x - x0) / F_RES;
    const fy = (y - y0) / F_RES;
    const i = Math.max(0, Math.min(FP - 2, Math.floor(fx)));
    const j = Math.max(0, Math.min(FP - 2, Math.floor(fy)));
    const tx = Math.max(0, Math.min(1, fx - i));
    const ty = Math.max(0, Math.min(1, fy - j));
    const a = arr[j * FP + i]; const b = arr[j * FP + i + 1];
    const c = arr[(j + 1) * FP + i]; const d = arr[(j + 1) * FP + i + 1];
    return (a * (1 - tx) + b * tx) * (1 - ty) + (c * (1 - tx) + d * tx) * ty;
  };
  // 三个等级各自的零等值线；主路 / 支路受掩码场裁剪（形成疏密差异与尽头路）
  const lines: Centerline[] = [];
  const maskedExtract = (g: Float32Array, keep: Uint8Array | null, rank: RoadClass): void => {
    const segs = extractCenterlines(g, x0, y0);
    const kept: Seg[] = [];
    for (const s of segs) {
      if (keep) {
        const mx = (s.ax + s.bx) / 2;
        const my = (s.ay + s.by) / 2;
        const fi = Math.max(0, Math.min(FP - 1, Math.round((mx - x0) / F_RES)));
        const fj = Math.max(0, Math.min(FP - 1, Math.round((my - y0) / F_RES)));
        if (!keep[fj * FP + fi]) continue;
      }
      kept.push(s);
    }
    const pieces = linkSegments(kept);
    // 鞍点单元会把同一条等值线拆成两段（相距 ≤ 2√2 m）：按端点距离与方向衔接合并
    for (let i = 0; i < pieces.length; i++) {
      const a = pieces[i];
      if (a.pts.length === 0) continue;
      for (let j = 0; j < pieces.length; j++) {
        if (i === j) continue;
        const b = pieces[j];
        if (b.pts.length === 0) continue;
        const an = a.pts.length / 2;
        const bn = b.pts.length / 2;
        // a 的尾端 接 b 的首端？
        const aex = a.pts[2 * (an - 1)]; const aey = a.pts[2 * (an - 1) + 1];
        const b0x = b.pts[0]; const b0y = b.pts[1];
        if (Math.hypot(aex - b0x, aey - b0y) > 3.6) continue;
        const merged = new Float32Array((an + bn) * 2);
        merged.set(a.pts, 0); merged.set(b.pts, an * 2);
        a.pts = merged;
        b.pts = new Float32Array(0);
      }
    }
    for (const line of pieces) {
      if (line.pts.length < 4) continue;
      line.cls = new Uint8Array(line.pts.length / 2);
      line.cls.fill(rank);
      lines.push(line);
    }
  };
  maskedExtract(gA, null, ROAD_CLASS.AVENUE);
  maskedExtract(gM, null, ROAD_CLASS.MAIN);
  maskedExtract(gL, keepL, ROAD_CLASS.MINOR);
  // 线段表 + 空间索引
  let segCount = 0;
  for (const line of lines) segCount += Math.max(0, line.pts.length / 2 - 1);
  const chunk: Chunk = {
    cx, cy, x0, y0, g: gA, dens,
    surf: new Uint8Array(P * P), cls: new Uint8Array(P * P), dist: new Uint8Array(P * P),
    junction: new Int32Array(P * P).fill(-1),
    lines, buildings: [], trees: [], lamps: [],
    segAx: new Float32Array(segCount), segAy: new Float32Array(segCount),
    segBx: new Float32Array(segCount), segBy: new Float32Array(segCount),
    segCls: new Uint8Array(segCount), segLine: new Uint16Array(segCount), segVtx: new Uint16Array(segCount),
    segGrid: [], ground: null,
  };
  const ng = P / 8;
  for (let k = 0; k < ng * ng; k++) chunk.segGrid.push([]);
  let si = 0;
  for (let li = 0; li < lines.length; li++) {
    const line = lines[li];
    const n = line.pts.length / 2;
    for (let k = 0; k + 1 < n; k++) {
      chunk.segAx[si] = line.pts[2 * k];
      chunk.segAy[si] = line.pts[2 * k + 1];
      chunk.segBx[si] = line.pts[2 * k + 2];
      chunk.segBy[si] = line.pts[2 * k + 3];
      chunk.segCls[si] = Math.max(line.cls[k], line.cls[k + 1]) as RoadClass;
      chunk.segLine[si] = li;
      chunk.segVtx[si] = k;
      const minx = Math.min(chunk.segAx[si], chunk.segBx[si]) - x0;
      const maxx = Math.max(chunk.segAx[si], chunk.segBx[si]) - x0;
      const miny = Math.min(chunk.segAy[si], chunk.segBy[si]) - y0;
      const maxy = Math.max(chunk.segAy[si], chunk.segBy[si]) - y0;
      for (let j = Math.max(0, Math.floor(miny / 8)); j <= Math.min(ng - 1, Math.floor(maxy / 8)); j++) {
        for (let i = Math.max(0, Math.floor(minx / 8)); i <= Math.min(ng - 1, Math.floor(maxx / 8)); i++) {
          chunk.segGrid[j * ng + i].push(si);
        }
      }
      si++;
    }
  }
  const surf = chunk.surf;
  const cls = chunk.cls;
  // 路面光栅化（含尽头回车场：不在光晕边界上的折线端点画一个半宽圆盘）
  const disc = (pxw: number, pyw: number, r: number, c: RoadClass): void => {
    const px = pxw - x0; const py = pyw - y0;
    const i0 = Math.max(0, Math.floor(px - r)); const i1 = Math.min(P - 1, Math.ceil(px + r));
    const j0 = Math.max(0, Math.floor(py - r)); const j1 = Math.min(P - 1, Math.ceil(py + r));
    for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) {
      const dx = i + 0.5 - px; const dy = j + 0.5 - py;
      if (dx * dx + dy * dy <= r * r) { const k = j * P + i; surf[k] = SURF.ROAD; if (c > cls[k]) cls[k] = c; }
    }
  };
  for (const line of lines) {
    const n = line.pts.length / 2;
    if (n < 2) continue;
    for (const e of [0, n - 1]) {
      const ex = line.pts[2 * e]; const ey = line.pts[2 * e + 1];
      const onBoundary = ex <= x0 + 0.5 || ey <= y0 + 0.5 || ex >= x0 + P - 0.5 || ey >= y0 + P - 0.5;
      if (!onBoundary) disc(ex, ey, 7.0, line.cls[e] as RoadClass); // 尽头回车场：半径 7 m
    }
  }
  for (let s = 0; s < segCount; s++) {
    const w = HALF_WIDTH[chunk.segCls[s]];
    const ax = chunk.segAx[s] - x0;
    const ay = chunk.segAy[s] - y0;
    const ex = chunk.segBx[s] - x0 - ax;
    const ey = chunk.segBy[s] - y0 - ay;
    const l2 = ex * ex + ey * ey;
    const i0 = Math.max(0, Math.floor(Math.min(ax, ax + ex) - w));
    const i1 = Math.min(P - 1, Math.ceil(Math.max(ax, ax + ex) + w));
    const j0 = Math.max(0, Math.floor(Math.min(ay, ay + ey) - w));
    const j1 = Math.min(P - 1, Math.ceil(Math.max(ay, ay + ey) + w));
    for (let j = j0; j <= j1; j++) {
      const py = j + 0.5 - ay;
      for (let i = i0; i <= i1; i++) {
        const px = i + 0.5 - ax;
        let t = l2 > 0 ? (px * ex + py * ey) / l2 : 0;
        t = t < 0 ? 0 : t > 1 ? 1 : t;
        const dx = px - ex * t;
        const dy = py - ey * t;
        if (dx * dx + dy * dy <= w * w) {
          const k = j * P + i;
          surf[k] = SURF.ROAD;
          if (chunk.segCls[s] > cls[k]) cls[k] = chunk.segCls[s];
        }
      }
    }
  }
  // 水域
  for (let j = 0; j < P; j++) {
    for (let i = 0; i < P; i++) {
      const k = j * P + i;
      if (surf[k] === SURF.ROAD) continue;
      if (waterF[Math.min(FP - 1, Math.round(j / F_RES)) * FP + Math.min(FP - 1, Math.round(i / F_RES))]) surf[k] = SURF.WATER;
    }
  }
  // 倒角距离（到路面），单位 1/3 米
  const dist = chunk.dist;
  for (let k = 0; k < P * P; k++) dist[k] = surf[k] === SURF.ROAD ? 0 : 250;
  const relax = (j: number, i: number, dj: number, di: number): void => {
    const nj = j + dj;
    const ni = i + di;
    if (nj < 0 || ni < 0 || nj >= P || ni >= P) return;
    const base = dist[nj * P + ni];
    if (base >= 250) return;
    const v = base + (dj !== 0 && di !== 0 ? 4 : 3);
    if (v < dist[j * P + i]) dist[j * P + i] = v;
  };
  for (let j = 0; j < P; j++) for (let i = 0; i < P; i++) { relax(j, i, -1, 0); relax(j, i, 0, -1); relax(j, i, -1, -1); relax(j, i, -1, 1); }
  for (let j = P - 1; j >= 0; j--) for (let i = P - 1; i >= 0; i--) { relax(j, i, 1, 0); relax(j, i, 0, 1); relax(j, i, 1, 1); relax(j, i, 1, -1); }
  // 人行道（2m）与公园
  for (let j = 0; j < P; j++) {
    for (let i = 0; i < P; i++) {
      const k = j * P + i;
      if (surf[k] !== SURF.GRASS) continue;
      if (dist[k] <= 6) { surf[k] = SURF.SIDEWALK; continue; }
      if (fieldAt(dens, x0 + i + 0.5, y0 + j + 0.5) < 84) surf[k] = SURF.PARK;
    }
  }
  // 沙滩：与水相邻的陆地
  for (let j = 0; j < P; j++) {
    for (let i = 0; i < P; i++) {
      const k = j * P + i;
      const s = surf[k];
      if (s !== SURF.GRASS && s !== SURF.PARK) continue;
      let nearWater = false;
      for (let dj = -1; dj <= 1 && !nearWater; dj++) {
        for (let di = -1; di <= 1; di++) {
          const nj = j + dj;
          const ni = i + di;
          if (nj < 0 || ni < 0 || nj >= P || ni >= P) continue;
          if (surf[nj * P + ni] === SURF.WATER) { nearWater = true; break; }
        }
      }
      if (nearWater) surf[k] = SURF.SAND;
    }
  }
  // 路口检测：先找中心线“交叉点”（不同折线的线段间距小于两者半宽），路口格 = 距交叉点 (半宽+4) 以内的路面格
  const jcells: number[] = [];
  const crossings: number[] = [];
  const ng2 = P / 8;
  for (let si = 0; si < segCount; si++) {
    const ax = chunk.segAx[si]; const ay = chunk.segAy[si]; const bx = chunk.segBx[si]; const by = chunk.segBy[si];
    if (ax < x0 + 2 || ay < y0 + 2 || ax > x0 + P - 2 || ay > y0 + P - 2) continue; // 只在核心附近找，避免邻块重复
    if (ax < x0 + HALO - 12 || ay < y0 + HALO - 12 || ax > x0 + HALO + CHUNK + 12 || ay > y0 + HALO + CHUNK + 12) continue;
    const gx = Math.floor((ax - x0) / 8); const gy = Math.floor((ay - y0) / 8);
    for (let jj = gy - 1; jj <= gy + 1; jj++) for (let ii = gx - 1; ii <= gx + 1; ii++) {
      if (ii < 0 || jj < 0 || ii >= ng2 || jj >= ng2) continue;
      for (const sj of chunk.segGrid[jj * ng2 + ii]) {
        if (sj <= si || chunk.segLine[sj] === chunk.segLine[si]) continue;
        const cx2 = chunk.segAx[sj]; const cy2 = chunk.segAy[sj]; const dx2 = chunk.segBx[sj]; const dy2 = chunk.segBy[sj];
        const wd = Math.min(HALF_WIDTH[chunk.segCls[si]], HALF_WIDTH[chunk.segCls[sj]]) + 1.5;
        // 线段间距：四个端点到对方线段的距离取最小
        const segDist = (px: number, py: number, x1: number, y1: number, x2: number, y2: number): number => {
          const ex = x2 - x1; const ey = y2 - y1; const l2 = ex * ex + ey * ey;
          let t = l2 > 0 ? ((px - x1) * ex + (py - y1) * ey) / l2 : 0; t = t < 0 ? 0 : t > 1 ? 1 : t;
          return Math.hypot(px - (x1 + ex * t), py - (y1 + ey * t));
        };
        const d = Math.min(segDist(ax, ay, cx2, cy2, dx2, dy2), segDist(bx, by, cx2, cy2, dx2, dy2), segDist(cx2, cy2, ax, ay, bx, by), segDist(dx2, dy2, ax, ay, bx, by));
        if (d < wd) crossings.push((ax + bx + cx2 + dx2) / 4, (ay + by + cy2 + dy2) / 4);
      }
    }
  }
  // 交叉点聚类（8 m）
  const cps: number[] = [];
  for (let q = 0; q < crossings.length; q += 2) {
    let merged = false;
    for (let k = 0; k < cps.length; k += 2) {
      if (Math.hypot(cps[k] - crossings[q], cps[k + 1] - crossings[q + 1]) < 8) { cps[k] = (cps[k] + crossings[q]) / 2; cps[k + 1] = (cps[k + 1] + crossings[q + 1]) / 2; merged = true; break; }
    }
    if (!merged) cps.push(crossings[q], crossings[q + 1]);
  }
  // 路口铺装：以交叉点为圆心、(最大半宽 + 1.5) 为半径的圆盘内，草地/人行道/公园/院落一律铺成路面，
  // 避免转弯车辆的贝塞尔路径切过路缘（人行道 / 院落被视为固体）
  for (let q = 0; q < cps.length; q += 2) {
    const cxp = cps[q]; const cyp = cps[q + 1];
    let maxCls: RoadClass = 0;
    for (let j = 0; j < P; j++) for (let i = 0; i < P; i++) {
      const k = j * P + i;
      if (surf[k] !== SURF.ROAD) continue;
      if (Math.hypot(x0 + i + 0.5 - cxp, y0 + j + 0.5 - cyp) <= HALF_WIDTH[2] + 2 && cls[k] > maxCls) maxCls = cls[k] as RoadClass;
    }
    const rPave = HALF_WIDTH[maxCls] + 1.5;
    const i0 = Math.max(0, Math.floor(cxp - x0 - rPave)); const i1 = Math.min(P - 1, Math.ceil(cxp - x0 + rPave));
    const j0 = Math.max(0, Math.floor(cyp - y0 - rPave)); const j1 = Math.min(P - 1, Math.ceil(cyp - y0 + rPave));
    for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) {
      const k = j * P + i;
      const s = surf[k];
      if (s === SURF.WATER || s === SURF.BUILDING) continue;
      if (Math.hypot(x0 + i + 0.5 - cxp, y0 + j + 0.5 - cyp) <= rPave) { surf[k] = SURF.ROAD; cls[k] = maxCls; }
    }
  }
  // 邻块可能拥有靠近边界的交叉点：把光晕内的交叉点也纳入（通过邻块的线段在本块光晕内）
  for (let j = 0; j < P; j++) {
    for (let i = 0; i < P; i++) {
      const k = j * P + i;
      if (surf[k] !== SURF.ROAD) continue;
      const px = x0 + i + 0.5; const py = y0 + j + 0.5;
      const rMax = HALF_WIDTH[cls[k]] + 4;
      for (let q = 0; q < cps.length; q += 2) {
        if (Math.hypot(cps[q] - px, cps[q + 1] - py) <= rMax) { jcells.push(k); break; }
      }
    }
  }
  // 簇的质心 / id 在世界级惰性完成（见 World.clusterJunction），保证跨区块一致
  for (const k of jcells) chunk.junction[k] = -2;
  // 建筑：3m 候选格 + 抖动，密度决定体量
  const rs = hash32(city.seed, cx, cy, 0x1234);
  for (let aj = HALO; aj < HALO + CHUNK; aj += 3) {
    for (let ai = HALO; ai < HALO + CHUNK; ai += 3) {
      const jx = ai + 1 + Math.floor(hash01(rs, ai, aj, 1) * 2);
      const jy = aj + 1 + Math.floor(hash01(rs, ai, aj, 2) * 2);
      if (jx >= HALO + CHUNK || jy >= HALO + CHUNK) continue;
      const k = jy * P + jx;
      if (surf[k] !== SURF.GRASS || dist[k] < 12) continue;
      // 路口附近加大退让（转弯车辆的车身扫掠范围）
      let nearJun = false;
      for (let q = 0; q < jcells.length && !nearJun; q++) { const kk = jcells[q]; const qi = kk % P; const qj = (kk - qi) / P; if (Math.abs(qi - jx) < 9 && Math.abs(qj - jy) < 9) nearJun = true; }
      if (nearJun) continue;
      const d = fieldAt(dens, x0 + jx + 0.5, y0 + jy + 0.5) / 255;
      const r1 = hash01(rs, jx, jy, 3);
      const r2 = hash01(rs, jx, jy, 4);
      let w: number;
      let h: number;
      let floors: number;
      // 高度分布压低（2–6 层为主），高层只作点缀，避免楼群遮挡街道
      const r5 = hash01(rs, jx, jy, 5);
      if (d > 0.62) { w = 10 + r1 * 8; h = 10 + r2 * 8; floors = r5 < 0.12 ? 9 + Math.floor(r5 / 0.12 * 5) : 3 + Math.floor(r5 * 4); }
      else if (d > 0.36) { w = 8 + r1 * 6; h = 8 + r2 * 6; floors = 2 + Math.floor(r5 * 4); }
      else { w = 7 + r1 * 4; h = 7 + r2 * 4; floors = 1 + Math.floor(r5 * 3); }
      for (let shrink = 0; shrink < 4; shrink++) {
        const iw = Math.floor(w);
        const ih = Math.floor(h);
        if (jx + iw > HALO + CHUNK || jy + ih > HALO + CHUNK) { w -= 2; h -= 2; continue; }
        let ok = true;
        for (let j = jy; j < jy + ih && ok; j++) {
          for (let i = jx; i < jx + iw; i++) if (surf[j * P + i] !== SURF.GRASS) { ok = false; break; }
        }
        if (!ok) { w -= 2; h -= 2; continue; }
        for (let j = jy; j < jy + ih; j++) for (let i = jx; i < jx + iw; i++) surf[j * P + i] = SURF.BUILDING;
        chunk.buildings.push({
          x0: x0 + jx, y0: y0 + jy, x1: x0 + jx + iw, y1: y0 + jy + ih,
          h: 0.6 + floors * 2.9, floors, style: Math.floor(hash01(rs, jx, jy, 6) * 6), seed: hash32(rs, jx, jy),
        });
        break;
      }
    }
  }
  // 高密度街区里建筑之间的剩余草地铺成庭院 / 停车坪，避免“绿点噪声”
  for (let j = 0; j < P; j++) {
    for (let i = 0; i < P; i++) {
      const k = j * P + i;
      if (surf[k] === SURF.GRASS && dist[k] > 6 && fieldAt(dens, x0 + i + 0.5, y0 + j + 0.5) >= 92) surf[k] = SURF.YARD;
    }
  }
  // 树木与路灯
  const treeCells: number[] = [];
  const nearTree = (i: number, j: number): boolean => {
    for (const k of treeCells) {
      const ti = k % P;
      const tj = (k - ti) / P;
      if (Math.abs(ti - i) <= 3 && Math.abs(tj - j) <= 3) return true;
    }
    return false;
  };
  for (let j = HALO; j < HALO + CHUNK; j++) {
    for (let i = HALO; i < HALO + CHUNK; i++) {
      const k = j * P + i;
      const r = hash01(rs, i, j, 7);
      if (surf[k] === SURF.PARK) {
        if (r < 0.045 && dist[k] >= 6) {
          chunk.trees.push({ x: x0 + i + 0.5, y: y0 + j + 0.5, variant: Math.floor(hash01(rs, i, j, 8) * 6), size: 0.8 + hash01(rs, i, j, 9) * 0.5 });
          surf[k] = SURF.TREE;
          treeCells.push(k);
        }
      } else if (surf[k] === SURF.SIDEWALK && dist[k] === 6 && cls[k] >= ROAD_CLASS.MAIN) {
        if (r < 0.05 && !nearTree(i, j)) {
          chunk.trees.push({ x: x0 + i + 0.5, y: y0 + j + 0.5, variant: Math.floor(hash01(rs, i, j, 8) * 6), size: 0.7 + hash01(rs, i, j, 9) * 0.4 });
          surf[k] = SURF.TREE;
          treeCells.push(k);
        }
      } else if (surf[k] === SURF.SIDEWALK && dist[k] === 3 && cls[k] >= ROAD_CLASS.MAIN && r < 0.03) {
        chunk.lamps.push({ x: x0 + i + 0.5, y: y0 + j + 0.5 });
      }
    }
  }
  return chunk;
}
