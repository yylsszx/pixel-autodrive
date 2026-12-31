// 程序化精灵（视角相关）：车辆按相对朝向 × 俯仰缓存；建筑按朝向/俯仰分桶缓存；树木 / 路灯 / 信号灯 / 战争道具。
// 全部用软件光栅化生成硬边像素，锚点为整数，绘制时按整数位置贴图。
import { Pix, rgb, shade, hash2, type PixColor } from './raster.ts';
import { PAL, heightScale } from './projection.ts';
import type { VehicleSpec } from '../engine/vehicle.ts';
import type { Building } from '../engine/world.ts';
import { ruinOf } from './war.ts';

export interface Sprite {
  pix: Pix;
  /** 锚点（精灵内的像素坐标，对应世界锚点） */
  ax: number;
  ay: number;
}

export interface View {
  S: number;
  yaw: number;
  k: number;
}

export const DIRS = 32;
export const YAW_STEPS = 72;   // 朝向分桶（5°）
export const K_STEPS = 40;     // 俯仰分桶（0.025）

export const yawKey = (yaw: number): number => Math.round((((yaw % (Math.PI * 2)) + Math.PI * 2) % (Math.PI * 2)) / (Math.PI * 2) * YAW_STEPS) % YAW_STEPS;
export const kKey = (k: number): number => Math.round(k * K_STEPS);

/** 世界相对偏移 → 精灵像素坐标的投影（含 yaw 旋转） */
type Proj = (dx: number, dy: number, z: number) => [number, number];

function makeProj(S: number, yaw: number, k: number, ax: number, ay: number): Proj {
  const c = Math.cos(yaw); const s = Math.sin(yaw); const h = heightScale(k);
  return (dx, dy, z) => {
    const xr = dx * c - dy * s; const yr = dx * s + dy * c;
    return [(xr - yr) * S + ax, (xr + yr) * S * k - z * S * h + ay];
  };
}

/** 裁剪非空区域并换算锚点 */
function crop(pix: Pix, ax: number, ay: number, pad = 1): Sprite {
  let x0 = pix.w; let y0 = pix.h; let x1 = -1; let y1 = -1;
  for (let y = 0; y < pix.h; y++) for (let x = 0; x < pix.w; x++) {
    if ((pix.data[y * pix.w + x] >>> 24) !== 0) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
  }
  if (x1 < 0) return { pix: new Pix(1, 1), ax: 0, ay: 0 };
  x0 = Math.max(0, x0 - pad); y0 = Math.max(0, y0 - pad); x1 = Math.min(pix.w - 1, x1 + pad); y1 = Math.min(pix.h - 1, y1 + pad);
  const out = new Pix(x1 - x0 + 1, y1 - y0 + 1);
  for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) out.data[(y - y0) * out.w + (x - x0)] = pix.data[y * pix.w + x];
  return { pix: out, ax: Math.round(ax) - x0, ay: Math.round(ay) - y0 };
}

// ---------------------------------------------------------------------------
// 车辆（相对朝向 → 投影 yaw = 0）
// ---------------------------------------------------------------------------

const vehicleCache = new Map<string, Sprite>();
let vehicleCacheSize = 0;

export function vehicleSprite(spec: VehicleSpec, colorIdx: number, heading: number, view: View, war = false): Sprite {
  const rel = heading - view.yaw;
  const dirIdx = ((Math.round(rel / (Math.PI * 2) * DIRS) % DIRS) + DIRS) % DIRS;
  const kk = kKey(view.k);
  const key = `${spec.kind}|${colorIdx}|${dirIdx}|${view.S}|${kk}|${war ? 1 : 0}`;
  let sp = vehicleCache.get(key);
  if (sp) return sp;
  const cc = colorIdx === 0 ? PAL.ego : PAL.carColors[(colorIdx - 1) % PAL.carColors.length];
  const base = spec.kind === 'apc' ? rgb(PAL.olive[0], PAL.olive[1], PAL.olive[2]) : rgb(cc[0], cc[1], cc[2]);
  sp = buildVehicleSprite(spec, base, (dirIdx / DIRS) * Math.PI * 2, view, war);
  if (vehicleCacheSize > 6000) { vehicleCache.clear(); vehicleCacheSize = 0; }
  vehicleCache.set(key, sp); vehicleCacheSize++;
  return sp;
}

export function buildVehicleSprite(spec: VehicleSpec, base: PixColor, heading: number, view: View, war = false): Sprite {
  const { S, k } = view;
  const f: [number, number] = [Math.cos(heading), Math.sin(heading)];
  const r: [number, number] = [-f[1], f[0]];
  const L = spec.len; const W = spec.wid;
  const isTruck = spec.kind === 'truck'; const isBus = spec.kind === 'bus'; const isVan = spec.kind === 'van'; const isApc = spec.kind === 'apc';
  const hBody = isTruck || isBus || isApc ? 1.25 : isVan ? 1.1 : 0.82;
  const hTop = isBus ? 2.6 : isTruck ? 2.6 : isApc ? 2.1 : isVan ? 1.9 : 1.42;
  const estimate = Math.ceil((L + W) * S * 1.1) + 12 + Math.ceil(hTop * S);
  const pix = new Pix(estimate, estimate);
  const proj = makeProj(S, 0, k, estimate / 2, estimate / 2 - 0.5);
  const top = shade(base, 1.14);
  const dark = shade(base, 0.86);
  const glass = rgb(PAL.glass[0], PAL.glass[1], PAL.glass[2]);
  const tire = rgb(PAL.tire[0], PAL.tire[1], PAL.tire[2]);
  const shadow = rgb(PAL.shadow[0], PAL.shadow[1], PAL.shadow[2], 120);
  // 地面投影（随精灵一起绘制）
  {
    const hl = L / 2 + 0.15; const hw = W / 2 + 0.15;
    const pts: number[] = [];
    for (const [a, b] of [[-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw]]) pts.push(...proj(f[0] * a + r[0] * b + 0.2, f[1] * a + r[1] * b + 0.3, 0));
    pix.fillPolyScan(pts, shadow, true);
  }
  // 车轮
  const wheelR = isTruck || isBus || isApc ? 0.45 : 0.33;
  const axles = isBus ? [-L / 2 + 1.2, L / 2 - 1.6] : isTruck || isApc ? [-L / 2 + 1.1, L / 2 - 1.4, isApc ? 0 : L / 2 - 1.4] : [-L * 0.3, L * 0.3];
  for (const a of axles) for (const side of [-1, 1]) {
    const cx = f[0] * a + r[0] * side * (W / 2 - 0.1); const cy = f[1] * a + r[1] * side * (W / 2 - 0.1);
    // 轮子：沿车身方向的小盒子
    const hl = wheelR * 0.75; const hw = 0.14;
    const pts = (z: number): number[] => {
      const out: number[] = [];
      for (const [da, db] of [[-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw]]) out.push(...proj(cx + f[0] * da + r[0] * db, cy + f[1] * da + r[1] * db, z));
      return out;
    };
    pix.fillPolyScan(pts(wheelR * 2), shade(tire, 1.25));
    for (const side2 of [-1, 1]) {
      const n: [number, number] = [r[0] * side2, r[1] * side2];
      const vis = (n[0] + n[1]);
      if (vis <= 0.02) continue;
      const q: number[] = [];
      const a0 = [-hl, side2 * hw], a1 = [hl, side2 * hw];
      q.push(...proj(cx + f[0] * a0[0] + r[0] * a0[1], cy + f[1] * a0[0] + r[1] * a0[1], 0), ...proj(cx + f[0] * a1[0] + r[0] * a1[1], cy + f[1] * a1[0] + r[1] * a1[1], 0), ...proj(cx + f[0] * a1[0] + r[0] * a1[1], cy + f[1] * a1[0] + r[1] * a1[1], wheelR * 2), ...proj(cx + f[0] * a0[0] + r[0] * a0[1], cy + f[1] * a0[0] + r[1] * a0[1], wheelR * 2));
      pix.fillPolyScan(q, tire);
    }
  }
  // 车身 / 驾驶室 / 货箱
  /** 车身坐标系下的长方体：四个侧面按朝向可见性着色，再画顶面 */
  const bodyBox = (cx: number, cy: number, hl: number, hw: number, z0: number, z1: number, c: PixColor, tc: PixColor): void => {
    const corner = (a: number, b: number, z: number): [number, number] => proj(cx + f[0] * a + r[0] * b, cy + f[1] * a + r[1] * b, z);
    const quad = (p0: [number, number], p1: [number, number], za: number, zb: number): number[] => [...corner(p0[0], p0[1], za), ...corner(p1[0], p1[1], za), ...corner(p1[0], p1[1], zb), ...corner(p0[0], p0[1], zb)];
    const sides: { n: [number, number]; p0: [number, number]; p1: [number, number] }[] = [
      { n: r, p0: [-hl, hw], p1: [hl, hw] },
      { n: [-r[0], -r[1]], p0: [-hl, -hw], p1: [hl, -hw] },
      { n: f, p0: [hl, -hw], p1: [hl, hw] },
      { n: [-f[0], -f[1]], p0: [-hl, -hw], p1: [-hl, hw] },
    ];
    const visible = sides.map((sd) => ({ ...sd, vis: sd.n[0] + sd.n[1] })).filter((sd) => sd.vis > 0.02).sort((x, y) => x.vis - y.vis);
    for (const sd of visible) pix.fillPolyScan(quad(sd.p0, sd.p1, z0, z1), shade(c, 0.66 + 0.3 * (sd.vis / Math.SQRT2)));
    pix.fillPolyScan([...corner(-hl, -hw, z1), ...corner(hl, -hw, z1), ...corner(hl, hw, z1), ...corner(-hl, hw, z1)], tc);
  };
  bodyBox(0, 0, L / 2, W / 2, 0.28, hBody, base, top);
  if (isTruck) {
    bodyBox(f[0] * (L / 2 - 1.1), f[1] * (L / 2 - 1.1), 1.0, W / 2 - 0.08, hBody, hTop, base, top);
    bodyBox(-f[0] * 0.6, -f[1] * 0.6, L / 2 - 2.4, W / 2 - 0.05, hBody, hTop, shade(base, 1.05), shade(base, 1.18));
  } else if (isBus || isApc) {
    bodyBox(0, 0, L / 2 - 0.05, W / 2 - 0.05, hBody, hTop, isApc ? dark : base, top);
    if (isApc) bodyBox(-f[0] * 0.4, -f[1] * 0.4, 0.9, 0.9, hTop, hTop + 0.55, dark, shade(dark, 1.15));
  } else {
    const cabFront = L / 2 - (isVan ? 0.5 : 1.35);
    const cabLen = isVan ? L - 1.4 : L * 0.5;
    const cabCenter = cabFront - cabLen / 2;
    bodyBox(f[0] * cabCenter, f[1] * cabCenter, cabLen / 2, W / 2 - 0.22, hBody, hTop, dark, top);
  }
  // 车窗
  const winTop = (a0: number, a1: number, hw: number, z: number): void => {
    const pts: number[] = [];
    for (const [a, b] of [[a0, -hw], [a1, -hw], [a1, hw], [a0, hw]]) pts.push(...proj(f[0] * a + r[0] * b, f[1] * a + r[1] * b, z));
    pix.fillPolyScan(pts, glass);
  };
  const winSide = (a0: number, a1: number, side: number, hw: number, z0: number, z1: number): void => {
    const pts: number[] = [];
    pts.push(...proj(f[0] * a0 + r[0] * hw * side, f[1] * a0 + r[1] * hw * side, z0), ...proj(f[0] * a1 + r[0] * hw * side, f[1] * a1 + r[1] * hw * side, z0), ...proj(f[0] * a1 + r[0] * hw * side, f[1] * a1 + r[1] * hw * side, z1), ...proj(f[0] * a0 + r[0] * hw * side, f[1] * a0 + r[1] * hw * side, z1));
    pix.fillPolyScan(pts, glass);
  };
  if (isTruck) {
    winTop(L / 2 - 1.7, L / 2 - 1.1, W / 2 - 0.35, hTop + 0.01);
    winSide(L / 2 - 1.9, L / 2 - 1.2, 1, W / 2 - 0.1, hBody + 0.3, hTop - 0.2);
    winSide(L / 2 - 1.9, L / 2 - 1.2, -1, W / 2 - 0.1, hBody + 0.3, hTop - 0.2);
  } else if (isBus) {
    for (let kk = 0; kk < 5; kk++) {
      const a0 = -L / 2 + 0.8 + kk * ((L - 2.2) / 5);
      winSide(a0, a0 + (L - 2.2) / 5 - 0.35, 1, W / 2 - 0.06, hBody + 0.45, hTop - 0.3);
      winSide(a0, a0 + (L - 2.2) / 5 - 0.35, -1, W / 2 - 0.06, hBody + 0.45, hTop - 0.3);
    }
    winTop(L / 2 - 1.0, L / 2 - 0.2, W / 2 - 0.3, hTop + 0.01);
  } else if (isApc) {
    winTop(L / 2 - 1.2, L / 2 - 0.4, W / 2 - 0.5, hTop + 0.01);
    winSide(L / 2 - 1.4, L / 2 - 0.6, 1, W / 2 - 0.06, hBody + 0.5, hTop - 0.35);
    winSide(L / 2 - 1.4, L / 2 - 0.6, -1, W / 2 - 0.06, hBody + 0.5, hTop - 0.35);
  } else {
    const cabFront = L / 2 - (isVan ? 0.5 : 1.35);
    const cabLen = isVan ? L - 1.4 : L * 0.5;
    const cabBack = cabFront - cabLen;
    winTop(cabFront - 0.9, cabFront - 0.15, W / 2 - 0.36, hTop + 0.01);
    winTop(cabBack + 0.12, cabBack + 0.55, W / 2 - 0.4, hTop + 0.01);
    winSide(cabBack + 0.3, cabFront - 0.6, 1, W / 2 - 0.23, hBody + 0.2, hTop - 0.15);
    winSide(cabBack + 0.3, cabFront - 0.6, -1, W / 2 - 0.23, hBody + 0.2, hTop - 0.15);
  }
  // 战争之城：军用车辆的车顶白色标记条
  if (war && (isApc || isTruck)) {
    winTop(-0.5, 0.5, 0.25, hTop + 0.6 + (isApc ? 0 : 0.02));
  }
  return crop(pix, estimate / 2, estimate / 2 - 0.5);
}

// ---------------------------------------------------------------------------
// 建筑（含废墟）
// ---------------------------------------------------------------------------

const buildingCache = new Map<number, Sprite>();
let buildingCacheSize = 0;
// 数值键（不产生字符串垃圾）：((id·72 + yawKey)·41 + kKey)·2 + war；id 按 S 无关，S 另乘一个Slot
const buildingIds = new WeakMap<Building, number>();
let nextBuildingId = 1;
const S_SLOT = 1000;
/** 建筑精灵的朝向分档数：GPU 下 72 档（5°，靠图层重投影平滑过渡）；软件渲染下 24 档（15°，减少旋转时的重新生成） */
let YAW_B = YAW_STEPS;
export function setBuildingYawSteps(n: number): void { if (n !== YAW_B) { YAW_B = n; buildingCache.clear(); buildingCacheSize = 0; } }
const bKey = (b: Building, view: View, war: boolean, yk: number): number => {
  let id = buildingIds.get(b);
  if (id === undefined) { id = nextBuildingId++; buildingIds.set(b, id); }
  return ((((id * S_SLOT + Math.round(view.S * 10)) * YAW_STEPS + yk) * (K_STEPS + 1) + kKey(view.k)) * 2 + (war ? 1 : 0));
};
const buildingKey = (b: Building, view: View, war: boolean): number => bKey(b, view, war, Math.round((((view.yaw % (Math.PI * 2)) + Math.PI * 2) % (Math.PI * 2)) / (Math.PI * 2) * YAW_B) % YAW_B);


export function buildingSprite(b: Building, view: View, war: boolean): Sprite {
  const key = buildingKey(b, view, war);
  let sp = buildingCache.get(key);
  if (sp) { buildingCache.delete(key); buildingCache.set(key, sp); return sp; } // LRU：移到最新
  sp = buildBuildingSprite(b, view, war);
  if (buildingCacheSize > 3000) {
    // 淘汰最早插入的一半（Map 保持插入顺序），避免整体清空后反复重生成
    const drop = buildingCacheSize / 2;
    let n = 0;
    for (const k of buildingCache.keys()) { buildingCache.delete(k); if (++n >= drop) break; }
    buildingCacheSize -= drop;
  }
  buildingCache.set(key, sp); buildingCacheSize++;
  return sp;
}

/** 相邻朝向容错查找：当前朝向没有缓存时，取 ±1、±2 档（≤10°）的已有精灵，不生成。
 *  用于追尾 / 手势中的逐精灵回退：形状略有偏差但位置精确，待视角稳定后再烘焙精确图层。 */
export function buildingSpriteNear(b: Building, view: View, war: boolean): Sprite | null {
  const yk = Math.round((((view.yaw % (Math.PI * 2)) + Math.PI * 2) % (Math.PI * 2)) / (Math.PI * 2) * YAW_B) % YAW_B;
  for (const d of [0, 1, -1, 2, -2]) {
    const sp = buildingCache.get(bKey(b, view, war, (yk + d + YAW_B) % YAW_B));
    if (sp) return sp;
  }
  return null;
}

export function buildBuildingSprite(b: Building, view: View, war: boolean): Sprite {
  const { S, yaw, k } = view;
  const w = b.x1 - b.x0; const d = b.y1 - b.y0;
  const ruin = war ? ruinOf(b) : { ruined: false, heightFactor: 1, burn: 0, jag: 0 };
  const H = b.h * ruin.heightFactor;
  const wc = ruin.ruined ? PAL.ruinWall : PAL.walls[b.style % PAL.walls.length];
  const wall = rgb(wc[0], wc[1], wc[2]);
  const wallDark = ruin.ruined ? rgb(PAL.ruinWallDark[0], PAL.ruinWallDark[1], PAL.ruinWallDark[2]) : wall;
  const roofC = ruin.ruined ? PAL.rubble : PAL.roof;
  const roof = rgb(roofC[0], roofC[1], roofC[2]);
  const glassDark = rgb(PAL.window[0], PAL.window[1], PAL.window[2]);
  const glassLit = rgb(PAL.windowLit[0], PAL.windowLit[1], PAL.windowLit[2]);
  const soot = rgb(PAL.soot[0], PAL.soot[1], PAL.soot[2]);
  const fireC = rgb(PAL.fire[0], PAL.fire[1], PAL.fire[2]);
  const ext = Math.abs(w * Math.cos(yaw)) + Math.abs(d * Math.sin(yaw)) + Math.abs(w * Math.sin(yaw)) + Math.abs(d * Math.cos(yaw));
  const W = Math.ceil(ext * S) + 8; const Hpx = Math.ceil(ext * S * k + (H + 1.5) * S * heightScale(k)) + 8;
  const pix = new Pix(W, Hpx);
  // 锚点：最靠近观察者的角（旋转深度最大）
  let ax = 0; let ay = 0; let bestD = -Infinity;
  const c = [[b.x0, b.y0], [b.x1, b.y0], [b.x1, b.y1], [b.x0, b.y1]];
  for (const q of c) { const dd = (q[0] * Math.cos(yaw) - q[1] * Math.sin(yaw)) + (q[0] * Math.sin(yaw) + q[1] * Math.cos(yaw)); if (dd > bestD) { bestD = dd; ax = q[0]; ay = q[1]; } }
  const axr = Math.round(W / 2); const ayr = Math.round(Hpx - 3);
  const proj = makeProj(S, yaw, k, axr, ayr);
  const rel = (q: number[]): [number, number] => [q[0] - ax, q[1] - ay];
  const P = (i: number, z: number): [number, number] => { const r = rel(c[i]); return proj(r[0], r[1], z); };
  const cy = Math.cos(yaw); const sy = Math.sin(yaw);
  // 墙面：按可见性，带烧焦渐变与（废墟）锯齿顶
  const faces: { i: number; vis: number }[] = [];
  for (let i = 0; i < 4; i++) {
    const a = c[i]; const bq = c[(i + 1) % 4];
    const nx = bq[1] - a[1]; const ny = -(bq[0] - a[0]);
    const rx = (nx * cy - ny * sy); const ry = (nx * sy + ny * cy);
    const vis = (rx + ry) / (Math.hypot(nx, ny) * Math.SQRT2);
    if (vis > 0.02) faces.push({ i, vis });
  }
  faces.sort((p, q) => p.vis - q.vis);
  for (const f of faces) {
    const i = f.i;
    const a = c[i]; const bq = c[(i + 1) % 4];
    const len = Math.hypot(bq[0] - a[0], bq[1] - a[1]);
    const shadeF = 0.62 + 0.34 * f.vis;
    let wallCol = shade(wall, shadeF);
    if (ruin.burn > 0.3) wallCol = shade(wallCol, 1 - ruin.burn * 0.35);
    const pts: number[] = [];
    if (ruin.ruined) {
      // 锯齿顶：沿边采样高度
      const n = Math.max(4, Math.round(len));
      pts.push(...P(i, 0), ...P((i + 1) % 4, 0));
      for (let q = n; q >= 0; q--) {
        const u = q / n;
        const hh = H * (0.72 + 0.5 * hash2(b.seed + i * 17, q, 3) * ruin.jag);
        const rx = a[0] + (bq[0] - a[0]) * u - ax; const ry = a[1] + (bq[1] - a[1]) * u - ay;
        pts.push(...proj(rx, ry, hh));
      }
    } else {
      pts.push(...P(i, 0), ...P((i + 1) % 4, 0), ...P((i + 1) % 4, H), ...P(i, H));
    }
    pix.fillPolyScan(pts, wallCol);
    // 底部基座
    const basePts: number[] = [];
    const zB = Math.min(0.6, H * 0.2);
    basePts.push(...P(i, 0), ...P((i + 1) % 4, 0), ...P((i + 1) % 4, zB), ...P(i, zB));
    if (!ruin.ruined) pix.fillPolyScan(basePts, shade(wallDark, 0.9));
    // 窗户
    const floorH = 2.9;
    const win = (u0: number, u1: number, z0: number, z1: number, color: PixColor): void => {
      const q: number[] = [];
      const at = (u: number, z: number): void => { q.push(...proj(a[0] + (bq[0] - a[0]) * u - ax, a[1] + (bq[1] - a[1]) * u - ay, z)); };
      at(u0, z0); at(u1, z0); at(u1, z1); at(u0, z1);
      pix.fillPolyScan(q, color);
    };
    const cols = Math.max(1, Math.floor((len - 1.2) / 2.3));
    for (let fl = 0; fl < b.floors; fl++) {
      const z0 = fl * floorH + 1.0; const z1 = Math.min(H - 0.35, fl * floorH + 2.3);
      if (z1 - z0 < 0.4) continue;
      for (let q = 0; q < cols; q++) {
        const u0 = (0.7 + q * 2.3 + (len - cols * 2.3 - 0.6) / 2) / len; const u1 = u0 + 1.3 / len;
        const hsh = hash2(b.seed, q * 7 + fl + i * 1000, 3);
        let color = hsh < (war ? 0.08 : 0.14) ? glassLit : glassDark;
        if (ruin.ruined && hsh > 0.55) color = soot;
        if (ruin.ruined && ruin.burn > 0.7 && hsh < 0.06) color = fireC;
        win(u0, u1, z0, z1, color);
      }
    }
    if (!ruin.ruined && len > 6 && i === 1) {
      const doorU = 0.5 - 0.6 / len;
      win(doorU, doorU + 1.2 / len, 0, 2.2, glassLit);
    }
  }
  // 屋顶（废墟：参差的碎砖面）
  const top = [...P(0, H), ...P(1, H), ...P(2, H), ...P(3, H)];
  pix.fillPolyScan(top, ruin.ruined ? shade(roof, 0.9) : shade(roof, 1.08));
  if (ruin.ruined) {
    // 碎砖纹理
    const nRubble = Math.round(w * d * 0.6);
    for (let q = 0; q < nRubble; q++) {
      const u = hash2(b.seed, q, 11); const v = hash2(b.seed, q, 12);
      const x = b.x0 + u * w - ax; const y = b.y0 + v * d - ay;
      const [sx, sy] = proj(x, y, H + hash2(b.seed, q, 13) * 0.6);
      pix.set(Math.round(sx), Math.round(sy), hash2(b.seed, q, 14) < 0.5 ? shade(roof, 0.75) : shade(roof, 1.2));
    }
    // 楼顶残余的半截墙
    const i2 = faces.length ? faces[0].i : 0;
    const a = c[i2]; const bq = c[(i2 + 1) % 4];
    const len = Math.hypot(bq[0] - a[0], bq[1] - a[1]);
    const n = Math.max(4, Math.round(len));
    const pts: number[] = [];
    for (let q = 0; q <= n; q++) {
      const u = q / n;
      pts.push(...proj(a[0] + (bq[0] - a[0]) * u - ax, a[1] + (bq[1] - a[1]) * u - ay, H + 0.8 * hash2(b.seed + 99, q, 5) * ruin.jag));
    }
    for (let q = n; q >= 0; q--) { const u = q / n; pts.push(...proj(a[0] + (bq[0] - a[0]) * u - ax, a[1] + (bq[1] - a[1]) * u - ay, H - 0.2)); }
    pix.fillPolyScan(pts, shade(wall, 0.7));
  } else {
    pix.polyOutline(top, shade(roof, 0.8));
    if (b.floors >= 2 && hash2(b.seed, 4, 4) < 0.7) {
      const ux = b.x0 + w * (0.3 + hash2(b.seed, 5, 5) * 0.4) - ax; const uy = b.y0 + d * (0.3 + hash2(b.seed, 6, 5) * 0.4) - ay;
      const s2 = 1.3;
      const corner = (dx: number, dy: number, z: number): [number, number] => proj(ux + dx, uy + dy, z);
      const base = [corner(-s2, -s2, H), corner(0, -s2, H), corner(0, 0, H), corner(-s2, 0, H)];
      const t2 = [corner(-s2, -s2, H + 1.1), corner(0, -s2, H + 1.1), corner(0, 0, H + 1.1), corner(-s2, 0, H + 1.1)];
      pix.fillPolyScan([...base[1], ...base[2], ...t2[2], ...t2[1]], shade(roof, 0.7));
      pix.fillPolyScan([...base[2], ...base[3], ...t2[3], ...t2[2]], shade(roof, 0.55));
      pix.fillPolyScan([...t2[0], ...t2[1], ...t2[2], ...t2[3]], shade(roof, 1.25));
    }
  }
  return crop(pix, axr, ayr);
}

// ---------------------------------------------------------------------------
// 树木 / 路灯 / 信号灯 / 战争道具
// ---------------------------------------------------------------------------

const treeCache = new Map<string, Sprite>();

export function treeSprite(variant: number, size: number, S: number, war = false): Sprite {
  const sz = Math.round(size * 4) / 4;
  const key = `${variant}|${sz}|${S}|${war ? 1 : 0}`;
  let sp = treeCache.get(key);
  if (sp) return sp;
  const R = 2.2 * sz * S;
  const conifer = variant >= 4;
  const W = Math.ceil(R * 2.6) + 4; const H = Math.ceil(R * (conifer ? 3.6 : 2.8)) + 6;
  const pix = new Pix(W, H);
  const cx = W / 2; const by = H - 2;
  const trunk = rgb(PAL.trunk[0], PAL.trunk[1], PAL.trunk[2]);
  const g = war ? PAL.tree[(variant + 3) % PAL.tree.length] : PAL.tree[variant % PAL.tree.length];
  const leaf = war ? rgb(g[0] * 0.8, g[1] * 0.82, g[2] * 0.8) : rgb(g[0], g[1], g[2]);
  const leafDark = shade(leaf, 0.78);
  const leafLight = war ? shade(leaf, 1.15) : rgb(PAL.treeLight[0], PAL.treeLight[1], PAL.treeLight[2]);
  pix.fillRect(Math.round(cx), Math.round(by - R * 0.9), S > 3 ? 2 : 1, Math.round(R * 0.9) + 1, trunk);
  if (conifer) {
    for (let i = 0; i < 3; i++) {
      const t = i / 3;
      const yTop = by - R * 1.0 - R * 2.4 * (1 - t) * 0.9;
      const yBot = by - R * 0.8 - R * 1.6 * (1 - t) * 0.9 + R * 0.9;
      const half = R * (0.55 + 0.55 * t);
      for (let y = Math.round(yTop); y <= Math.round(yBot); y++) {
        const f = (y - yTop) / Math.max(1, yBot - yTop);
        const hw = Math.round(half * f);
        pix.hline(Math.round(cx) - hw, Math.round(cx) + hw, y, leaf);
      }
      for (let y = Math.round(yTop); y <= Math.round(yBot); y++) {
        const f = (y - yTop) / Math.max(1, yBot - yTop);
        const hw = Math.round(half * f * 0.45);
        if (hw > 0) pix.hline(Math.round(cx) - hw, Math.round(cx) - Math.max(1, Math.round(hw * 0.3)), y, leafLight);
      }
      pix.hline(Math.round(cx) - Math.round(half * 0.1), Math.round(cx) + Math.round(half * 0.1), Math.round(yBot), leafDark);
    }
  } else {
    const cy1 = by - R * 1.5;
    pix.fillEllipse(cx, cy1, R * 1.25, R * 1.05, leaf);
    pix.fillEllipse(cx + R * 0.45, cy1 + R * 0.25, R * 0.7, R * 0.55, leafDark);
    pix.fillEllipse(cx - R * 0.35, cy1 - R * 0.4, R * 0.75, R * 0.6, leafLight);
    for (let i = 0; i < 10; i++) {
      const a = hash2(variant, i, 1) * Math.PI * 2; const rr = hash2(variant, i, 2) * R * 0.9;
      pix.set(Math.round(cx + Math.cos(a) * rr * 1.2), Math.round(cy1 + Math.sin(a) * rr * 0.9), hash2(variant, i, 3) < 0.5 ? leafDark : leafLight);
    }
  }
  sp = crop(pix, cx, by);
  treeCache.set(key, sp);
  return sp;
}

const lampCache = new Map<string, Sprite>();

export function lampSprite(S: number): Sprite {
  const key = `lamp|${S}`;
  let sp = lampCache.get(key);
  if (sp) return sp;
  const h = Math.round(4.2 * S);
  const pix = new Pix(8, h + 4);
  const pole = rgb(PAL.lamp[0], PAL.lamp[1], PAL.lamp[2]);
  const light = rgb(PAL.lampLight[0], PAL.lampLight[1], PAL.lampLight[2]);
  pix.fillRect(4, 2, Math.max(1, Math.round(S / 3)), h, pole);
  pix.fillRect(1, 2, 4, Math.max(1, Math.round(S / 3)), shade(pole, 0.8));
  pix.fillRect(1, 3, Math.max(1, Math.round(S / 3)), 1, light);
  pix.fillRect(0, 4, 3, 1, rgb(60, 62, 70));
  sp = { pix, ax: 4, ay: h + 2 };
  lampCache.set(key, sp);
  return sp;
}

const signalCache = new Map<string, Sprite>();

/** 信号灯灯头：state 0 绿 / 1 黄 / 2 红 / -1 全灭；灯杆由静态层绘制 */
export function signalPoleSprite(S: number): Sprite {
  const key = `sigpole|${S}`;
  let sp = signalCache.get(key);
  if (sp) return sp;
  const h = Math.round(4.6 * S);
  const headW = Math.max(3, Math.round(0.7 * S)); const headH = Math.max(5, Math.round(1.5 * S));
  const pix = new Pix(headW + 4, h + headH + 2);
  const pole = rgb(PAL.signal[0], PAL.signal[1], PAL.signal[2]);
  const cx = 2 + (headW >> 1);
  pix.fillRect(cx, headH + 1, Math.max(1, Math.round(S / 3)), h, pole);
  pix.fillRect(1, 0, headW + 2, headH + 1, shade(pole, 0.85));
  pix.fillRect(2, 1, headW, headH - 1, pole);
  sp = { pix, ax: cx, ay: h + headH + 1 };
  signalCache.set(key, sp);
  return sp;
}

export function signalHeadSprite(state: number, S: number): Sprite {
  const key = `sighead|${state}|${S}`;
  let sp = signalCache.get(key);
  if (sp) return sp;
  const headW = Math.max(3, Math.round(0.7 * S)); const headH = Math.max(5, Math.round(1.5 * S));
  const pix = new Pix(headW, headH - 1);
  const off = rgb(PAL.lampOff[0], PAL.lampOff[1], PAL.lampOff[2]);
  const on = [rgb(PAL.greenOn[0], PAL.greenOn[1], PAL.greenOn[2]), rgb(PAL.yellowOn[0], PAL.yellowOn[1], PAL.yellowOn[2]), rgb(PAL.redOn[0], PAL.redOn[1], PAL.redOn[2])];
  const lampH = Math.max(1, Math.floor((headH - 2) / 3));
  for (let i = 0; i < 3; i++) {
    const order = 2 - i;
    const c = state === order ? on[order] : off;
    pix.fillRect(0, i * lampH, headW, lampH, c);
  }
  sp = { pix, ax: 0, ay: 0 };
  signalCache.set(key, sp);
  return sp;
}

const wreckCache = new Map<string, Sprite>();

/** 烧毁的车辆残骸（静态道具，16 个朝向） */
export function wreckSprite(kind: number, heading: number, view: View): Sprite {
  const rel = heading - view.yaw;
  const dirIdx = ((Math.round(rel / (Math.PI * 2) * 16) % 16) + 16) % 16;
  const key = `wreck|${kind}|${dirIdx}|${view.S}|${kKey(view.k)}`;
  let sp = wreckCache.get(key);
  if (sp) return sp;
  const spec = kind === 0 ? { kind: 'compact', len: 3.9, wid: 1.7, wheelbase: 2.45, vmax: 30, amax: 3.6, bmax: 8.5, steerMax: 0.62, h: 1.45 }
    : kind === 1 ? { kind: 'sedan', len: 4.5, wid: 1.82, wheelbase: 2.7, vmax: 32, amax: 3.4, bmax: 8.5, steerMax: 0.6, h: 1.45 }
      : { kind: 'van', len: 5.2, wid: 1.95, wheelbase: 3.1, vmax: 28, amax: 2.8, bmax: 7.5, steerMax: 0.58, h: 2.0 };
  sp = buildVehicleSprite(spec as VehicleSpec, rgb(PAL.wreck[0], PAL.wreck[1], PAL.wreck[2]), (dirIdx / 16) * Math.PI * 2, view, false);
  wreckCache.set(key, sp);
  return sp;
}

const propCache = new Map<string, Sprite>();

/** 沙袋 / 路障（检查站道具） */
export function barrierSprite(variant: number, view: View): Sprite {
  const key = `barrier|${variant}|${view.S}|${yawKey(view.yaw)}|${kKey(view.k)}`;
  let sp = propCache.get(key);
  if (sp) return sp;
  const { S, yaw, k } = view;
  const pix = new Pix(Math.ceil(6 * S) + 6, Math.ceil(2 * S + 3 * S) + 6);
  const proj = makeProj(S, yaw, k, pix.w / 2, pix.h - 3);
  const sand = variant === 0 ? rgb(190, 170, 120) : rgb(150, 140, 120);
  if (variant === 0) {
    // 沙袋堆：三层椭圆
    for (let i = 0; i < 3; i++) {
      const z = i * 0.35;
      const hw = 2.2 - i * 0.3; const hd = 0.6;
      const pts: number[] = [];
      for (const [a, b] of [[-hw, -hd], [hw, -hd], [hw, hd], [-hw, hd]]) pts.push(...proj(a, b, z));
      pix.fillPolyScan(pts, shade(sand, 0.85 + i * 0.1));
      const top: number[] = [];
      for (const [a, b] of [[-hw, -hd], [hw, -hd], [hw, hd], [-hw, hd]]) top.push(...proj(a, b, z + 0.35));
      pix.fillPolyScan(top, shade(sand, 1.1 + i * 0.05));
    }
  } else {
    // 混凝土路障：梯形截面
    const pts: number[] = [];
    for (const [a, b, z] of [[-2, -0.4, 0], [2, -0.4, 0], [2, 0.4, 0], [-2, 0.4, 0]]) pts.push(...proj(a, b, z));
    pix.fillPolyScan(pts, shade(sand, 0.8));
    const front: number[] = [];
    for (const [a, z] of [[-2, 0], [2, 0], [1.9, 0.9], [-1.9, 0.9]]) front.push(...proj(a, 0.4, z));
    pix.fillPolyScan(front, shade(sand, 1.05));
    const side: number[] = [];
    for (const [b, z] of [[-0.4, 0], [0.4, 0], [0.4, 0.9], [-0.4, 0.9]]) side.push(...proj(2, b, z));
    pix.fillPolyScan(side, shade(sand, 0.9));
    const topPts: number[] = [];
    for (const [a, b] of [[-1.9, -0.35], [1.9, -0.35], [1.9, 0.35], [-1.9, 0.35]]) topPts.push(...proj(a, b, 0.9));
    pix.fillPolyScan(topPts, shade(sand, 1.2));
    // 条纹
    for (let i = -1; i <= 1; i++) {
      const q: number[] = [];
      for (const [a, z] of [[i * 1.1 - 0.3, 0.05], [i * 1.1 + 0.1, 0.05], [i * 1.1 + 0.1, 0.85], [i * 1.1 - 0.3, 0.85]]) q.push(...proj(a, 0.42, z));
      pix.fillPolyScan(q, rgb(200, 70, 56));
    }
  }
  sp = crop(pix, pix.w / 2, pix.h - 3);
  propCache.set(key, sp);
  return sp;
}

export function clearSpriteCaches(): void {
  vehicleCache.clear(); buildingCache.clear(); buildingCacheSize = 0; treeCache.clear(); lampCache.clear(); signalCache.clear(); wreckCache.clear(); propCache.clear();
  vehicleCacheSize = 0; buildingCacheSize = 0;
}
