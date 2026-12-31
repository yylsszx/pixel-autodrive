// 程序化精灵：车辆（按类型 × 颜色 × 32 个朝向）、建筑（按楼块）、树木、路灯、信号灯。
// 全部用软件光栅化生成硬边像素，锚点为整数，绘制时按整数位置贴图。
import { Pix, rgb, shade, hash2, type PixColor } from './raster.ts';
import { PAL } from './projection.ts';
import type { VehicleSpec } from '../engine/vehicle.ts';
import type { Building } from '../engine/world.ts';

export interface Sprite {
  pix: Pix;
  /** 锚点（精灵内的像素坐标，对应世界锚点） */
  ax: number;
  ay: number;
}

const DIRS = 32;
const VIEW_X = 1; const VIEW_Y = 1; // 观察者朝向 +x+y

/** 世界点（相对锚点）→ 精灵像素坐标 */
type Proj = (x: number, y: number, z: number) => [number, number];

function makeProj(S: number, ax: number, ay: number): Proj {
  return (x, y, z) => [(x - y) * S + ax, (x + y) * S * 0.5 - z * S + ay];
}

/** 画一个长方体（中心相对锚点 c，轴向基 f/r，半长 hl/hw，z 范围），返回可见面信息 */
function box(pix: Pix, proj: Proj, cx: number, cy: number, f: [number, number], r: [number, number], hl: number, hw: number, z0: number, z1: number, color: PixColor, topColor: PixColor): void {
  const corners = (a: number, b: number, z: number): [number, number] => proj(cx + f[0] * a + r[0] * b, cy + f[1] * a + r[1] * b, z);
  // 顶面
  pix.fillPoly([...corners(-hl, -hw, z1), ...corners(hl, -hw, z1), ...corners(hl, hw, z1), ...corners(-hl, hw, z1)], topColor);
  // 侧面：法向朝向观察者的两个
  const faces: { n: [number, number]; pts: number[] }[] = [
    { n: f, pts: [...corners(hl, -hw, z0), ...corners(hl, hw, z0), ...corners(hl, hw, z1), ...corners(hl, -hw, z1)] },
    { n: [-f[0], -f[1]], pts: [...corners(-hl, -hw, z0), ...corners(-hl, hw, z0), ...corners(-hl, hw, z1), ...corners(-hl, -hw, z1)] },
    { n: r, pts: [...corners(-hl, hw, z0), ...corners(hl, hw, z0), ...corners(hl, hw, z1), ...corners(-hl, hw, z1)] },
    { n: [-r[0], -r[1]], pts: [...corners(-hl, -hw, z0), ...corners(hl, -hw, z0), ...corners(hl, -hw, z1), ...corners(-hl, -hw, z1)] },
  ];
  let best = -Infinity;
  for (const fc of faces) { const d = fc.n[0] * VIEW_X + fc.n[1] * VIEW_Y; if (d > 0 && d > best) best = d; }
  for (const fc of faces) {
    const d = fc.n[0] * VIEW_X + fc.n[1] * VIEW_Y;
    if (d <= 0.02) continue;
    pix.fillPoly(fc.pts, shade(color, d >= best - 1e-6 ? 0.9 : 0.72));
  }
}

// ---------------------------------------------------------------------------
// 车辆
// ---------------------------------------------------------------------------

const vehicleCache = new Map<string, Sprite>();

export function vehicleSprite(spec: VehicleSpec, colorIdx: number, heading: number, S: number): Sprite {
  const dirIdx = ((Math.round(heading / (Math.PI * 2) * DIRS) % DIRS) + DIRS) % DIRS;
  const key = `${spec.kind}|${colorIdx}|${dirIdx}|${S}`;
  let sp = vehicleCache.get(key);
  if (sp) return sp;
  const cc = PAL.carColors[(colorIdx - 1) % PAL.carColors.length];
  const base = colorIdx === 0 ? rgb(PAL.ego[0], PAL.ego[1], PAL.ego[2]) : rgb(cc[0], cc[1], cc[2]);
  sp = buildVehicleSprite(spec, base, (dirIdx / DIRS) * Math.PI * 2, S);
  vehicleCache.set(key, sp);
  return sp;
}

export function buildVehicleSprite(spec: VehicleSpec, base: PixColor, heading: number, S: number): Sprite {
  const f: [number, number] = [Math.cos(heading), Math.sin(heading)];
  const r: [number, number] = [-f[1], f[0]];
  const L = spec.len; const W = spec.wid;
  const isTruck = spec.kind === 'truck'; const isBus = spec.kind === 'bus'; const isVan = spec.kind === 'van';
  const hBody = isTruck || isBus ? 1.3 : isVan ? 1.1 : 0.85;
  const hTop = isBus ? 2.6 : isTruck ? 2.6 : isVan ? 1.9 : 1.42;
  // 先用大画布与临时锚点求包围盒，再裁剪
  const pad = 6;
  const estimate = Math.ceil((L + W) * S) + pad * 2 + Math.ceil(hTop * S);
  const pix = new Pix(estimate, estimate);
  const proj = makeProj(S, estimate / 2, estimate / 2 - 0.5);
  const top = shade(base, 1.14);
  const dark = shade(base, 0.86);
  const glass = rgb(PAL.glass[0], PAL.glass[1], PAL.glass[2]);
  const tire = rgb(PAL.tire[0], PAL.tire[1], PAL.tire[2]);
  // 车轮：小盒子，在轴向位置 a、横向 ±W/2 处
  const wheelR = isTruck || isBus ? 0.42 : 0.33;
  const axles = isBus ? [-L / 2 + 1.2, L / 2 - 1.6] : isTruck ? [-L / 2 + 1.0, L / 2 - 1.3] : [-L * 0.3, L * 0.3];
  for (const a of axles) for (const side of [-1, 1]) {
    const cx = f[0] * a + r[0] * side * (W / 2 - 0.08); const cy = f[1] * a + r[1] * side * (W / 2 - 0.08);
    box(pix, proj, cx, cy, f, r, wheelR * 0.7, 0.12, 0.02, wheelR * 2, tire, shade(tire, 1.2));
  }
  // 车身
  box(pix, proj, 0, 0, f, r, L / 2, W / 2, 0.28, hBody, base, top);
  // 驾驶室 / 货箱
  if (isTruck) {
    // 驾驶室在前部，货箱在后部
    box(pix, proj, f[0] * (L / 2 - 1.1), f[1] * (L / 2 - 1.1), f, r, 1.0, W / 2 - 0.08, hBody, hTop, base, top);
    box(pix, proj, -f[0] * 0.6, -f[1] * 0.6, f, r, L / 2 - 2.4, W / 2 - 0.05, hBody, hTop, shade(base, 1.05), shade(base, 1.18));
  } else if (isBus) {
    box(pix, proj, 0, 0, f, r, L / 2 - 0.05, W / 2 - 0.05, hBody, hTop, base, top);
  } else {
    const cabFront = L / 2 - (isVan ? 0.5 : 1.35);
    const cabLen = isVan ? L - 1.4 : L * 0.5;
    const cabCenter = cabFront - cabLen / 2;
    box(pix, proj, f[0] * cabCenter, f[1] * cabCenter, f, r, cabLen / 2, W / 2 - 0.22, hBody, hTop, dark, top);
  }
  // 车窗：用深色小面片贴在驾驶室顶面与侧面
  const winTop = (a0: number, a1: number, hw: number, z: number): void => {
    const pts = [...proj(f[0] * a0 - r[0] * hw, f[1] * a0 - r[1] * hw, z), ...proj(f[0] * a1 - r[0] * hw, f[1] * a1 - r[1] * hw, z), ...proj(f[0] * a1 + r[0] * hw, f[1] * a1 + r[1] * hw, z), ...proj(f[0] * a0 + r[0] * hw, f[1] * a0 + r[1] * hw, z)];
    pix.fillPoly(pts, glass);
  };
  const winSide = (a0: number, a1: number, side: number, hw: number, z0: number, z1: number): void => {
    const pts = [...proj(f[0] * a0 + r[0] * hw * side, f[1] * a0 + r[1] * hw * side, z0), ...proj(f[0] * a1 + r[0] * hw * side, f[1] * a1 + r[1] * hw * side, z0), ...proj(f[0] * a1 + r[0] * hw * side, f[1] * a1 + r[1] * hw * side, z1), ...proj(f[0] * a0 + r[0] * hw * side, f[1] * a0 + r[1] * hw * side, z1)];
    pix.fillPoly(pts, glass);
  };
  if (isTruck) {
    winTop(L / 2 - 1.7, L / 2 - 1.1, W / 2 - 0.35, hTop + 0.01);
    winSide(L / 2 - 1.9, L / 2 - 1.2, 1, W / 2 - 0.1, hBody + 0.3, hTop - 0.2);
    winSide(L / 2 - 1.9, L / 2 - 1.2, -1, W / 2 - 0.1, hBody + 0.3, hTop - 0.2);
  } else if (isBus) {
    // 一排侧窗
    for (let k = 0; k < 5; k++) {
      const a0 = -L / 2 + 0.8 + k * ((L - 2.2) / 5);
      winSide(a0, a0 + (L - 2.2) / 5 - 0.35, 1, W / 2 - 0.06, hBody + 0.45, hTop - 0.3);
      winSide(a0, a0 + (L - 2.2) / 5 - 0.35, -1, W / 2 - 0.06, hBody + 0.45, hTop - 0.3);
    }
    winTop(L / 2 - 1.0, L / 2 - 0.2, W / 2 - 0.3, hTop + 0.01);
  } else {
    const cabFront = L / 2 - (isVan ? 0.5 : 1.35);
    const cabLen = isVan ? L - 1.4 : L * 0.5;
    const cabBack = cabFront - cabLen;
    winTop(cabFront - 0.9, cabFront - 0.15, W / 2 - 0.36, hTop + 0.01);
    winTop(cabBack + 0.12, cabBack + 0.55, W / 2 - 0.4, hTop + 0.01);
    winSide(cabBack + 0.3, cabFront - 0.6, 1, W / 2 - 0.23, hBody + 0.22, hTop - 0.15);
    winSide(cabBack + 0.3, cabFront - 0.6, -1, W / 2 - 0.23, hBody + 0.22, hTop - 0.15);
  }
  return cropToSprite(pix, proj, estimate / 2, estimate / 2 - 0.5);
}

/** 根据非空像素裁剪精灵并换算锚点 */
function cropToSprite(pix: Pix, proj: Proj, ax: number, ay: number): Sprite {
  let x0 = pix.w; let y0 = pix.h; let x1 = -1; let y1 = -1;
  for (let y = 0; y < pix.h; y++) for (let x = 0; x < pix.w; x++) {
    if ((pix.data[y * pix.w + x] >>> 24) !== 0) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
  }
  if (x1 < 0) return { pix: new Pix(1, 1), ax: 0, ay: 0 };
  x0 -= 1; y0 -= 1; x1 += 1; y1 += 1;
  const out = new Pix(x1 - x0 + 1, y1 - y0 + 1);
  for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
    const v = pix.data[y * pix.w + x];
    out.data[(y - y0) * out.w + (x - x0)] = v;
  }
  // 锚点像素 = 原锚点像素向下取整；proj 输出的像素中心对齐到整数
  void proj;
  return { pix: out, ax: Math.round(ax) - x0, ay: Math.round(ay) - y0 };
}

// ---------------------------------------------------------------------------
// 建筑
// ---------------------------------------------------------------------------

const buildingCache = new Map<string, Sprite>();

export function buildingSprite(b: Building, S: number): Sprite {
  const key = `${b.x0}|${b.y0}|${b.x1}|${b.y1}|${b.h}|${b.style}|${b.seed}|${S}`;
  let sp = buildingCache.get(key);
  if (sp) return sp;
  sp = buildBuildingSprite(b, S);
  buildingCache.set(key, sp);
  return sp;
}

export function buildBuildingSprite(b: Building, S: number): Sprite {
  const w = b.x1 - b.x0; const d = b.y1 - b.y0; const H = b.h;
  const wc = PAL.walls[b.style % PAL.walls.length];
  const wall = rgb(wc[0], wc[1], wc[2]);
  const roof = rgb(PAL.roof[0], PAL.roof[1], PAL.roof[2]);
  const glassDark = rgb(PAL.window[0], PAL.window[1], PAL.window[2]);
  const glassLit = rgb(PAL.windowLit[0], PAL.windowLit[1], PAL.windowLit[2]);
  // 画布：锚点放在前角（x1,y1,0），向上留出高度余量
  const W = Math.ceil((w + d) * S) + 6; const Hpx = Math.ceil((w + d) * S * 0.5 + H * S) + 6;
  const pix = new Pix(W, Hpx);
  const ax = W / 2; const ay = Hpx - 3;
  const proj = makeProj(S, ax, ay);
  // 三个面（相对前角）
  const p = (dx: number, dy: number, z: number): [number, number] => proj(dx, dy, z);
  const quad = (...pts: [number, number][]): number[] => pts.flat();
  const top = quad(p(-w, -d, H), p(0, -d, H), p(0, 0, H), p(-w, 0, H));
  const faceX = quad(p(0, -d, 0), p(0, 0, 0), p(0, 0, H), p(0, -d, H));
  const faceY = quad(p(-w, 0, 0), p(0, 0, 0), p(0, 0, H), p(-w, 0, H));
  // 墙面阴影渐变（底部略暗）
  pix.fillPoly(faceX, shade(wall, 0.9));
  pix.fillPoly(faceY, shade(wall, 0.74));
  // 底部一圈略深（基座）
  pix.fillPoly(quad(p(0, -d, 0), p(0, 0, 0), p(0, 0, 0.5), p(0, -d, 0.5)), shade(wall, 0.8));
  pix.fillPoly(quad(p(-w, 0, 0), p(0, 0, 0), p(0, 0, 0.5), p(-w, 0, 0.5)), shade(wall, 0.66));
  // 屋顶
  pix.fillPoly(top, shade(roof, 1.08));
  pix.polyOutline(top, shade(roof, 0.8));
  // 窗户
  const floorH = 2.9;
  const winOn = (face: 'x' | 'y', u0: number, u1: number, z0: number, z1: number, lit: boolean): void => {
    let pts: number[];
    if (face === 'x') pts = [...p(0, -u1, z0), ...p(0, -u0, z0), ...p(0, -u0, z1), ...p(0, -u1, z1)];
    else pts = [...p(-u1, 0, z0), ...p(-u0, 0, z0), ...p(-u0, 0, z1), ...p(-u1, 0, z1)];
    pix.fillPoly(pts, lit ? glassLit : glassDark);
  };
  const cols = (len: number): number => Math.max(1, Math.floor((len - 1.2) / 2.3));
  for (let f = 0; f < b.floors; f++) {
    const z0 = f * floorH + 1.0; const z1 = Math.min(H - 0.4, f * floorH + 2.3);
    for (let k = 0; k < cols(d); k++) {
      const u0 = 0.7 + k * 2.3 + (d - cols(d) * 2.3 - 0.6) / 2; const u1 = u0 + 1.3;
      winOn('x', u0, u1, z0, z1, hash2(b.seed, k * 7 + f, 3) < 0.14);
    }
    for (let k = 0; k < cols(w); k++) {
      const u0 = 0.7 + k * 2.3 + (w - cols(w) * 2.3 - 0.6) / 2; const u1 = u0 + 1.3;
      winOn('y', u0, u1, z0, z1, hash2(b.seed, k * 11 + f, 5) < 0.14);
    }
  }
  // 底层门脸（+y 面）
  if (w > 6) {
    const doorU = w * 0.5 - 0.6;
    winOn('y', doorU, doorU + 1.2, 0, 2.2, true);
    winOn('y', 1.0, Math.min(w * 0.5 - 1.2, 4.2), 0.6, 2.4, hash2(b.seed, 1, 9) < 0.6);
    winOn('y', Math.max(doorU + 1.8, w - 4.2), w - 1.0, 0.6, 2.4, hash2(b.seed, 2, 9) < 0.6);
  }
  // 屋顶设备
  if (b.floors >= 2 && hash2(b.seed, 4, 4) < 0.7) {
    const ux = -w * (0.3 + hash2(b.seed, 5, 5) * 0.4); const uy = -d * (0.3 + hash2(b.seed, 6, 5) * 0.4);
    const s2 = 1.3;
    const base = [p(ux - s2, uy - s2, H), p(ux, uy - s2, H), p(ux, uy, H), p(ux - s2, uy, H)];
    const t2 = [p(ux - s2, uy - s2, H + 1.1), p(ux, uy - s2, H + 1.1), p(ux, uy, H + 1.1), p(ux - s2, uy, H + 1.1)];
    pix.fillPoly(quad(base[1], base[2], t2[2], t2[1]), shade(roof, 0.7));
    pix.fillPoly(quad(base[2], base[3], t2[3], t2[2]), shade(roof, 0.55));
    pix.fillPoly(quad(t2[0], t2[1], t2[2], t2[3]), shade(roof, 1.25));
  }
  return cropToSprite(pix, proj, ax, ay);
}

// ---------------------------------------------------------------------------
// 树木 / 路灯 / 信号灯
// ---------------------------------------------------------------------------

const treeCache = new Map<string, Sprite>();

export function treeSprite(variant: number, size: number, S: number): Sprite {
  const sz = Math.round(size * 4) / 4;
  const key = `${variant}|${sz}|${S}`;
  let sp = treeCache.get(key);
  if (sp) return sp;
  const R = 2.2 * sz * S;
  const conifer = variant >= 4;
  const W = Math.ceil(R * 2.6) + 4; const H = Math.ceil(R * (conifer ? 3.6 : 2.8)) + 6;
  const pix = new Pix(W, H);
  const cx = W / 2; const by = H - 2;
  const trunk = rgb(PAL.trunk[0], PAL.trunk[1], PAL.trunk[2]);
  const g = PAL.tree[variant % PAL.tree.length];
  const leaf = rgb(g[0], g[1], g[2]);
  const leafDark = shade(leaf, 0.78);
  const leafLight = rgb(PAL.treeLight[0], PAL.treeLight[1], PAL.treeLight[2]);
  // 树干
  pix.fillRect(Math.round(cx), Math.round(by - R * 0.9), 1 + (S > 3 ? 1 : 0), Math.round(R * 0.9) + 1, trunk);
  if (conifer) {
    const layers = 3;
    for (let i = 0; i < layers; i++) {
      const t = i / layers;
      const yTop = by - R * 1.0 - R * 2.4 * (1 - t) * 0.9;
      const yBot = by - R * 0.8 - R * 1.6 * (1 - t) * 0.9 + R * 0.9;
      const half = R * (0.55 + 0.55 * t);
      for (let y = Math.round(yTop); y <= Math.round(yBot); y++) {
        const f = (y - yTop) / Math.max(1, yBot - yTop);
        const hw = Math.round(half * f);
        pix.hline(Math.round(cx) - hw, Math.round(cx) + hw, y, leaf);
      }
      // 高光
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
    // 叶簇纹理
    for (let i = 0; i < 10; i++) {
      const a = hash2(variant, i, 1) * Math.PI * 2; const rr = hash2(variant, i, 2) * R * 0.9;
      pix.set(Math.round(cx + Math.cos(a) * rr * 1.2), Math.round(cy1 + Math.sin(a) * rr * 0.9), hash2(variant, i, 3) < 0.5 ? leafDark : leafLight);
    }
  }
  // 裁剪后锚点 = 树干底部中心
  sp = cropToSprite(pix, (x, y) => [x, y], cx, by);
  return sp;
}

const lampCache = new Map<string, Sprite>();

export function lampSprite(S: number): Sprite {
  const key = `lamp|${S}`;
  let sp = lampCache.get(key);
  if (sp) return sp;
  const h = Math.round(4.2 * S);
  const pix = new Pix(6, h + 4);
  const pole = rgb(PAL.lamp[0], PAL.lamp[1], PAL.lamp[2]);
  const light = rgb(PAL.lampLight[0], PAL.lampLight[1], PAL.lampLight[2]);
  pix.fillRect(3, 2, 1, h, pole);
  pix.fillRect(1, 2, 3, 2, shade(pole, 0.8));
  pix.fillRect(1, 3, 1, 1, light);
  pix.fillRect(0, 4, 3, 1, rgb(60, 62, 70));
  sp = { pix, ax: 3, ay: h + 2 };
  lampCache.set(key, sp);
  return sp;
}

const signalCache = new Map<string, Sprite>();

/** 信号灯：state 0 绿 / 1 黄 / 2 红 / -1 全灭 */
export function signalSprite(state: number, S: number): Sprite {
  const key = `sig|${state}|${S}`;
  let sp = signalCache.get(key);
  if (sp) return sp;
  const h = Math.round(4.6 * S);
  const headW = Math.max(3, Math.round(0.7 * S)); const headH = Math.max(5, Math.round(1.5 * S));
  const pix = new Pix(headW + 4, h + headH + 2);
  const pole = rgb(PAL.signal[0], PAL.signal[1], PAL.signal[2]);
  const off = rgb(PAL.lampOff[0], PAL.lampOff[1], PAL.lampOff[2]);
  const on = [rgb(PAL.greenOn[0], PAL.greenOn[1], PAL.greenOn[2]), rgb(PAL.yellowOn[0], PAL.yellowOn[1], PAL.yellowOn[2]), rgb(PAL.redOn[0], PAL.redOn[1], PAL.redOn[2])];
  const cx = 2 + (headW >> 1);
  pix.fillRect(cx, headH + 1, 1, h, pole);
  pix.fillRect(1, 0, headW + 2, headH + 1, shade(pole, 0.85));
  pix.fillRect(2, 1, headW, headH - 1, pole);
  const lampH = Math.max(1, Math.floor((headH - 2) / 3));
  for (let i = 0; i < 3; i++) {
    const order = 2 - i; // 0 红在上
    const c = state === order ? on[order] : off;
    pix.fillRect(2 + 1, 1 + 1 + i * lampH, headW - 2, lampH, c);
  }
  sp = { pix, ax: cx, ay: h + headH + 1 };
  signalCache.set(key, sp);
  return sp;
}

export function clearSpriteCaches(): void {
  vehicleCache.clear(); buildingCache.clear(); treeCache.clear(); lampCache.clear(); signalCache.clear();
}
