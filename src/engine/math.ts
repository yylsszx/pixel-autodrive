// 基础数学：全部用平面对象 {x, y}，避免热路径里的分配。

export const TAU = Math.PI * 2;
export const HALF_PI = Math.PI / 2;

export interface Vec2 {
  x: number;
  y: number;
}

export function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

export function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

export function smoothstep(t: number): number {
  const c = clamp(t, 0, 1);
  return c * c * (3 - 2 * c);
}

/** 把角度规范到 (-π, π] */
export function wrapAngle(a: number): number {
  a = (a + Math.PI) % TAU;
  if (a < 0) a += TAU;
  return a - Math.PI;
}

/** 从 a 转到 b 的最短有符号角度 */
export function angleDiff(a: number, b: number): number {
  return wrapAngle(b - a);
}

export function dot(ax: number, ay: number, bx: number, by: number): number {
  return ax * bx + ay * by;
}

/** z 分量的叉积（屏幕坐标系 y 向下：结果 < 0 表示 b 在 a 的左侧） */
export function cross(ax: number, ay: number, bx: number, by: number): number {
  return ax * by - ay * bx;
}

export function len(x: number, y: number): number {
  return Math.sqrt(x * x + y * y);
}

export function dist(ax: number, ay: number, bx: number, by: number): number {
  return Math.sqrt((ax - bx) * (ax - bx) + (ay - by) * (ay - by));
}

/** 有符号夹角 a→b（y 向下坐标系） */
export function signedAngle(ax: number, ay: number, bx: number, by: number): number {
  return Math.atan2(cross(ax, ay, bx, by), dot(ax, ay, bx, by));
}

export function normalize(x: number, y: number, out: Vec2): Vec2 {
  const l = Math.sqrt(x * x + y * y);
  if (l < 1e-9) {
    out.x = 1;
    out.y = 0;
  } else {
    out.x = x / l;
    out.y = y / l;
  }
  return out;
}

export function cubicBezier(
  x0: number, y0: number, x1: number, y1: number, x2: number, y2: number, x3: number, y3: number, t: number, out: Vec2,
): Vec2 {
  const mt = 1 - t;
  const a = mt * mt * mt;
  const b = 3 * mt * mt * t;
  const c = 3 * mt * t * t;
  const d = t * t * t;
  out.x = a * x0 + b * x1 + c * x2 + d * x3;
  out.y = a * y0 + b * y1 + c * y2 + d * y3;
  return out;
}

/**
 * 两棵 OBB（带朝向的矩形）的分离轴测试。
 * 返回 null 表示不相交；否则返回 {nx, ny, depth}：把 B 推离 A 的最小平移向量方向与深度。
 */
export interface ObbCorners {
  // 四个角按顺序：前左、前右、后右、后左
  ax: number; ay: number; bx: number; by: number; cx: number; cy: number; dx: number; dy: number;
}

export function obbOverlap(
  A: ObbCorners, B: ObbCorners, out: { nx: number; ny: number; depth: number },
): boolean {
  // 四条边法线（两个盒子各两条，因为矩形对边平行）
  const edges = [
    B.bx - B.ax, B.by - B.ay,
    B.dx - B.ax, B.dy - B.ay,
    A.bx - A.ax, A.by - A.ay,
    A.dx - A.ax, A.dy - A.ay,
  ];
  let best = Infinity;
  let bnx = 0;
  let bny = 0;
  const Ac = [A.ax, A.ay, A.bx, A.by, A.cx, A.cy, A.dx, A.dy];
  const Bc = [B.ax, B.ay, B.bx, B.by, B.cx, B.cy, B.dx, B.dy];
  for (let e = 0; e < 8; e += 2) {
    const ex = edges[e];
    const ey = edges[e + 1];
    const nx = -ey;
    const ny = ex;
    let amin = Infinity; let amax = -Infinity;
    for (let i = 0; i < 8; i += 2) {
      const p = Ac[i] * nx + Ac[i + 1] * ny;
      if (p < amin) amin = p;
      if (p > amax) amax = p;
    }
    let bmin = Infinity; let bmax = -Infinity;
    for (let i = 0; i < 8; i += 2) {
      const p = Bc[i] * nx + Bc[i + 1] * ny;
      if (p < bmin) bmin = p;
      if (p > bmax) bmax = p;
    }
    const overlap = Math.min(amax, bmax) - Math.max(amin, bmin);
    if (overlap <= 0) return false;
    if (overlap < best) {
      best = overlap;
      bnx = nx;
      bny = ny;
    }
  }
  // 把法线规范成从 A 指向 B
  const acx = (A.ax + A.cx) / 2;
  const acy = (A.ay + A.cy) / 2;
  const bcx = (B.ax + B.cx) / 2;
  const bcy = (B.ay + B.cy) / 2;
  const nl = Math.sqrt(bnx * bnx + bny * bny) || 1;
  bnx /= nl;
  bny /= nl;
  if ((bcx - acx) * bnx + (bcy - acy) * bny < 0) {
    bnx = -bnx;
    bny = -bny;
  }
  out.nx = bnx;
  out.ny = bny;
  out.depth = best;
  return true;
}
