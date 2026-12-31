// 主车传感器模型：24 线激光雷达（车辆 / 静态物两个通道）+ 导航路径前瞻点 + 自车状态 + 信号灯。
// 全部归一化到 [-1, 1] 或 [0, 1]，组成 63 维观测向量。

import type { World, Path } from './world.ts';
import { pathPointAt } from './world.ts';
import { SPEED_LIMIT } from './citynn.ts';
import type { Vehicle } from './vehicle.ts';
import type { RouteInfo } from './npc/driver.ts';
import { clamp } from './math.ts';

export const RAYS = 24;
export const RANGE = 40;
export const LOOKAHEAD = [5, 10, 18] as const;
export const OBS_DIM = RAYS * 2 + 15 + 3 + 2; // 68

/** 射线与带朝向矩形（车辆）的最近交点距离；无交点返回 Infinity */
export function rayObb(ox: number, oy: number, dx: number, dy: number, v: Vehicle): number {
  // 变换到车辆坐标系（原点为车心，x 向前）
  const fx = Math.cos(v.heading); const fy = Math.sin(v.heading);
  const rx = -fy; const ry = fx;
  const lx = (ox - v.x) * fx + (oy - v.y) * fy;
  const ly = (ox - v.x) * rx + (oy - v.y) * ry;
  const ldx = dx * fx + dy * fy;
  const ldy = dx * rx + dy * ry;
  const hl = v.spec.len / 2; const hw = v.spec.wid / 2;
  let tmin = -Infinity; let tmax = Infinity;
  // x 轴
  if (Math.abs(ldx) < 1e-9) { if (lx < -hl || lx > hl) return Infinity; }
  else {
    let t1 = (-hl - lx) / ldx; let t2 = (hl - lx) / ldx;
    if (t1 > t2) { const t = t1; t1 = t2; t2 = t; }
    if (t1 > tmin) tmin = t1;
    if (t2 < tmax) tmax = t2;
  }
  // y 轴
  if (Math.abs(ldy) < 1e-9) { if (ly < -hw || ly > hw) return Infinity; }
  else {
    let t1 = (-hw - ly) / ldy; let t2 = (hw - ly) / ldy;
    if (t1 > t2) { const t = t1; t1 = t2; t2 = t; }
    if (t1 > tmin) tmin = t1;
    if (t2 < tmax) tmax = t2;
  }
  if (tmax < Math.max(tmin, 0)) return Infinity;
  return Math.max(tmin, 0);
}

export interface RayHit { dist: number; vehicle: boolean }

/** 单根射线的最近命中（静态物步进 0.5 m；车辆精确 slab 测试） */
export function castRay(world: World, ego: Vehicle, others: Vehicle[], ang: number, out: RayHit): RayHit {
  const dx = Math.cos(ang); const dy = Math.sin(ang);
  let dS = RANGE;
  for (let d = 0.5; d < RANGE; d += 0.5) {
    if (world.isSolid(ego.x + dx * d, ego.y + dy * d)) { dS = d; break; }
  }
  let dV = RANGE;
  for (let i = 0; i < others.length; i++) {
    const o = others[i];
    if (o === ego) continue;
    const ex = o.x - ego.x; const ey = o.y - ego.y;
    if (ex * ex + ey * ey > (RANGE + 6) * (RANGE + 6)) continue;
    const t = rayObb(ego.x, ego.y, dx, dy, o);
    if (t < dV) dV = t;
  }
  if (dV < dS) { out.dist = dV; out.vehicle = true; }
  else { out.dist = dS; out.vehicle = false; }
  return out;
}

const rayBuf: RayHit = { dist: 0, vehicle: false };
const pBuf = { x: 0, y: 0 };

/** 填充观测向量 */
export function observe(
  world: World, ego: Vehicle, others: Vehicle[], path: Path, info: RouteInfo,
  prevSteer: number, prevAccel: number, signal: number, out: Float32Array,
  hits?: Float32Array, ruleStop = -1, ruleYield = false, threatUrgency = 0, threatDist = 1,
): Float32Array {
  for (let i = 0; i < RAYS; i++) {
    const ang = ego.heading + (i / RAYS) * Math.PI * 2;
    const h = castRay(world, ego, others, ang, rayBuf);
    out[2 * i] = h.vehicle ? 1 - h.dist / RANGE : 0;
    out[2 * i + 1] = h.vehicle ? 0 : 1 - h.dist / RANGE;
    if (hits) { hits[2 * i] = h.dist; hits[2 * i + 1] = h.vehicle ? 1 : 0; }
  }
  const fx = Math.cos(ego.heading); const fy = Math.sin(ego.heading);
  const rx = -fy; const ry = fx;
  let k = RAYS * 2;
  for (let i = 0; i < LOOKAHEAD.length; i++) {
    const p = pathPointAt(path, info.s + LOOKAHEAD[i], pBuf);
    const dx = p.x - ego.x; const dy = p.y - ego.y;
    out[k++] = (dx * fx + dy * fy) / LOOKAHEAD[i];
    out[k++] = (dx * rx + dy * ry) / LOOKAHEAD[i];
  }
  out[k++] = ego.speed / 30;
  out[k++] = clamp(prevSteer / ego.spec.steerMax, -1, 1);
  out[k++] = clamp(prevAccel / 6, -1, 1);
  const hasJ = info.junction !== null && info.entry !== null && info.distToLine >= 0 && info.distToLine < RANGE && !info.inJunction;
  const prox = hasJ ? 1 - info.distToLine / RANGE : 0;
  out[k++] = hasJ && signal === 0 ? prox : 0;
  out[k++] = hasJ && signal === 1 ? prox : 0;
  out[k++] = hasJ && signal === 2 ? prox : 0;
  out[k++] = hasJ ? clamp(info.distToLine / RANGE, 0, 1) : 1;
  out[k++] = SPEED_LIMIT[info.cls] / 30;
  out[k++] = info.inJunction ? 1 : 0;
  // 规则层（交通规则 / 路权）给出的停车要求：需要停车 0/1、到停车点的距离、正在让行
  out[k++] = ruleStop >= 0 ? 1 : 0;
  out[k++] = ruleStop >= 0 ? clamp(ruleStop / RANGE, 0, 1) : 1;
  out[k++] = ruleYield ? 1 : 0;
  // 战争之城：前方弹着威胁（紧急度 0..1）与到弹着点的距离（沿路径）
  out[k++] = threatUrgency;
  out[k++] = threatDist;
  return out;
}

export const OBS_NAMES: string[] = (() => {
  const n: string[] = [];
  for (let i = 0; i < RAYS; i++) { n.push(`射线${i}车辆`); n.push(`射线${i}静态`); }
  n.push('路径5m前', '路径5m右', '路径10m前', '路径10m右', '路径18m前', '路径18m右');
  n.push('车速', '上次转向', '上次加减速', '绿灯', '黄灯', '红灯', '路口距离', '限速', '在路口内');
  n.push('规则需停车', '规则停车距离', '规则让行', '弹着威胁', '弹着距离');
  return n;
})();
