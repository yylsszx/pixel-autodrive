// 华为 ADS 3.0 风格的分层端到端全栈（蒸馏成浏览器可跑的小网络）：
//   GOD 大网（感知）  ：原始传感器（激光雷达 + 前视摄像头 + 导航）→ 前方占用栅格（静态物 / 车辆两个通道）、
//                       道路结构（前方车道中心线逐站横向偏移、车道是否到头、停车线距离）、红绿灯状态、车流信息。
//                       标签由仿真世界"自动标注"（对应华为云端 4D 重建自动标注）。
//   PDP（预决策规划）  ：GOD 的输出 + 自车状态 + 导航 → 直接输出轨迹点序列（8 个时间站点的前向方向 + 允许车速），
//                       用行为克隆 / DAgger 从规则教师蒸馏，再用进化策略微调。
//   本能安全网络       ：50 Hz 反应式避让 + 基于占用栅格的前向安全车速，确定性兜底。
// 本文件只定义网络尺寸、传感器 / 标签的构造、前向与底层运动控制；训练在 src/train/stack.ts。
import { Mlp, type HiddenAct, type OutAct, type ForwardCache } from '../nn.ts';
import type { Rng } from '../rng.ts';
import type { World, Path, CenterHit } from '../world.ts';
import { pathPointAt } from '../world.ts';
import { castRay, rayObb, type RayHit } from '../sensors.ts';
import { HALF_WIDTH, SPEED_LIMIT } from '../citynn.ts';
import type { Vehicle } from '../vehicle.ts';
import type { Detected } from './perceive.ts';
import { clamp } from '../math.ts';

export const GOD_CFG = {
  rays: 64,            // 激光雷达线数（360°）
  range: 45,           // 激光雷达 / 摄像头量程（m）
  camCols: 24,         // 前视摄像头：方位列数
  camFov: 1.0,         // 前视摄像头半视场角（rad，约 ±57°）
  gridCols: 16,        // 占用栅格：横向 16 格 × 3 m = ±24 m
  gridRows: 16,        // 纵向 16 行 × 3 m = 0 … 48 m
  cell: 3,
  laneN: 12,           // 道路结构：前方每 4 m 一站，共 48 m
  laneStep: 4,
  laneScale: 12,       // 横向偏移归一化尺度（m）
} as const;

/** PDP 轨迹站点：前方弧长（m），共 8 站 */
export const PDP_STATIONS = [3, 6, 10, 15, 21, 28, 36, 45] as const;
export const PDP_VMAX = 30;

/** GOD 输入：激光雷达（每线 车辆/静态 距离 + 两类命中点的直角坐标，即点云）+ 摄像头（每列 静态/车辆/中心线/边线 距离 + 中心线/边线 命中点直角坐标）+ 自车 3 + 导航 3 + 红绿灯识别 4 */
export const GOD_IN = GOD_CFG.rays * 4 + GOD_CFG.camCols * 8 + 3 + 3 + 4;   // 458
export const GOD_OCC = GOD_CFG.gridCols * GOD_CFG.gridRows;          // 256
export const GOD_OUT = GOD_CFG.gridCols * GOD_CFG.gridRows * 2 + GOD_CFG.laneN + 1 + 1 + 1 + 3 + 2; // 532
/** GOD 大网最后一层隐层宽度：PDP 除 GOD 的输出外还直接吸收这层高维特征（感知到规划的信息无损传递） */
export const GOD_HID = 320;
export const PDP_IN = GOD_OUT + GOD_HID + 3 + 3 + 2;   // GOD 输出 + GOD 隐层特征 + 自车 3 + 导航 3 + 弹着预警 2（战争之城）
export const PDP_OUT = PDP_STATIONS.length * 3;

// GOD 输出布局
// 输出布局：先二分类通道（占用 / 车道到头 / 在路口 / 红绿灯），再回归通道（道路结构 / 停车线 / 车流）
export const GOD_OFF = {
  occStatic: 0,
  occVehicle: GOD_OCC,
  laneEnd: GOD_OCC * 2,
  inJunction: GOD_OCC * 2 + 1,
  light: GOD_OCC * 2 + 2,                      // 无 / 绿 / 黄 / 红（4 维 one-hot）
  road: GOD_OCC * 2 + 6,                       // 道路结构：前方车道 / 参考通道在各站的横向偏移（右正，m / laneScale），裁剪 ±1
  stopLine: GOD_OCC * 2 + 6 + GOD_CFG.laneN,   // 到停车线距离 / 48，无路口为 1
  flow: GOD_OCC * 2 + 6 + GOD_CFG.laneN + 1,   // 前方车流平均速度 / 30、车辆数 / 4
} as const;
/** 二分类 / 回归通道数 */
export const GOD_NBIN = GOD_OCC * 2 + 2 + 4;
export const GOD_NREG = GOD_OUT - GOD_NBIN;

export interface AvStack { god: Mlp; pdp: Mlp; }

export function newGod(rng: Rng): Mlp {
  // 线性输出：占用 / 红绿灯通道在损失里按 sigmoid 处理（推理时再过 sigmoid）
  return Mlp.random([GOD_IN, GOD_HID, GOD_HID, GOD_OUT], rng, 'relu' as HiddenAct, 'linear' as OutAct);
}

export function newPdp(rng: Rng): Mlp {
  return Mlp.random([PDP_IN, 256, 128, PDP_OUT], rng, 'tanh' as HiddenAct, 'tanh' as OutAct);
}

// ---------------------------------------------------------------------------
// 原始传感器（只用车辆自身测量，不含任何全局信息）
// ---------------------------------------------------------------------------

const rayBuf: RayHit = { dist: 0, vehicle: false };
const centerBuf: CenterHit = { x: 0, y: 0, tx: 0, ty: 0, lateral: 0, cls: 0, lineIdx: 0, vtxIdx: 0 };

/** 把 GOD 的原始输入向量填好：[激光雷达 (车辆距离, 静态距离, 车辆命中点 x, 静态命中点 y) × rays] [摄像头 (静态, 车辆, 中心线, 边线 距离, 中心线命中点 x/y, 边线命中点 x/y) × cols] [自车 3] [导航 3] [红绿灯识别 4]
 *  命中点直角坐标以自车为原点（前向 / 右向，/ 量程），等价于激光雷达点云——占用栅格因此是输入的近似线性可分函数，不必让网络从极坐标里学三角函数
 *  light：前方信号灯（摄像头识别结果）——到停车线的距离（1 − d/48，不可见为 0）与识别到的颜色（绿 / 黄 / 红 one-hot，不可见全 0）
 *  返回前校验写入维度等于 GOD_IN。 */
export function godSensors(world: World, ego: Vehicle, vehicles: Vehicle[], goal: { x: number; y: number } | null, prevSteer: number, prevAccel: number, light: { dist: number; signal: number } | null, out: Float32Array): Float32Array {
  const R = GOD_CFG.range;
  let k = 0;
  for (let i = 0; i < GOD_CFG.rays; i++) {
    const ang = ego.heading + (i / GOD_CFG.rays) * Math.PI * 2;
    const h = castRay(world, ego, vehicles, ang, rayBuf);
    out[k++] = h.vehicle ? 1 - h.dist / R : 0;
    out[k++] = h.vehicle ? 0 : 1 - h.dist / R;
    const rel = ang - ego.heading;
    out[k++] = h.dist < R ? h.dist * Math.cos(rel) / R : 0;
    out[k++] = h.dist < R ? h.dist * Math.sin(rel) / R : 0;
  }
  // 前视摄像头：每个方位列沿视线步进 1 m，记录最近的静态物、车辆、中心虚线、边线距离（归一化为 1 − d/R）
  for (let c = 0; c < GOD_CFG.camCols; c++) {
    const a = ego.heading + ((c + 0.5) / GOD_CFG.camCols * 2 - 1) * GOD_CFG.camFov;
    const dx = Math.cos(a); const dy = Math.sin(a);
    let dStatic = 0; let dCenter = 0; let dEdge = 0;
    for (let d = 1; d <= R; d += 1) {
      const px = ego.x + dx * d; const py = ego.y + dy * d;
      if (!dStatic && world.isSolid(px, py)) dStatic = d;
      if ((!dCenter || !dEdge) && world.nearestCenterline(px, py, centerBuf, a)) {
        const lat = Math.abs(centerBuf.lateral);
        if (!dCenter && lat < 0.3) dCenter = d;
        if (!dEdge && Math.abs(lat - (HALF_WIDTH[centerBuf.cls] - 0.3)) < 0.3) dEdge = d;
      }
      if (dStatic && dCenter && dEdge) break;
    }
    // 命中点的直角坐标（列方向相对自车航向的夹角 = a − heading）
    const rel = a - ego.heading; const cx = Math.cos(rel); const sx = Math.sin(rel);
    let dVeh = 0;
    for (const o of vehicles) { if (o === ego) continue; const t = rayObb(ego.x, ego.y, dx, dy, o); if (t < R && (!dVeh || t < dVeh)) dVeh = t; }
    out[k++] = dStatic ? 1 - dStatic / R : 0;
    out[k++] = dVeh ? 1 - dVeh / R : 0;
    out[k++] = dCenter ? 1 - dCenter / R : 0;
    out[k++] = dEdge ? 1 - dEdge / R : 0;
    out[k++] = dCenter ? dCenter * cx / R : 0;
    out[k++] = dCenter ? dCenter * sx / R : 0;
    out[k++] = dEdge ? dEdge * cx / R : 0;
    out[k++] = dEdge ? dEdge * sx / R : 0;
  }
  out[k++] = ego.speed / 30;
  out[k++] = clamp(prevSteer / ego.spec.steerMax, -1, 1);
  out[k++] = clamp(prevAccel / 6, -1, 1);
  // 导航：目标点（战争之城检查站）相对方向、道路等级限速（地图 / 导航信息）
  navFeatures(ego, goal, SPEED_LIMIT[world.classAt(ego.x, ego.y)] / 30, navBuf);
  out[k++] = navBuf[0]; out[k++] = navBuf[1]; out[k++] = navBuf[2];
  // 红绿灯识别：只在信号路口停车线前方 48 m 内可见
  out[k++] = light && light.signal >= 0 ? clamp(1 - light.dist / 48, 0, 1) : 0;
  out[k++] = light && light.signal === 0 ? 1 : 0;
  out[k++] = light && light.signal === 1 ? 1 : 0;
  out[k++] = light && light.signal === 2 ? 1 : 0;
  // 布局守卫：写入维度必须与 GOD_IN 一致（Float32Array 越界写入会被静默丢弃，曾导致自车 / 导航 / 红绿灯输入缺失）
  if (k !== out.length || k !== GOD_IN) throw new Error(`GOD 输入布局不一致：写入 ${k} 维，应为 ${GOD_IN} 维`);
  return out;
}
const navBuf = new Float32Array(3);

const pBuf = { x: 0, y: 0 };

/**
 * GOD 的"自动标注"标签（来自仿真世界）：占用栅格、前方车道中心线、车道到头、停车线距离、是否在路口、红绿灯、车流。
 * lane 为教师感知到的车道参考线（世界真值的局部可见版本）。
 */
/** road：教师当前的参考通道（车道内为感知车道线，路口内为规划路径），sMe 为车辆在该通道上的当前弧长 */
export function godLabels(world: World, ego: Vehicle, vehicles: Vehicle[], road: Path, sMe: number, laneEnds: boolean, distToLine: number, inJunction: boolean, signal: number, out: Float32Array): Float32Array {
  out.fill(0);
  const fx = Math.cos(ego.heading); const fy = Math.sin(ego.heading);
  const C = GOD_CFG.cell; const cols = GOD_CFG.gridCols; const rows = GOD_CFG.gridRows;
  // 占用栅格：静态物——每格取 3×3 个采样点，任一点被占据即算；车辆——格子中心落在车辆外接矩形（外扩半格）内即算
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const sMid = (r + 0.5) * C; const lMid = (c + 0.5 - cols / 2) * C;
      for (let q = 0; q < 9; q++) {
        const s = sMid + ((q % 3) - 1) * C * 0.3; const l = lMid + (Math.floor(q / 3) - 1) * C * 0.3;
        if (world.isSolid(ego.x + fx * s - fy * l, ego.y + fy * s + fx * l)) { out[GOD_OFF.occStatic + r * cols + c] = 1; break; }
      }
    }
  }
  for (const o of vehicles) {
    if (o === ego) continue;
    const ds = (o.x - ego.x) * fx + (o.y - ego.y) * fy; const dl = (o.x - ego.x) * -fy + (o.y - ego.y) * fx;
    if (ds < -10 || ds > rows * C + 6 || Math.abs(dl) > cols * C / 2 + 6) continue;
    const r0 = Math.max(0, Math.floor((ds - o.spec.len / 2 - 1.5) / C)); const r1 = Math.min(rows - 1, Math.floor((ds + o.spec.len / 2 + 1.5) / C));
    const c0 = Math.max(0, Math.floor((dl - o.spec.wid / 2 - 1.5 + cols * C / 2) / C)); const c1 = Math.min(cols - 1, Math.floor((dl + o.spec.wid / 2 + 1.5 + cols * C / 2) / C));
    for (let r = r0; r <= r1; r++) for (let c = c0; c <= c1; c++) {
      const s = (r + 0.5) * C; const l = (c + 0.5 - cols / 2) * C;
      if (Math.abs(s - ds) < o.spec.len / 2 + C / 2 && Math.abs(l - dl) < o.spec.wid / 2 + C / 2) { out[GOD_OFF.occVehicle + r * cols + c] = 1; out[GOD_OFF.occStatic + r * cols + c] = 0; }
    }
  }
  // 道路结构：参考通道在各站的横向偏移（右正），通道不够长时沿末端切线延伸
  for (let i = 0; i < GOD_CFG.laneN; i++) {
    const s = sMe + (i + 1) * GOD_CFG.laneStep;
    const p = pathPointAt(road, Math.min(s, road.total), pBuf);
    let x = p.x; let y = p.y;
    if (road.total < s && road.xs.length >= 2) {
      const n = road.xs.length; const tx = road.xs[n - 1] - road.xs[n - 2]; const ty = road.ys[n - 1] - road.ys[n - 2]; const tl = Math.hypot(tx, ty) || 1;
      x += tx / tl * (s - road.total); y += ty / tl * (s - road.total);
    }
    const dx = x - ego.x; const dy = y - ego.y;
    out[GOD_OFF.road + i] = clamp(((-dx * fy + dy * fx)) / GOD_CFG.laneScale, -1, 1);
  }
  out[GOD_OFF.laneEnd] = laneEnds ? 1 : 0;
  out[GOD_OFF.stopLine] = distToLine >= 0 ? clamp(distToLine / 48, 0, 1) : 1;
  out[GOD_OFF.inJunction] = inJunction ? 1 : 0;
  out[GOD_OFF.light + (signal >= 0 && signal <= 2 ? signal + 1 : 0)] = 1;
  // 车流：前方 30 m、横向 ±5 m 内车辆的平均速度与数量
  let vs = 0; let n = 0;
  for (const o of vehicles) {
    if (o === ego) continue;
    const s = (o.x - ego.x) * fx + (o.y - ego.y) * fy; const l = (o.x - ego.x) * -fy + (o.y - ego.y) * fx;
    if (s > 0 && s < 30 && Math.abs(l) < 5) { vs += o.speed; n++; }
  }
  out[GOD_OFF.flow] = n ? vs / n / 30 : 1;
  out[GOD_OFF.flow + 1] = Math.min(1, n / 4);
  return out;
}

/** GOD 前向：线性输出 → 概率（占用 / 红绿灯过 sigmoid），其余通道裁剪到合理范围 */
const godCache: ForwardCache = { a: [] };

export function godForward(god: Mlp, godIn: Float32Array, out: Float32Array, hid?: Float32Array): Float32Array {
  godCache.a.length = 0;
  const y = god.forward(godIn, out, hid ? godCache : undefined);
  if (hid) hid.set(godCache.a[godCache.a.length - 2].subarray(0, GOD_HID));
  for (let i = 0; i < GOD_OCC * 2; i++) y[i] = 1 / (1 + Math.exp(-y[i]));
  for (let i = 0; i < GOD_CFG.laneN; i++) y[GOD_OFF.road + i] = clamp(y[GOD_OFF.road + i], -1, 1);
  y[GOD_OFF.laneEnd] = clamp(y[GOD_OFF.laneEnd], 0, 1);
  y[GOD_OFF.stopLine] = clamp(y[GOD_OFF.stopLine], 0, 1);
  y[GOD_OFF.inJunction] = clamp(y[GOD_OFF.inJunction], 0, 1);
  // 红绿灯：摄像头识别很可靠，把 4 个概率锐化为近似 one-hot（argmax 0.92，其余 0.0267），避免下游对"软"概率反应迟缓
  {
    let am = 0;
    for (let i = 1; i < 4; i++) if (y[GOD_OFF.light + i] > y[GOD_OFF.light + am]) am = i;
    for (let i = 0; i < 4; i++) y[GOD_OFF.light + i] = i === am ? 0.92 : 0.8 / 3;
  }
  y[GOD_OFF.flow] = clamp(y[GOD_OFF.flow], 0, 1);
  y[GOD_OFF.flow + 1] = clamp(y[GOD_OFF.flow + 1], 0, 1);
  return y;
}

/** PDP 输入：GOD 输出（概率）+ 自车状态 + 导航 */
/** 导航特征：目标点相对方向（前向、右向）与当前道路等级限速 */
export function navFeatures(ego: Vehicle, goal: { x: number; y: number } | null, speedLimitNorm: number, out: Float32Array): void {
  const fx = Math.cos(ego.heading); const fy = Math.sin(ego.heading);
  if (goal) { const d = Math.hypot(goal.x - ego.x, goal.y - ego.y) || 1; out[0] = ((goal.x - ego.x) * fx + (goal.y - ego.y) * fy) / d; out[1] = ((goal.x - ego.x) * -fy + (goal.y - ego.y) * fx) / d; }
  else { out[0] = 0; out[1] = 0; }
  out[2] = speedLimitNorm;
}

export function pdpInput(godOut: Float32Array, godHid: Float32Array, egoSpeedNorm: number, prevSteer: number, prevAccel: number, nav: Float32Array, threatUrgency: number, threatDist: number, out: Float32Array): Float32Array {
  out.set(godOut.subarray(0, GOD_OUT));
  out.set(godHid.subarray(0, GOD_HID), GOD_OUT);
  let k = GOD_OUT + GOD_HID;
  out[k++] = egoSpeedNorm; out[k++] = prevSteer; out[k++] = prevAccel;
  out[k++] = nav[0]; out[k++] = nav[1]; out[k++] = nav[2];
  out[k++] = threatUrgency; out[k++] = threatDist;
  return out;
}

// ---------------------------------------------------------------------------
// PDP 轨迹 → 运动控制（纯追踪横向 + 速度剖面跟踪纵向）
// ---------------------------------------------------------------------------

export interface TrajPoint { x: number; y: number; v: number; s: number }

/** 把 PDP 输出解码为世界坐标下的轨迹点序列（写入复用数组） */
export function decodeTrajectory(y: ArrayLike<number>, ego: Vehicle, pts: TrajPoint[]): TrajPoint[] {
  const fx = Math.cos(ego.heading); const fy = Math.sin(ego.heading);
  for (let k = 0; k < PDP_STATIONS.length; k++) {
    let dx = y[3 * k]; let dy = y[3 * k + 1];
    const n = Math.hypot(dx, dy);
    if (n < 0.2) { dx = 1; dy = 0; } else { dx /= n; dy /= n; }
    const s = PDP_STATIONS[k];
    const p = pts[k] ?? (pts[k] = { x: 0, y: 0, v: 0, s: 0 });
    p.x = ego.x + (dx * fx - dy * fy) * s;
    p.y = ego.y + (dx * fy + dy * fx) * s;
    p.v = clamp((y[3 * k + 2] + 1) * 0.5 * PDP_VMAX, 0, PDP_VMAX);
    p.s = s;
  }
  return pts;
}

const tgtBuf = { x: 0, y: 0 };

/** 教师在当前状态下给出的轨迹标签：参考路径在各站的前向方向 + 各站允许车速（目标速度、停车剖面、前车限制三者取最小） */
export function teacherTrajectory(ego: Vehicle, path: Path, sMe: number, vTarget: number, stopGap: number, leadGap: number, leadSpeed: number, bComfort: number, out: Float32Array): Float32Array {
  const fx = Math.cos(ego.heading); const fy = Math.sin(ego.heading);
  for (let k = 0; k < PDP_STATIONS.length; k++) {
    const s = PDP_STATIONS[k];
    const p = pathPointAt(path, Math.min(sMe + s, path.total), tgtBuf);
    let x = p.x; let y = p.y;
    if (path.total < sMe + s && path.xs.length >= 2) {
      const n = path.xs.length; const tx = path.xs[n - 1] - path.xs[n - 2]; const ty = path.ys[n - 1] - path.ys[n - 2]; const tl = Math.hypot(tx, ty) || 1;
      x += tx / tl * (sMe + s - path.total); y += ty / tl * (sMe + s - path.total);
    }
    const dx = x - ego.x; const dy = y - ego.y; const dist = Math.hypot(dx, dy) || 1;
    const lx = (dx * fx + dy * fy) / dist; const ly = (-dx * fy + dy * fx) / dist;
    let v = vTarget;
    if (stopGap >= 0) v = Math.min(v, Math.sqrt(2 * bComfort * Math.max(stopGap - s, 0)));
    if (leadGap < Infinity) v = Math.min(v, leadSpeed + Math.sqrt(2 * bComfort * Math.max(leadGap - s, 0)));
    out[3 * k] = clamp(lx, -1, 1); out[3 * k + 1] = clamp(ly, -1, 1); out[3 * k + 2] = clamp(v / PDP_VMAX * 2 - 1, -1, 1);
  }
  return out;
}

/** 底层运动控制：跟踪 PDP 轨迹 → {steer（目标前轮转角）, accel（期望加速度）} */
export function trackTrajectory(ego: Vehicle, pts: TrajPoint[], out: { steer: number; accel: number }): { steer: number; accel: number } {
  const fx = Math.cos(ego.heading); const fy = Math.sin(ego.heading);
  // 横向：纯追踪，前视点取轨迹上弧长 Ld 处（站点间线性插值）
  const Ld = clamp(3.5 + 0.75 * ego.speed, 3.5, 12);
  let tx: number; let ty: number;
  if (Ld <= pts[0].s) { tx = pts[0].x; ty = pts[0].y; }
  else {
    tx = pts[pts.length - 1].x; ty = pts[pts.length - 1].y;
    for (let k = 1; k < pts.length; k++) {
      if (pts[k].s >= Ld) {
        const a = pts[k - 1]; const b = pts[k]; const t = (Ld - a.s) / Math.max(1e-6, b.s - a.s);
        tx = a.x + (b.x - a.x) * t; ty = a.y + (b.y - a.y) * t; break;
      }
    }
  }
  const alpha = Math.atan2(-(tx - ego.x) * fy + (ty - ego.y) * fx, (tx - ego.x) * fx + (ty - ego.y) * fy);
  const steer = clamp(Math.atan2(2 * ego.spec.wheelbase * Math.sin(alpha), Ld), -ego.spec.steerMax, ego.spec.steerMax);
  // 纵向：各站允许车速反推现在的允许车速（匀减速关系），取最小；再 P 控制
  const b = ego.spec.bmax * 0.6;
  let vAllow = pts[0].v;
  for (let k = 1; k < pts.length; k++) vAllow = Math.min(vAllow, Math.sqrt(pts[k].v * pts[k].v + 2 * b * (pts[k].s - pts[0].s)));
  // 对称 P 控制（增益 2.0）：PDP 输出的速度码有 ±1.5 m/s 量级的回归噪声，带固定减速偏置的映射会把噪声放大成逐帧的制动 / 加速抖动
  const accel = clamp(2.0 * (vAllow - ego.speed), -ego.spec.bmax * 0.85, ego.spec.amax);
  out.steer = steer; out.accel = accel;
  return out;
}

// ---------------------------------------------------------------------------
// 本能安全网络：50 Hz 确定性兜底。静态 = min(占用格版, 射线版)，车辆 = 反应层跟踪对象
// ---------------------------------------------------------------------------

/** 占用格版静态安全车速：前方本车道（±1.8 m + 半车宽）内最近的静态占用格 → 允许车速。
 *  3 m 格粒度自带宽裕量——贴着并行墙行驶时格子先被点亮（车速被压到很低），是防侧向刮蹭的主力；
 *  代价是墙面实际还隔 1–2 m 时也会早停（车辆格融合修复后实测不再造成卡死回合）。 */
export function cellStaticSpeed(godOut: Float32Array, ego: Vehicle): number {
  const cols = GOD_CFG.gridCols; const C = GOD_CFG.cell;
  const b = ego.spec.bmax * 0.7;
  for (let r = 0; r < GOD_CFG.gridRows; r++) {
    const s = (r + 0.5) * C;
    let hit = false;
    for (let c = 0; c < cols; c++) {
      const l = (c + 0.5 - cols / 2) * C;
      if (Math.abs(l) > 1.8 + ego.spec.wid / 2) continue;
      if (godOut[GOD_OFF.occStatic + r * cols + c] > 0.6) { hit = true; break; }
    }
    if (hit) { const gap = s - C / 2 - ego.spec.len / 2; return Math.sqrt(2 * b * Math.max(gap - 1.5, 0)); }
  }
  return Infinity;
}

/** 射线版静态安全车速：前方本车道内最近的静态命中点 → 允许车速；无命中返回 Infinity。
 *  直接用原始传感器（激光雷达 64 线 + 前视摄像头各列）的命中点，不经过 GOD 的占用栅格——
 *  占用格在路口转弯时有秒级感知滞后（撞墙发生在墙"刚刚"出现在栅格里的时刻），命中点零延迟，补上这个洞。 */
export function lidarStaticSpeed(godIn: Float32Array, ego: Vehicle): number {
  const R = GOD_CFG.range;
  const halfLane = 1.8 + ego.spec.wid / 2;
  const b = ego.spec.bmax * 0.7;
  let vSafe = Infinity;
  const consider = (px: number, py: number): void => {
    if (px <= 0.5 || px > R || Math.abs(py) > halfLane) return;
    const gap = px - ego.spec.len / 2;
    const v = Math.sqrt(2 * b * Math.max(gap - 1.2, 0));
    if (v < vSafe) vSafe = v;
  };
  for (let i = 0; i < GOD_CFG.rays; i++) {
    const b4 = 4 * i;
    if (godIn[b4 + 1] > 0.02 && (godIn[b4 + 2] !== 0 || godIn[b4 + 3] !== 0)) consider(godIn[b4 + 2] * R, godIn[b4 + 3] * R);
  }
  const camBase = GOD_CFG.rays * 4;
  for (let c = 0; c < GOD_CFG.camCols; c++) {
    const b8 = camBase + 8 * c;
    if (godIn[b8] > 0.02) {
      const d = R * (1 - godIn[b8]);
      const rel = ((c + 0.5) / GOD_CFG.camCols * 2 - 1) * GOD_CFG.camFov;
      consider(d * Math.cos(rel), d * Math.sin(rel));
    }
  }
  return vSafe;
}

/** 本能层静态安全车速 = min(占用格宽裕量版, 射线零延迟版) */
export function instinctSpeed(godIn: Float32Array, godOut: Float32Array, ego: Vehicle): number {
  return Math.min(cellStaticSpeed(godOut, ego), lidarStaticSpeed(godIn, ego));
}

/** 车辆占用融合：GOD 预测的车辆格只有在自车感知（激光雷达 / 视野内被跟踪的对象）证实时才保留，
 *  否则压到 0.12 以下——既防止幻影格经 PDP 输入把车冻在路口里，也让运行时输入分布更接近训练标签
 *  （标签里的车辆占用全部来自真实车辆）。在 runStack 的 godForward 之后调用。 */
export function fuseVehicleOccupancy(godOut: Float32Array, objects: Detected[], ego: Vehicle): void {
  if (objects.length === 0) {
    for (let i = 0; i < GOD_OCC; i++) if (godOut[GOD_OFF.occVehicle + i] > 0.12) godOut[GOD_OFF.occVehicle + i] = 0.12;
    return;
  }
  const fx = Math.cos(ego.heading); const fy = Math.sin(ego.heading);
  const C = GOD_CFG.cell; const cols = GOD_CFG.gridCols;
  for (let r = 0; r < GOD_CFG.gridRows; r++) {
    for (let c = 0; c < cols; c++) {
      const i = GOD_OFF.occVehicle + r * cols + c;
      if (godOut[i] <= 0.12) continue;
      const s = (r + 0.5) * C; const l = (c + 0.5 - cols / 2) * C;
      const wx = ego.x + fx * s - fy * l; const wy = ego.y + fy * s + fx * l;
      let ok = false;
      for (const d of objects) {
        const o = d.vehicle;
        if (Math.abs(o.x - wx) <= 4.5 && Math.abs(o.y - wy) <= 4.5) { ok = true; break; }
      }
      if (!ok) godOut[i] = 0.12;
    }
  }
}

/** 本能层加速度上限：静态安全车速（占用格 ∩ 射线）+ 反应式避让（对被跟踪的车辆）；均为 50 Hz 确定性兜底 */
export function instinctAccel(ego: Vehicle, godIn: Float32Array, godOut: Float32Array, reactive: number | null): number | null {
  const vSafe = instinctSpeed(godIn, godOut, ego);
  let a: number | null = vSafe < ego.speed ? Math.max(-ego.spec.bmax * 0.8, Math.min(ego.spec.amax, (vSafe - ego.speed) / 0.35)) : null;
  if (reactive !== null && (a === null || reactive < a)) a = reactive;
  return a;
}

// ---------------------------------------------------------------------------
// 序列化
// ---------------------------------------------------------------------------

/** 权重可用两种形式：逐层数值数组（训练器导出 / 调试），或 base64 编码的 float16 紧凑形式（页面加载，体积约为前者的 1/10） */
export type WeightsPlain = number[][] | string[];
export interface NetPlain { sizes: number[]; hidden: string; out: string; w: WeightsPlain; b: WeightsPlain; fmt?: 'f16' }
export interface StackPlain { god: NetPlain; pdp: NetPlain; meta?: Record<string, unknown> }

export function stackToPlain(s: AvStack, meta?: Record<string, unknown>): StackPlain {
  return { god: s.god.toPlain(), pdp: s.pdp.toPlain(), meta };
}

// ---- float16 编解码（IEEE 754 binary16，手工位运算，不依赖 Float16Array）----

const f32Buf = new Float32Array(1); const f32View = new DataView(f32Buf.buffer);

/** float32 → float16（就近偶数舍入） */
function toF16(x: number): number {
  f32Buf[0] = x; const v = f32View.getUint32(0, true);
  const sign = (v >>> 16) & 0x8000; const exp = (v >>> 23) & 0xff; const man = v & 0x7fffff;
  if (exp === 0xff) return sign | 0x7c00 | (man ? 0x200 : 0);
  const e = exp - 127 + 15;
  if (e >= 31) return sign | 0x7c00;                                   // 溢出 → 无穷
  if (e > 0) {
    const half = 1 << 12; let m = man >>> 13;
    if ((man & half) || ((man & 0x1fff) && (m & 1))) m++;
    if (m === 0x400) return sign | ((e + 1) >= 31 ? 0x7c00 : ((e + 1) << 10));   // 进位到下一指数
    return sign | (e << 10) | m;
  }
  if (e < -10) return sign;                                            // 小于最小次正规数的一半 → 0
  const full = man | 0x800000; const shift = 14 - e; const half = 1 << (shift - 1);
  let m = full >>> shift;
  if ((full & half) || ((full & (half - 1)) && (m & 1))) m++;
  return sign | (m & 0x3ff) | (m === 0x400 ? 0x400 : 0);               // 1024 即最小正规数
}

function fromF16(h: number): number {
  const sign = (h & 0x8000) ? -1 : 1; const exp = (h >> 10) & 0x1f; const man = h & 0x3ff;
  if (exp === 0) return sign * man * Math.pow(2, -24);                  // 次正规数
  if (exp === 31) return man ? NaN : sign * Infinity;
  return sign * (1 + man / 1024) * Math.pow(2, exp - 15);
}

function b64ToBytes(s: string): Uint8Array {
  const bin = atob(s); const u = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i);
  return u;
}
function bytesToB64(u: Uint8Array): string {
  let bin = ''; const CH = 0x8000;
  for (let i = 0; i < u.length; i += CH) bin += String.fromCharCode.apply(null, Array.from(u.subarray(i, i + CH)));
  return btoa(bin);
}

export function encodeF16(arr: Float32Array): string {
  const u = new Uint8Array(arr.length * 2); const dv = new DataView(u.buffer);
  for (let i = 0; i < arr.length; i++) dv.setUint16(i * 2, toF16(arr[i]));
  return bytesToB64(u);
}

export function decodeF16(s: string): Float32Array {
  const u = b64ToBytes(s); const dv = new DataView(u.buffer, u.byteOffset, u.byteLength); const out = new Float32Array(u.length >> 1);
  for (let i = 0; i < out.length; i++) out[i] = fromF16(dv.getUint16(i * 2));
  return out;
}

function weightsFromPlain(p: string | number[], n: number): Float32Array {
  const a = typeof p === 'string' ? decodeF16(p) : Float32Array.from(p);
  if (a.length !== n) throw new Error(`权重长度不符：${a.length} ≠ ${n}`);
  return a;
}

/** 把逐层数组形式的网络转成 float16 + base64 紧凑形式（体积约为 1/10，精度损失在 1e-3 相对量级） */
export function compactNet(p: { sizes: number[]; hidden: string; out: string; w: number[][]; b: number[][] }): NetPlain {
  return { sizes: p.sizes.slice(), hidden: p.hidden, out: p.out, fmt: 'f16', w: p.w.map((a) => encodeF16(Float32Array.from(a))), b: p.b.map((a) => encodeF16(Float32Array.from(a))) };
}

/** 紧凑形式的全栈（页面加载用） */
export function compactStack(p: StackPlain): StackPlain {
  return { god: compactNet(p.god as { sizes: number[]; hidden: string; out: string; w: number[][]; b: number[][] }), pdp: compactNet(p.pdp as { sizes: number[]; hidden: string; out: string; w: number[][]; b: number[][] }), meta: p.meta };
}

export function netFromPlain(p: NetPlain): Mlp {
  const m = new Mlp(p.sizes, p.hidden as HiddenAct, p.out as OutAct);
  for (let l = 0; l < m.W.length; l++) { m.W[l].set(weightsFromPlain(p.w[l], m.W[l].length)); m.b[l].set(weightsFromPlain(p.b[l], m.b[l].length)); }
  return m;
}

export function stackFromPlain(p: StackPlain): AvStack {
  return { god: netFromPlain(p.god), pdp: netFromPlain(p.pdp) };
}

/** 新建一组缓冲区（每个仿真实例一份，避免跨实例共享） */
export interface StackBuffers { godIn: Float32Array; godOut: Float32Array; godHid: Float32Array; godLabel: Float32Array; pdpIn: Float32Array; pdpOut: Float32Array; pdpSmooth: Float32Array; pdpInit: boolean; pdpAct: Float32Array; nav: Float32Array; pts: TrajPoint[]; ctrl: { steer: number; accel: number } }

/** PDP 输出的时序平滑系数（10 Hz）：新帧权重 0.6、上一帧 0.4，抑制逐帧抖动，相当于规划器的轨迹时序一致性 */
export const PDP_SMOOTH = 0.6;

/** 时序平滑：首帧直接采用，之后 pdpSmooth = PDP_SMOOTH · pdpOut + (1 − PDP_SMOOTH) · pdpSmooth */
export function smoothPdp(B: StackBuffers): Float32Array {
  if (!B.pdpInit) { B.pdpSmooth.set(B.pdpOut); B.pdpInit = true; return B.pdpSmooth; }
  for (let i = 0; i < PDP_OUT; i++) B.pdpSmooth[i] = PDP_SMOOTH * B.pdpOut[i] + (1 - PDP_SMOOTH) * B.pdpSmooth[i];
  return B.pdpSmooth;
}

export function newStackBuffers(): StackBuffers {
  return { godIn: new Float32Array(GOD_IN), godOut: new Float32Array(GOD_OUT), godHid: new Float32Array(GOD_HID), godLabel: new Float32Array(GOD_OUT), pdpIn: new Float32Array(PDP_IN), pdpOut: new Float32Array(PDP_OUT), pdpSmooth: new Float32Array(PDP_OUT), pdpInit: false, pdpAct: new Float32Array(PDP_OUT), nav: new Float32Array(3), pts: [], ctrl: { steer: 0, accel: 0 } };
}
