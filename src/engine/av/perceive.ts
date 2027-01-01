// 车端感知（传感器模型）：每辆车只能"看见"自己视野内的东西——
//   · 车道线：沿本车道向前最多 laneSight 米，且被前方同车道的车辆遮挡（看不到车底下的线）；
//   · 路口：停车线 / 信号灯 / 出口几何在 junctionSight 米内可见（信号灯架空，不被前车遮挡）；
//   · 周围车辆：前向远距 + 360° 近距，带方位、距离、可见的转向灯与所在路口；
//   · 不提供：远处的断头路信息、他车的规划 / 意图、信号相位剩余时间。
// 对应 Apollo / Autoware / 华为 ADS（GOD + RCR）"感知 → 预测 → 规划"流水线里的感知层。
import { World, newPath, type Path, type Junction, type JunctionEntry } from '../world.ts';
import { HALF_WIDTH, type RoadClass } from '../citynn.ts';
import type { Vehicle } from '../vehicle.ts';

export const SENSOR = {
  rangeFar: 55,      // 前向远距（m）：主激光雷达 / 摄像头
  fovFar: 1.22,      // 前向远距视场半角（rad，约 ±70°）
  rangeNear: 26,     // 360° 近距（m）：角雷达 / 环视
  laneSight: 60,     // 车道线可见距离（m）
  occlPad: 2.5,      // 前车遮挡车道线的余量（m）
  junctionSight: 48, // 路口几何 / 信号灯可见距离（m）
  predictHorizon: 3, // 预测时域（s）
} as const;

/** 探测到的车辆（只含可观测信息） */
export interface Detected {
  vehicle: Vehicle;
  dist: number;
  /** 相对本车航向的方位角（rad，右正） */
  bearing: number;
  /** 可见的转向灯：0 无 / 1 左 / 2 右 */
  blinker: 0 | 1 | 2;
  /** 估计的航向角速度（rad/s，由上一周期航向差分得到） */
  yawRate: number;
  /** 该车当前所在路口 id（-1 不在路口内） */
  junctionId: number;
  /** 该车被追踪到驶入当前路口的时刻（-1 不在路口内） */
  inJunctionSince: number;
}

/** 路口中一条可见的出口（道路几何） */
export interface ExitView {
  entry: JunctionEntry;
  /** 相对本车驶入方向的转角（rad，左正） */
  angle: number;
  cls: RoadClass;
  /** 出口车道紧邻路口处是否被停住的车辆堵住（可见） */
  blocked: boolean;
}

/** 可见的路口 */
export interface JunctionView {
  junction: Junction;
  entry: JunctionEntry;
  entryIdx: number;
  /** 到停车线的距离（m） */
  distToLine: number;
  /** 信号灯当前颜色：-1 无 / 0 绿 / 1 黄 / 2 红 */
  signal: number;
  exits: ExitView[];
}

export interface Perception {
  /** 传感器覆盖范围内的车辆 */
  objects: Detected[];
  /** 感知到的本车道参考线（可见部分 + 推演延伸到停车线或前方 12 m） */
  lane: Path;
  /** 生成参考线时使用的车道偏移（规划器据此平移到当前偏移） */
  laneOff: number;
  /** 可见车道线的弧长（m，被前车遮挡时短于 laneTraced） */
  laneVisible: number;
  /** 沿本车道追踪到的车道线总长（m）：判断是否到头的依据 */
  laneTraced: number;
  cls: RoadClass;
  /** 可见范围内车道走到尽头 */
  laneEnds: boolean;
  laneEndsAtBoundary: boolean;
  junction: JunctionView | null;
}

export function newPerception(): Perception {
  return { objects: [], lane: newPath(), laneOff: 0, laneVisible: 0, laneTraced: 0, cls: 0, laneEnds: false, laneEndsAtBoundary: false, junction: null };
}

/** 每辆车的可观测追踪信息（由仿真核心维护） */
export interface TrackInfo {
  blinkers: (0 | 1 | 2)[];
  yawRates: Float32Array;
  junctionIds: Int32Array;
  inJunctionSince: Float64Array;
  /** 上次记录时所在的路口 id（换路口时重置驶入时刻） */
  inJunctionId: Int32Array;
  /** 驶入当前路口时所在的进口道编号（驶入瞬间按位置 / 航向记录，之后在路口内不再变化） */
  junctionEntry: Int32Array;
}

const centerBuf: Path = newPath();

/** 感知一圈：把全局世界状态过滤成本车"看得见"的局部信息 */
export function perceive(world: World, v: Vehicle, laneOff: number, vehicles: Vehicle[], track: TrackInfo, t: number, out: Perception): void {
  const fx = Math.cos(v.heading); const fy = Math.sin(v.heading);
  // ---- 周围车辆（距离 + 视场过滤）
  out.objects.length = 0;
  let nearestAheadS = Infinity;
  for (let i = 0; i < vehicles.length; i++) {
    const o = vehicles[i];
    if (o === v) continue;
    const dx = o.x - v.x; const dy = o.y - v.y;
    const d2 = dx * dx + dy * dy;
    if (d2 > SENSOR.rangeFar * SENSOR.rangeFar) continue;
    const d = Math.sqrt(d2);
    const along = dx * fx + dy * fy; const lat = -dx * fy + dy * fx; // lat 右正
    if (Math.abs(Math.atan2(lat, along)) > SENSOR.fovFar && d > SENSOR.rangeNear) continue;
    out.objects.push({ vehicle: o, dist: d, bearing: Math.atan2(lat, along), blinker: track.blinkers[i], yawRate: track.yawRates[i], junctionId: track.junctionIds[i], inJunctionSince: track.inJunctionSince[i] });
    // 遮挡：正前方横向重叠的车 → 其车尾之后的车道线不可见
    if (along > 0 && Math.abs(lat) < (v.spec.wid + o.spec.wid) / 2 + 0.3) {
      const sRear = along - o.spec.len / 2;
      if (sRear < nearestAheadS) nearestAheadS = sRear;
    }
  }
  // ---- 车道线：先沿本车道追踪 laneSight 米（地面上的车道线本身），再按遮挡截出可见部分
  out.laneOff = laneOff;
  world.lanePath(v.x, v.y, v.heading, laneOff, SENSOR.laneSight, out.lane);
  let full = out.lane.total;
  if (out.lane.xs.length < 2) {
    out.lane.xs.length = 0; out.lane.ys.length = 0; out.lane.cum.length = 0; out.lane.total = 0;
    push(out.lane, v.x, v.y); push(out.lane, v.x + fx * 5, v.y + fy * 5);
    full = 0;
  }
  out.cls = out.lane.cls;
  // 车道是否真的到头：只看追踪到的长度（前方有车遮挡视线不算到头）
  out.laneEnds = full < 10 && !out.lane.endsAtBoundary;
  out.laneEndsAtBoundary = out.lane.endsAtBoundary;
  out.laneTraced = full;
  // ---- 路口：停车线 / 信号灯架空，可以越过前车看到 → 沿完整追踪结果扫描
  let jS = -1; let jId = -1;
  for (let i = 1; i < out.lane.xs.length; i++) {
    if (out.lane.cum[i] > SENSOR.junctionSight) break;
    const id = world.junctionIdAt(out.lane.xs[i], out.lane.ys[i]);
    if (id >= 0) { jS = out.lane.cum[i]; jId = id; break; }
  }
  if (jId < 0 && Math.abs(laneOff) > 0.3 && world.lanePath(v.x, v.y, v.heading, 0, SENSOR.junctionSight, centerBuf)) {
    for (let i = 1; i < centerBuf.xs.length; i++) { const id = world.junctionIdAt(centerBuf.xs[i], centerBuf.ys[i]); if (id >= 0) { jS = centerBuf.cum[i]; jId = id; break; } }
  }
  // ---- 可见部分：正前方横向重叠的车会挡住其车尾之后的车道线
  const vis = Math.min(full, Math.max(6, nearestAheadS - SENSOR.occlPad));
  truncate(out.lane, vis);
  out.laneVisible = vis;
  // 推演延伸：可见段之后按最后看到的切线直线向前，至少覆盖到停车线（路口可见时）或前方 12 m
  extend(out.lane, jId >= 0 ? jS + 1 : Math.min(vis + 12, SENSOR.laneSight));
  out.junction = null;
  if (jId < 0 || jS > SENSOR.junctionSight) return;
  const j = world.junction(jId);
  if (!j || j.entries.length < 2) return;
  let hitIdx = 0;
  for (let i = 0; i < out.lane.cum.length; i++) if (out.lane.cum[i] >= jS) { hitIdx = i; break; }
  const entryIdx = findEntryIdx(j, v, out.lane.xs[hitIdx], out.lane.ys[hitIdx]);
  const entry = j.entries[entryIdx];
  if (!entry) return;
  const inX = -entry.dx; const inY = -entry.dy;
  const exits: ExitView[] = [];
  for (let e = 0; e < j.entries.length; e++) {
    if (e === entryIdx) continue;
    const ex = j.entries[e];
    const a = Math.atan2(inX * ex.dy - inY * ex.dx, inX * ex.dx + inY * ex.dy); // 左正
    exits.push({ entry: ex, angle: a, cls: ex.cls, blocked: exitBlocked(out.objects, ex) });
  }
  out.junction = { junction: j, entry, entryIdx, distToLine: jS - 3.0, signal: j.signalized ? world.signalState(j, entry, t) : -1, exits };
}

function push(p: Path, x: number, y: number): void {
  const n = p.xs.length;
  p.xs.push(x); p.ys.push(y);
  p.cum.push(n === 0 ? 0 : p.cum[n - 1] + Math.hypot(x - p.xs[n - 1], y - p.ys[n - 1]));
  p.total = p.cum[p.cum.length - 1];
}

/** 把折线截断到弧长 s（在截断点插入插值点） */
function truncate(p: Path, s: number): void {
  if (p.total <= s || p.xs.length < 2) return;
  let i = 1;
  while (i < p.cum.length && p.cum[i] < s) i++;
  if (i >= p.cum.length) return;
  const c0 = p.cum[i - 1]; const c1 = p.cum[i];
  const t = c1 > c0 ? (s - c0) / (c1 - c0) : 0;
  const x = p.xs[i - 1] + (p.xs[i] - p.xs[i - 1]) * t; const y = p.ys[i - 1] + (p.ys[i] - p.ys[i - 1]) * t;
  p.xs.length = i; p.ys.length = i; p.cum.length = i;
  push(p, x, y);
}

/** 按最后一段的切线直线延伸，直到弧长达到 to（每 2 m 一点） */
function extend(p: Path, to: number): void {
  const n = p.xs.length;
  if (n < 2 || to <= p.total) return;
  const tx = p.xs[n - 1] - p.xs[n - 2]; const ty = p.ys[n - 1] - p.ys[n - 2];
  const tl = Math.hypot(tx, ty) || 1;
  const ext = to - p.total; // 先算好总延伸量（push 会更新 p.total，不能在循环里重算）
  const k = Math.max(1, Math.round(ext / 2));
  const bx = p.xs[n - 1]; const by = p.ys[n - 1];
  for (let q = 1; q <= k; q++) push(p, bx + tx / tl * ext * q / k, by + ty / tl * ext * q / k);
}

/** 把感知到的参考线整体平移到当前车道偏移（感知与本周期规划之间偏移可能已变化） */
export function shiftLane(p: Path, laneOffPerceived: number, laneOffNow: number, heading: number): void {
  const d = laneOffNow - laneOffPerceived;
  if (Math.abs(d) < 1e-4) return;
  const rx = -Math.sin(heading); const ry = Math.cos(heading); // 右向
  for (let i = 0; i < p.xs.length; i++) { p.xs[i] += rx * d; p.ys[i] += ry * d; }
}

/** 本车驶入路口时对应的进口道（行驶方向与进口道外向方向相反） */
function findEntryIdx(j: Junction, v: Vehicle, hintX: number, hintY: number): number {
  let best = -1; let bestScore = -Infinity;
  for (let e = 0; e < j.entries.length; e++) {
    const en = j.entries[e];
    const dot = -(en.dx * Math.cos(v.heading) + en.dy * Math.sin(v.heading));
    if (dot <= 0.2) continue;
    const score = dot * 4 - Math.hypot(en.x - hintX, en.y - hintY);
    if (score > bestScore) { bestScore = score; best = e; }
  }
  if (best < 0) { let bd = Infinity; for (let e = 0; e < j.entries.length; e++) { const d = Math.hypot(j.entries[e].x - v.x, j.entries[e].y - v.y); if (d < bd) { bd = d; best = e; } } }
  return best;
}

/** 出口紧邻路口的 14 m 内有停住 / 极慢的车挡住去路 */
function exitBlocked(objects: Detected[], ex: JunctionEntry): boolean {
  for (const d of objects) {
    const o = d.vehicle;
    if (o.speed > 1.5) continue;
    const ax = o.x - ex.x; const ay = o.y - ex.y;
    const along = ax * ex.dx + ay * ex.dy;
    if (along < -1 || along > 14) continue;
    if (Math.abs(-ax * ex.dy + ay * ex.dx) < HALF_WIDTH[ex.cls]) return true;
  }
  return false;
}
