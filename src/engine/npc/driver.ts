// 脚本级"超级司机"：一条车端自动驾驶流水线（规则版），也是行为克隆阶段的教师。行为差异由 12 维基因组（traits）调制。
//
//   感知 perceive()  →  只拿到视野内的车道线、路口几何 / 信号颜色、周围车辆（见 av/perceive.ts）
//   规划 buildRoute() →  候选方案（每个可见出口一条参考路径）→ 代价比较 → 选定并提交；变道 / 超车基于轨迹预测做安全检查
//   速度 drive()      →  限速 × 偏好、弯道与转弯的横向加速度限制、前车 IDM、停车线减速剖面、绿灯"能停或能过"的进路口速度
//   控制 drive()      →  纯追踪横向控制 + 纵向加速度；50 Hz 的反应式紧急避让在仿真核心里执行（reactiveAccel）
//
// 对应业界的分层：Apollo 的 EM 规划器（多条参考线各自做路径 / 速度优化后择优）、Autoware 的行为规划模块
// （变道 / 避让各自提案，经安全检查后执行）、华为 ADS 的"感知 → 预测 → 交互搜索选候选"。

import type { Junction, JunctionEntry, Path } from '../world.ts';
import { newPath, pathClear, pathPush, pathPointAt, pathNearestS } from '../world.ts';
import { HALF_WIDTH, LANES_PER_DIR, SPEED_LIMIT, type RoadClass } from '../citynn.ts';
import type { Vehicle } from '../vehicle.ts';
import { clamp, smoothstep, signedAngle, cubicBezier, type Vec2 } from '../math.ts';
import type { Rng } from '../rng.ts';
import type { Perception, JunctionView, Detected } from '../av/perceive.ts';
import { shiftLane } from '../av/perceive.ts';
import { predictAt } from '../av/predict.ts';

export const GENE_COUNT = 12;
export const GENE_NAMES = ['速度偏好', '车头时距', '最小间距', '加速性', '舒适减速', '礼让程度', '变道意愿', '左转倾向', '右转倾向', '车道偏好', '接受间隙', '分心程度'];

export interface Traits {
  vFactor: number;    // 限速倍率
  T: number;          // IDM 车头时距 s
  s0: number;         // IDM 最小间距 m
  aMax: number;       // 舒适加速上限
  bConf: number;      // 舒适减速度
  yieldMargin: number;// 让行时间裕量 s
  laneEager: number;  // 变道意愿
  pLeft: number;
  pRight: number;
  lanePref: number;   // 0 内侧车道 ↔ 1 外侧车道
  acceptTT: number;   // 路口可接受间隙 s
  distraction: number;// 偶发减速（分心）
}

export function traits(g: ArrayLike<number>): Traits {
  return {
    vFactor: 0.78 + 0.42 * g[0],
    T: 0.9 + 1.3 * g[1],
    s0: 1.4 + 2.2 * g[2],
    aMax: 1.9 + 1.6 * g[3],
    bConf: 1.8 + 1.8 * g[4],
    yieldMargin: 0.2 + 1.3 * g[5],
    laneEager: g[6],
    pLeft: 0.04 + 0.4 * g[7],
    pRight: 0.04 + 0.4 * g[8],
    lanePref: g[9],
    acceptTT: 1.6 + 2.4 * g[10],
    distraction: g[11],
  };
}

export function defaultGenome(out = new Float32Array(GENE_COUNT)): Float32Array {
  out.fill(0.5);
  return out;
}

/** 教师基因组：稳健、守规矩、加速果断 */
export function teacherGenome(out = new Float32Array(GENE_COUNT)): Float32Array {
  const t = [0.5, 0.62, 0.5, 0.62, 0.55, 0.65, 0.3, 0.5, 0.5, 0.6, 0.6, 0.0];
  for (let i = 0; i < GENE_COUNT; i++) out[i] = t[i];
  return out;
}

export type Turn = 0 | 1 | 2; // 直行 / 左 / 右
export interface JunctionPlan {
  junction: Junction;
  junctionId: number;
  entry: JunctionEntry;
  entryIdx: number;
  exit: JunctionEntry;
  exitIdx: number;
  turn: Turn;
  path: Path;
  s: number;
  /** 从路径起点到进口道（停车线 + 1.5 m）的弧长 */
  approachLen: number;
  laneIdxOut: number;
  /** 进入路口前应处于的车道编号与偏移（左转内侧 / 右转外侧） */
  laneIdxIn: number;
  offIn: number;
  targetSpeed: number;
  /** 路口参考路径上驶出路口（贝塞尔段结束）的弧长 */
  exitS: number;
}

export interface DriveState {
  plan: JunctionPlan | null;
  laneIdx: number;
  laneOff: number;
  laneOffFrom: number;
  laneOffTo: number;
  laneT: number;
  laneChanging: boolean;
  waitingSince: number;
  /** 驶入路口（越过停车线）的时刻，用于路口内的通行次序 */
  commitT: number;
  status: string;
  targetSpeed: number;
  leadId: number;
  leadGap: number;
  blinker: 0 | 1 | 2;
  uTurn: Path | null;
  uS: number;
  signal: number;       // 面前信号灯：-1 无 / 0 绿 / 1 黄 / 2 红
  yielding: boolean;
  /** 本路口已越过停车线（用于闯灯判定） */
  lineCrossed: boolean;
  /** 当前因让行而需要与之保持距离的车辆（-1 无） */
  blockId: number;
  /** 本 tick 规则层给出的停车要求：到停车点的距离（< 0 表示无需停车） */
  stopGap: number;
  /** 教师的平滑期望车速（行为克隆标签）：min(目标速度, 停车剖面允许速度, 前车限制速度) */
  desiredSpeed: number;
  leadSpeed: number;
}

export function newDriveState(): DriveState {
  return {
    plan: null, laneIdx: -1, laneOff: 0, laneOffFrom: 0, laneOffTo: 0, laneT: 1, laneChanging: false,
    waitingSince: -1, commitT: -1, status: '', targetSpeed: 0, leadId: -1, leadGap: 99, blinker: 0, uTurn: null, uS: 0, signal: -1, yielding: false, lineCrossed: false, blockId: -1, stopGap: -1, desiredSpeed: 0, leadSpeed: 0,
  };
}

export interface DriveContext {
  t: number;
  dt: number;
  v: Vehicle;
  /** 本周期感知结果（规划的环境信息唯一来源） */
  per: Perception;
  traits: Traits;
  rng: Rng;
  /** 路口通行次序仲裁（由仿真核心提供）：返回 true 表示允许驶入；拒绝时 out.blockId 为阻挡我的车辆 id */
  requestEntry?: (jId: number, entryIdx: number, turn: Turn, out?: { blockId: number }) => boolean;
  /** 导航目标（战争之城检查站）：出口代价偏向目标方向 */
  goal?: { x: number; y: number } | null;
  /** 弹着预警（战争之城）：{x, y, tImpact} */
  threats?: { x: number; y: number; tImpact: number }[];
  /** 探测一段车道（仅限视野内的一小段，例如路口出口车道紧邻处） */
  senseLane: (x: number, y: number, heading: number, laneOff: number, length: number, out: Path) => boolean;
  /** 点是否位于某个路口区域内 / 按 id 取路口（只用于识别视野内紧邻的下一个路口） */
  junctionIdAt: (x: number, y: number) => number;
  junctionById: (id: number) => Junction | null;
}

export interface RouteInfo {
  inJunction: boolean;
  junction: Junction | null;
  entry: JunctionEntry | null;
  distToLine: number;   // 到停车线的距离（无路口时 -1）
  s: number;            // 车辆在路径上的弧长位置
  deadEnd: boolean;
  approachingDeadEnd: boolean;
  cls: RoadClass;
  /** 驶出当前路口后紧邻的下一个路口（相邻路口可能相距很近，需提前减速） */
  nextJunction: Junction | null;
  distToNext: number;
}

export function laneOffset(cls: RoadClass, idx: number): number {
  const lanes = LANES_PER_DIR[cls];
  const half = HALF_WIDTH[cls];
  return half - (idx + 0.5) * (half / lanes);
}

const exitBuf: Path = newPath();
const nextBuf: Path = newPath();
const reqOut = { blockId: -1 };
const tmpVec: Vec2 = { x: 0, y: 0 };
/** 纯追踪前视距离 Ld = LD_A + LD_B·v（米），上限 LD_MAX：越短跟踪越紧但越容易抖动 */
const LD_A = Number(process.env.LD_A ?? 2.5); const LD_B = Number(process.env.LD_B ?? 0.75); const LD_MAX = Number(process.env.LD_MAX ?? 12);
const predVec: Vec2 = { x: 0, y: 0 };

function copyPath(src: Path, dst: Path): void {
  pathClear(dst);
  for (let i = 0; i < src.xs.length; i++) pathPush(dst, src.xs[i], src.ys[i]);
  dst.cls = src.cls;
  dst.endsAtBoundary = src.endsAtBoundary;
  dst.clsOut = src.clsOut;
}

/** 找到某辆车驶入路口 j 时对应的进口道（行驶方向与进口道外向方向相反） */
export function findEntry(j: Junction, x: number, y: number, heading: number, hintX?: number, hintY?: number): number {
  let best = -1;
  let bestScore = -Infinity;
  for (let e = 0; e < j.entries.length; e++) {
    const en = j.entries[e];
    const dot = -(en.dx * Math.cos(heading) + en.dy * Math.sin(heading));
    if (dot <= 0.2) continue;
    const hx = hintX ?? x; const hy = hintY ?? y;
    const score = dot * 4 - Math.hypot(en.x - hx, en.y - hy) * 1.0;
    if (score > bestScore) { bestScore = score; best = e; }
  }
  if (best < 0) {
    let bd = Infinity;
    for (let e = 0; e < j.entries.length; e++) {
      const d = Math.hypot(j.entries[e].x - x, j.entries[e].y - y);
      if (d < bd) { bd = d; best = e; }
    }
  }
  return best;
}

// ------------------------------------------------------------------
// 规划：候选出口 → 代价 → 选定 → 参考路径
// ------------------------------------------------------------------

interface Candidate { exitIdx: number; turn: Turn; laneIn: number; offIn: number; needShift: boolean; shiftDist: number; feasible: boolean; cost: number; }

/** 为可见路口的每个出口打分。代价 = 驾驶偏好 + 导航方向 + 出口堵塞 + 需要变道 + 来不及变道（不可行） */
function evaluateExits(ctx: DriveContext, st: DriveState, jv: JunctionView, jS: number): Candidate[] {
  const v = ctx.v; const tr = ctx.traits;
  const inLanes = LANES_PER_DIR[jv.entry.cls];
  const curIdx = st.laneIdx >= 0 && st.laneIdx < inLanes ? st.laneIdx : Math.round(tr.lanePref * (inLanes - 1));
  const gx = ctx.goal ? ctx.goal.x - jv.junction.x : 0; const gy = ctx.goal ? ctx.goal.y - jv.junction.y : 0;
  const gl = ctx.goal ? Math.hypot(gx, gy) || 1 : 1;
  const out: Candidate[] = [];
  for (let e = 0; e < jv.exits.length; e++) {
    const ex = jv.exits[e];
    if (Math.abs(ex.angle) > 2.5) continue; // 掉头出口不选
    const turn: Turn = ex.angle < -0.6 ? 1 : ex.angle > 0.6 ? 2 : 0;
    const laneIn = turn === 1 ? 0 : turn === 2 ? inLanes - 1 : curIdx;
    const offIn = laneOffset(jv.entry.cls, laneIn);
    const needShift = Math.abs(offIn - st.laneOff) > 0.5;
    const shiftDist = needShift ? v.speed * 1.8 + 4 : 0;
    const feasible = !needShift || jS - 3 >= shiftDist;
    let cost = -Math.log(turn === 0 ? 0.62 : turn === 1 ? tr.pLeft : tr.pRight);
    if (ctx.goal) { const dot = (ex.entry.dx * gx + ex.entry.dy * gy) / gl; cost += 4.0 * (1 - dot); }
    if (ex.blocked) cost += 2.5;
    if (needShift) cost += 0.4;
    if (!feasible) cost += 8;
    out.push({ exitIdx: e, turn, laneIn, offIn, needShift, shiftDist, feasible, cost });
  }
  return out;
}

/** 按"代价 + 噪声"选一个候选：教师（主车）近乎确定性地取最优，NPC 按基因组带随机性 */
function pickCandidate(ctx: DriveContext, cands: Candidate[]): Candidate | null {
  if (cands.length === 0) return null;
  const sigma = ctx.v.isEgo ? 0.05 : 0.35;
  let best: Candidate | null = null; let bestScore = Infinity;
  for (const c of cands) {
    const u = Math.max(1e-9, ctx.rng.next());
    const score = c.cost + sigma * -Math.log(u); // 代价 + Gumbel 噪声（等价于 softmax 采样）
    if (score < bestScore) { bestScore = score; best = c; }
  }
  return best;
}

/** 折线的最大曲率（相邻段方向变化 / 段长） */
function maxCurvature(p: Path, from = 2): number {
  let maxKappa = 0;
  for (let i = from; i < p.xs.length; i++) {
    const ax = p.xs[i - 1] - p.xs[i - 2]; const ay = p.ys[i - 1] - p.ys[i - 2];
    const bx = p.xs[i] - p.xs[i - 1]; const by = p.ys[i] - p.ys[i - 1];
    const la = Math.hypot(ax, ay) || 1; const lb = Math.hypot(bx, by) || 1;
    let dh = Math.abs(Math.atan2(ay, ax) - Math.atan2(by, bx)); if (dh > Math.PI) dh = Math.PI * 2 - dh;
    const kappa = dh / ((la + lb) / 2);
    if (kappa > maxKappa) maxKappa = kappa;
  }
  return maxKappa;
}

/** 生成经过路口的参考路径：进口车道 → 二次贝塞尔 → 出口车道（可见的一小段），并提交为规划 */
function commitJunctionPlan(ctx: DriveContext, st: DriveState, lane: Path, jS: number, jv: JunctionView, cand: Candidate, out: Path): JunctionPlan {
  const j = jv.junction; const entry = jv.entry; const ex = jv.exits[cand.exitIdx].entry;
  const outLanes = LANES_PER_DIR[ex.cls];
  let laneIdxOut = cand.turn === 0 && st.laneIdx >= 0 ? Math.min(st.laneIdx, outLanes - 1) : Math.round(ctx.traits.lanePref * (outLanes - 1));
  if (cand.turn === 2) laneIdxOut = outLanes - 1;
  if (cand.turn === 1) laneIdxOut = 0;
  const offOut = laneOffset(ex.cls, laneIdxOut);
  const jpath = newPath();
  jpath.clsOut = ex.cls;
  jpath.cls = entry.cls;
  for (let i = 0; i < lane.xs.length; i++) {
    // 至少保留起点（车辆当前位置）：就地恢复后车辆可能已在停车线上 / 路口内，此时 jS ≈ 0，进口段为空
    if (i > 0 && lane.cum[i] > jS - 0.5) break;
    pathPush(jpath, lane.xs[i], lane.ys[i]);
  }
  const approachLen = jpath.total;
  const orx = -ex.dy; const ory = ex.dx;
  const p3x = ex.x + orx * offOut; const p3y = ex.y + ory * offOut;
  // 路口段用三次贝塞尔连接：起点 = 进口车道末端，起点切向 = 进口车道在停车线处的方向，
  // 终点 = 出口车道起点，终点切向 = 出口方向 → 与两侧车道线相切连续，不会有折角（折角会让高速驶入的车跟不住、冲出路面）
  const nApp = jpath.xs.length;
  // 起点切向：有进口段时取进口段末端方向；车辆已在路口内（进口段只有一个点）时沿车辆当前航向，保证与车辆姿态相切连续
  let tInX = Math.cos(ctx.v.heading); let tInY = Math.sin(ctx.v.heading);
  if (nApp >= 2) {
    const ax = jpath.xs[nApp - 1] - jpath.xs[nApp - 2]; const ay = jpath.ys[nApp - 1] - jpath.ys[nApp - 2];
    const al = Math.hypot(ax, ay);
    if (al > 1e-3) { tInX = ax / al; tInY = ay / al; }
  }
  const p0x = jpath.xs[nApp - 1]; const p0y = jpath.ys[nApp - 1];
  const span = Math.hypot(p3x - p0x, p3y - p0y) || 1;
  const d1 = Math.max(4, span * 0.42);
  let p1x = p0x + tInX * d1; let p1y = p0y + tInY * d1;
  let p2x = p3x - ex.dx * d1; let p2y = p3y - ex.dy * d1;
  // 其他进口道的等待区（停车线后方、车道中心处，再向后延伸）：贝塞尔若过于靠近，则把控制点向远离方向推
  const waitZones: number[] = [];
  for (let e2 = 0; e2 < j.entries.length; e2++) {
    if (e2 === jv.entryIdx || e2 === cand.exitIdx) continue;
    const en2 = j.entries[e2];
    for (const back of [2.5, 5.5]) {
      const rx2 = -en2.dy; const ry2 = en2.dx;
      waitZones.push(en2.x - en2.dx * back + rx2 * 1.9, en2.y - en2.dy * back + ry2 * 1.9);
    }
  }
  if (waitZones.length > 0) {
    const bez = (t: number, out: Vec2): Vec2 => {
      const mt = 1 - t;
      out.x = mt * mt * mt * p0x + 3 * t * mt * mt * p1x + 3 * t * t * mt * p2x + t * t * t * p3x;
      out.y = mt * mt * mt * p0y + 3 * t * mt * mt * p1y + 3 * t * t * mt * p2y + t * t * t * p3y;
      return out;
    };
    for (let iter = 0; iter < 3; iter++) {
      let minD = Infinity; let worst = -1;
      for (let q = 0; q <= 10; q++) {
        const b = bez(q / 10, tmpVec);
        for (let z = 0; z < waitZones.length; z += 2) {
          const d = Math.hypot(b.x - waitZones[z], b.y - waitZones[z + 1]);
          if (d < minD) { minD = d; worst = z; }
        }
      }
      if (minD >= 4.5 || worst < 0) break;
      const awayX = j.x - waitZones[worst]; const awayY = j.y - waitZones[worst + 1];
      const al = Math.hypot(awayX, awayY) || 1;
      p1x += (awayX / al) * 2; p1y += (awayY / al) * 2; p2x += (awayX / al) * 2; p2y += (awayY / al) * 2;
    }
  }
  const N = 28;
  const bezStart = jpath.xs.length;
  for (let i = 0; i <= N; i++) {
    const t = i / N; const mt = 1 - t;
    tmpVec.x = mt * mt * mt * p0x + 3 * t * mt * mt * p1x + 3 * t * t * mt * p2x + t * t * t * p3x;
    tmpVec.y = mt * mt * mt * p0y + 3 * t * mt * mt * p1y + 3 * t * t * mt * p2y + t * t * t * p3y;
    pathPush(jpath, tmpVec.x, tmpVec.y);
  }
  const exitS = jpath.total;
  const headingOut = Math.atan2(ex.dy, ex.dx);
  if (ctx.senseLane(ex.x, ex.y, headingOut, offOut, 8, exitBuf)) {
    for (let i = 1; i < exitBuf.xs.length; i++) pathPush(jpath, exitBuf.xs[i], exitBuf.ys[i]);
  }
  // 路口内允许车速：直行尽量快，转弯受横向加速度限制（v = sqrt(aLat / κ)），κ 取贝塞尔段的最大曲率
  let targetSpeed: number;
  if (cand.turn === 0) targetSpeed = j.signalized ? 14 : 9;
  else targetSpeed = clamp(Math.sqrt((2.6 + 0.6 * ctx.traits.vFactor) / Math.max(maxCurvature(jpath, bezStart + 2), 1e-4)), 4.5, 9);
  const plan: JunctionPlan = {
    junction: j, junctionId: j.id, entry, entryIdx: jv.entryIdx, exit: ex, exitIdx: cand.exitIdx, turn: cand.turn,
    path: jpath, s: 0, approachLen, laneIdxOut, laneIdxIn: cand.laneIn, offIn: cand.offIn, targetSpeed, exitS,
  };
  st.plan = plan;
  copyPath(jpath, out);
  return plan;
}

/** 构建本 tick 的行驶路径（车道保持 / 路口参考路径），并给出路口上下文 */
export function buildRoute(ctx: DriveContext, st: DriveState, path: Path, info: RouteInfo): void {
  const v = ctx.v;
  const per = ctx.per;
  info.inJunction = false; info.junction = null; info.entry = null; info.distToLine = -1; info.deadEnd = false; info.approachingDeadEnd = false;
  info.nextJunction = null; info.distToNext = -1;
  info.cls = per.cls;
  // 车道保持参考线：感知到的车道线（平移到当前车道偏移），并从车辆当前位置平滑汇入车道（前 10 m 线性过渡）
  const lane = per.lane;
  shiftLane(lane, per.laneOff, st.laneOff, v.heading);
  blendFromVehicle(lane, v);
  if (st.plan) {
    const p = st.plan;
    // 进度只允许在 [s-1, s+2.5] 窗口内推进，避免急弯处跳到路径后段
    let s = pathNearestS(p.path, v.x, v.y, Math.max(0, p.s - 1), p.s + 2.5);
    // 车辆若已偏离窗口内的路径点（例如刚驶出弯道），在剩余路径上重新找最近点，避免进度"卡住"
    pathPointAt(p.path, s, tmpVec);
    if (Math.hypot(v.x - tmpVec.x, v.y - tmpVec.y) > 1.5) {
      const s2 = pathNearestS(p.path, v.x, v.y, Math.max(0, p.s - 1));
      if (Math.hypot(v.x - pathPointAt(p.path, s2, tmpVec).x, v.y - tmpVec.y) < Math.hypot(v.x - pathPointAt(p.path, s, tmpVec).x, v.y - tmpVec.y)) s = s2;
    }
    p.s = s;
    if (s >= p.path.total - 4.0) {
      st.plan = null;
      st.laneIdx = p.laneIdxOut;
      st.laneOff = st.laneOffTo = st.laneOffFrom = laneOffset(p.exit.cls, p.laneIdxOut);
      st.laneT = 1;
      st.laneChanging = false;
    } else {
      copyPath(p.path, path);
      const j = p.junction;
      info.junction = j;
      info.entry = p.entry;
      const e = p.entry;
      const along = (v.x - e.x) * -e.dx + (v.y - e.y) * -e.dy;
      info.inJunction = along > -1.5;
      info.distToLine = info.inJunction ? -1 : -along - 3.0;
      // 前瞻：驶过停车线后，沿出口车道向前看 30 m，找紧邻的下一个路口（到其停车线的距离）
      if (info.inJunction && s > p.approachLen - 2) {
        const n = p.path.xs.length;
        if (n >= 2) {
          const hd = Math.atan2(p.path.ys[n - 1] - p.path.ys[n - 2], p.path.xs[n - 1] - p.path.xs[n - 2]);
          if (ctx.senseLane(p.path.xs[n - 1], p.path.ys[n - 1], hd, laneOffset(p.exit.cls, p.laneIdxOut), 30, nextBuf)) {
            for (let i = 1; i < nextBuf.xs.length; i++) {
              const nid = ctx.junctionIdAt(nextBuf.xs[i], nextBuf.ys[i]);
              if (nid < 0 || nid === p.junctionId) continue;
              const nj = ctx.junctionById(nid);
              if (nj && nj.entries.length >= 2) { info.nextJunction = nj; info.distToNext = (p.path.total - s) + nextBuf.cum[i] - 3; }
              break;
            }
          }
        }
      }
      // 已提交但尚未开始变道，而来不及完成变道 → 改选仍可行的出口（优先代价最低者）
      if (!info.inJunction && p.turn !== 0 && !st.laneChanging && Math.abs(st.laneOff - p.offIn) > 0.5 && info.distToLine < v.speed * 1.8 + 6 && per.junction && per.junction.junction === j && lane.xs.length >= 2) {
        const alts = evaluateExits(ctx, st, per.junction, info.distToLine + 3).filter((c) => c.feasible && c.exitIdx !== p.exitIdx).sort((a, b) => a.cost - b.cost);
        if (alts.length > 0) {
          commitJunctionPlan(ctx, st, lane, info.distToLine + 3, per.junction, alts[0], path);
          info.s = 0;
          return;
        }
      }
      info.s = s;
      return;
    }
  }
  if (st.uTurn) {
    const s = pathNearestS(st.uTurn, v.x, v.y, Math.max(0, st.uS - 1), st.uS + 3);
    st.uS = s;
    if (s >= st.uTurn.total - 2.5) {
      st.uTurn = null;
      st.laneIdx = -1;
    } else {
      copyPath(st.uTurn, path);
      info.s = s;
      return;
    }
  }
  if (lane.xs.length < 2) {
    copyPath(lane, path);
    info.s = 0;
    info.deadEnd = true;
    return;
  }
  const jv = per.junction;
  if (!jv) {
    copyPath(lane, path);
    info.s = 0;
    info.deadEnd = per.laneEnds;
    info.approachingDeadEnd = per.laneTraced < 24 && !per.laneEndsAtBoundary;
    return;
  }
  info.distToLine = jv.distToLine;
  info.junction = jv.junction;
  info.entry = jv.entry;
  const pick = pickCandidate(ctx, evaluateExits(ctx, st, jv, jv.distToLine + 3));
  if (!pick) { copyPath(lane, path); info.s = 0; return; }
  commitJunctionPlan(ctx, st, lane, jv.distToLine + 3, jv, pick, path);
  info.s = 0;
}

/** 脚本驾驶决策：返回 {steer(目标前轮转角 rad), accel(期望加速度 m/s²)} */
export function drive(ctx: DriveContext, st: DriveState, path: Path, info: RouteInfo): { steer: number; accel: number } {
  const v = ctx.v;
  const tr = ctx.traits;
  buildRoute(ctx, st, path, info);
  st.signal = -1;
  st.yielding = false;
  // 车道偏好（首次），以及道路等级变化时重新对齐车道偏移
  if (!info.inJunction && !st.uTurn) {
    const lanes = LANES_PER_DIR[info.cls];
    if (st.laneIdx < 0 || st.laneIdx >= lanes) {
      st.laneIdx = Math.round(tr.lanePref * (lanes - 1));
      const off = laneOffset(info.cls, st.laneIdx);
      if (st.laneChanging || Math.abs(off - st.laneOff) > 0.3) { st.laneOffFrom = st.laneOff; st.laneOffTo = off; st.laneT = 0; st.laneChanging = true; }
      else st.laneOff = st.laneOffTo = st.laneOffFrom = off;
    }
  }
  // 路口前变道：左转内侧 / 右转外侧（距离允许则尽早开始，基于预测做安全检查）
  if (st.plan && !info.inJunction && !st.laneChanging && Math.abs(st.laneOff - st.plan.offIn) > 0.5 && info.distToLine > v.speed * 1.8 + 6 && laneClear(ctx, st.plan.offIn - st.laneOff, v.speed)) {
    startLaneChange(st, st.plan.offIn, st.plan.laneIdxIn);
  }
  // 变道进度
  if (st.laneChanging) {
    st.laneT = Math.min(1, st.laneT + ctx.dt / 1.6);
    st.laneOff = st.laneOffFrom + (st.laneOffTo - st.laneOffFrom) * smoothstep(st.laneT);
    if (st.laneT >= 1) { st.laneChanging = false; st.laneOff = st.laneOffTo; }
    // 中途被挡（目标车道前方近距离出现慢车 / 停车）且进度不到一半 → 退回原车道
    else if (st.laneT < 0.5 && !laneClear(ctx, st.laneOffTo - st.laneOffFrom, v.speed)) { const f = st.laneOffFrom; st.laneOffFrom = st.laneOffTo; st.laneOffTo = f; st.laneT = 1 - st.laneT; }
  }
  st.blinker = st.plan ? (st.plan.turn === 1 ? 1 : st.plan.turn === 2 ? 2 : 0) : st.laneChanging ? (st.laneOffTo > st.laneOffFrom ? 2 : 1) : 0;
  // ---- 速度规划
  let vTarget = SPEED_LIMIT[info.cls] * tr.vFactor;
  const bConf0 = Math.min(tr.bConf, v.spec.bmax);
  const dist = info.distToLine;
  if (!info.inJunction && info.junction && info.entry && dist >= 0) {
    const j = info.junction;
    if (st.plan && st.plan.turn !== 0) {
      // 转弯：按减速剖面把车速降到路口内允许车速
      vTarget = Math.min(vTarget, Math.sqrt(st.plan.targetSpeed * st.plan.targetSpeed + 2 * bConf0 * 0.85 * Math.max(dist, 0)));
    } else if (j.signalized) {
      // 绿灯直行：保证"黄灯亮起时要么能以 4 m/s² 停住、要么能在黄灯 + 全红（3 s）内越过"，否则减速到可停住的速度
      const sig = ctx.per.junction && ctx.per.junction.junction === j ? ctx.per.junction.signal : -1;
      if (sig === 0) {
        const vStop = Math.sqrt(2 * 4.0 * Math.max(dist - 2, 0));
        const vPass = (dist + 12) / 3.0;
        if (vTarget > vStop && vTarget < vPass) vTarget = vStop;
      }
    } else if (dist < 30 && crossTraffic(ctx, j)) {
      // 无信号路口且能看到交叉车流：30 m 内压到 7.5 m/s，保证让行停车来得及
      vTarget = Math.min(vTarget, 7.5);
    }
  }
  // 出口处紧邻下一个路口：提前把车速压到 6 m/s，保证下一路口的信号 / 让行停车来得及
  if (info.distToNext >= 0 && info.distToNext < 30) vTarget = Math.min(vTarget, 6);
  const sMe = st.plan || st.uTurn ? info.s : pathNearestS(path, v.x, v.y);
  info.s = sMe;
  // 曲率限速：前方 4/14/24 m 三点的方向变化（只在真实看到的车道线范围内评估；被前车遮挡后的直线推演段不算）
  if (!info.inJunction && path.total > sMe + 24 && (st.plan !== null || ctx.per.laneVisible > sMe + 24)) {
    const a = pathPointAt(path, sMe + 4, tmpVec);
    const ax = a.x; const ay = a.y;
    const b = pathPointAt(path, sMe + 14, tmpVec);
    const bx = b.x; const by = b.y;
    const c = pathPointAt(path, sMe + 24, tmpVec);
    let dh = Math.abs(Math.atan2(c.y - by, c.x - bx) - Math.atan2(by - ay, bx - ax));
    if (dh > Math.PI) dh = Math.PI * 2 - dh;
    const kappa = dh / 10;
    if (kappa > 1e-4) vTarget = Math.min(vTarget, Math.sqrt((2.4 + tr.vFactor) / kappa));
  }
  if (info.inJunction && st.plan) vTarget = Math.min(vTarget, st.plan.targetSpeed * (0.85 + 0.3 * tr.vFactor));
  if (st.uTurn) vTarget = Math.min(vTarget, 2.8);
  if (info.approachingDeadEnd && !st.uTurn) vTarget = Math.min(vTarget, 4);
  if (info.deadEnd && !st.uTurn) {
    // 尽头：泪滴形掉头
    const fx = Math.cos(v.heading); const fy = Math.sin(v.heading);
    const rx = -fy; const ry = fx;
    const up = newPath();
    const p3x = v.x + fx * 0.5 - rx * (2 * st.laneOff + 0.5);
    const p3y = v.y + fy * 0.5 - ry * (2 * st.laneOff + 0.5);
    pathPush(up, v.x, v.y);
    for (let i = 1; i <= 24; i++) {
      cubicBezier(v.x, v.y, v.x + fx * 6, v.y + fy * 6, p3x + fx * 6, p3y + fy * 6, p3x, p3y, i / 24, tmpVec);
      pathPush(up, tmpVec.x, tmpVec.y);
    }
    st.uTurn = up;
    st.uS = 0;
    copyPath(up, path);
    vTarget = 2.8;
  }
  // ---- 规则层：弹着 / 信号灯 / 让行 → 停车要求
  let stopGap = -1;
  if (ctx.threats && ctx.threats.length > 0 && path.xs.length > 1) {
    for (const th of ctx.threats) {
      const dtI = th.tImpact - ctx.t;
      if (dtI > 2.5) continue;
      const sT = pathNearestS(path, th.x, th.y, Math.max(0, sMe + 1), sMe + 34);
      const pt = pathPointAt(path, sT, tmpVec);
      const lat = Math.hypot(th.x - pt.x, th.y - pt.y);
      if (lat < 8 && sT > sMe + 3) {
        const gapT = sT - sMe - 9;
        if (stopGap < 0 || gapT < stopGap) stopGap = Math.max(0.5, gapT);
      }
    }
  }
  if (info.junction && info.entry && info.distToLine >= 0 && !info.inJunction) {
    const j = info.junction;
    const canStop = (b: number): boolean => info.distToLine > (v.speed * v.speed) / (2 * b) + 1.0;
    const sig = ctx.per.junction && ctx.per.junction.junction === j ? ctx.per.junction.signal : -1;
    if (j.signalized) {
      st.signal = sig;
      // 红灯必须停（除非已越过停车线）；黄灯：已停住或低速且在线前 → 等待；否则只有在以 4 m/s² 停不住时才通过
      const stopFor = sig === 2 ? info.distToLine > -0.5 : sig === 1 ? (v.speed < 1.0 && info.distToLine > -0.5 ? true : !canStop(4.0)) : false;
      if (stopFor) stopGap = info.distToLine;
    }
    // 不堵在路口里：出口车道紧邻处（路口后方 14 m 内）有停住 / 缓行的同向车时，先在停车线外等待
    if (stopGap < 0 && info.distToLine < 14 && st.plan && exitLaneBlocked(ctx, st.plan)) {
      stopGap = info.distToLine;
      st.status = '路口外等待';
    }
    // 通行次序：信号允许通行（或无信号）时，还需路口内无冲突车且没有更早的申请者
    if (stopGap < 0 && info.distToLine < 30 && ctx.requestEntry) {
      const entryIdx = st.plan ? st.plan.entryIdx : findEntry(j, v.x, v.y, v.heading);
      reqOut.blockId = -1;
      if (!ctx.requestEntry(j.id, entryIdx, st.plan ? st.plan.turn : 0, reqOut)) {
        st.yielding = true;
        stopGap = info.distToLine;
        st.blockId = reqOut.blockId;
      }
    }
  }
  st.stopGap = stopGap;
  if (info.inJunction) { if (st.commitT < 0) st.commitT = ctx.t; }
  else if (info.distToLine >= 0 || !info.junction) st.commitT = -1;
  // 等待计时
  if (v.speed < 0.6 && stopGap >= 0 && stopGap < 5) {
    if (st.waitingSince < 0) st.waitingSince = ctx.t;
  } else {
    st.waitingSince = -1;
  }
  // 分心：周期性轻微减速
  if (tr.distraction > 0.01) {
    const ph = Math.sin(ctx.t * 0.7 + v.id * 1.7);
    if (ph > 1 - tr.distraction * 0.5) vTarget *= 0.75;
  }
  // ---- 前车与横穿障碍：把感知到的车辆投影到我的路径上
  //   同向车按当前占用算前车；交叉 / 对向的移动车辆先做轨迹预测，预测会横穿到我路径前方的按"虚拟前车"减速
  let leadGap = Infinity;
  let leadSpeed = 0;
  let leadId = -1;
  for (const d of ctx.per.objects) {
    const o = d.vehicle;
    const sO = pathNearestS(path, o.x, o.y, Math.max(0, sMe - 2));
    if (o.id === st.blockId && sO > sMe - 1.5) {
      const gap = sO - sMe - (v.spec.len + o.spec.len) / 2;
      if (gap < leadGap) { leadGap = gap; leadSpeed = o.speed; leadId = o.id; }
      continue;
    }
    const sameDir = Math.cos(o.heading - v.heading) >= 0.85;
    if (sameDir && o.speed > 1.5 && d.dist < 30) {
      // 汇入（道路合并、浅角 / Y 形路口里两条进口道汇向相邻甚至重叠的出口、旁道车正在切进来）：
      // 同向车按当前车道占用算不出前车，按 1.5 s 后的相对位置判断——对方会落到我的路径上（且在我前方）的，按前车处理
      const tau = 1.5;
      predictAt(d, tau, predVec);
      const sP = pathNearestS(path, predVec.x, predVec.y, Math.max(0, sMe - 2));
      if (sP > sMe + 1 && sP < sMe + 8 + v.speed * tau) {
        const pp = pathPointAt(path, sP, tmpVec);
        if (Math.hypot(predVec.x - pp.x, predVec.y - pp.y) < (v.spec.wid + o.spec.wid) / 2 + 1.0) {
          const gap = Math.max(sP - sMe - (v.spec.len + o.spec.len) / 2, 0.5);
          if (gap < leadGap) { leadGap = gap; leadSpeed = o.speed; leadId = o.id; }
          continue;
        }
      }
    }
    if (!sameDir && o.speed > 1.5 && !info.inJunction) {
      // 已在我要进的同一个路口里、且比我先进入的车：按当前占用让行
      const myJ = st.plan ? st.plan.junctionId : info.junction ? info.junction.id : -1;
      const oCommitted = d.junctionId >= 0 && d.junctionId === myJ && d.inJunctionSince >= 0;
      if (!oCommitted || (st.commitT >= 0 && st.commitT <= d.inJunctionSince + 1e-6)) {
        // 只在"双方大约同时到达冲突点"时才让行：对方明显先到（早已通过）或明显后到（我先过）都不必减速
        const horizon = Math.min(2.5, Math.max(0.6, (d.dist - 6) / Math.max(v.speed, 3)));
        let cross = false;
        for (let k = 1; k <= 5 && !cross; k++) {
          const oTT = (horizon * k) / 5;
          predictAt(d, oTT, predVec);
          const sP = pathNearestS(path, predVec.x, predVec.y, Math.max(0, sMe - 2));
          const pp = pathPointAt(path, sP, tmpVec);
          if (Math.hypot(predVec.x - pp.x, predVec.y - pp.y) < 2.5 && sP > sMe + 1 && sP < sMe + 6 + v.speed * horizon) {
            const myTT = (sP - sMe) / Math.max(v.speed, 2);
            if (Math.abs(myTT - oTT) < 1.5) cross = true;
          }
        }
        if (!cross) continue;
        const gap = d.dist - 6;
        if (gap < leadGap) { leadGap = Math.max(gap, 0.5); leadSpeed = 0; leadId = o.id; }
        continue;
      }
    }
    // 最近点落在参考线末端之外（例如停在路口出口外、刚好压在车道线可见范围之外的车队）：
    // 沿末端切向延长投影，仍按占用算前车，否则会"看不见"出口处停住的车
    let sOcc = sO;
    let lat: number;
    if (sO >= path.total - 1e-3 && path.xs.length >= 2) {
      const n = path.xs.length;
      const tx = path.xs[n - 1] - path.xs[n - 2]; const ty = path.ys[n - 1] - path.ys[n - 2];
      const tl = Math.hypot(tx, ty) || 1;
      const dx = o.x - path.xs[n - 1]; const dy = o.y - path.ys[n - 1];
      const along = (dx * tx + dy * ty) / tl;
      if (along > 0) { sOcc = path.total + along; lat = Math.abs((-dx * ty + dy * tx) / tl); } else { lat = Math.hypot(dx, dy); }
    } else {
      const p = pathPointAt(path, sO, tmpVec);
      lat = Math.hypot(o.x - p.x, o.y - p.y);
    }
    if (lat < (v.spec.wid + o.spec.wid) / 2 + 0.7 && sOcc > sMe - 1.0) {
      const gap = sOcc - sMe - (v.spec.len + o.spec.len) / 2;
      if (gap < leadGap) { leadGap = gap; leadSpeed = o.speed; leadId = o.id; }
    } else if (!sameDir && o.speed <= 1.5 && !info.inJunction && d.dist < 25 && d.dist - 5 < leadGap) {
      // 停住 / 极慢的横向车（例如正在掉头的车）横在近处 → 按距离当作障碍
      leadGap = d.dist - 5; leadSpeed = 0; leadId = o.id;
    }
  }
  st.leadId = leadId;
  st.leadGap = leadGap;
  // ---- 超车变道决策（多车道、非路口、前车慢；基于预测检查目标车道）
  if (!info.inJunction && !st.laneChanging && !st.uTurn && st.plan === null && LANES_PER_DIR[info.cls] > 1 && (info.distToLine < 0 || info.distToLine > 22)) {
    const lanes = LANES_PER_DIR[info.cls];
    if (leadId >= 0 && leadGap < 30 && leadSpeed < vTarget - 2 && ctx.rng.next() < tr.laneEager * 0.15) {
      for (const cand of [st.laneIdx + 1, st.laneIdx - 1]) {
        if (cand < 0 || cand >= lanes) continue;
        const off = laneOffset(info.cls, cand);
        if (laneClear(ctx, off - st.laneOff, v.speed)) { startLaneChange(st, off, cand); break; }
      }
    }
  }
  // ---- 纵向控制：IDM（有前车）或 P 控制（无前车），叠加停车线 / 弹着减速剖面
  const aMax = Math.min(tr.aMax, v.spec.amax);
  const bConf = Math.min(tr.bConf, v.spec.bmax);
  let a: number;
  if (leadId >= 0) {
    const gap = Math.max(leadGap, 0.3);
    const dv = v.speed - leadSpeed;
    const sStar = tr.s0 + Math.max(0, v.speed * tr.T + (v.speed * dv) / (2 * Math.sqrt(aMax * bConf)));
    a = aMax * (1 - Math.pow(v.speed / Math.max(vTarget, 1), 4) - (sStar / gap) * (sStar / gap));
  } else {
    a = clamp(1.4 * (vTarget - v.speed), -bConf, aMax);
  }
  if (stopGap > 0) {
    // 停车点：跟踪减速剖面 v_allow = sqrt(2·b·gap)（b = 0.9·舒适减速度，停车点前 1 m 停住）
    const gap = Math.max(stopGap - 1.0, 0);
    const bProf = bConf * 0.9;
    const vAllow = Math.sqrt(2 * bProf * gap);
    a = Math.min(a, -bProf + (vAllow - v.speed) / 0.4);
    if (gap < 0.3 && v.speed < 0.5) a = Math.min(a, -v.spec.bmax);
  }
  a = clamp(a, -v.spec.bmax, v.spec.bmax);
  st.targetSpeed = vTarget;
  st.leadSpeed = leadSpeed;
  // 平滑期望车速（供行为克隆作为标签）：目标速度、停车剖面、前车间距三者取最小
  {
    let vd = vTarget;
    if (stopGap > 0) vd = Math.min(vd, Math.sqrt(2 * bConf * 0.9 * Math.max(stopGap - 1.0, 0)));
    if (leadId >= 0) vd = Math.min(vd, leadSpeed + Math.sqrt(2 * bConf * Math.max(leadGap - tr.s0, 0)));
    st.desiredSpeed = Math.max(0, vd);
  }
  // ---- 横向控制：纯追踪（前视距离随车速增大；高速弯道误差见 bench-drive 的 latRms）
  const Ld = clamp(LD_A + LD_B * v.speed, 3.5, LD_MAX);
  const tgt = pathPointAt(path, sMe + Ld, tmpVec);
  const alpha = signedAngle(Math.cos(v.heading), Math.sin(v.heading), tgt.x - v.x, tgt.y - v.y);
  const steer = clamp(Math.atan2(2 * v.spec.wheelbase * Math.sin(alpha), Ld), -v.spec.steerMax, v.spec.steerMax);
  st.status = st.uTurn ? '掉头' : st.signal === 2 ? '红灯' : st.yielding ? '让行' : st.status === '路口外等待' && stopGap >= 0 && !info.inJunction ? '路口外等待' : info.inJunction ? (st.plan && st.plan.turn === 1 ? '左转' : st.plan && st.plan.turn === 2 ? '右转' : '通过路口') : st.laneChanging ? '变道' : leadId >= 0 ? '跟车' : '巡航';
  return { steer, accel: a };
}

/** 参考线从车辆当前位置出发汇入车道：把前 BLEND 米的点按比例向车辆侧向偏移，避免换线（驶出路口 / 变道结束）瞬间参考线在车旁"跳一下" */
const BLEND = 10;
function blendFromVehicle(lane: Path, v: Vehicle): void {
  const n = lane.xs.length;
  if (n < 3 || lane.total < 4) return;
  const tx = lane.xs[1] - lane.xs[0]; const ty = lane.ys[1] - lane.ys[0];
  const tl = Math.hypot(tx, ty) || 1;
  const nx = -ty / tl; const ny = tx / tl; // 左法向
  const e0 = (v.x - lane.xs[0]) * nx + (v.y - lane.ys[0]) * ny; // 车辆相对参考线起点的横向偏移（左正）
  if (Math.abs(e0) < 0.05) return;
  for (let i = 0; i < n && lane.cum[i] < BLEND; i++) {
    const w = 1 - lane.cum[i] / BLEND;
    lane.xs[i] += nx * e0 * w; lane.ys[i] += ny * e0 * w;
  }
}

function startLaneChange(st: DriveState, offTo: number, laneIdx: number): void {
  st.laneOffFrom = st.laneOff; st.laneOffTo = offTo; st.laneT = 0; st.laneChanging = true; st.laneIdx = laneIdx;
}

/** 目标车道（相对本车道横向平移 shift）在我周围是否安全：前方 14 m 无车，后方来车按 2 s 预测不会追上 */
function laneClear(ctx: DriveContext, shift: number, speed: number): boolean {
  const v = ctx.v;
  for (const d of ctx.per.objects) {
    const o = d.vehicle;
    const dx = o.x - v.x; const dy = o.y - v.y;
    const s = dx * v.fwdX + dy * v.fwdY;
    const l = dx * v.rightX + dy * v.rightY;
    if (Math.abs(l - shift) > 2.1) continue;
    if (s >= 0 && s < 14) return false;
    if (s < 0 && s > -18) {
      if (o.speed > speed - 1 && -s - o.spec.len < 12) return false;
      predictAt(d, 2, predVec);
      const s2 = (predVec.x - v.x) * v.fwdX + (predVec.y - v.y) * v.fwdY;
      if (s2 > -4 - o.spec.len) return false;
    }
  }
  return true;
}

/** 出口车道是否被堵：把感知到的车辆投影到路口参考路径上，驶出路口处（贝塞尔段结束后 9 m 内）有停住（< 0.5 m/s）的车，
 *  进去就会卡在路口里 */
function exitLaneBlocked(ctx: DriveContext, plan: JunctionPlan): boolean {
  const p = plan;
  for (const d of ctx.per.objects) {
    const o = d.vehicle;
    if (o.speed > 0.5) continue;
    const sO = pathNearestS(p.path, o.x, o.y, Math.max(0, p.approachLen - 2));
    if (sO < p.approachLen + 2 || sO > p.exitS + 9) continue;
    const pt = pathPointAt(p.path, sO, tmpVec);
    if (Math.hypot(o.x - pt.x, o.y - pt.y) < (ctx.v.spec.wid + o.spec.wid) / 2 + 0.7) return true;
  }
  return false;
}

/** 无信号路口附近（40 m 内）是否有其他车辆在移动或等待 */
function crossTraffic(ctx: DriveContext, j: Junction): boolean {
  for (const d of ctx.per.objects) {
    const o = d.vehicle;
    const dj = Math.hypot(o.x - j.x, o.y - j.y);
    if (dj > 40) continue;
    if (o.speed > 1 || d.inJunctionSince >= 0) return true;
    if (dj < 26) return true; // 停在别的进口道前排队
  }
  return false;
}

/** 50 Hz 反应式紧急避让：正前方（范围随车速增大：4 m + 0.5 s 车程）有车身重叠风险的车 → 返回加速度上限，否则返回 null */
export function reactiveAccel(v: Vehicle, objects: Detected[]): number | null {
  const emRange = 4 + 0.5 * v.speed;
  const fx = Math.cos(v.heading); const fy = Math.sin(v.heading);
  let best: number | null = null;
  for (const d of objects) {
    const o = d.vehicle;
    const dx = o.x - v.x; const dy = o.y - v.y;
    const rr = emRange + 5;
    if (dx * dx + dy * dy > rr * rr) continue;
    const ahead = dx * fx + dy * fy;
    const side = Math.abs(-dx * fy + dy * fx);
    const gap = ahead - (v.spec.len + o.spec.len) / 2;
    if (ahead > 0 && side < (v.spec.wid + o.spec.wid) / 2 + 0.5 && gap < emRange) {
      const need = -Math.min(v.spec.bmax * 0.6, 1.5 * (emRange - gap) + 1);
      if (best === null || need < best) best = need;
    }
  }
  return best;
}

export type { Perception };
