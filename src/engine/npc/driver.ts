// 脚本级“超级司机”：纯追踪转向 + IDM 跟驰 + 路口让行 / 信号灯 + 车道保持与变道 + 尽头掉头。
// 这是 NPC 的驾驶内核，也是主车行为克隆阶段的教师；行为差异由 12 维基因组（traits）调制。

import type { World, Junction, JunctionEntry, Path } from '../world.ts';
import { newPath, pathClear, pathPush, pathPointAt, pathNearestS } from '../world.ts';
import { HALF_WIDTH, LANES_PER_DIR, SPEED_LIMIT, type RoadClass } from '../citynn.ts';
import type { Vehicle } from '../vehicle.ts';
import { clamp, smoothstep, signedAngle, cubicBezier, type Vec2 } from '../math.ts';
import type { Rng } from '../rng.ts';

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

/** 教师基因组：稳健、守规矩 */
export function teacherGenome(out = new Float32Array(GENE_COUNT)): Float32Array {
  const t = [0.45, 0.62, 0.5, 0.4, 0.55, 0.65, 0.3, 0.5, 0.5, 0.6, 0.6, 0.0];
  for (let i = 0; i < GENE_COUNT; i++) out[i] = t[i];
  return out;
}

export type Turn = 0 | 1 | 2; // 直行 / 左 / 右
export interface JunctionPlan {
  junctionId: number;
  entryIdx: number;
  exitIdx: number;
  turn: Turn;
  path: Path;
  s: number;
  /** 从路径起点到进口道（停车线 + 1.5 m）的弧长 */
  approachLen: number;
  laneIdxOut: number;
  targetSpeed: number;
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
  world: World;
  v: Vehicle;
  t: number;
  dt: number;
  others: Vehicle[];
  states: (DriveState | null)[];
  traits: Traits;
  rng: Rng;
  /** 路口预约（由仿真核心提供）：返回 true 表示允许驶入；拒绝时 out.blockId 为阻挡我的车辆 id */
  requestEntry?: (jId: number, entryIdx: number, turn: Turn, out?: { blockId: number }) => boolean;
  /** 导航目标（战争之城检查站）：出口选择偏向目标方向 */
  goal?: { x: number; y: number } | null;
  /** 弹着预警（战争之城）：{x, y, tImpact} */
  threats?: { x: number; y: number; tImpact: number }[];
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
const straightBuf: Path = newPath();
const nextBuf: Path = newPath();
const reqOut = { blockId: -1 };
const tmpVec: Vec2 = { x: 0, y: 0 };

function copyPath(src: Path, dst: Path): void {
  pathClear(dst);
  for (let i = 0; i < src.xs.length; i++) pathPush(dst, src.xs[i], src.ys[i]);
  dst.cls = src.cls;
  dst.endsAtBoundary = src.endsAtBoundary;
  dst.clsOut = src.clsOut;
}

/** 找到某辆车驶入路口 j 时对应的进口道（行驶方向与进口道外向方向相反） */
export function findEntry(j: Junction, x: number, y: number, heading: number, hintX?: number, hintY?: number): number {
  // 优先：行驶方向反平行于进口道外向方向、且最接近 hint（车道路径与路口边界的交点）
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

/** 构建本 tick 的行驶路径（车道保持 / 路口贝塞尔 + 出口车道），并给出路口上下文 */
export function buildRoute(ctx: DriveContext, st: DriveState, path: Path, info: RouteInfo): void {
  const v = ctx.v;
  const world = ctx.world;
  info.inJunction = false; info.junction = null; info.entry = null; info.distToLine = -1; info.deadEnd = false; info.approachingDeadEnd = false;
  info.nextJunction = null; info.distToNext = -1;
  info.cls = world.classAt(v.x, v.y);
  if (st.plan) {
    const p = st.plan;
    // 进度只允许在 [s-1, s+2.5] 窗口内推进，避免急弯处跳到路径后段
    const s = pathNearestS(p.path, v.x, v.y, Math.max(0, p.s - 1), p.s + 2.5);
    p.s = s;
    if (s >= p.path.total - 4.0) {
      st.plan = null;
      st.laneIdx = p.laneIdxOut;
      st.laneOff = st.laneOffTo = st.laneOffFrom = laneOffset(p.path.clsOut, p.laneIdxOut);
      st.laneT = 1;
      st.laneChanging = false;
    } else {
      copyPath(p.path, path);
      const j = world.junction(p.junctionId);
      info.junction = j;
      info.entry = j && p.entryIdx < j.entries.length ? j.entries[p.entryIdx] : null;
      // 是否越过停车线：用车辆在进口道内向上的投影判断（停车线在进口道边界点后方 1.5 m）
      if (info.entry) {
        const e = info.entry;
        const along = (v.x - e.x) * -e.dx + (v.y - e.y) * -e.dy;
        info.inJunction = along > -1.5;
        info.distToLine = info.inJunction ? -1 : -along - 3.0;
      } else {
        info.inJunction = true;
        info.distToLine = -1;
      }
      // 前瞻：驶过停车线后，沿出口车道向前看 40 m，找紧邻的下一个路口（到其停车线的距离）
      if (info.inJunction && s > p.approachLen - 2) {
        const n = p.path.xs.length;
        if (n >= 2) {
          const hd = Math.atan2(p.path.ys[n - 1] - p.path.ys[n - 2], p.path.xs[n - 1] - p.path.xs[n - 2]);
          if (world.lanePath(p.path.xs[n - 1], p.path.ys[n - 1], hd, laneOffset(p.path.clsOut, p.laneIdxOut), 40, nextBuf)) {
            for (let i = 1; i < nextBuf.xs.length; i++) {
              const nid = world.junctionIdAt(nextBuf.xs[i], nextBuf.ys[i]);
              if (nid < 0 || nid === p.junctionId) continue;
              const nj = world.junction(nid);
              if (nj && nj.entries.length >= 2) { info.nextJunction = nj; info.distToNext = (p.path.total - s) + nextBuf.cum[i] - 3; }
              break;
            }
          }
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
  // 车道保持路径
  const lane = world.lanePathBuf;
  const ok = world.lanePath(v.x, v.y, v.heading, st.laneOff, 70, lane);
  if (!ok || lane.xs.length < 2) {
    pathClear(path);
    pathPush(path, v.x, v.y);
    pathPush(path, v.x + Math.cos(v.heading) * 5, v.y + Math.sin(v.heading) * 5);
    info.s = 0;
    info.deadEnd = true;
    return;
  }
  info.cls = lane.cls;
  // 前方路口：沿车道扫描；外侧车道可能擦过路口区域，再沿中心线扫一遍
  let jS = -1;
  let jId = -1;
  for (let i = 1; i < lane.xs.length; i++) {
    const id = world.junctionIdAt(lane.xs[i], lane.ys[i]);
    if (id >= 0) { jS = lane.cum[i]; jId = id; break; }
  }
  if (jId < 0 && Math.abs(st.laneOff) > 0.3 && world.lanePath(v.x, v.y, v.heading, 0, 70, straightBuf)) {
    for (let i = 1; i < straightBuf.xs.length; i++) {
      const id = world.junctionIdAt(straightBuf.xs[i], straightBuf.ys[i]);
      if (id >= 0) { jS = straightBuf.cum[i]; jId = id; break; }
    }
  }
  if (jS < 0 || jS > 34) {
    copyPath(lane, path);
    info.s = 0;
    info.deadEnd = lane.total < 6 && !lane.endsAtBoundary;
    info.approachingDeadEnd = lane.total < 22 && !lane.endsAtBoundary;
    return;
  }
  const j = world.junction(jId);
  info.distToLine = jS - 3.0;
  info.junction = j;
  if (!j || j.entries.length < 2) {
    copyPath(lane, path);
    info.s = 0;
    return;
  }
  // 规划路口：选出口
  const hitIdx = Math.min(lane.xs.length - 1, Math.max(0, lane.xs.findIndex((_, i) => lane.cum[i] >= jS)));
  const entryIdx = findEntry(j, v.x, v.y, v.heading, lane.xs[hitIdx], lane.ys[hitIdx]);
  const entry = j.entries[entryIdx];
  info.entry = entry;
  const inDirX = -entry.dx;
  const inDirY = -entry.dy;
  // 出口候选：排除掉头出口与“断头路”出口（前方 40 m 内到头且不在区块光晕边界上）
  const exitsAll: { idx: number; turn: Turn; w: number; dead: boolean }[] = [];
  for (let e = 0; e < j.entries.length; e++) {
    if (e === entryIdx) continue;
    const ex = j.entries[e];
    const a = signedAngle(inDirX, inDirY, ex.dx, ex.dy);
    if (Math.abs(a) > 2.5) continue; // 掉头出口不选
    const turn: Turn = a < -0.6 ? 1 : a > 0.6 ? 2 : 0;
    const dead = world.isDeadEnd(ex.x, ex.y, Math.atan2(ex.dy, ex.dx), 400);
    exitsAll.push({ idx: e, turn, w: turn === 0 ? 0.62 : turn === 1 ? ctx.traits.pLeft : ctx.traits.pRight, dead });
  }
  const exits = exitsAll.some((e) => !e.dead) ? exitsAll.filter((e) => !e.dead) : exitsAll;
  if (exits.length === 0) {
    copyPath(lane, path);
    info.s = 0;
    return;
  }
  // 目标导向：出口方向与"路口→目标"方向的夹角越小权重越大（exp(4·cos)），无目标时按转向偏好
  let pick: { idx: number; turn: Turn; w: number; dead: boolean } | null = null;
  if (ctx.goal) {
    // 目标导向：85% 选与"路口→目标"方向最一致的出口（平局按转向偏好），其余按 exp(3.5·cos) 加权随机，
    // 保证检查站任务能沿路网到达，同时保留一点随机性
    const gx = ctx.goal.x - j.x; const gy = ctx.goal.y - j.y;
    const gl = Math.hypot(gx, gy) || 1;
    let best = -Infinity;
    for (const e of exits) {
      const en = j.entries[e.idx];
      const dot = (en.dx * gx + en.dy * gy) / gl;
      e.w *= Math.exp(3.5 * dot);
      if (dot > best + 0.05 || (Math.abs(dot - best) <= 0.05 && pick && e.w > pick.w)) { best = dot; pick = e; }
    }
    if (ctx.rng.next() < 0.85 && pick) { /* 使用最优出口 */ } else pick = null;
  }
  if (!pick) {
    let total = 0;
    for (const e of exits) total += e.w;
    let r = ctx.rng.next() * total;
    pick = exits[0];
    for (const e of exits) { r -= e.w; if (r <= 0) { pick = e; break; } }
  }
  let ex = j.entries[pick.idx];
  const outLanes = LANES_PER_DIR[ex.cls];
  let laneIdxOut = pick.turn === 0 && st.laneIdx >= 0 ? Math.min(st.laneIdx, outLanes - 1) : Math.round(ctx.traits.lanePref * (outLanes - 1));
  if (pick.turn === 2) laneIdxOut = outLanes - 1;
  if (pick.turn === 1) laneIdxOut = 0;
  // 多车道道路上左转必须从内侧车道出发：距离不足则改选直行 / 右转
  const inLanes = LANES_PER_DIR[entry.cls];
  const curIdx = st.laneIdx >= 0 ? st.laneIdx : Math.round(ctx.traits.lanePref * (inLanes - 1));
  if (pick.turn === 1 && inLanes > 1 && curIdx !== 0 && jS < 26) {
    const alt = exits.filter((e) => e.turn !== 1);
    if (alt.length > 0) { pick = alt[ctx.rng.int(alt.length)]; }
  }
  // 进入路口前的车道：右转走外侧、左转走内侧（若距离允许则先变道）
  let laneIdxIn = curIdx;
  if (pick.turn === 2) laneIdxIn = inLanes - 1;
  if (pick.turn === 1) laneIdxIn = 0;
  const offIn = laneOffset(entry.cls, laneIdxIn);
  if (jS > 22 && Math.abs(offIn - st.laneOffTo) > 0.5) {
    st.laneOffFrom = st.laneOff;
    st.laneOffTo = offIn;
    st.laneT = 0;
    st.laneChanging = true;
    st.laneIdx = laneIdxIn;
  }
  ex = j.entries[pick.idx];
  const offOut = laneOffset(ex.cls, laneIdxOut);
  const jpath = newPath();
  jpath.clsOut = ex.cls;
  jpath.cls = entry.cls;
  for (let i = 0; i < lane.xs.length; i++) {
    if (lane.cum[i] > jS - 0.5) break;
    pathPush(jpath, lane.xs[i], lane.ys[i]);
  }
  const approachLen = jpath.total;
  const ox = ex.dx; const oy = ex.dy;
  const orx = -oy; const ory = ox;
  const p3x = ex.x + orx * offOut; const p3y = ex.y + ory * offOut;
  {
    // 统一使用经过路口质心附近的二次贝塞尔（直行时近似直线）；若路径靠近其他进口道的等待区，则把中点推离
    const rx = inDirY; const ry = -inDirX;
    const p0x = entry.x + rx * st.laneOff; const p0y = entry.y + ry * st.laneOff;
    let pmx = j.x; let pmy = j.y;
    // 其他进口道的等待区（停车线后方、车道中心处，再向后延伸）
    const waitZones: number[] = [];
    for (let e2 = 0; e2 < j.entries.length; e2++) {
      if (e2 === entryIdx || e2 === pick.idx) continue;
      const en2 = j.entries[e2];
      for (const back of [2.5, 5.5]) {
        const rx2 = -en2.dy; const ry2 = en2.dx; // 该进口道行驶方向（内向）的右侧
        waitZones.push(en2.x - en2.dx * back + rx2 * 1.9, en2.y - en2.dy * back + ry2 * 1.9);
      }
    }
    for (let iter = 0; iter < 3; iter++) {
      let minD = Infinity; let worst = -1;
      for (let q = 0; q <= 10; q++) {
        const t = q / 10; const mt = 1 - t;
        const bx = mt * mt * p0x + 2 * t * mt * pmx + t * t * p3x; const by = mt * mt * p0y + 2 * t * mt * pmy + t * t * p3y;
        for (let z = 0; z < waitZones.length; z += 2) {
          const d = Math.hypot(bx - waitZones[z], by - waitZones[z + 1]);
          if (d < minD) { minD = d; worst = z; }
        }
      }
      if (minD >= 4.5 || worst < 0) break;
      const awayX = j.x - waitZones[worst]; const awayY = j.y - waitZones[worst + 1];
      const al = Math.hypot(awayX, awayY) || 1;
      pmx += (awayX / al) * 3; pmy += (awayY / al) * 3;
    }
    const N = 28;
    for (let i = 0; i <= N; i++) {
      const t = i / N;
      const mt = 1 - t;
      tmpVec.x = mt * mt * p0x + 2 * t * mt * pmx + t * t * p3x;
      tmpVec.y = mt * mt * p0y + 2 * t * mt * pmy + t * t * p3y;
      pathPush(jpath, tmpVec.x, tmpVec.y);
    }
  }
  {
    const headingOut = Math.atan2(oy, ox);
    if (world.lanePath(ex.x, ex.y, headingOut, offOut, 8, exitBuf)) {
      for (let i = 1; i < exitBuf.xs.length; i++) pathPush(jpath, exitBuf.xs[i], exitBuf.ys[i]);
    }
  }
  st.plan = {
    junctionId: jId, entryIdx, exitIdx: pick.idx, turn: pick.turn, path: jpath, s: 0, approachLen, laneIdxOut,
    targetSpeed: pick.turn === 0 ? 9 : pick.turn === 1 ? 6.5 : 5,
  };
  copyPath(jpath, path);
  info.s = 0;
}


/** 脚本驾驶决策：返回 {steer(目标前轮转角 rad), accel(期望加速度 m/s²)} */
export function drive(ctx: DriveContext, st: DriveState, path: Path, info: RouteInfo): { steer: number; accel: number } {
  const v = ctx.v;
  const world = ctx.world;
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
  // 变道进度
  if (st.laneChanging) {
    st.laneT = Math.min(1, st.laneT + ctx.dt / 1.6);
    st.laneOff = st.laneOffFrom + (st.laneOffTo - st.laneOffFrom) * smoothstep(st.laneT);
    if (st.laneT >= 1) { st.laneChanging = false; st.laneOff = st.laneOffTo; }
  }
  st.blinker = st.plan ? (st.plan.turn === 1 ? 1 : st.plan.turn === 2 ? 2 : 0) : st.laneChanging ? (st.laneOffTo > st.laneOffFrom ? 2 : 1) : 0;
  // 目标速度
  let vTarget = SPEED_LIMIT[info.cls] * tr.vFactor;
  if (!info.inJunction && info.distToLine >= 0 && info.distToLine < 30) vTarget = Math.min(vTarget, 7.5);
  // 出口处紧邻下一个路口：提前把车速压到 6 m/s，保证下一路口的信号 / 让行停车来得及
  if (info.distToNext >= 0 && info.distToNext < 30) vTarget = Math.min(vTarget, 6);
  const sMe = st.plan || st.uTurn ? info.s : pathNearestS(path, v.x, v.y);
  info.s = sMe;
  // 曲率限速：前方 4/14/24 m 三点的方向变化
  if (!info.inJunction && path.total > sMe + 24) {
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
    // 回车场内的泪滴形掉头：前进 6 m、向左回旋、回到对向车道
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
  // 前方路口：信号灯 / 让行
  let stopGap = -1;
  // 战争之城：弹着点在前进路径上（2.5 s 内落地）→ 在弹着点前 9 m 停住等待；已越过则继续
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
    if (j.signalized) {
      const sig = world.signalState(j, info.entry, ctx.t);
      st.signal = sig;
      // 红灯必须停（除非已越过停车线）；黄灯：舒适减速停不住、且需要超过 0.8·bmax 才停住时才通过
      // 黄灯：已停住或低速且在线前 → 继续等待；否则只有在舒适减速停不住且需要超过 0.8·bmax 时才通过
      const stopFor = sig === 2 ? info.distToLine > -0.5 : sig === 1 ? (v.speed < 1.0 && info.distToLine > -0.5 ? true : canStop(v.spec.bmax * 0.8)) : false;
      if (stopFor) stopGap = info.distToLine;
    }
    // 预约制：信号允许通行（或无信号）时，还需路口内无冲突车且没有更早的申请者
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
  // 驶入路口的时刻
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
  // 前车（路径投影）
  let leadGap = Infinity;
  let leadSpeed = 0;
  let leadId = -1;
  for (let i = 0; i < ctx.others.length; i++) {
    const o = ctx.others[i];
    if (o === v) continue;
    const ddx = o.x - v.x; const ddy = o.y - v.y;
    if (ddx * ddx + ddy * ddy > 70 * 70) continue;
    // 交叉 / 对向车流不作为“前车”：路口通行次序由让行逻辑与驶入次序决定，
    // 只有已经驶入同一路口且先于我驶入的车才需要我在路口内让它先行。
    // 但停着（或极慢）且横在我路径上的车（例如邻接路口排队等待的车）必须当作障碍，否则会撞上。
    const sO = pathNearestS(path, o.x, o.y, Math.max(0, sMe - 2));
    // 让行对象（汇入 / 交叉的冲突车）：不论横向偏移与航向，按它在我路径上的投影当作前车，避免在汇入点撞上
    if (o.id === st.blockId && sO > sMe - 1.5) {
      const gap = sO - sMe - (v.spec.len + o.spec.len) / 2;
      if (gap < leadGap) { leadGap = gap; leadSpeed = o.speed; leadId = o.id; }
      continue;
    }
    if (Math.cos(o.heading - v.heading) < 0.85 && o.speed > 1.5) {
      const os = ctx.states[i];
      const oCommitted = os !== null && os.plan !== null && st.plan !== null && os.plan.junctionId === st.plan.junctionId && os.commitT >= 0;
      if (!oCommitted || st.commitT >= 0 && st.commitT <= (os as DriveState).commitT + 1e-6) continue;
    }
    const p = pathPointAt(path, sO, tmpVec);
    const lat = Math.hypot(o.x - p.x, o.y - p.y);
    if (lat < (v.spec.wid + o.spec.wid) / 2 + 0.7 && sO > sMe - 1.0) {
      const gap = sO - sMe - (v.spec.len + o.spec.len) / 2;
      if (gap < leadGap) { leadGap = gap; leadSpeed = o.speed; leadId = o.id; }
    }
  }
  st.leadId = leadId;
  st.leadGap = leadGap;
  // 变道决策（多车道、非路口、前车慢）
  if (!info.inJunction && !st.laneChanging && !st.uTurn && st.plan === null && LANES_PER_DIR[info.cls] > 1 && (info.distToLine < 0 || info.distToLine > 22)) {
    const lanes = LANES_PER_DIR[info.cls];
    if (leadId >= 0 && leadGap < 30 && leadSpeed < vTarget - 2 && ctx.rng.next() < tr.laneEager * 0.15) {
      for (const cand of [st.laneIdx + 1, st.laneIdx - 1]) {
        if (cand < 0 || cand >= lanes) continue;
        const off = laneOffset(info.cls, cand);
        const shift = off - st.laneOff;
        let blocked = false;
        for (const o of ctx.others) {
          if (o === v) continue;
          const s = (o.x - v.x) * v.fwdX + (o.y - v.y) * v.fwdY;
          const l = (o.x - v.x) * v.rightX + (o.y - v.y) * v.rightY;
          if (Math.abs(l - shift) < 2.1 && ((s > -15 && s < 0 && o.speed > v.speed - 1) || (s >= 0 && s < 14))) { blocked = true; break; }
        }
        if (!blocked) {
          st.laneOffFrom = st.laneOff; st.laneOffTo = off; st.laneT = 0; st.laneChanging = true; st.laneIdx = cand;
          break;
        }
      }
    }
  }
  // 纵向控制：IDM（有前车）或 P 控制（无前车），叠加停车线虚拟前车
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
    // 停车线：跟踪减速剖面 v_allow = sqrt(2·b·gap)（b = 0.9·舒适减速度，线前 0.3 m 停住）。
    // 剖面上匀减速 −b；偏离剖面按 1/0.4 s 的比例修正（高于剖面刹得更狠，低于剖面少刹），模型无滚动阻力，必须主动跟踪而不能“滑行”
    const gap = Math.max(stopGap - 1.0, 0);
    const bProf = bConf * 0.9;
    const vAllow = Math.sqrt(2 * bProf * gap);
    a = Math.min(a, -bProf + (vAllow - v.speed) / 0.4);
    if (gap < 0.3 && v.speed < 0.5) a = Math.min(a, -v.spec.bmax);
  }
  // 近距离紧急避让：正前方（范围随车速增大：4 m + 0.5 s 车程）有车身重叠风险的车 → 强减速
  const emRange = 4 + 0.5 * v.speed;
  for (let i = 0; i < ctx.others.length; i++) {
    const o = ctx.others[i];
    if (o === v) continue;
    const dx = o.x - v.x; const dy = o.y - v.y;
    const rr = emRange + 5;
    if (dx * dx + dy * dy > rr * rr) continue;
    const ahead = dx * Math.cos(v.heading) + dy * Math.sin(v.heading);
    const side = Math.abs(-dx * Math.sin(v.heading) + dy * Math.cos(v.heading));
    const gap = ahead - (v.spec.len + o.spec.len) / 2;
    if (ahead > 0 && side < (v.spec.wid + o.spec.wid) / 2 + 0.5 && gap < emRange) {
      a = Math.min(a, -Math.min(v.spec.bmax * 0.6, 1.5 * (emRange - gap) + 1));
    }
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
  // 横向控制：纯追踪
  const Ld = clamp(2.5 + 0.75 * v.speed, 3.5, 12);
  const tgt = pathPointAt(path, sMe + Ld, tmpVec);
  const alpha = signedAngle(Math.cos(v.heading), Math.sin(v.heading), tgt.x - v.x, tgt.y - v.y);
  const steer = clamp(Math.atan2(2 * v.spec.wheelbase * Math.sin(alpha), Ld), -v.spec.steerMax, v.spec.steerMax);
  st.status = st.uTurn ? '掉头' : st.signal === 2 ? '红灯' : st.yielding ? '让行' : info.inJunction ? (st.plan && st.plan.turn === 1 ? '左转' : st.plan && st.plan.turn === 2 ? '右转' : '通过路口') : st.laneChanging ? '变道' : leadId >= 0 ? '跟车' : '巡航';
  return { steer, accel: a };
}
