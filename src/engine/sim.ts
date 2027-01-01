// 仿真核心：固定步长（物理 50 Hz，控制 10 Hz），确定性随机流，NPC 生成/回收，
// 碰撞（车辆 SAT / 静态格）与事件记录，回合终止条件。浏览器与 Node 共用，不依赖 DOM。

import { World, SURF, newPath, pathClear, pathNearestS, type Path } from './world.ts';
import { City, HALF_WIDTH, LANES_PER_DIR, SPEED_LIMIT } from './citynn.ts';
import { Vehicle, SPECS, NPC_KINDS, NPC_KIND_WEIGHTS, NPC_KINDS_WAR, NPC_KIND_WEIGHTS_WAR, type SpecKind, type VehicleSpec } from './vehicle.ts';
import { Rng, hash32 } from './rng.ts';
import { obbOverlap, type ObbCorners } from './math.ts';
import { drive, buildRoute, newDriveState, traits, defaultGenome, teacherGenome, findEntry, laneOffset, reactiveAccel, type DriveState, type DriveContext, type RouteInfo, type Traits, type JunctionPlan } from './npc/driver.ts';
import { GOD_IN, smoothPdp, godSensors, fuseVehicleOccupancy, instinctSpeed, godLabels, godForward, pdpInput, decodeTrajectory, trackTrajectory, instinctAccel, newStackBuffers, teacherTrajectory, type AvStack, type StackBuffers, type TrajPoint } from './av/stack.ts';
import { perceive, newPerception, type Perception, type TrackInfo } from './av/perceive.ts';
import { observe, OBS_DIM, RAYS, castRay, type RayHit } from './sensors.ts';
import type { Mlp } from './nn.ts';

export const DT = 0.02;
export const CONTROL_EVERY = 5;
/** 就地恢复的最长时长（s）：刹停后即重新规划 */
export const RECOVER_MAX = 3.0;
export const CONTROL_DT = DT * CONTROL_EVERY;
/** 策略输出的期望车速上限（m/s） */
export const V_DES_MAX = 25;

export type EgoMode = 'script' | 'policy' | 'manual' | 'none';

export interface SimConfig {
  city: City;
  episodeSeed: number;
  npcCount?: number;
  horizon?: number;
  egoMode: EgoMode;
  policy?: Mlp | null;
  npcGenomes?: Float32Array[];
  world?: World;
  /** 策略模式下同时计算教师动作（DAgger 数据采集） */
  dagger?: boolean;
  /** 战争之城：弹着预警、检查站任务 */
  war?: boolean;
  /** 连续驾驶（默认开启）：碰撞 / 闯灯 / 卡死 / 被弹着只记事件并就地恢复继续行驶，不结束回合；到达 horizon 才结束 */
  continuous?: boolean;
  /** ADS 风格全栈（GOD 大网 → PDP）：给出时策略模式改用全栈驾驶 */
  stack?: AvStack | null;
  /** 每个控制周期记录全栈训练样本（GOD 的传感器输入 / 自动标注标签、教师的轨迹标签） */
  recordStack?: boolean;
  /** 主车生成点附近搜索的起点（默认城市中心） */
}

/** 全栈训练样本（每个控制周期一条） */
export interface StackSample {
  /** GOD 原始传感器输入（GOD_IN 维） */
  godIn: Float32Array;
  /** GOD 自动标注标签（GOD_OUT 维；无感知结果时为 null） */
  godLabel: Float32Array | null;
  /** 教师轨迹标签（PDP_OUT 维）：各站前向方向 + 允许车速 */
  pdpAct: Float32Array;
  /** 自车状态 [车速/30, 上次转向, 上次加速度/6] */
  ego: Float32Array;
  /** 导航 [目标前向, 目标右向, 限速/30] */
  nav: Float32Array;
  /** 弹着预警 [紧急度, 距离] */
  threat: Float32Array;
}

export interface SimEvent {
  t: number;
  type: 'collision' | 'hitStatic' | 'redLight' | 'nearMiss' | 'stuck' | 'npcRedLight' | 'offRoad' | 'explosion' | 'shellHit' | 'checkpoint' | 'missionComplete';
  a: number;
  b: number;
  x: number;
  y: number;
  fault: number;
}

export interface SimMetrics {
  collisions: number;
  egoCollisions: number;
  hitStatic: number;
  redLights: number;
  nearMisses: number;
  offRoadTicks: number;
  hardBrakeTicks: number;
  ticks: number;
  distance: number;
  npcRedLights: number;
  shellHits: number;
  checkpoints: number;
  /** 就地恢复次数（碰撞 / 闯灯 / 卡死 / 被弹着） */
  recoveries: number;
  /** 完成的任务数（战争之城） */
  missions: number;
}

export class Sim {
  readonly world: World;
  readonly rng: Rng;
  readonly routeRng: Rng;
  readonly cfg: SimConfig;
  readonly horizon: number;
  time = 0;
  stepCount = 0;
  controlTicks = 0;
  readonly controlDt = CONTROL_DT;
  vehicles: Vehicle[] = [];
  states: (DriveState | null)[] = [];
  npcTraits: (Traits | null)[] = [];
  npcGenomeIdx: number[] = [];
  readonly npcPaths: Path[] = [];
  readonly npcInfos: RouteInfo[] = [];
  ego: Vehicle;
  egoState: DriveState;
  events: SimEvent[] = [];
  done = false;
  doneReason = '';
  obs = new Float32Array(OBS_DIM);
  /** 教师在当前状态下的动作（dagger 模式下每个控制 tick 更新） */
  readonly teacherAct = new Float32Array(2);
  // ---- 战争之城 ----
  /** 弹着预警：{x, y, tImpact} */
  readonly shells: { x: number; y: number; tImpact: number }[] = [];
  private nextShellT = 3;
  /** 当前检查站（导航目标） */
  checkpoint: { x: number; y: number } | null = null;
  checkpointIdx = 0;
  readonly totalCheckpoints = 5;
  /** 被炸毁的 NPC 残骸（渲染用） */
  readonly warWrecks: { x: number; y: number; heading: number; kind: number; t: number }[] = [];
  /** 本 tick 新产生的爆炸（渲染特效用，由外部读取后清理） */
  explosions: { x: number; y: number; t: number }[] = [];
  /** 观测用：威胁紧急度 / 距离 */
  threatUrgency = 0;
  threatDist = 1;
  /** 最近一次雷达扫描的命中（dist, vehicle 标志）× RAYS，供渲染叠加 */
  readonly lidar = new Float32Array(RAYS * 2);
  private rayBuf: RayHit = { dist: 0, vehicle: false };
  prevSteer = 0;
  prevAccel = 0;
  /** 全栈缓冲区：GOD 输入 / 输出 / 标签、PDP 输入 / 输出 / 标签 */
  readonly stackBuf: StackBuffers = newStackBuffers();
  /** recordStack 时每个控制周期追加一条全栈样本 */
  readonly stackSamples: StackSample[] = [];
  /** PDP 输出的轨迹（世界坐标，供叠加显示） */
  pdpTraj: TrajPoint[] = [];
  manualSteer = 0;
  manualAccel = 0;
  readonly egoPath: Path = newPath();
  readonly egoInfo: RouteInfo = { inJunction: false, junction: null, entry: null, distToLine: -1, s: 0, deadEnd: false, approachingDeadEnd: false, cls: 0, nextJunction: null, distToNext: -1 };
  /** 本 tick 的路径与上一 tick 是同一条（进度奖励需要） */
  egoPathContinuity = false;
  egoOffRoad = false;
  egoSignal = -1;
  readonly metrics: SimMetrics = { collisions: 0, egoCollisions: 0, hitStatic: 0, redLights: 0, nearMisses: 0, offRoadTicks: 0, hardBrakeTicks: 0, ticks: 0, distance: 0, npcRedLights: 0, shellHits: 0, checkpoints: 0, recoveries: 0, missions: 0 };
  nextId = 1;
  /** 连续驾驶模式 */
  readonly continuous: boolean;
  /** 主车就地恢复剩余时间（> 0：刹停等待，不规划） */
  /** 就地恢复剩余时间（s）：刹停后重新规划；停稳前最多持续 RECOVER_MAX 秒 */
  private egoRecoverT = 0;
  /** 每辆车的感知结果（与 vehicles 对齐；渲染叠加可读 egoPerception） */
  readonly perceptions: (Perception | null)[] = [];
  private track: TrackInfo = { blinkers: [], yawRates: new Float32Array(16), junctionIds: new Int32Array(16), inJunctionSince: new Float64Array(16), inJunctionId: new Int32Array(16), junctionEntry: new Int32Array(16) };
  private lastJunction: number[] = [];
  private prevDistLine: number[] = [];
  private nearMissCooldown: Map<string, number> = new Map();
  // 车辆接触段：pairKey → 首次接触时间 / 最近接触时间 / 该接触段中让行倒车的车
  private contactSince: Map<string, number> = new Map();
  private contactLast: Map<string, number> = new Map();
  private pairLoser: Map<string, Vehicle> = new Map();
  private pairCounted: Set<string> = new Set();
  // 车辆与固体的接触：vehicleId → 首次接触时间；已计数的车辆集合
  private staticSince: Map<number, number> = new Map();
  private staticLast: Map<number, number> = new Map();
  private staticCounted: Set<number> = new Set();
  // 主车连续静止时间与其中合法等待（红灯 / 排队）时间
  private egoStill = 0;
  private egoStillLegit = 0;
  private cornersA: ObbCorners = { ax: 0, ay: 0, bx: 0, by: 0, cx: 0, cy: 0, dx: 0, dy: 0 };
  private cornersB: ObbCorners = { ax: 0, ay: 0, bx: 0, by: 0, cx: 0, cy: 0, dx: 0, dy: 0 };
  private mtv = { nx: 0, ny: 0, depth: 0 };
  private sampleXs = new Float64Array(9);
  private sampleYs = new Float64Array(9);
  private genomes: Float32Array[];
  private teacher: Traits;
  private policy: Mlp | null;

  constructor(cfg: SimConfig) {
    this.cfg = cfg;
    this.world = cfg.world ?? new World(cfg.city);
    this.rng = new Rng(hash32(cfg.city.seed, cfg.episodeSeed, 0x51a7f00d));
    this.routeRng = new Rng(hash32(cfg.episodeSeed, 0x7ab1));
    this.horizon = cfg.horizon ?? 45;
    this.policy = cfg.policy ?? null;
    this.genomes = cfg.npcGenomes && cfg.npcGenomes.length > 0 ? cfg.npcGenomes : [defaultGenome()];
    this.teacher = traits(teacherGenome());
    this.ego = this.spawnEgo();
    this.egoState = newDriveState();
    // 主车固定在索引 0，各并行数组保持对齐
    this.vehicles.push(this.ego);
    this.states.push(this.egoState);
    this.npcTraits.push(null);
    this.npcGenomeIdx.push(-1);
    this.lastJunction.push(-1);
    this.prevDistLine.push(1);
    this.npcPaths.push(this.egoPath);
    this.npcInfos.push(this.egoInfo);
    this.perceptions.push(newPerception());
    this.track.inJunctionSince.fill(-1);
    this.continuous = cfg.continuous ?? true;
    const n = cfg.npcCount ?? 12;
    for (let i = 0; i < n; i++) this.trySpawnNPC(12, 120, true);
  }

  /** 战争之城：把检查站放在主车规划路径的前方（约 40–70 m 处的路面点），像赛道检查点一样"顺路"出现；
   *  路径太短时退而取主车前方 60–90 m 的路面点。这样任务可以通过正常驾驶完成，而弹着预警才是真正的阻碍。 */
  private pickCheckpoint(): void {
    const path = this.egoPath;
    if (path.xs.length < 3 || path.total < 28) { this.checkpoint = null; return; } // 路径太短：等下一次规划
    // 取路径上 28 m 之外、靠近末端的点；避免落在路口区域内
    for (let k = 0; k < 4; k++) {
      const want = Math.max(28, path.total * (0.7 + this.rng.next() * 0.3));
      const i = Math.min(path.xs.length - 1, Math.max(0, Math.round((want / path.total) * (path.xs.length - 1))));
      const x = path.xs[i]; const y = path.ys[i];
      if (Math.hypot(x - this.ego.x, y - this.ego.y) >= 24 && this.world.isRoad(x, y) && this.world.junctionIdAt(x, y) < 0) {
        this.checkpoint = { x, y };
        return;
      }
    }
    this.checkpoint = null;
  }

  /** 战争之城逻辑（每个控制 tick）：弹着预警生成与落地、检查站到达判定 */
  private updateWar(): void {
    const ego = this.ego;
    // 新的弹着预警：偏向主车前方路径
    if (this.time >= this.nextShellT) {
      let tx: number; let ty: number;
      if (this.rng.next() < 0.65 && this.egoPath.xs.length > 1) {
        const s = this.egoInfo.s + 22 + this.rng.next() * 40;
        const i = Math.min(this.egoPath.xs.length - 1, Math.max(0, Math.round(s / Math.max(0.5, this.egoPath.total / this.egoPath.xs.length))));
        const dx = this.egoPath.xs[i] - ego.x; const dy = this.egoPath.ys[i] - ego.y;
        const l = Math.hypot(dx, dy) || 1;
        tx = ego.x + dx / l * Math.min(l, 22 + this.rng.next() * 40) + (this.rng.next() - 0.5) * 8;
        ty = ego.y + dy / l * Math.min(l, 22 + this.rng.next() * 40) + (this.rng.next() - 0.5) * 8;
      } else {
        const a = this.rng.next() * Math.PI * 2; const r = 12 + this.rng.next() * 35;
        tx = ego.x + Math.cos(a) * r; ty = ego.y + Math.sin(a) * r;
      }
      this.shells.push({ x: tx, y: ty, tImpact: this.time + 1.7 });
      this.nextShellT = this.time + 4.5 + this.rng.next() * 4;
    }
    // 落地
    for (let i = this.shells.length - 1; i >= 0; i--) {
      const sh = this.shells[i];
      if (this.time < sh.tImpact) continue;
      this.shells.splice(i, 1);
      this.explosions.push({ x: sh.x, y: sh.y, t: this.time });
      this.events.push({ t: this.time, type: 'explosion', a: 0, b: 0, x: sh.x, y: sh.y, fault: 0 });
      // 主车受损
      if (Math.hypot(ego.x - sh.x, ego.y - sh.y) < 6) {
        this.metrics.shellHits++;
        this.events.push({ t: this.time, type: 'shellHit', a: ego.id, b: 0, x: ego.x, y: ego.y, fault: ego.id });
        this.fail('shellHit');
      }
      // NPC 被炸毁 → 残骸
      for (let k = this.vehicles.length - 1; k >= 0; k--) {
        const v = this.vehicles[k];
        if (v.isEgo) continue;
        if (Math.hypot(v.x - sh.x, v.y - sh.y) < 5.5) {
          this.warWrecks.push({ x: v.x, y: v.y, heading: v.heading, kind: v.spec.kind === 'apc' || v.spec.kind === 'truck' ? 2 : v.spec.kind === 'van' || v.spec.kind === 'suv' ? 2 : Math.floor(this.rng.next() * 2), t: this.time });
          this.removeVehicle(k);
        }
      }
    }
    // 检查站
    // 检查站：等规划路径就绪后再选（放在路径前方），避免开局落在别的街上
    if (!this.checkpoint) this.pickCheckpoint();
    const cp = this.checkpoint;
    if (cp && Math.hypot(ego.x - cp.x, ego.y - cp.y) < 9) {
      this.metrics.checkpoints++;
      this.events.push({ t: this.time, type: 'checkpoint', a: ego.id, b: this.checkpointIdx, x: cp.x, y: cp.y, fault: 0 });
      this.checkpointIdx++;
      if (this.checkpointIdx >= this.totalCheckpoints) {
        this.events.push({ t: this.time, type: 'missionComplete', a: ego.id, b: 0, x: cp.x, y: cp.y, fault: 0 });
        if (this.continuous) { this.metrics.missions++; this.checkpointIdx = 0; this.pickCheckpoint(); }
        else this.terminate('missionComplete');
      } else this.pickCheckpoint();
    }
    // 观测用的威胁特征：沿路径前方 34 m 内最近弹着点
    this.threatUrgency = 0; this.threatDist = 1;
    if (this.shells.length > 0 && this.egoPath.xs.length > 1) {
      let best = Infinity;
      for (const th of this.shells) {
        const dtI = th.tImpact - this.time;
        if (dtI > 2.5) continue;
        const sT = pathNearestS(this.egoPath, th.x, th.y, Math.max(0, this.egoInfo.s + 1), this.egoInfo.s + 34);
        const i = Math.min(this.egoPath.xs.length - 1, Math.max(0, Math.round(sT / Math.max(0.5, this.egoPath.total / this.egoPath.xs.length))));
        if (Math.hypot(th.x - this.egoPath.xs[i], th.y - this.egoPath.ys[i]) > 8) continue;
        const urg = (2.5 - dtI) / 2.5;
        if (urg > this.threatUrgency) this.threatUrgency = urg;
        if (sT < best) best = sT;
      }
      if (best < Infinity) this.threatDist = Math.max(0, Math.min(1, (best - this.egoInfo.s) / 34));
    }
  }

  private spawnEgo(): Vehicle {
    const spec: VehicleSpec = SPECS.ego;
    // 从城市中心附近螺旋搜索一个车道中心点
    const cx = 1024; const cy = 1024;
    const hit = { x: 0, y: 0, tx: 1, ty: 0, lateral: 0, cls: 0 as 0 | 1 | 2, lineIdx: 0, vtxIdx: 0 };
    for (let r = 96; r < 460; r += 6) {
      for (let a = 0; a < 16; a++) {
        const ang = (a / 16) * Math.PI * 2 + r * 0.1;
        const px = cx + Math.cos(ang) * r; const py = cy + Math.sin(ang) * r;
        if (!this.world.isRoad(px, py) || this.world.junctionIdAt(px, py) >= 0) continue;
        if (!this.world.nearestCenterline(px, py, hit)) continue;
        if (Math.abs(hit.lateral) > 0.8) continue;
        const sign = this.routeRng.next() < 0.5 ? 1 : -1;
        const heading = Math.atan2(hit.ty * sign, hit.tx * sign);
        const off = laneOffset(hit.cls, 0);
        const x = hit.x - hit.ty * sign * off;
        const y = hit.y + hit.tx * sign * off;
        // 前方 35 m 内不能有路口（保证有足够距离处理信号 / 让行）
        let clearAhead = true;
        for (let d = 0; d <= 35; d += 2) {
          if (this.world.junctionIdAt(x + Math.cos(heading) * d, y + Math.sin(heading) * d) >= 0) { clearAhead = false; break; }
        }
        if (!clearAhead) continue;
        if (this.world.isDeadEnd(x, y, heading, 250)) continue;
        const v = new Vehicle(this.nextId++, spec, x, y, heading, 4);
        v.isEgo = true;
        v.colorIdx = 0;
        return v;
      }
    }
    const v = new Vehicle(this.nextId++, spec, cx, cy, 0, 0);
    v.isEgo = true;
    return v;
  }

  /** 尝试在主车周围 [minR, maxR] 环带内生成一辆 NPC */
  trySpawnNPC(minR: number, maxR: number, initial: boolean): Vehicle | null {
    const hit = { x: 0, y: 0, tx: 1, ty: 0, lateral: 0, cls: 0 as 0 | 1 | 2, lineIdx: 0, vtxIdx: 0 };
    for (let attempt = 0; attempt < 14; attempt++) {
      const ang = this.rng.next() * Math.PI * 2;
      const r = minR + this.rng.next() * (maxR - minR);
      const px = this.ego.x + Math.cos(ang) * r;
      const py = this.ego.y + Math.sin(ang) * r;
      if (!this.world.isRoad(px, py) || this.world.junctionIdAt(px, py) >= 0) continue;
      if (!this.world.nearestCenterline(px, py, hit)) continue;
      if (Math.abs(hit.lateral) > HALF_WIDTH[hit.cls] - 1.6) continue;
      const sign = this.rng.next() < 0.5 ? 1 : -1;
      const heading = Math.atan2(hit.ty * sign, hit.tx * sign);
      const lanes = LANES_PER_DIR[hit.cls];
      const idx = this.rng.int(lanes);
      const off = laneOffset(hit.cls, idx);
      const x = hit.x - hit.ty * sign * off;
      const y = hit.y + hit.tx * sign * off;
      if (this.world.junctionIdAt(x, y) >= 0) continue;
      // 不生成在断头路上
      if (this.world.isDeadEnd(x, y, heading, 40)) continue;
      let clearAhead = true;
      for (let d = -8; d <= 14; d += 2) {
        if (this.world.junctionIdAt(x + Math.cos(heading) * d, y + Math.sin(heading) * d) >= 0) { clearAhead = false; break; }
      }
      if (!clearAhead) continue;
      let blocked = false;
      for (const v of this.vehicles) {
        const d = Math.hypot(v.x - x, v.y - y);
        if (d < 10 || (initial && v.isEgo && d < 14)) { blocked = true; break; }
      }
      if (blocked) continue;
      // 车身范围内不能有固体格
      let solid = false;
      const hl = (SPECS.sedan.len / 2) + 1; const hw = (SPECS.bus.wid / 2) + 0.5;
      const fx2 = Math.cos(heading); const fy2 = Math.sin(heading);
      for (let sx = -1; sx <= 1 && !solid; sx++) for (let sy = -1; sy <= 1 && !solid; sy++) {
        if (this.world.isSolid(x + fx2 * hl * sx - fy2 * hw * sy, y + fy2 * hl * sx + fx2 * hw * sy)) solid = true;
      }
      if (solid) continue;
      // 类型（加权）
      let totalW = 0;
      for (const w of (this.cfg.war ? NPC_KIND_WEIGHTS_WAR : NPC_KIND_WEIGHTS)) totalW += w;
      const kinds = this.cfg.war ? NPC_KINDS_WAR : NPC_KINDS;
      const weights = this.cfg.war ? NPC_KIND_WEIGHTS_WAR : NPC_KIND_WEIGHTS;
      let pick = this.rng.next() * totalW;
      let kind: SpecKind = 'sedan';
      for (let k = 0; k < kinds.length; k++) { pick -= weights[k]; if (pick <= 0) { kind = kinds[k]; break; } }
      const v = new Vehicle(this.nextId++, SPECS[kind], x, y, heading, Math.min(SPEED_LIMIT[hit.cls] * 0.5, 8));
      v.colorIdx = 1 + this.rng.int(11);
      const gi = (this.vehicles.length - 1) % this.genomes.length;
      this.vehicles.push(v);
      this.states.push(newDriveState());
      this.npcTraits.push(traits(this.genomes[gi]));
      this.npcGenomeIdx.push(gi);
      this.lastJunction.push(-1);
      this.prevDistLine.push(1);
      this.npcPaths.push(newPath());
      this.npcInfos.push({ inJunction: false, junction: null, entry: null, distToLine: -1, s: 0, deadEnd: false, approachingDeadEnd: false, cls: 0, nextJunction: null, distToNext: -1 });
      this.perceptions.push(newPerception());
      // 车道状态
      const st = this.states[this.states.length - 1]!;
      st.laneIdx = idx;
      st.laneOff = st.laneOffTo = st.laneOffFrom = off;
      return v;
    }
    return null;
  }

  /** 路口预约表：junctionId → { inside: Set<vehicleId>, requests: Map<vehicleId, {t, entryIdx, turn}> } */
  readonly junctionCtl = new Map<number, { inside: Set<number>; requests: Map<number, { t: number; entryIdx: number; turn: number; dist: number }> }>();
  private ctl(jId: number): { inside: Set<number>; requests: Map<number, { t: number; entryIdx: number; turn: number; dist: number }> } {
    let c = this.junctionCtl.get(jId);
    if (!c) { c = { inside: new Set(), requests: new Map() }; this.junctionCtl.set(jId, c); }
    return c;
  }

  /** 每个控制 tick 更新路口内车辆集合，清理过期申请 */
  private updateJunctionCtl(): void {
    const nowInside = new Map<number, Set<number>>();
    for (const v of this.vehicles) {
      const jId = this.world.junctionIdAt(v.x, v.y);
      if (jId < 0) continue;
      let set = nowInside.get(jId);
      if (!set) { set = new Set(); nowInside.set(jId, set); }
      set.add(v.id);
    }
    for (const [jId, c] of this.junctionCtl) {
      c.inside = nowInside.get(jId) ?? new Set<number>();
      for (const id of [...c.requests.keys()]) {
        if (c.inside.has(id)) { c.requests.delete(id); continue; }
        const v = this.vehicles.find((q) => q.id === id);
        const st = v ? this.states[this.vehicles.indexOf(v)] : null;
        const active = v && st && st.plan && st.plan.junctionId === jId && st.plan.s < st.plan.approachLen + 2 && (st.plan.approachLen - st.plan.s) < 32;
        if (!active) c.requests.delete(id);
      }
      if (c.inside.size === 0 && c.requests.size === 0) this.junctionCtl.delete(jId);
    }
  }

  /** 路口预约：允许驶入则登记申请并返回 true。
   *  无信号路口：排斥（路口内有其他进口道的车即等待）+ 先申请先通行。
   *  信号路口：同向绿灯下对向直行互不冲突；左转让对向直行 / 右转；路口内有冲突车即等待。 */
  requestEntry(jId: number, entryIdx: number, turn: number, v: Vehicle, out?: { blockId: number }): boolean {
    if (out) out.blockId = -1;
    const c = this.ctl(jId);
    const j = this.world.junction(jId);
    if (!j) return true;
    const signalized = j.signalized;
    const entry = j.entries[entryIdx];
    // 对向进口道：外向方向夹角在 30° 以内（更宽松会把浅角汇入当成对向，导致双方同时“直行”而相撞）
    const isOpposite = (e2: number): boolean => {
      const en = j.entries[e2];
      return e2 !== entryIdx && entry !== undefined && en !== undefined && en.dx * entry.dx + en.dy * entry.dy > 0.866;
    };
    // 与另一辆车是否冲突（按其进口道与转向）
    const conflicts = (oeIdx: number, oTurn: number, oHeading: number): boolean => {
      // 同一进口道且航向一致（±25°）才算同一队列；汇入路口的不同道路即使进口道编号相同也互相冲突
      if (oeIdx === entryIdx && Math.cos(oHeading - v.heading) > 0.9) return false;
      if (signalized && isOpposite(oeIdx) && turn === 0 && oTurn === 0) return false;
      return true;
    };
    // 路口内的冲突车
    const cands: Vehicle[] = [];
    for (const id of c.inside) {
      if (id === v.id) return true; // 已在路口内
      const o = this.vehicles.find((q) => q.id === id);
      if (!o) { c.inside.delete(id); continue; }
      const os = this.states[this.vehicles.indexOf(o)];
      // 意图只来自可观测信息：所在进口道按位置 / 航向判断，转向按可见的转向灯判断
      const oi = this.vehicles.indexOf(o);
      const tracked = this.track.inJunctionSince[oi] >= 0 && this.track.inJunctionId[oi] === jId ? this.track.junctionEntry[oi] : -1;
      const oeIdx = tracked >= 0 && tracked < j.entries.length ? tracked : findEntry(j, o.x, o.y, o.heading);
      const oTurn = os && os.blinker === 1 ? 1 : os && os.blinker === 2 ? 2 : 0;
      if (conflicts(oeIdx, oTurn, o.heading)) cands.push(o);
    }
    // 登记申请（记录到停车线距离，用于汇入时的优先级）
    const myInfo = v.isEgo ? this.egoInfo : this.npcInfos[this.vehicles.indexOf(v)];
    let r = c.requests.get(v.id);
    if (!r) { r = { t: this.time, entryIdx, turn, dist: myInfo ? myInfo.distToLine : 99 }; c.requests.set(v.id, r); }
    r.entryIdx = entryIdx; r.turn = turn; if (myInfo) r.dist = myInfo.distToLine;
    // 其他申请者的优先级
    const otherVeh = (id: number): Vehicle | undefined => this.vehicles.find((q) => q.id === id);
    for (const [id, q] of c.requests) {
      if (id === v.id || !conflicts(q.entryIdx, q.turn, otherVeh(id)?.heading ?? v.heading)) continue;
      const sameMerge = q.entryIdx === entryIdx; // 同一进口道、不同汇入方向：谁更靠近停车线谁先走
      // 无信号路口：主干道优先——对方来自更高等级道路（且还在靠近 / 等待）时让它先行
      const qEntry = j.entries[q.entryIdx];
      const mainRoadFirst = !signalized && qEntry !== undefined && qEntry.cls > entry.cls && q.dist < 24;
      const blockedHere = mainRoadFirst
        || (signalized && turn === 1 && isOpposite(q.entryIdx) && q.turn !== 1)
        || (sameMerge ? q.dist < r.dist - 1.5 || (Math.abs(q.dist - r.dist) <= 1.5 && (q.t < r.t - 0.01 || (Math.abs(q.t - r.t) <= 0.01 && id < v.id)))
          : q.t < r.t - 0.01 || (Math.abs(q.t - r.t) <= 0.01 && id < v.id));
      if (!blockedHere) continue; // 左转让对向；先申请先通行；汇入时靠前者先通行
      const ov = otherVeh(id);
      if (ov) cands.push(ov);
    }
    if (cands.length > 0) {
      // 阻挡者 = 冲突车中沿我的路径投影最靠前（最近）的那辆，驾驶器据此在汇入点前保持距离
      const myPath = v.isEgo ? this.egoPath : this.npcPaths[this.vehicles.indexOf(v)];
      const sMe = myInfo ? myInfo.s : 0;
      let best: Vehicle | null = null; let bestD = Infinity;
      for (const o of cands) {
        const d = pathNearestS(myPath, o.x, o.y, Math.max(0, sMe - 2)) - sMe;
        if (d > -2.5 && d < bestD) { bestD = d; best = o; }
      }
      if (!best) best = cands[0];
      if (out) out.blockId = best.id;
      return false;
    }
    return true;
  }

  private ctxFor(i: number, tr: Traits): DriveContext {
    const v = this.vehicles[i];
    const per = this.perceptions[i];
    if (!per) throw new Error('缺少感知结果');
    return this.ctxBase(v, per, tr);
  }

  /** 用本车感知结果构造驾驶上下文；环境信息只能经由感知与受限的探测函数进入规划器 */
  private ctxBase(v: Vehicle, per: Perception, tr: Traits): DriveContext {
    const world = this.world;
    return {
      t: this.time, dt: CONTROL_DT, v, per, traits: tr, rng: this.rng,
      requestEntry: (jId, entryIdx, turn, out) => this.requestEntry(jId, entryIdx, turn, v, out),
      senseLane: (x, y, heading, off, len, out) => world.lanePath(x, y, heading, off, Math.min(len, 30), out),
      junctionIdAt: (x, y) => world.junctionIdAt(x, y),
      junctionById: (id) => world.junction(id),
    };
  }

  /** 更新每辆车的可观测追踪信息（航向角速度、所在路口、驶入路口时刻、转向灯），再做一轮感知 */
  private perceiveAll(): void {
    const n = this.vehicles.length;
    const tr = this.track;
    if (tr.yawRates.length < n) { tr.yawRates = new Float32Array(n * 2); tr.junctionIds = new Int32Array(n * 2); tr.inJunctionSince = new Float64Array(n * 2); tr.inJunctionSince.fill(-1); tr.inJunctionId = new Int32Array(n * 2); tr.junctionEntry = new Int32Array(n * 2); }
    tr.blinkers.length = n;
    for (let i = 0; i < n; i++) {
      const v = this.vehicles[i];
      const st = this.states[i];
      let dh = v.heading - v.ctrlHeading;
      if (dh > Math.PI) dh -= Math.PI * 2; else if (dh < -Math.PI) dh += Math.PI * 2;
      tr.yawRates[i] = CONTROL_DT > 0 ? dh / CONTROL_DT : 0;
      v.ctrlHeading = v.heading;
      const jId = this.world.junctionIdAt(v.x, v.y);
      tr.junctionIds[i] = jId;
      if (jId >= 0) {
        if (tr.inJunctionSince[i] < 0 || tr.inJunctionId[i] !== jId) {
          tr.inJunctionSince[i] = this.time;
          // 驶入瞬间记录所在进口道（此时航向仍与进口道一致），路口内按此判断它来自哪条路
          const jj = this.world.junction(jId);
          tr.junctionEntry[i] = jj ? findEntry(jj, v.x, v.y, v.heading) : -1;
        }
      } else tr.inJunctionSince[i] = -1;
      tr.inJunctionId[i] = jId;
      tr.blinkers[i] = st ? st.blinker : 0;
    }
    for (let i = 0; i < n; i++) {
      const v = this.vehicles[i];
      const st = this.states[i];
      let per = this.perceptions[i];
      if (!per) { per = newPerception(); this.perceptions[i] = per; }
      perceive(this.world, v, st ? st.laneOff : 0, this.vehicles, tr, this.time, per);
    }
  }

  /** 主车感知结果（渲染叠加 / 调试用） */
  get egoPerception(): Perception | null { return this.perceptions[0] ?? null; }

  /** 主车是否允许倒车脱困（脚本模式，以及带本能安全网络的全栈模式）：顶住静态物 2 s 或楔住时直线倒车 1.8 s */
  private get egoReverses(): boolean { return this.cfg.egoMode === 'script' || (this.cfg.egoMode === 'policy' && !!this.cfg.stack); }
  /** 主车最近的撞静态物时刻（全栈模式：8 s 内 ≥3 次即视为顶在墙上，倒车脱困） */
  private egoStaticHits: number[] = [];
  /** 低速近墙兜底（Apollo fallback 场景思路）：本能层把车速压到爬行说明 PDP 轨迹正对静态物，横向临时交给教师 */
  private stackCrawl = false;

  /** 推进一步物理步长 */
  step(): void {
    if (this.done) return;
    this.time += DT;
    this.stepCount++;
    for (const v of this.vehicles) v.step(DT);
    // 50 Hz 反应式避让：规划器给出期望加速度（10 Hz），每个物理步再用最新的车辆位置做一次正前方碰撞检查
    if (this.controlTicks > 0) {
      for (let i = 0; i < this.vehicles.length; i++) {
        const v = this.vehicles[i];
        if (v.backTimer > 0 && !(v.isEgo && !this.egoReverses)) continue;
        const per = this.perceptions[i];
        const g = per ? reactiveAccel(v, per.objects) : null;
        // 主车在全栈模式下：本能安全网络 = GOD 占用栅格前向安全车速 ∩ 反应式避让
        const gg = v.isEgo && this.cfg.stack && this.cfg.egoMode === 'policy' && this.controlTicks > 0 ? instinctAccel(v, this.stackBuf.godIn, this.stackBuf.godOut, g) : g;
        v.accelTarget = gg !== null ? Math.min(v.plannedAccel, gg) : v.plannedAccel;
      }
    }
    this.metrics.distance += Math.hypot(this.ego.x - this.ego.px, this.ego.y - this.ego.py);
    this.checkCollisions();
    if (this.stepCount % CONTROL_EVERY === 0) this.controlTick();
    if (this.stepCount % 25 === 0) this.manageNPCs();
    this.metrics.ticks++;
    if (this.time >= this.horizon) this.terminate('timeout');
  }

  private controlTick(): void {
    this.controlTicks++;
    this.updateJunctionCtl();
    this.perceiveAll();
    if (this.cfg.war) this.updateWar();
    // NPC
    for (let i = 0; i < this.vehicles.length; i++) {
      const v = this.vehicles[i];
      if (v.isEgo) continue;
      const st = this.states[i];
      const tr = this.npcTraits[i];
      if (!st || !tr) continue;
      const ctx = this.ctxFor(i, tr);
      const out = drive(ctx, st, this.npcPaths[i], this.npcInfos[i]);
      v.steerTarget = out.steer;
      v.plannedAccel = out.accel; v.accelTarget = out.accel;
    }
    // 主车
    const ego = this.ego;
    const egoCtx: DriveContext = { ...this.ctxBase(ego, this.perceptions[0] ?? newPerception(), this.teacher), rng: this.routeRng, goal: this.cfg.war ? this.checkpoint : null, threats: this.cfg.war ? this.shells : undefined };
    const prevPlan = this.egoState.plan;
    const prevUTurn = this.egoState.uTurn;
    if (this.egoRecoverT > 0 && ego.backTimer > 0) this.egoRecoverT = 0;   // 待倒车脱困：跳过刹停阶段
    if (this.egoRecoverT > 0) {
      // 就地恢复：刹停、回正方向，期间不规划；停稳（且至少持续 0.3 s）后立即重新规划，最长 RECOVER_MAX 秒
      this.egoRecoverT -= CONTROL_DT;
      ego.steerTarget = 0;
      const stop = ego.speed > 0.3 ? -Math.min(ego.spec.bmax * 0.8, 7.0) : 0;
      ego.plannedAccel = stop; ego.accelTarget = stop;
      this.egoInfo.inJunction = false; this.egoInfo.junction = null; this.egoInfo.entry = null; this.egoInfo.distToLine = -1; this.egoInfo.distToNext = -1; this.egoInfo.s = 0;
      this.egoSignal = -1;
      this.egoState.signal = -1; this.egoState.yielding = false; this.egoState.stopGap = -1; this.egoState.status = '恢复'; this.egoState.desiredSpeed = 0;
      this.egoPathContinuity = false;
      pathClear(this.egoPath);
      if (ego.speed < 0.3 && this.egoRecoverT < RECOVER_MAX - 0.3) this.egoRecoverT = 0;
      return;
    }
    if (this.cfg.egoMode === 'script') {
      // drive() 内部会构建路径
      const out = drive(egoCtx, this.egoState, this.egoPath, this.egoInfo);
      ego.steerTarget = out.steer;
      ego.plannedAccel = out.accel; ego.accelTarget = out.accel;
      if (this.cfg.recordStack) this.recordStackSample();
    } else if (this.cfg.egoMode === 'policy' && this.cfg.stack) {
      // ---- ADS 风格全栈：GOD 大网（感知）→ PDP（预决策规划）→ 运动控制；规则教师只做紧急制动安全盾并提供 DAgger 标签
      const t = drive(egoCtx, this.egoState, this.egoPath, this.egoInfo);
      this.teacherAct[0] = t.steer / ego.spec.steerMax;
      this.teacherAct[1] = this.egoState.desiredSpeed / V_DES_MAX * 2 - 1;
      this.runStack();
      // 低速近墙兜底：vSafe < 2 视为轨迹正对静态物（进入），恢复到 4 以上交还 PDP（迟滞）
      const vSafe = instinctSpeed(this.stackBuf.godIn, this.stackBuf.godOut, ego);
      this.stackCrawl = this.stackCrawl ? vSafe < 4.0 : vSafe < 2.0;
      ego.steerTarget = this.stackCrawl ? t.steer : this.stackBuf.ctrl.steer;
      let acc = this.stackBuf.ctrl.accel;
      // 规则安全盾：教师紧急制动；或教师要求停车 / 让行（红灯、让行、停车线）而全栈仍想更快时，跟随教师的减速，避免缓慢滑过停车线
      if (t.accel < -4 || ((this.egoState.stopGap >= 0 || this.egoState.yielding) && t.accel < acc)) acc = t.accel;
      ego.plannedAccel = acc; ego.accelTarget = acc;
      this.prevSteer = ego.steerTarget; this.prevAccel = acc;
      if (this.cfg.recordStack) this.recordStackSample();
    } else {
      buildRoute(egoCtx, this.egoState, this.egoPath, this.egoInfo);
    }
    this.egoPathContinuity = (this.egoState.plan === prevPlan) && (this.egoState.uTurn === prevUTurn) && !this.egoInfo.inJunction;
    // 信号状态（用于观测 / HUD）
    this.egoSignal = -1;
    if (this.egoInfo.junction && this.egoInfo.entry && this.egoInfo.junction.signalized && !this.egoInfo.inJunction) {
      this.egoSignal = this.world.signalState(this.egoInfo.junction, this.egoInfo.entry, this.time);
    }
    if (this.cfg.egoMode === 'policy' && this.policy && !this.cfg.stack) {
      // 规则层：教师逻辑在当前状态给出的停车 / 让行要求（交通规则与路权），作为观测的一部分；
      // dagger 模式下同时记录教师的完整纠正动作
      const t = drive(egoCtx, this.egoState, this.egoPath, this.egoInfo);
      this.teacherAct[0] = t.steer / ego.spec.steerMax;
      this.teacherAct[1] = this.egoState.desiredSpeed / V_DES_MAX * 2 - 1;
      observe(this.world, ego, this.vehicles, this.egoPath, this.egoInfo, this.prevSteer, this.prevAccel, this.egoSignal, this.obs, this.lidar, this.egoState.stopGap, this.egoState.yielding, this.threatUrgency, this.threatDist);
      // 策略输出 [转向 −1..1, 期望车速 0..V_DES_MAX]；底层 P 控制跟踪期望车速，教师的紧急制动作为安全盾
      const a = this.policy.forward(this.obs);
      const steer = Math.max(-1, Math.min(1, a[0])) * ego.spec.steerMax;
      const vDes = (Math.max(-1, Math.min(1, a[1])) + 1) * 0.5 * V_DES_MAX;
      // 减速时带 −1.5 m/s² 前馈，保证能跟上减速剖面而不越过停车线
      let acc = vDes < ego.speed
        ? Math.max(-ego.spec.bmax * 0.85, Math.min(ego.spec.amax, 2.5 * (vDes - ego.speed) - 1.5))
        : Math.min(ego.spec.amax, 1.6 * (vDes - ego.speed));
      if (t.accel < -4) acc = t.accel;
      ego.steerTarget = steer;
      ego.plannedAccel = acc; ego.accelTarget = acc;
      this.prevSteer = steer;
      this.prevAccel = acc;
    } else if (this.cfg.egoMode === 'manual') {
      ego.steerTarget = this.manualSteer * ego.spec.steerMax;
      const acc = Math.max(-1, Math.min(1, this.manualAccel));
      ego.plannedAccel = acc > 0 ? acc * ego.spec.amax : acc * ego.spec.bmax; ego.accelTarget = ego.plannedAccel;
    }
    // 倒车让行期间覆盖驾驶决策：直线倒车
    for (const v of this.vehicles) {
      if (v.backTimer > 0 && !(v.isEgo && !this.egoReverses)) { v.plannedAccel = -2.5; v.accelTarget = -2.5; v.steerTarget = 0; }
    }
    // 路面 / 事件
    this.updateEgoStatus();
    this.checkSignals();
  }

  /** 摄像头看到的前方信号灯：感知到信号路口且在停车线前 → {到停车线距离, 颜色}；否则 null */
  private lightView(): { dist: number; signal: number } | null {
    const jv = this.perceptions[0]?.junction;
    if (!jv || !jv.junction.signalized || this.egoInfo.inJunction || jv.distToLine < 0 || jv.distToLine > 48) return null;
    return { dist: jv.distToLine, signal: this.world.signalState(jv.junction, jv.entry, this.time) };
  }

  /** GOD 大网 + PDP 前向：原始传感器 → 感知输出 → 轨迹 → 运动控制 */
  private runStack(): void {
    const B = this.stackBuf; const st = this.cfg.stack!; const ego = this.ego;
    const goal = this.cfg.war ? this.checkpoint : null;
    godSensors(this.world, ego, this.vehicles, goal, this.prevSteer, this.prevAccel, this.lightView(), B.godIn);
    godForward(st.god, B.godIn, B.godOut, B.godHid);
    // 感知融合：车辆占用格须被自车实际跟踪到的对象证实（对应 Apollo/Autoware 的障碍物跟踪，防止幻影格冻死路口）
    fuseVehicleOccupancy(B.godOut, this.perceptions[0]?.objects ?? [], ego);
    // 导航特征（与 godSensors 末尾一致）
    B.nav[0] = B.godIn[GOD_IN - 3]; B.nav[1] = B.godIn[GOD_IN - 2]; B.nav[2] = B.godIn[GOD_IN - 1];
    pdpInput(B.godOut, B.godHid, ego.speed / 30, this.prevSteer / ego.spec.steerMax, this.prevAccel / 6, B.nav, this.threatUrgency, this.threatDist, B.pdpIn);
    st.pdp.forward(B.pdpIn, B.pdpOut);
    decodeTrajectory(smoothPdp(B), ego, B.pts);
    trackTrajectory(ego, B.pts, B.ctrl);
    this.pdpTraj = B.pts;
  }

  /** 记录一条全栈样本：GOD 传感器输入、自动标注标签、教师轨迹标签、PDP 额外输入（自车 / 导航 / 弹着） */
  private recordStackSample(): void {
    const B = this.stackBuf; const ego = this.ego; const st = this.egoState; const per = this.perceptions[0];
    const goal = this.cfg.war ? this.checkpoint : null;
    godSensors(this.world, ego, this.vehicles, goal, this.prevSteer, this.prevAccel, this.lightView(), B.godIn);
    if (per) {
      const jv = per.junction;
      // 本周期的信号颜色（主循环在分支之后才更新 egoSignal，这里现算，避免标签滞后一个周期）
      const info = this.egoInfo;
      const sig = info.junction && info.entry && info.junction.signalized && !info.inJunction ? this.world.signalState(info.junction, info.entry, this.time) : -1;
      godLabels(this.world, ego, this.vehicles, this.egoPath, this.egoInfo.s, per.laneEnds, jv ? jv.distToLine : -1, info.inJunction, sig, B.godLabel);
    }
    const tr = this.teacher;
    const bComfort = Math.min(tr.bConf, ego.spec.bmax) * 0.9;
    teacherTrajectory(ego, this.egoPath, this.egoInfo.s, st.desiredSpeed, st.stopGap, st.leadGap, st.leadSpeed, bComfort, B.pdpAct);
    B.nav[0] = B.godIn[GOD_IN - 3]; B.nav[1] = B.godIn[GOD_IN - 2]; B.nav[2] = B.godIn[GOD_IN - 1];
    this.stackSamples.push({ godIn: Float32Array.from(B.godIn), godLabel: per ? Float32Array.from(B.godLabel) : null, pdpAct: Float32Array.from(B.pdpAct), ego: Float32Array.from([ego.speed / 30, this.prevSteer / ego.spec.steerMax, this.prevAccel / 6]), nav: Float32Array.from(B.nav), threat: Float32Array.from([this.threatUrgency, this.threatDist]) });
  }

  private updateEgoStatus(): void {
    const ego = this.ego;
    ego.samplePoints(this.sampleXs, this.sampleYs);
    let off = 0;
    for (let k = 0; k < 9; k++) {
      const s = this.world.surfAt(this.sampleXs[k], this.sampleYs[k]);
      if (s !== SURF.ROAD) off++;
    }
    this.egoOffRoad = off >= 3;
    if (this.egoOffRoad) this.metrics.offRoadTicks++;
    if (ego.accel < -5) this.metrics.hardBrakeTicks++;
    // 近距离冲突（TTC）
    for (const o of this.vehicles) {
      if (o === ego) continue;
      const dx = o.x - ego.x; const dy = o.y - ego.y;
      const d = Math.hypot(dx, dy) - (ego.spec.len + o.spec.len) / 2;
      if (d > 10) continue;
      const evx = Math.cos(ego.heading) * ego.speed - Math.cos(o.heading) * o.speed;
      const evy = Math.sin(ego.heading) * ego.speed - Math.sin(o.heading) * o.speed;
      const closing = -(dx * evx + dy * evy) / Math.max(d, 0.1);
      const key = `${Math.min(ego.id, o.id)}-${Math.max(ego.id, o.id)}`;
      const ttc = closing > 0.5 ? d / closing : 99;
      if ((ttc < 1.2 || (d < 2.5 && closing > 1)) && this.time - (this.nearMissCooldown.get(key) ?? -10) > 3) {
        this.nearMissCooldown.set(key, this.time);
        this.metrics.nearMisses++;
        this.events.push({ t: this.time, type: 'nearMiss', a: ego.id, b: o.id, x: ego.x, y: ego.y, fault: ego.id });
      }
    }
    // 停滞检测：连续静止（< 0.3 m/s）时间。红灯前等待、跟在停着的车后面排队属合法等待，不计入；
    // 但连续静止超过 40 s（无论原因）仍判定为停滞
    if (ego.speed < 0.3) {
      this.egoStill += DT;
      if (this.egoLegitWait()) this.egoStillLegit += DT;
    } else {
      this.egoStill = 0; this.egoStillLegit = 0;
    }
    if (this.egoStill - this.egoStillLegit > 20 || this.egoStill > 40) {
      this.events.push({ t: this.time, type: 'stuck', a: ego.id, b: 0, x: ego.x, y: ego.y, fault: ego.id });
      this.fail('stuck');
    }
  }

  /** 主车是否处于合法等待（红灯前、排队、让行且有冲突车在路口内）——奖励的静止惩罚据此豁免 */
  get egoWaiting(): boolean { return this.egoLegitWait(); }

  /** 主车当前是否处于合法等待状态（红灯前、排队、让行且有冲突车在路口内） */
  private egoLegitWait(): boolean {
    const st = this.egoState; const info = this.egoInfo;
    if (st.signal === 2 && info.distToLine >= -0.5) return true;
    if (st.leadId >= 0 && st.leadGap < 12) {
      const lead = this.vehicles.find((q) => q.id === st.leadId);
      if (lead && lead.speed < 1.0) return true;
    }
    if (st.yielding && info.junction) {
      const c = this.junctionCtl.get(info.junction.id);
      if (c && (c.inside.size > 0 || c.requests.size > 1)) return true;
    }
    return false;
  }

  private checkSignals(): void {
    for (let i = 0; i < this.vehicles.length; i++) {
      const v = this.vehicles[i];
      const st = this.states[i];
      // 有路口规划：以“越过本进口道停车线”为准（相邻路口区域可能重叠，不能用区域进出判断）
      if (st && st.plan && st.plan.junctionId >= 0) {
        // 停车点 = 进口道投影 along = -3（与驾驶器的停车线一致）；车辆中心越过停车点即为“越线”
        const info = v.isEgo ? this.egoInfo : this.npcInfos[i];
        const d = info.distToLine;
        const prev = this.prevDistLine[i] ?? 1;
        const crossed = (d >= 0 && d < 0.25) || (d < 0 && prev >= 0 && prev < 1.0);
        if (crossed && !st.lineCrossed) {
          st.lineCrossed = true;
          const j = this.world.junction(st.plan.junctionId);
          if (j && j.signalized && st.plan.entryIdx < j.entries.length && this.world.signalState(j, j.entries[st.plan.entryIdx], this.time) === 2) {
            this.recordRedLight(v, j);
          }
        }
        if (d > 1.0 || d < 0) st.lineCrossed = false;
        this.prevDistLine[i] = d;
        continue;
      }
      // 无规划却驶入信号路口区域（极少见）
      const jId = this.world.junctionIdAt(v.x, v.y);
      const prev = this.lastJunction[i];
      if (jId >= 0 && prev < 0) {
        const j = this.world.junction(jId);
        if (j && j.signalized) {
          const e = findEntry(j, v.x, v.y, v.heading);
          if (e >= 0 && this.world.signalState(j, j.entries[e], this.time) === 2) this.recordRedLight(v, j);
        }
      }
      this.lastJunction[i] = jId;
    }
  }

  private recordRedLight(v: Vehicle, j: { id: number }): void {
    if (v.isEgo) {
      this.metrics.redLights++;
      this.events.push({ t: this.time, type: 'redLight', a: v.id, b: 0, x: v.x, y: v.y, fault: v.id });
      this.fail('redLight');
    } else {
      this.metrics.npcRedLights++;
      this.events.push({ t: this.time, type: 'npcRedLight', a: v.id, b: 0, x: v.x, y: v.y, fault: v.id });
    }
    void j;
  }

  private manageNPCs(): void {
    // 回收远处 / 卡死的 NPC
    for (let i = this.vehicles.length - 1; i >= 0; i--) {
      const v = this.vehicles[i];
      if (v.isEgo) continue;
      const far = Math.hypot(v.x - this.ego.x, v.y - this.ego.y) > 150;
      if (far) { this.removeVehicle(i); continue; }
      // 卡死恢复（按位移）：静止 15 s（红灯 / 排队等合法等待不计入），或离开路面 5 s 内没动 → 重新安置
      const moved = Math.hypot(v.x - v.stuckX, v.y - v.stuckY);
      if (moved > 0.5) { v.stuckTimer = 0; v.stuckLegit = 0; v.stuckX = v.x; v.stuckY = v.y; }
      else {
        v.stuckTimer += 0.5;
        const st = this.states[i]; const info = this.npcInfos[i];
        let legit = false;
        if (st && info) {
          if (st.signal === 2 && info.distToLine >= -0.5) legit = true;
          else if (st.leadId >= 0 && st.leadGap < 12) { const lead = this.vehicles.find((q) => q.id === st.leadId); if (lead && lead.speed < 1.0) legit = true; }
          else if (st.yielding && info.junction) { const c = this.junctionCtl.get(info.junction.id); if (c && (c.inside.size > 0 || c.requests.size > 1)) legit = true; }
        }
        if (legit) v.stuckLegit += 0.5;
      }
      const offRoad = this.world.surfAt(v.x, v.y) !== SURF.ROAD && this.world.junctionIdAt(v.x, v.y) < 0;
      if (v.stuckTimer - v.stuckLegit > 15 || v.stuckTimer > 40 || (offRoad && v.stuckTimer > 5)) this.removeVehicle(i);
    }
    const target = this.cfg.npcCount ?? 12;
    let count = this.vehicles.length - 1;
    let attempts = 0;
    while (count < target && attempts < 6) {
      if (this.trySpawnNPC(30, 120, false)) count++;
      attempts++;
    }
  }

  removeVehicle(i: number): void {
    this.vehicles.splice(i, 1);
    this.states.splice(i, 1);
    this.npcTraits.splice(i, 1);
    this.npcGenomeIdx.splice(i, 1);
    this.lastJunction.splice(i, 1);
    this.prevDistLine.splice(i, 1);
    this.npcPaths.splice(i, 1);
    this.npcInfos.splice(i, 1);
    this.perceptions.splice(i, 1);
  }

  private checkCollisions(): void {
    const n = this.vehicles.length;
    for (let i = 0; i < n; i++) {
      const a = this.vehicles[i];
      // 静态碰撞
      a.samplePoints(this.sampleXs, this.sampleYs);
      let hitIdx = -1;
      for (let k = 0; k < 9; k++) {
        if (this.world.isSolid(this.sampleXs[k], this.sampleYs[k])) { hitIdx = k; break; }
      }
      if (hitIdx >= 0) {
        // 沿远离固体格的方向推出
        const sx = Math.floor(this.sampleXs[hitIdx]); const sy = Math.floor(this.sampleYs[hitIdx]);
        let dx = a.x - (sx + 0.5); let dy = a.y - (sy + 0.5);
        const l = Math.hypot(dx, dy) || 1;
        dx /= l; dy /= l;
        for (let it = 0; it < 10; it++) {
          a.x += dx * 0.15; a.y += dy * 0.15;
          a.samplePoints(this.sampleXs, this.sampleYs);
          let any = false;
          for (let k = 0; k < 9; k++) if (this.world.isSolid(this.sampleXs[k], this.sampleYs[k])) { any = true; break; }
          if (!any) break;
        }
        // 同一段接触只计一次（离开固体 1 s 后再接触才算新的一次）
        if (!this.staticCounted.has(a.id) && this.time - a.lastHitTime > 1.0) {
          this.staticCounted.add(a.id);
          a.lastHitTime = this.time;
          this.events.push({ t: this.time, type: 'hitStatic', a: a.id, b: 0, x: a.x, y: a.y, fault: a.id });
          this.metrics.hitStatic++;
          if (a.isEgo) this.fail('hitStatic');
        }
        // 顶在固体上超过 2 s 且几乎不动 → 倒车脱离
        this.staticLast.set(a.id, this.time);
        const since = this.staticSince.get(a.id);
        if (since === undefined) this.staticSince.set(a.id, this.time);
        else if (this.time - since > 2.0 && a.speed < 0.8 && a.backTimer <= 0 && !(a.isEgo && !this.egoReverses)) { a.backTimer = 1.8; this.staticSince.delete(a.id); }
        a.speed *= 0.2;
      }
    }
    // 清理已离开固体的车辆的接触记录
    for (const v of this.vehicles) {
      if (!this.staticSince.has(v.id)) continue;
      v.samplePoints(this.sampleXs, this.sampleYs);
      let touching = false;
      for (let k = 0; k < 9; k++) if (this.world.isSolid(this.sampleXs[k], this.sampleYs[k])) { touching = true; break; }
      const last = this.staticLast.get(v.id) ?? -10;
      if (!touching && this.time - last > 1.0) this.staticCounted.delete(v.id);
      if (!touching && this.time - last > 3.0) { this.staticSince.delete(v.id); this.staticLast.delete(v.id); }
    }
    // 车辆两两
    for (let i = 0; i < n; i++) {
      const a = this.vehicles[i];
      for (let j = i + 1; j < n; j++) {
        const b = this.vehicles[j];
        const dx = b.x - a.x; const dy = b.y - a.y;
        const rr = (a.spec.len + b.spec.len) / 2;
        if (dx * dx + dy * dy > rr * rr) continue;
        a.corners(this.cornersA);
        b.corners(this.cornersB);
        if (!obbOverlap(this.cornersA, this.cornersB, this.mtv)) continue;
        const key = a.id < b.id ? `${a.id}-${b.id}` : `${b.id}-${a.id}`;
        if (!this.contactSince.has(key)) this.contactSince.set(key, this.time);
        this.contactLast.set(key, this.time);
        const nx = this.mtv.nx; const ny = this.mtv.ny; const depth = this.mtv.depth;
        b.x += nx * depth * 0.5; b.y += ny * depth * 0.5;
        a.x -= nx * depth * 0.5; a.y -= ny * depth * 0.5;
        // 责任：车头正对对方且更快者为追尾方
        const aFront = (dx * Math.cos(a.heading) + dy * Math.sin(a.heading)) > 0;
        const bFront = (-dx * Math.cos(b.heading) - dy * Math.sin(b.heading)) > 0;
        let fault = 0;
        if (aFront && !bFront) fault = a.id; else if (bFront && !aFront) fault = b.id;
        else fault = a.speed >= b.speed ? a.id : b.id;
        // 同一接触段只计一次碰撞（分开 1 s 以上再接触才算新的一次）
        if (!this.pairCounted.has(key) && this.time - Math.max(a.lastHitTime, b.lastHitTime) > 1.0) {
          this.pairCounted.add(key);
          a.lastHitTime = b.lastHitTime = this.time;
          this.events.push({ t: this.time, type: 'collision', a: a.id, b: b.id, x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, fault });
          this.metrics.collisions++;
          if (a.isEgo || b.isEgo) { this.metrics.egoCollisions++; this.fail('collision'); }
        }
        a.speed *= 0.3; b.speed *= 0.3;
        // 相互楔住：持续接触 ≥ 1.5 s 且双方几乎不动 → 低优先级的一方倒车让行
        if (this.time - (this.contactSince.get(key) ?? this.time) >= 1.5 && a.speed < 0.8 && b.speed < 0.8) {
          const loser = this.pairLoser.get(key) ?? this.pickLoser(a, b);
          this.pairLoser.set(key, loser);
          if (loser.backTimer <= 0 && loser.speed >= -0.1) loser.backTimer = 1.8;
        }
      }
    }
    // 清理已分开的接触段
    for (const [key, tLast] of this.contactLast) {
      if (this.time - tLast > 1.0) { this.contactLast.delete(key); this.contactSince.delete(key); this.pairLoser.delete(key); this.pairCounted.delete(key); }
    }
  }

  /** 楔住时选择让行（倒车）的一方：主车在策略/手动模式下总是 NPC 让；脚本模式下未驶入路口者让，其次编号大者让 */
  private pickLoser(a: Vehicle, b: Vehicle): Vehicle {
    const npcA = !a.isEgo; const npcB = !b.isEgo;
    if (npcA !== npcB) {
      const ego = npcA ? b : a; const npc = npcA ? a : b;
      if (this.cfg.egoMode !== 'script') return npc;
      const egoSt = this.states[this.vehicles.indexOf(ego)]; const npcSt = this.states[this.vehicles.indexOf(npc)];
      const egoCommitted = egoSt ? egoSt.commitT >= 0 : false; const npcCommitted = npcSt ? npcSt.commitT >= 0 : false;
      if (egoCommitted !== npcCommitted) return egoCommitted ? npc : ego;
      return npc;
    }
    const sa = this.states[this.vehicles.indexOf(a)]; const sb = this.states[this.vehicles.indexOf(b)];
    const ca = sa ? sa.commitT : -1; const cb = sb ? sb.commitT : -1;
    if ((ca >= 0) !== (cb >= 0)) return ca >= 0 ? b : a;
    return a.id > b.id ? a : b;
  }

  /** 主车失误（碰撞 / 闯灯 / 撞静态物 / 卡死 / 被弹着击中）。
   *  连续驾驶模式：记一次就地恢复——刹停（最长 3 s）、清掉规划与路口申请，然后从当前位置重新感知、规划，继续沿路行驶；
   *  非连续模式：结束回合。 */
  private fail(reason: 'collision' | 'redLight' | 'hitStatic' | 'stuck' | 'shellHit'): void {
    if (!this.continuous) { this.terminate(reason); return; }
    this.metrics.recoveries++;
    this.egoRecoverT = RECOVER_MAX;
    const st = this.egoState;
    st.plan = null; st.uTurn = null; st.laneIdx = -1; st.laneChanging = false; st.blockId = -1; st.lineCrossed = false; st.commitT = -1;
    for (const c of this.junctionCtl.values()) c.requests.delete(this.ego.id);
    this.egoStill = 0; this.egoStillLegit = 0;
    if (reason === 'stuck') this.ego.backTimer = 1.8;
    else if (reason === 'hitStatic' && this.egoReverses && this.cfg.egoMode !== 'script') {
      // 本能安全网络的脱困：短时间内反复撞上同一处静态物（规划层把车往墙里带）→ 直线倒车 1.8 s 后重新感知规划
      const now = this.time; this.egoStaticHits = this.egoStaticHits.filter((t) => now - t < 8); this.egoStaticHits.push(now);
      if (this.egoStaticHits.length >= 3 && this.ego.backTimer <= 0) { this.ego.backTimer = 1.8; this.egoStaticHits.length = 0; }
    }
  }

  /** 切换战争之城（不中断行驶）：清空弹着 / 检查站状态，从当前位置继续 */
  setWar(on: boolean): void {
    this.cfg.war = on;
    this.shells.length = 0; this.explosions.length = 0; this.checkpoint = null; this.checkpointIdx = 0; this.nextShellT = this.time + 3;
    this.threatUrgency = 0; this.threatDist = 1;
  }

  terminate(reason: string): void {
    if (this.done) return;
    this.done = true;
    this.doneReason = reason;
  }

  /** 仅用于显示的雷达扫描（非策略模式下由渲染循环以 10 Hz 调用） */
  computeLidar(): void {
    const ego = this.ego;
    for (let i = 0; i < RAYS; i++) {
      const h = castRay(this.world, ego, this.vehicles, ego.heading + (i / RAYS) * Math.PI * 2, this.rayBuf);
      this.lidar[2 * i] = h.dist; this.lidar[2 * i + 1] = h.vehicle ? 1 : 0;
    }
  }

  /** 便捷：主车与某车的距离 */
  distanceToEgo(v: Vehicle): number {
    return Math.hypot(v.x - this.ego.x, v.y - this.ego.y);
  }

  /** 获取主车当前路径（渲染叠加用） */
  get egoRoute(): Path { return this.egoPath; }

  /** 当前主车路口规划（HUD 用） */
  get egoPlan(): JunctionPlan | null { return this.egoState.plan; }
}
