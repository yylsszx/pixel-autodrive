// 车辆：运动学自行车模型（以前后轴中点为参考，带轴距偏移修正），
// 带转向速率限制与随速度变化的横向加速度上限。

import type { ObbCorners } from './math.ts';

export interface VehicleSpec {
  kind: string;
  len: number;      // 车身长
  wid: number;      // 车身宽
  wheelbase: number;
  vmax: number;     // 最大速度 m/s
  amax: number;     // 最大加速度
  bmax: number;     // 最大制动减速度
  steerMax: number; // 最大前轮转角 rad
  h: number;        // 车身高度（渲染用）
}

export const SPECS = {
  compact: { kind: 'compact', len: 3.9, wid: 1.7, wheelbase: 2.45, vmax: 30, amax: 3.6, bmax: 8.5, steerMax: 0.62, h: 1.45 },
  sedan: { kind: 'sedan', len: 4.5, wid: 1.82, wheelbase: 2.7, vmax: 32, amax: 3.4, bmax: 8.5, steerMax: 0.6, h: 1.45 },
  suv: { kind: 'suv', len: 4.7, wid: 1.9, wheelbase: 2.8, vmax: 30, amax: 3.2, bmax: 8.0, steerMax: 0.6, h: 1.75 },
  van: { kind: 'van', len: 5.2, wid: 1.95, wheelbase: 3.1, vmax: 28, amax: 2.8, bmax: 7.5, steerMax: 0.58, h: 2.0 },
  truck: { kind: 'truck', len: 8.0, wid: 2.4, wheelbase: 4.6, vmax: 23, amax: 1.9, bmax: 6.5, steerMax: 0.5, h: 3.0 },
  bus: { kind: 'bus', len: 11.0, wid: 2.5, wheelbase: 5.6, vmax: 20, amax: 1.5, bmax: 6.0, steerMax: 0.48, h: 3.1 },
  apc: { kind: 'apc', len: 6.2, wid: 2.4, wheelbase: 3.6, vmax: 26, amax: 2.6, bmax: 7.5, steerMax: 0.55, h: 2.2 },
  ego: { kind: 'ego', len: 4.6, wid: 1.86, wheelbase: 2.75, vmax: 33, amax: 3.5, bmax: 9.0, steerMax: 0.6, h: 1.5 },
} as const satisfies Record<string, VehicleSpec>;

export type SpecKind = keyof typeof SPECS;
export const NPC_KINDS: SpecKind[] = ['compact', 'sedan', 'sedan', 'suv', 'suv', 'van', 'truck', 'bus'];
/** 战争之城：装甲车与军用卡车居多 */
export const NPC_KINDS_WAR: SpecKind[] = ['sedan', 'suv', 'van', 'apc', 'apc', 'apc', 'truck', 'compact'];
export const NPC_KIND_WEIGHTS_WAR = [14, 16, 10, 24, 12, 8, 10, 6];
/** NPC 类型权重（公交车/卡车较少） */
export const NPC_KIND_WEIGHTS = [22, 30, 30, 15, 15, 8, 6, 2];

export const A_LAT_MAX = 8.0;        // 轮胎横向加速度上限（转向角随速度收窄）
export const STEER_RATE = 2.6;       // 前轮转角变化率 rad/s

export class Vehicle {
  id: number;
  spec: VehicleSpec;
  x: number; y: number;      // 车身中心
  heading: number;
  speed: number;
  steer = 0;                 // 当前前轮转角
  steerTarget = 0;
  accelTarget = 0;           // 期望加速度 m/s²（每个物理步 = min(plannedAccel, 反应式避让上限)）
  /** 规划器给出的期望加速度（10 Hz），供 50 Hz 反应式避让取最小值 */
  plannedAccel = 0;
  /** 上一个控制周期的航向（估计航向角速度用） */
  ctrlHeading = 0;
  accel = 0;                 // 当前实际加速度（供奖励/HUD）
  colorIdx = 0;
  isEgo = false;
  // 上一物理步的位姿（渲染插值）
  px: number; py: number; pheading: number;
  // 碰撞事件冷却
  lastHitTime = -10;
  stuckTimer = 0;
  stuckX = 0;
  stuckY = 0;
  // 其中属于合法等待（红灯 / 排队）的时间
  stuckLegit = 0;
  // 倒车让行计时（>0 时允许倒车，用于解开相互楔住的死锁）
  backTimer = 0;

  constructor(id: number, spec: VehicleSpec, x: number, y: number, heading: number, speed = 0) {
    this.id = id;
    this.spec = spec;
    this.x = x; this.y = y; this.heading = heading; this.speed = speed;
    this.px = x; this.py = y; this.pheading = heading; this.ctrlHeading = heading;
    this.stuckX = x; this.stuckY = y;
  }

  get fwdX(): number { return Math.cos(this.heading); }
  get fwdY(): number { return Math.sin(this.heading); }
  get rightX(): number { return -Math.sin(this.heading); }
  get rightY(): number { return Math.cos(this.heading); }

  /** 固定步长积分 */
  step(dt: number): void {
    this.px = this.x; this.py = this.y; this.pheading = this.heading;
    // 转向速率限制
    const dmax = STEER_RATE * dt;
    this.steer += Math.max(-dmax, Math.min(dmax, this.steerTarget - this.steer));
    // 横向加速度上限 → 有效最大转角
    const cap = Math.atan((A_LAT_MAX * this.spec.wheelbase) / Math.max(this.speed * this.speed, 1.0));
    const lim = Math.min(this.spec.steerMax, cap);
    const delta = Math.max(-lim, Math.min(lim, this.steer));
    // 纵向：加速度限制 + 静止时不倒滑（倒车让行期间允许倒车，最高 2.5 m/s）
    const backing = this.backTimer > 0;
    if (backing) this.backTimer = Math.max(0, this.backTimer - dt);
    let a = Math.max(-this.spec.bmax, Math.min(this.spec.amax, this.accelTarget));
    if (this.speed <= 0.01 && a < 0 && !backing) a = 0;
    if (this.speed < 0 && a > 0) a = Math.min(a, 3);
    this.accel = a;
    const v = this.speed;
    const omega = (v / this.spec.wheelbase) * Math.tan(delta);
    const half = this.spec.wheelbase / 2;
    const cos = Math.cos(this.heading);
    const sin = Math.sin(this.heading);
    this.x += (v * cos - omega * half * sin) * dt;
    this.y += (v * sin + omega * half * cos) * dt;
    this.heading += omega * dt;
    this.speed = Math.max(backing || this.speed < 0 ? -2.5 : 0, Math.min(this.spec.vmax, v + a * dt));
    if (this.speed < -0.01 && this.backTimer <= 0) this.speed = Math.min(this.speed + this.spec.bmax * dt, 0);
    if (this.heading > Math.PI) this.heading -= Math.PI * 2;
    else if (this.heading < -Math.PI) this.heading += Math.PI * 2;
  }

  /** 四角：前左、前右、后右、后左 */
  corners(out: ObbCorners): ObbCorners {
    const hl = this.spec.len / 2;
    const hw = this.spec.wid / 2;
    const fx = Math.cos(this.heading); const fy = Math.sin(this.heading);
    const rx = -fy; const ry = fx;
    out.ax = this.x + fx * hl - rx * hw; out.ay = this.y + fy * hl - ry * hw;
    out.bx = this.x + fx * hl + rx * hw; out.by = this.y + fy * hl + ry * hw;
    out.cx = this.x - fx * hl + rx * hw; out.cy = this.y - fy * hl + ry * hw;
    out.dx = this.x - fx * hl - rx * hw; out.dy = this.y - fy * hl - ry * hw;
    return out;
  }

  /** 车身包围盒内的采样点（中心、四角、四边中点）→ 9 个点，供路面/碰撞检测 */
  samplePoints(xs: { [k: number]: number; length: number }, ys: { [k: number]: number; length: number }): void {
    const hl = this.spec.len / 2;
    const hw = this.spec.wid / 2;
    const fx = Math.cos(this.heading); const fy = Math.sin(this.heading);
    const rx = -fy; const ry = fx;
    let n = 0;
    xs[n] = this.x; ys[n] = this.y; n++;
    for (let sx = -1; sx <= 1; sx += 2) {
      for (let sy = -1; sy <= 1; sy += 2) {
        xs[n] = this.x + fx * hl * sx + rx * hw * sy; ys[n] = this.y + fy * hl * sx + ry * hw * sy; n++;
      }
    }
    for (let sy = -1; sy <= 1; sy += 2) {
      xs[n] = this.x + rx * hw * sy; ys[n] = this.y + ry * hw * sy; n++;
      xs[n] = this.x + fx * hl * sy; ys[n] = this.y + fy * hl * sy; n++;
    }
  }
}
