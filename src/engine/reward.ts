// 主车训练奖励：进度 + 事件惩罚 + 舒适性/合规塑形。每个控制 tick（0.1 s）累加一次。

import type { Sim } from './sim.ts';
import { SPEED_LIMIT } from './citynn.ts';

export interface RewardWeights {
  progress: number;
  collision: number;
  hitStatic: number;
  redLight: number;
  nearMiss: number;
  stuck: number;
  offRoad: number;
  hardBrake: number;
  jerk: number;
  latAccel: number;
  idle: number;
  shellHit: number;
  checkpoint: number;
  missionComplete: number;
}

export const DEFAULT_WEIGHTS: RewardWeights = {
  /** 每个控制 tick（0.1 s）以限速行驶得 0.2；45 s 最多约 +90 */
  progress: 0.2,
  collision: -20,
  hitStatic: -20,
  redLight: -15,
  nearMiss: -0.5,
  stuck: -5,
  offRoad: -0.1,
  hardBrake: -0.03,
  jerk: -0.02,
  latAccel: -0.02,
  /** 非合法等待（红灯 / 让行 / 排队）情况下静止的每 tick 惩罚 */
  idle: -0.05,
  shellHit: -30,
  checkpoint: 20,
  missionComplete: 30,
};

export type RewardKey = keyof RewardWeights;

export const LAT_ACCEL_LIMIT = 6;

export class RewardTracker {
  readonly w: RewardWeights;
  total = 0;
  readonly parts: Record<RewardKey, number>;
  private lastX: number | null = null;
  private lastY = 0;
  private lastAccel = 0;
  private eventIdx = 0;

  constructor(w: RewardWeights = DEFAULT_WEIGHTS) {
    this.w = w;
    this.parts = { progress: 0, collision: 0, hitStatic: 0, redLight: 0, nearMiss: 0, stuck: 0, offRoad: 0, hardBrake: 0, jerk: 0, latAccel: 0, idle: 0, shellHit: 0, checkpoint: 0, missionComplete: 0 };
  }

  /** 在每个控制 tick 的物理更新之后调用 */
  tick(sim: Sim): number {
    const ego = sim.ego;
    let r = 0;
    // 进度：实际位移在前向上的投影 / (限速 × tick 时长)（不依赖路径连续性，路口内同样计分）
    if (this.lastX !== null) {
      const dx = ego.x - this.lastX; const dy = ego.y - this.lastY;
      const ds = Math.max(-1, Math.min(5, dx * ego.fwdX + dy * ego.fwdY));
      const vLim = SPEED_LIMIT[sim.egoInfo.cls];
      const gain = this.w.progress * (ds / (vLim * sim.controlDt));
      r += gain;
      this.parts.progress += gain;
    }
    this.lastX = ego.x; this.lastY = ego.y;
    // 非合法等待下的静止惩罚（防止“原地不动”成为最优解）
    if (ego.speed < 0.5 && !sim.egoWaiting) { r += this.w.idle; this.parts.idle += this.w.idle; }
    if (sim.egoOffRoad) { r += this.w.offRoad; this.parts.offRoad += this.w.offRoad; }
    if (ego.accel < -5) { r += this.w.hardBrake; this.parts.hardBrake += this.w.hardBrake; }
    if (Math.abs(ego.accel - this.lastAccel) > 4) { r += this.w.jerk; this.parts.jerk += this.w.jerk; }
    this.lastAccel = ego.accel;
    const latA = (ego.speed * ego.speed * Math.tan(ego.steer)) / ego.spec.wheelbase;
    if (Math.abs(latA) > LAT_ACCEL_LIMIT) { r += this.w.latAccel; this.parts.latAccel += this.w.latAccel; }
    // 事件
    for (; this.eventIdx < sim.events.length; this.eventIdx++) {
      const e = sim.events[this.eventIdx];
      if (e.a !== ego.id && e.b !== ego.id) continue;
      let val = 0;
      if (e.type === 'collision') val = this.w.collision;
      else if (e.type === 'hitStatic') val = this.w.hitStatic;
      else if (e.type === 'redLight') val = this.w.redLight;
      else if (e.type === 'nearMiss') val = ego.speed > 1 ? this.w.nearMiss : 0; // 静止时被别人贴近不算自己的险情
      else if (e.type === 'stuck') val = this.w.stuck;
      else if (e.type === 'shellHit') val = this.w.shellHit;
      else if (e.type === 'checkpoint') val = this.w.checkpoint;
      else if (e.type === 'missionComplete') val = this.w.missionComplete;
      if (val !== 0) {
        r += val;
        const key = e.type as RewardKey;
        this.parts[key] += val;
      }
    }
    this.total += r;
    return r;
  }
}
