// 回合运行与数据采集：教师（脚本）驾驶录制行为克隆样本；策略驾驶计算奖励。浏览器 Worker 与 Node 共用。
import { City } from '../engine/citynn.ts';
import { World } from '../engine/world.ts';
import { Sim, CONTROL_EVERY, V_DES_MAX, type SimConfig } from '../engine/sim.ts';
import { RewardTracker, type RewardWeights } from '../engine/reward.ts';
import { observe, OBS_DIM } from '../engine/sensors.ts';
import { Mlp } from '../engine/nn.ts';
import type { Rng } from '../engine/rng.ts';
import type { AvStack } from '../engine/av/stack.ts';
import type { StackSample } from '../engine/sim.ts';

export interface RolloutOptions {
  horizon?: number;
  npcCount?: number;
  npcGenomes?: Float32Array[];
  weights?: RewardWeights;
  /** 录制教师观测/动作（行为克隆样本） */
  record?: boolean;
  /** 策略驾驶时录制教师在当前状态下的纠正动作（DAgger 样本） */
  dagger?: boolean;
  /** 战争之城模式 */
  war?: boolean;
  /** ADS 风格全栈（策略模式下由 GOD → PDP 驾驶） */
  stack?: AvStack | null;
  /** 教师驾驶时记录全栈训练样本 */
  recordStack?: boolean;
}

export interface Sample { obs: Float32Array; act: Float32Array; }

export interface RolloutResult {
  reward: number;
  parts: Record<string, number>;
  steps: number;
  controlSteps: number;
  distance: number;
  egoCollisions: number;
  redLights: number;
  hitStatic: number;
  nearMisses: number;
  offRoadTicks: number;
  doneReason: string;
  samples: Sample[];
  /** 教师模式下：对 NPC 群体的难度统计（供 NPC 进化） */
  egoHardBrakes: number;
  npcCollisions: number;
  npcRedLights: number;
  /** NPC 撞到主车（责任在 NPC）的次数 */
  npcFaultEgoCollisions: number;
  /** 连续驾驶：就地恢复次数（碰撞 / 闯灯 / 撞静态物 / 卡死 / 被弹着）与完成的任务轮数 */
  recoveries: number;
  missions: number;
  /** 全栈训练样本（recordStack / dagger + stack 时） */
  stackSamples: StackSample[];
}

/** 运行一个回合。policy 为 null 时用脚本教师驾驶 */
export function rollout(world: World, city: City, seed: number, policy: Mlp | null, opts: RolloutOptions = {}): RolloutResult {
  const cfg: SimConfig = { city, episodeSeed: seed, egoMode: policy ? 'policy' : 'script', policy, world, npcCount: opts.npcCount ?? 12, horizon: opts.horizon ?? 60, npcGenomes: opts.npcGenomes, dagger: opts.dagger === true, war: opts.war === true, stack: opts.stack ?? null, recordStack: opts.recordStack === true || (opts.dagger === true && !!opts.stack) };
  const sim = new Sim(cfg);
  const tracker = new RewardTracker(opts.weights);
  const samples: Sample[] = [];
  const obs = new Float32Array(OBS_DIM);
  const record = opts.record === true;
  let controlSteps = 0;
  while (!sim.done) {
    const before = sim.stepCount;
    sim.step();
    if (sim.stepCount % CONTROL_EVERY === 0 && sim.stepCount !== before - 1) {
      controlSteps++;
      tracker.tick(sim);
      if (record && !sim.done) {
        const ego = sim.ego;
        const prevSteer = ego.steerTarget / ego.spec.steerMax;
        observe(world, ego, sim.vehicles, sim.egoPath, sim.egoInfo, prevSteer, ego.accelTarget, sim.egoSignal, obs, undefined, sim.egoState.stopGap, sim.egoState.yielding, sim.threatUrgency, sim.threatDist);
        samples.push({ obs: Float32Array.from(obs), act: new Float32Array([prevSteer, sim.egoState.desiredSpeed / V_DES_MAX * 2 - 1]) });
      } else if (opts.dagger && policy && !sim.done && sim.controlTicks > 1) {
        // 观测取策略实际看到的 sim.obs（上一 tick 的动作为 prevSteer/prevAccel）
        samples.push({ obs: Float32Array.from(sim.obs), act: new Float32Array([Math.max(-1, Math.min(1, sim.teacherAct[0])), Math.max(-1, Math.min(1, sim.teacherAct[1]))]) });
      }
    }
  }
  // 终止 tick（事件在最后一步产生时也要计入）
  tracker.tick(sim);
  const m = sim.metrics;
  const egoId = sim.ego.id;
  let npcFaultEgoCollisions = 0;
  for (const e of sim.events) if (e.type === 'collision' && (e.a === egoId || e.b === egoId) && e.fault !== egoId) npcFaultEgoCollisions++;
  return {
    reward: tracker.total, parts: { ...tracker.parts }, steps: sim.stepCount, controlSteps, distance: m.distance,
    egoCollisions: m.egoCollisions, redLights: m.redLights, hitStatic: m.hitStatic, nearMisses: m.nearMisses, offRoadTicks: m.offRoadTicks,
    doneReason: sim.doneReason, samples, egoHardBrakes: m.hardBrakeTicks, npcCollisions: m.collisions - m.egoCollisions, npcRedLights: m.npcRedLights, npcFaultEgoCollisions,
    recoveries: m.recoveries, missions: m.missions,
    stackSamples: sim.stackSamples,
  };
}

export const POLICY_SIZES = [OBS_DIM, 64, 32, 2] as const;

/** 新建策略网络（输入 OBS_DIM 维观测，输出 [转向, 期望车速] ∈ [-1, 1]²） */
export function newPolicy(rng: Rng): Mlp {
  return Mlp.random([...POLICY_SIZES], rng);
}
