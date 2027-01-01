// Worker 端评估核心：持有自己的城市 / 世界实例，执行候选策略、NPC 基因组与样本采集的回合运行。
import { City } from '../engine/citynn.ts';
import { World } from '../engine/world.ts';
import { Mlp } from '../engine/nn.ts';
import { Rng } from '../engine/rng.ts';
import { rollout, newPolicy, type Sample } from './rollout.ts';
import type { PolicyMetrics, NpcEval } from './trainer.ts';
import { newPdp, type StackPlain, type AvStack, netFromPlain } from '../engine/av/stack.ts';
import type { StackSample } from '../engine/sim.ts';

export interface PerSeed { seed: number; reward: number; distance: number; clean: boolean; egoCollisions: number; redLights: number; nearMisses: number; doneReason: string; recoveries: number }

export class WorkerCore {
  readonly city: City;
  readonly world: World;
  private scratch: Mlp;
  private rng = new Rng(99);

  constructor(citySeed = 1) {
    this.city = new City(citySeed);
    this.world = new World(this.city, 2000);
    this.scratch = newPolicy(this.rng);
  }

  private netFor(theta: Float32Array): Mlp {
    this.scratch.loadVector(theta);
    return this.scratch;
  }

  /** 战争之城回合占比：按种子奇偶交替 */
  private warFor(seed: number, warMix: number): boolean { return warMix >= 1 ? true : warMix <= 0 ? false : seed % 2 === 0; }

  /** 每个候选在同一组种子上的平均回报 */
  evalThetas(thetas: Float32Array[], seeds: number[], npcGenomes: Float32Array[], warMix = 0): number[] {
    const out = new Array<number>(thetas.length).fill(0);
    for (let k = 0; k < thetas.length; k++) {
      const net = this.netFor(thetas[k]);
      let s = 0;
      for (const seed of seeds) s += rollout(this.world, this.city, seed, net, { npcGenomes, war: this.warFor(seed, warMix) }).reward;
      out[k] = s / Math.max(1, seeds.length);
    }
    return out;
  }

  /** NPC 基因组适应度：给主车制造的压力 − 自身违规 */
  evalNpc(genomes: Float32Array[], theta: Float32Array, seeds: number[], warMix = 0): NpcEval[] {
    const net = this.netFor(theta);
    return genomes.map((g) => {
      let fitness = 0; let egoColl = 0; let npcColl = 0; let npcRed = 0; let hb = 0;
      for (const seed of seeds) {
        const r = rollout(this.world, this.city, seed, net, { npcGenomes: [g], war: this.warFor(seed, warMix) });
        fitness += 0.6 * r.egoHardBrakes + 1.5 * r.nearMisses - 3 * r.npcCollisions - 5 * r.npcRedLights - 12 * r.npcFaultEgoCollisions;
        egoColl += r.npcFaultEgoCollisions; npcColl += r.npcCollisions; npcRed += r.npcRedLights; hb += r.egoHardBrakes;
      }
      const n = Math.max(1, seeds.length);
      return { fitness: fitness / n, egoCollisions: egoColl, npcCollisions: npcColl, npcRedLights: npcRed, hardBrakes: hb };
    });
  }

  /** 教师驾驶录制样本；给出 theta 时改为策略驾驶 + 教师纠正（DAgger） */
  collect(seeds: number[], npcGenomes: Float32Array[], theta?: Float32Array, warMix = 0): Sample[] {
    const out: Sample[] = [];
    if (theta) {
      const net = this.netFor(theta);
      for (const seed of seeds) out.push(...rollout(this.world, this.city, seed, net, { dagger: true, npcGenomes, war: this.warFor(seed, warMix) }).samples);
    } else {
      for (const seed of seeds) out.push(...rollout(this.world, this.city, seed, null, { record: true, npcGenomes, war: this.warFor(seed, warMix) }).samples);
    }
    return out;
  }

  // ---- ADS 风格全栈（GOD 大网 → PDP）
  private stackScratch!: AvStack;
  private stackKey = '';

  private stackFor(god: StackPlain['god'], pdpTheta: Float32Array | null): AvStack {
    // GOD 只在参数变化时重建（按第一层首行做廉价指纹），PDP 每次只覆盖参数向量
    const fp = god.sizes.join(',') + '|' + (god.w[0] as number[]).slice(0, 8).map((v) => v.toFixed(5)).join(',');
    if (!this.stackScratch || fp !== this.stackKey) { this.stackScratch = { god: netFromPlain(god), pdp: newPdp(this.rng) }; this.stackKey = fp; }
    if (pdpTheta) this.stackScratch.pdp.loadVector(pdpTheta);
    return this.stackScratch;
  }

  /** 采集全栈样本：给出 stack 时由全栈驾驶（DAgger），否则教师驾驶录制 */
  collectStack(seeds: number[], npcGenomes: Float32Array[], warMix: number, stack?: { god: StackPlain['god']; pdpTheta: Float32Array }): StackSample[] {
    const out: StackSample[] = [];
    const av = stack ? this.stackFor(stack.god, stack.pdpTheta) : null;
    for (const seed of seeds) out.push(...rollout(this.world, this.city, seed, av ? av.pdp : null, { npcGenomes, war: this.warFor(seed, warMix), stack: av, recordStack: !av, dagger: !!av }).stackSamples);
    return out;
  }

  /** 每个候选 PDP 参数向量在同一组种子上的平均回报（GOD 固定） */
  evalStackPdp(thetas: Float32Array[], god: StackPlain['god'], seeds: number[], npcGenomes: Float32Array[], warMix = 0): number[] {
    const out = new Array<number>(thetas.length).fill(0);
    for (let k = 0; k < thetas.length; k++) {
      const av = this.stackFor(god, thetas[k]);
      let s = 0;
      for (const seed of seeds) s += rollout(this.world, this.city, seed, av.pdp, { npcGenomes, war: this.warFor(seed, warMix), stack: av }).reward;
      out[k] = s / Math.max(1, seeds.length);
    }
    return out;
  }

  /** 全栈指标测量：pdpTheta 为 null 时用教师 */
  measureStack(god: StackPlain['god'] | null, pdpTheta: Float32Array | null, seeds: number[], npcGenomes: Float32Array[], warMix = 0): { metrics: PolicyMetrics; perSeed: PerSeed[] } {
    const av = god && pdpTheta ? this.stackFor(god, pdpTheta) : null;
    const perSeed: PerSeed[] = [];
    for (const seed of seeds) {
      const r = rollout(this.world, this.city, seed, av ? av.pdp : null, { npcGenomes, war: this.warFor(seed, warMix), stack: av });
      perSeed.push({ seed, reward: r.reward, distance: r.distance, clean: r.recoveries === 0, egoCollisions: r.egoCollisions, redLights: r.redLights, nearMisses: r.nearMisses, doneReason: r.doneReason, recoveries: r.recoveries });
    }
    return { metrics: summarize(perSeed), perSeed };
  }

  /** 指标测量：theta 为 null 时用教师；返回汇总与逐回合明细（便于多 Worker 合并） */
  measure(theta: Float32Array | null, seeds: number[], npcGenomes: Float32Array[], warMix = 0): { metrics: PolicyMetrics; perSeed: PerSeed[] } {
    const net = theta ? this.netFor(theta) : null;
    const perSeed: PerSeed[] = [];
    for (const seed of seeds) {
      const r = rollout(this.world, this.city, seed, net, { npcGenomes, war: this.warFor(seed, warMix) });
      perSeed.push({ seed, reward: r.reward, distance: r.distance, clean: r.recoveries === 0, egoCollisions: r.egoCollisions, redLights: r.redLights, nearMisses: r.nearMisses, doneReason: r.doneReason, recoveries: r.recoveries });
    }
    return { metrics: summarize(perSeed), perSeed };
  }
}

/** 把逐回合明细汇总成指标 */
export function summarize(perSeed: PerSeed[]): PolicyMetrics {
  const n = Math.max(1, perSeed.length);
  const mean = perSeed.reduce((a, b) => a + b.reward, 0) / n;
  const std = Math.sqrt(perSeed.reduce((a, b) => a + (b.reward - mean) ** 2, 0) / n);
  const doneReasons: Record<string, number> = {};
  for (const p of perSeed) doneReasons[p.doneReason] = (doneReasons[p.doneReason] ?? 0) + 1;
  return {
    reward: mean, rewardStd: std, distance: perSeed.reduce((a, b) => a + b.distance, 0) / n, cleanRate: perSeed.filter((p) => p.clean).length / n,
    egoCollisions: perSeed.reduce((a, b) => a + b.egoCollisions, 0), redLights: perSeed.reduce((a, b) => a + b.redLights, 0), nearMisses: perSeed.reduce((a, b) => a + b.nearMisses, 0), doneReasons,
  };
}
