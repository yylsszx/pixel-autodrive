// 训练编排（浏览器主线程与 Node 共用）：行为克隆预训练 → 进化策略微调（含 NPC 群体协同进化）→ 评估。
// 所有回合运行都通过 Evaluator 接口交给 Worker 池，主线程只做参数更新与进度汇报。
import { Mlp } from '../engine/nn.ts';
import { Rng } from '../engine/rng.ts';
import { trainBC, type BCResult } from './bc.ts';
import { EvolutionStrategy } from './es.ts';
import { initialPopulation, evolveNpc } from './npcEvo.ts';
import { newPolicy, type Sample } from './rollout.ts';

export interface PolicyMetrics {
  reward: number;
  rewardStd: number;
  distance: number;
  cleanRate: number;
  egoCollisions: number;
  redLights: number;
  nearMisses: number;
  doneReasons: Record<string, number>;
}

export interface NpcEval { fitness: number; egoCollisions: number; npcCollisions: number; npcRedLights: number; hardBrakes: number; }

/** 评估后端：把回合运行分发给 Worker 池 */
export interface Evaluator {
  /** warMix：战争之城回合占比（0 无 / 0.5 按种子奇偶交替 / 1 全部） */
  evalThetas(thetas: Float32Array[], seeds: number[], npcGenomes: Float32Array[], warMix: number): Promise<number[]>;
  evalNpc(genomes: Float32Array[], theta: Float32Array, seeds: number[], warMix: number): Promise<NpcEval[]>;
  collect(seeds: number[], npcGenomes: Float32Array[], theta: Float32Array | undefined, warMix: number): Promise<Sample[]>;
  measure(theta: Float32Array | null, seeds: number[], npcGenomes: Float32Array[], warMix: number): Promise<PolicyMetrics>;
}

export type TrainStage = 'idle' | 'collect' | 'bc' | 'es' | 'npc' | 'eval' | 'done' | 'stopped';

/** 策略优劣：干净回合率 ≥ 75% 的候选里比回报（回报已含碰撞 / 闯灯 / 静止惩罚）；都不达标时先比干净率 */
export function betterPolicy(a: PolicyMetrics, b: PolicyMetrics): boolean {
  const okA = a.cleanRate >= 0.75; const okB = b.cleanRate >= 0.75;
  if (okA !== okB) return okA;
  if (okA) return a.reward > b.reward;
  return a.cleanRate > b.cleanRate || (a.cleanRate === b.cleanRate && a.reward > b.reward);
}

export interface TrainProgress {
  stage: TrainStage;
  text: string;
  current: number;
  best: number;
  history: number[];
  log: string[];
}

export interface BCOptions { episodes?: number; epochs?: number; lr?: number; daggerRounds?: number; daggerEpisodes?: number; warMix?: number; }
export interface ESOptions { generations?: number; population?: number; seedsPerCand?: number; evalSeeds?: number; npcEvery?: number; npcCount?: number; sigma?: number; stepRel?: number; warMix?: number; }

export class Trainer {
  readonly net: Mlp;
  readonly rng: Rng;
  npcGenomes: Float32Array[];
  private es: EvolutionStrategy | null = null;
  private stopped = false;
  private listeners: ((p: TrainProgress) => void)[] = [];
  readonly progress: TrainProgress = { stage: 'idle', text: '未开始', current: 0, best: 0, history: [], log: [] };
  bestTheta: Float32Array | null = null;
  anchorTheta: Float32Array | null = null;
  bestReward = -Infinity;
  hasPolicy = false;

  private evaluator: Evaluator;
  constructor(evaluator: Evaluator, seed = 1234, npcSize = 8) {
    this.evaluator = evaluator;
    this.rng = new Rng(seed);
    this.net = newPolicy(this.rng);
    this.npcGenomes = initialPopulation(this.rng, npcSize);
  }

  onChange(cb: (p: TrainProgress) => void): void {
    this.listeners.push(cb);
  }

  private emit(): void {
    for (const cb of this.listeners) cb(this.progress);
  }

  private log(msg: string): void {
    this.progress.log.push(msg);
    if (this.progress.log.length > 200) this.progress.log.shift();
    this.emit();
  }

  stop(): void { this.stopped = true; }

  get running(): boolean { return this.progress.stage !== 'idle' && this.progress.stage !== 'done' && this.progress.stage !== 'stopped'; }

  /** 把训练好的策略用于主车：返回网络 */
  policy(): Mlp {
    const p = newPolicy(this.rng);
    if (this.bestTheta) p.loadVector(this.bestTheta);
    return p;
  }

  async runBC(opts: BCOptions = {}): Promise<void> {
    this.stopped = false;
    const episodes = opts.episodes ?? 24;
    this.progress.stage = 'collect'; this.progress.text = `教师驾驶录制中 0/${episodes}`; this.emit();
    const seeds: number[] = [];
    for (let i = 0; i < episodes; i++) seeds.push(5000 + i);
    const wm = opts.warMix ?? 0.5;
    const samples = await this.evaluator.collect(seeds, this.npcGenomes, undefined, wm);
    if (this.stopped) { this.progress.stage = 'stopped'; this.progress.text = '已停止'; this.emit(); return; }
    this.log(`行为克隆：采集 ${samples.length} 个样本（${episodes} 回合）`);
    this.progress.stage = 'bc';
    const train = (set: Sample[], epochs: number, lr = opts.lr ?? 3e-3): BCResult => trainBC(set, this.net, this.rng, {
      epochs, lr,
      onEpoch: (ep, tr, va) => {
        this.progress.text = `行为克隆 轮次 ${ep + 1}：训练损失 ${tr.toFixed(4)} 验证 ${va.toFixed(4)}`;
        this.progress.current = va;
        this.emit();
      },
    });
    let res = train(samples, opts.epochs ?? 16);
    this.log(`行为克隆：训练损失 ${res.trainLoss.toFixed(4)}，验证损失 ${res.valLoss.toFixed(4)}`);
    // 检查点选择：在固定种子上评估（干净回合优先，再比回报），保留最佳
    const evalSeeds = [7000, 7001, 7002, 7003, 7004, 7005, 7006, 7007];
    let best = await this.evaluator.measure(Float32Array.from(this.net.toVector()), evalSeeds, this.npcGenomes, wm);
    let bestTheta = Float32Array.from(this.net.toVector());
    this.log(`BC 检查点 0：干净 ${Math.round(best.cleanRate * 100)}% 回报 ${best.reward.toFixed(1)}`);
    // DAgger：让当前策略驾驶，教师在策略访问到的状态上给出纠正动作，再以较小学习率继续训练
    const rounds = opts.daggerRounds ?? 3;
    for (let round = 0; round < rounds; round++) {
      if (this.stopped) break;
      const dSeeds: number[] = [];
      for (let i = 0; i < (opts.daggerEpisodes ?? 16); i++) dSeeds.push(5100 + round * 100 + i);
      this.progress.text = `DAgger 第 ${round + 1}/${rounds} 轮：策略驾驶 + 教师纠正采集中`; this.emit();
      const dagger = await this.evaluator.collect(dSeeds, this.npcGenomes, Float32Array.from(bestTheta), wm);
      if (this.stopped) break;
      const mixed = samples.concat(dagger, dagger);
      // 从最佳检查点出发做微调
      this.net.loadVector(bestTheta);
      res = train(mixed, Math.max(6, Math.round((opts.epochs ?? 16) * 0.5)), (opts.lr ?? 3e-3) * 0.4);
      this.log(`DAgger 第 ${round + 1} 轮：新增 ${dagger.length} 个纠正样本，验证损失 ${res.valLoss.toFixed(4)}`);
      const mm = await this.evaluator.measure(Float32Array.from(this.net.toVector()), evalSeeds, this.npcGenomes, wm);
      const better = betterPolicy(mm, best);
      this.log(`BC 检查点 ${round + 1}：干净 ${Math.round(mm.cleanRate * 100)}% 回报 ${mm.reward.toFixed(1)}${better ? ' ★' : ''}`);
      if (better) { best = mm; bestTheta = Float32Array.from(this.net.toVector()); }
    }
    this.net.loadVector(bestTheta);
    this.hasPolicy = true;
    const m = best;
    this.progress.history.push(m.reward);
    this.progress.best = m.reward;
    this.bestTheta = Float32Array.from(this.net.toVector());
    this.bestReward = m.reward;
    this.log(`BC 策略评估：平均回报 ${m.reward.toFixed(1)}（干净回合 ${Math.round(m.cleanRate * 100)}%，行驶 ${m.distance.toFixed(0)} m）`);
    this.progress.stage = 'done'; this.progress.text = '行为克隆完成'; this.emit();
  }

  async runES(opts: ESOptions = {}): Promise<void> {
    this.stopped = false;
    if (!this.hasPolicy) { this.log('尚未做行为克隆，先以随机网络开始 ES'); }
    const gens = opts.generations ?? 10;
    const seedsPerCand = opts.seedsPerCand ?? 3;
    const wm = opts.warMix ?? 0.5;
    const evalSeeds: number[] = [];
    const nEval = opts.evalSeeds ?? 4;
    for (let i = 0; i < nEval; i++) evalSeeds.push(7100 + i);
    if (!this.es) {
      this.es = new EvolutionStrategy(this.net, this.rng, { population: opts.population ?? 24, sigma: opts.sigma ?? 0.03, stepRel: opts.stepRel ?? 0.04, anchorPull: 0.03 });
      if (this.hasPolicy) { this.es.setAnchor(this.net); this.anchorTheta = Float32Array.from(this.net.toVector()); }
    }
    this.progress.stage = 'es'; this.emit();
    for (let g = 0; g < gens; g++) {
      if (this.stopped) break;
      const seeds: number[] = [];
      for (let i = 0; i < seedsPerCand; i++) seeds.push(6000 + g * seedsPerCand + i);
      const info = await this.es.step(g, async (thetas, sd) => {
        this.progress.text = `进化策略 第 ${g + 1}/${gens} 代：评估 ${thetas.length} 个候选 × ${sd.length} 回合`;
        this.emit();
        return this.evaluator.evalThetas(thetas, sd, this.npcGenomes, wm);
      }, seeds);
      // 用固定评估种子衡量当前均值策略
      const theta = Float32Array.from(this.es.theta);
      const m = await this.evaluator.measure(theta, evalSeeds, this.npcGenomes, wm);
      this.progress.history.push(m.reward);
      this.progress.current = m.reward;
      this.progress.text = `进化策略 第 ${g + 1}/${gens} 代：训练 ${info.meanFitness.toFixed(1)}（±${info.std.toFixed(1)}）评估 ${m.reward.toFixed(1)}`;
      this.emit();
      const improved = m.reward > this.bestReward;
      if (improved) { this.bestReward = m.reward; this.bestTheta = theta; this.progress.best = m.reward; }
      this.log(`第 ${g + 1} 代：训练回报 ${info.meanFitness.toFixed(1)}，评估 ${m.reward.toFixed(1)}${improved ? ' ★' : ''}，干净回合 ${Math.round(m.cleanRate * 100)}%`);
      this.hasPolicy = true;
      // NPC 协同进化：每 npcEvery 代评估一次基因组群体
      if ((opts.npcEvery ?? 2) > 0 && (g + 1) % (opts.npcEvery ?? 2) === 0 && g + 1 < gens) {
        this.progress.stage = 'npc'; this.progress.text = `NPC 群体进化：评估 ${this.npcGenomes.length} 个基因组`; this.emit();
        const npcSeeds = [8000 + g * 2, 8001 + g * 2];
        const scores = await this.evaluator.evalNpc(this.npcGenomes, this.bestTheta ?? theta, npcSeeds, wm);
        const fit = scores.map((s) => s.fitness);
        const before = scores.map((s) => s.fitness.toFixed(1)).join(' ');
        this.npcGenomes = evolveNpc(this.npcGenomes, fit, this.rng);
        this.log(`NPC 进化：适应度 [${before}] → 保留前 ${Math.ceil(this.npcGenomes.length / 2)} 名并变异`);
        this.progress.stage = 'es'; this.emit();
      }
    }
    // 最终选择：在独立种子上比较 锚点（BC 解）与 ES 过程中的最佳者——干净回合优先，再比回报
    if (this.anchorTheta && this.bestTheta && !this.stopped) {
      const finalSeeds: number[] = [];
      for (let i = 0; i < 12; i++) finalSeeds.push(7300 + i);
      const [ma, mb] = await Promise.all([
        this.evaluator.measure(this.anchorTheta, finalSeeds, this.npcGenomes, wm),
        this.evaluator.measure(this.bestTheta, finalSeeds, this.npcGenomes, wm),
      ]);
      const pickEs = betterPolicy(mb, ma);
      this.log(`最终选择（12 回合）：BC 干净 ${Math.round(ma.cleanRate * 100)}% 回报 ${ma.reward.toFixed(1)} vs ES 干净 ${Math.round(mb.cleanRate * 100)}% 回报 ${mb.reward.toFixed(1)} → 采用${pickEs ? 'ES' : 'BC'}`);
      if (!pickEs) { this.bestTheta = this.anchorTheta; this.bestReward = ma.reward; this.progress.best = ma.reward; }
      else this.progress.best = mb.reward;
    }
    if (this.bestTheta) this.net.loadVector(this.bestTheta);
    this.progress.stage = this.stopped ? 'stopped' : 'done';
    this.progress.text = this.stopped ? '已停止' : `进化策略完成：最佳评估回报 ${this.bestReward.toFixed(1)}`;
    this.emit();
  }

  /** 对比评估：教师 / 当前最佳策略 */
  async evaluate(npcGenomes?: Float32Array[], warMix = 0.5): Promise<{ teacher: PolicyMetrics; policy: PolicyMetrics }> {
    const seeds = [7000, 7001, 7002, 7003, 7004, 7005, 7006, 7007];
    const genomes = npcGenomes ?? this.npcGenomes;
    this.progress.stage = 'eval'; this.progress.text = '评估中：教师 / 策略'; this.emit();
    const teacher = await this.evaluator.measure(null, seeds, genomes, warMix);
    const policy = await this.evaluator.measure(this.bestTheta ?? Float32Array.from(this.net.toVector()), seeds, genomes, warMix);
    this.log(`评估：教师 ${teacher.reward.toFixed(1)}（干净 ${Math.round(teacher.cleanRate * 100)}%） vs 策略 ${policy.reward.toFixed(1)}（干净 ${Math.round(policy.cleanRate * 100)}%，碰撞 ${policy.egoCollisions}，闯灯 ${policy.redLights}）`);
    this.progress.stage = 'done'; this.progress.text = '评估完成'; this.emit();
    return { teacher, policy };
  }

  /** 导出 / 导入 */
  exportWeights(): string {
    const p = newPolicy(this.rng);
    if (this.bestTheta) p.loadVector(this.bestTheta);
    return JSON.stringify({ ...p.toPlain(), npcGenomes: this.npcGenomes.map((g) => Array.from(g)), bestReward: this.bestReward });
  }

  importWeights(json: string): boolean {
    try {
      const obj = JSON.parse(json) as { sizes: number[]; w: number[][]; b: number[][]; npcGenomes?: number[][] };
      if (!Array.isArray(obj.sizes) || !Array.isArray(obj.w)) return false;
      const p = Mlp.fromPlain({ sizes: obj.sizes, hidden: 'tanh', out: 'tanh', w: obj.w, b: obj.b });
      this.net.copyFrom(p);
      this.bestTheta = Float32Array.from(p.toVector());
      this.hasPolicy = true;
      if (obj.npcGenomes) this.npcGenomes = obj.npcGenomes.map((g) => Float32Array.from(g));
      return true;
    } catch {
      return false;
    }
  }
}
