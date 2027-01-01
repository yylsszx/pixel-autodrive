// 全栈训练编排（浏览器主线程与 Node 共用）：
//   ① GOD 大网：教师驾驶采集 + 自动标注 → 监督训练（占用 / 道路结构 / 红绿灯 / 车流）→ 在独立回合上验证精度；
//   ② PDP：以训练好的 GOD 的输出为输入，行为克隆教师的轨迹标签（含 DAgger 纠正），检查点按"干净回合优先"选择；
//   ③ 进化策略微调 PDP（GOD 冻结）；④ 评估：教师 vs 全栈。
import { Mlp } from '../engine/nn.ts';
import { Rng } from '../engine/rng.ts';
import { newGod, newPdp, stackToPlain, stackFromPlain, netFromPlain, type AvStack, type StackPlain, type NetPlain } from '../engine/av/stack.ts';
import type { StackSample } from '../engine/sim.ts';
import { trainGod, evalGod, toPdpSamples, trainPdp, type GodMetrics } from './stack.ts';
import { EvolutionStrategy } from './es.ts';
import { initialPopulation } from './npcEvo.ts';
import { betterPolicy, type PolicyMetrics, type TrainProgress } from './trainer.ts';

/** 全栈评估后端：回合运行交给 Worker 池 / Worker 线程 */
export interface StackEvaluator {
  /** 采集全栈样本：给出 stack 时由全栈驾驶（DAgger），否则教师驾驶录制 */
  collectStack(seeds: number[], npcGenomes: Float32Array[], warMix: number, stack?: { god: StackPlain['god']; pdpTheta: Float32Array }): Promise<StackSample[]>;
  /** 每个候选 PDP 参数向量在同一组种子上的平均回报（GOD 固定） */
  evalStackPdp(thetas: Float32Array[], god: StackPlain['god'], seeds: number[], npcGenomes: Float32Array[], warMix: number): Promise<number[]>;
  /** 指标测量：pdpTheta 为 null 时用教师 */
  measureStack(god: StackPlain['god'] | null, pdpTheta: Float32Array | null, seeds: number[], npcGenomes: Float32Array[], warMix: number): Promise<PolicyMetrics>;
  /** 可选：把监督训练放到 Worker 线程执行（浏览器端，避免阻塞页面）；缺省时在当前线程同步训练（Node） */
  trainGodInWorker?(samples: StackSample[], valSamples: StackSample[], god: NetPlain, opts: { epochs?: number; lr?: number; batchSize?: number }, onText: (text: string) => void): Promise<{ god: NetPlain; val: GodMetrics; history: { train: number; val: number }[] }>;
  trainPdpInWorker?(pdpIn: Float32Array[], act: Float32Array[], pdp: NetPlain, opts: { epochs?: number; lr?: number; batchSize?: number }, onText: (text: string) => void): Promise<{ pdp: NetPlain; trainLoss: number; valLoss: number }>;
}

export interface StackTrainOptions {
  godEpisodes?: number; godValEpisodes?: number; godEpochs?: number; godLr?: number;
  epochs?: number; lr?: number; daggerRounds?: number; daggerEpisodes?: number; warMix?: number;
  generations?: number; population?: number; seedsPerCand?: number; evalSeeds?: number;
  /** 每个检查点评估后回调（导出调试用） */
  onCheckpoint?: (stackJson: string, tag: string) => void;
}

export class StackTrainer {
  readonly god: Mlp;
  readonly pdp: Mlp;
  readonly rng: Rng;
  npcGenomes: Float32Array[];
  readonly progress: TrainProgress = { stage: 'idle', text: '未开始', current: 0, best: 0, history: [], log: [] };
  bestTheta: Float32Array | null = null;
  anchorTheta: Float32Array | null = null;
  bestReward = -Infinity;
  godMetrics: ReturnType<typeof evalGod> | null = null;
  private stopped = false;
  private listeners: ((p: TrainProgress) => void)[] = [];
  private evaluator: StackEvaluator;

  constructor(evaluator: StackEvaluator, seed = 2027, npcSize = 8) {
    this.evaluator = evaluator;
    this.rng = new Rng(seed);
    this.god = newGod(this.rng);
    this.pdp = newPdp(this.rng);
    this.npcGenomes = initialPopulation(this.rng, npcSize);
  }

  onChange(cb: (p: TrainProgress) => void): void { this.listeners.push(cb); }
  private emit(): void { for (const cb of this.listeners) cb(this.progress); }
  private log(msg: string): void { this.progress.log.push(msg); if (this.progress.log.length > 200) this.progress.log.shift(); this.emit(); }
  stop(): void { this.stopped = true; }
  get running(): boolean { return this.progress.stage !== 'idle' && this.progress.stage !== 'done' && this.progress.stage !== 'stopped'; }

  get stack(): AvStack {
    const s = { god: this.god.clone(), pdp: this.pdp.clone() };
    if (this.bestTheta) s.pdp.loadVector(this.bestTheta);
    return s;
  }

  /** ① GOD 大网：采集 + 监督训练 */
  async trainGod(opts: StackTrainOptions = {}): Promise<void> {
    this.stopped = false;
    const episodes = opts.godEpisodes ?? 48; const valEpisodes = opts.godValEpisodes ?? 6;
    const wm = opts.warMix ?? 0.5;
    const seeds: number[] = []; for (let i = 0; i < episodes; i++) seeds.push(9000 + i);
    const valSeeds: number[] = []; for (let i = 0; i < valEpisodes; i++) valSeeds.push(9500 + i);
    this.progress.stage = 'collect'; this.progress.text = `GOD 大网：教师驾驶采集 ${episodes + valEpisodes} 回合`; this.emit();
    const [samples, valSamples] = await Promise.all([
      this.evaluator.collectStack(seeds, this.npcGenomes, wm),
      this.evaluator.collectStack(valSeeds, this.npcGenomes, wm),
    ]);
    if (this.stopped) { this.progress.stage = 'stopped'; this.progress.text = '已停止'; this.emit(); return; }
    this.log(`GOD 大网：采集 ${samples.length} 个样本（${episodes} 回合），验证 ${valSamples.length} 个（${valEpisodes} 回合）`);
    this.progress.stage = 'bc';
    const gOpts = { epochs: opts.godEpochs ?? 5, lr: opts.godLr ?? 1e-3 };
    const gText = (text: string, loss: number) => { this.progress.text = text; this.progress.current = loss; this.emit(); };
    let res: { history: { train: number; val: number }[]; val: GodMetrics };
    if (this.evaluator.trainGodInWorker) {
      const r = await this.evaluator.trainGodInWorker(samples, valSamples, this.god.toPlain(), gOpts, (text) => gText(text, NaN));
      this.god.copyFrom(netFromPlain(r.god)); res = { history: r.history, val: r.val };
    } else {
      res = trainGod(samples, valSamples, this.god, this.rng, { ...gOpts, onEpoch: (ep, tr, va) => gText(`GOD 大网 轮次 ${ep + 1}：损失 ${tr.toFixed(3)} 验证 ${va.loss.toFixed(3)}（占用 IoU ${va.iouStatic.toFixed(2)}/${va.iouVehicle.toFixed(2)}，车道 RMSE ${va.roadRmse.toFixed(2)} m，红绿灯 ${(va.lightAcc * 100).toFixed(0)}%）`, va.loss) });
    }
    this.godMetrics = res.val;
    const m = res.val;
    this.log(`GOD 大网：验证 占用 IoU 静态 ${m.iouStatic.toFixed(2)} 车辆 ${m.iouVehicle.toFixed(2)}，道路结构 RMSE ${m.roadRmse.toFixed(2)} m（48 m 内），红绿灯识别 ${(m.lightAcc * 100).toFixed(0)}%，停车线误差 ${m.stopErr.toFixed(1)} m`);
    this.progress.stage = 'done'; this.progress.text = 'GOD 大网训练完成'; this.emit();
  }

  /** ② PDP：行为克隆 + DAgger */
  async trainPdp(opts: StackTrainOptions = {}): Promise<void> {
    this.stopped = false;
    const wm = opts.warMix ?? 0.5;
    const episodes = opts.godEpisodes ?? 48;
    const seeds: number[] = []; for (let i = 0; i < episodes; i++) seeds.push(9000 + i);
    this.progress.stage = 'collect'; this.progress.text = `PDP：教师轨迹标签采集中（${episodes} 回合）`; this.emit();
    const samples = await this.evaluator.collectStack(seeds, this.npcGenomes, wm);
    if (this.stopped) { this.progress.stage = 'stopped'; this.progress.text = '已停止'; this.emit(); return; }
    const god = this.god.toPlain();
    const { pdpIn, act } = toPdpSamples(samples, this.god);
    this.log(`PDP：${pdpIn.length} 个轨迹样本`);
    this.progress.stage = 'bc';
    const train = async (inp: Float32Array[], a: Float32Array[], epochs: number, lr: number) => {
      const pText = (text: string, va: number) => { this.progress.text = text; this.progress.current = va; this.emit(); };
      if (this.evaluator.trainPdpInWorker) {
        const r = await this.evaluator.trainPdpInWorker(inp, a, this.pdp.toPlain(), { epochs, lr }, (text) => pText(text, NaN));
        this.pdp.copyFrom(netFromPlain(r.pdp)); return { trainLoss: r.trainLoss, valLoss: r.valLoss };
      }
      return trainPdp(inp, a, this.pdp, this.rng, { epochs, lr, onEpoch: (ep, tr, va) => pText(`PDP 行为克隆 轮次 ${ep + 1}：训练损失 ${tr.toFixed(4)} 验证 ${va.toFixed(4)}`, va) });
    };
    let res = await train(pdpIn, act, opts.epochs ?? 16, opts.lr ?? 3e-3);
    this.log(`PDP 行为克隆：训练损失 ${res.trainLoss.toFixed(4)}，验证损失 ${res.valLoss.toFixed(4)}`);
    // 检查点评估用 16 个回合（8 个太少，选择噪声大）；全栈优先看干净回合率（相差超过 12 个百分点就选更干净的），再比回报
    const evalSeeds: number[] = []; for (let i = 0; i < 16; i++) evalSeeds.push(7000 + i);
    const better = (a: PolicyMetrics, b: PolicyMetrics): boolean => Math.abs(a.cleanRate - b.cleanRate) > 0.12 ? a.cleanRate > b.cleanRate : betterPolicy(a, b);
    let best = await this.evaluator.measureStack(god, Float32Array.from(this.pdp.toVector()), evalSeeds, this.npcGenomes, wm);
    let bestTheta = Float32Array.from(this.pdp.toVector());
    this.log(`PDP 检查点 0：干净 ${Math.round(best.cleanRate * 100)}% 回报 ${best.reward.toFixed(1)}`);
    this.bestTheta = bestTheta; if (opts.onCheckpoint) opts.onCheckpoint(this.exportStack(), 'bc');
    const rounds = opts.daggerRounds ?? 3;
    for (let round = 0; round < rounds; round++) {
      if (this.stopped) break;
      const dSeeds: number[] = []; for (let i = 0; i < (opts.daggerEpisodes ?? 16); i++) dSeeds.push(9700 + round * 100 + i);
      this.progress.text = `PDP DAgger 第 ${round + 1}/${rounds} 轮：全栈驾驶 + 教师纠正采集中`; this.emit();
      const dagger = await this.evaluator.collectStack(dSeeds, this.npcGenomes, wm, { god, pdpTheta: bestTheta });
      if (this.stopped) break;
      const d = toPdpSamples(dagger, this.god);
      this.pdp.loadVector(bestTheta);
      res = await train(pdpIn.concat(d.pdpIn, d.pdpIn), act.concat(d.act, d.act), Math.max(6, Math.round((opts.epochs ?? 16) * 0.5)), (opts.lr ?? 3e-3) * 0.4);
      const mm = await this.evaluator.measureStack(god, Float32Array.from(this.pdp.toVector()), evalSeeds, this.npcGenomes, wm);
      const isBetter = better(mm, best);
      this.log(`PDP DAgger 第 ${round + 1} 轮：新增 ${d.pdpIn.length} 个纠正样本，验证损失 ${res.valLoss.toFixed(4)}；检查点 干净 ${Math.round(mm.cleanRate * 100)}% 回报 ${mm.reward.toFixed(1)}${isBetter ? ' ★' : ''}`);
      if (isBetter) { best = mm; bestTheta = Float32Array.from(this.pdp.toVector()); }
      this.bestTheta = bestTheta; if (opts.onCheckpoint) opts.onCheckpoint(this.exportStack(), `dagger${round + 1}`);
    }
    this.pdp.loadVector(bestTheta);
    this.bestTheta = bestTheta; this.anchorTheta = Float32Array.from(bestTheta); this.bestReward = best.reward;
    this.progress.history.push(best.reward); this.progress.best = best.reward;
    this.progress.stage = 'done'; this.progress.text = 'PDP 训练完成'; this.emit();
  }

  /** ③ 进化策略微调 PDP（GOD 冻结） */
  async runEs(opts: StackTrainOptions = {}): Promise<void> {
    this.stopped = false;
    if (!this.bestTheta) this.bestTheta = Float32Array.from(this.pdp.toVector());
    const gens = opts.generations ?? 6; const wm = opts.warMix ?? 0.5;
    const god = this.god.toPlain();
    const es = new EvolutionStrategy(this.pdp, this.rng, { population: opts.population ?? 12, sigma: 0.02, stepRel: 0.03, anchorPull: 0.03 });
    this.pdp.loadVector(this.bestTheta); es.setAnchor(this.pdp);
    this.anchorTheta = Float32Array.from(this.bestTheta);
    const evalSeeds: number[] = []; for (let i = 0; i < (opts.evalSeeds ?? 4); i++) evalSeeds.push(7100 + i);
    this.progress.stage = 'es'; this.emit();
    for (let g = 0; g < gens; g++) {
      if (this.stopped) break;
      const seeds: number[] = []; for (let i = 0; i < (opts.seedsPerCand ?? 4); i++) seeds.push(6000 + g * 10 + i);
      const info = await es.step(g, async (thetas, sd) => {
        this.progress.text = `PDP 进化策略 第 ${g + 1}/${gens} 代：评估 ${thetas.length} 个候选 × ${sd.length} 回合`; this.emit();
        return this.evaluator.evalStackPdp(thetas, god, sd, this.npcGenomes, wm);
      }, seeds);
      const theta = Float32Array.from(es.theta);
      const m = await this.evaluator.measureStack(god, theta, evalSeeds, this.npcGenomes, wm);
      this.progress.history.push(m.reward); this.progress.current = m.reward;
      this.progress.text = `PDP 进化策略 第 ${g + 1}/${gens} 代：训练 ${info.meanFitness.toFixed(1)}（±${info.std.toFixed(1)}）评估 ${m.reward.toFixed(1)}`;
      this.emit();
      const improved = m.reward > this.bestReward;
      if (improved) { this.bestReward = m.reward; this.bestTheta = theta; this.progress.best = m.reward; }
      this.log(`PDP 第 ${g + 1} 代：训练回报 ${info.meanFitness.toFixed(1)}，评估 ${m.reward.toFixed(1)}${improved ? ' ★' : ''}，干净回合 ${Math.round(m.cleanRate * 100)}%`);
    }
    if (this.anchorTheta && this.bestTheta && !this.stopped) {
      const finalSeeds: number[] = []; for (let i = 0; i < 12; i++) finalSeeds.push(7300 + i);
      const [ma, mb] = await Promise.all([
        this.evaluator.measureStack(god, this.anchorTheta, finalSeeds, this.npcGenomes, wm),
        this.evaluator.measureStack(god, this.bestTheta, finalSeeds, this.npcGenomes, wm),
      ]);
      const pickEs = betterPolicy(mb, ma);
      this.log(`最终选择（12 回合）：BC 干净 ${Math.round(ma.cleanRate * 100)}% 回报 ${ma.reward.toFixed(1)} vs ES 干净 ${Math.round(mb.cleanRate * 100)}% 回报 ${mb.reward.toFixed(1)} → 采用${pickEs ? 'ES' : 'BC'}`);
      if (!pickEs) { this.bestTheta = this.anchorTheta; this.bestReward = ma.reward; this.progress.best = ma.reward; } else this.progress.best = mb.reward;
    }
    this.pdp.loadVector(this.bestTheta);
    this.progress.stage = this.stopped ? 'stopped' : 'done';
    this.progress.text = this.stopped ? '已停止' : `PDP 进化策略完成：最佳评估回报 ${this.bestReward.toFixed(1)}`;
    this.emit();
  }

  /** ④ 评估：教师 vs 全栈 */
  async evaluate(warMix = 0.5): Promise<{ teacher: PolicyMetrics; policy: PolicyMetrics }> {
    const seeds: number[] = []; for (let i = 0; i < 8; i++) seeds.push(7000 + i);
    this.progress.stage = 'eval'; this.progress.text = '评估中：教师 / 全栈'; this.emit();
    const god = this.god.toPlain();
    const teacher = await this.evaluator.measureStack(null, null, seeds, this.npcGenomes, warMix);
    const policy = await this.evaluator.measureStack(god, this.bestTheta ?? Float32Array.from(this.pdp.toVector()), seeds, this.npcGenomes, warMix);
    this.log(`评估：教师 ${teacher.reward.toFixed(1)}（干净 ${Math.round(teacher.cleanRate * 100)}%） vs 全栈 ${policy.reward.toFixed(1)}（干净 ${Math.round(policy.cleanRate * 100)}%，碰撞 ${policy.egoCollisions}，闯灯 ${policy.redLights}）`);
    this.progress.stage = 'done'; this.progress.text = '评估完成'; this.emit();
    return { teacher, policy };
  }

  exportStack(): string {
    const s = { god: this.god, pdp: this.pdp };
    if (this.bestTheta) s.pdp.loadVector(this.bestTheta);
    return JSON.stringify({ ...stackToPlain(s, { godMetrics: this.godMetrics ?? undefined, bestReward: Number.isFinite(this.bestReward) ? this.bestReward : undefined }), npcGenomes: this.npcGenomes.map((g) => Array.from(g)) });
  }

  importStack(json: string): boolean {
    try {
      const obj = JSON.parse(json) as StackPlain & { npcGenomes?: number[][] };
      if (!obj.god || !obj.pdp) return false;
      const s = stackFromPlain(obj);
      this.god.copyFrom(s.god);
      const gm = (obj as { meta?: { godMetrics?: unknown } }).meta?.godMetrics;
      if (gm && typeof gm === 'object') this.godMetrics = gm as ReturnType<typeof evalGod>;
      // PDP 只在结构一致时加载（输入维度随版本变化时保留新初始化的 PDP）
      if (s.pdp.sizes.join(',') === this.pdp.sizes.join(',')) { this.pdp.copyFrom(s.pdp); this.bestTheta = Float32Array.from(s.pdp.toVector()); }
      if (obj.npcGenomes) this.npcGenomes = obj.npcGenomes.map((g) => Float32Array.from(g));
      return true;
    } catch { return false; }
  }
}
