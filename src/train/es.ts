// 进化策略（OpenAI-ES）：对策略参数 θ 做高斯扰动采样、按排名塑形的适应度估计梯度，并以行为克隆解为锚点防止漂移。
// 评估与采样解耦：调用方提供 evaluate(thetas, seeds) → 每个候选的平均回报（可并行、可在 Worker 中执行）。
import { Mlp } from '../engine/nn.ts';
import type { Rng } from '../engine/rng.ts';

export interface ESOptions {
  population?: number;      // 每代候选数（含正负扰动对）
  sigma?: number;           // 扰动标准差
  /** 每代沿 ES 方向移动的相对步长（相对参数范数 ‖θ‖），尺度无关 */
  stepRel?: number;
  anchorPull?: number;      // 每代向锚点（BC 解）靠拢的比例
  weightDecay?: number;
  onGeneration?: (info: ESGenerationInfo) => void | Promise<void>;
}

export interface ESGenerationInfo {
  gen: number;
  meanFitness: number;
  bestFitness: number;
  sigma: number;
  std: number;
}

export type EvaluateFn = (thetas: Float32Array[], seeds: number[]) => Promise<number[]> | number[];

export class EvolutionStrategy {
  readonly theta: Float64Array;
  anchor: Float64Array | null = null;
  sigma: number;
  readonly rng: Rng;
  private opts: Required<Omit<ESOptions, 'onGeneration' | 'lr'>>;
  private onGeneration?: ESOptions['onGeneration'];

  constructor(net: Mlp, rng: Rng, opts: ESOptions = {}) {
    this.theta = net.toVector();
    this.rng = rng;
    this.sigma = opts.sigma ?? 0.08;
    this.onGeneration = opts.onGeneration;
    this.opts = {
      population: opts.population ?? 24,
      sigma: this.sigma,
      stepRel: opts.stepRel ?? 0.04,
      anchorPull: opts.anchorPull ?? 0.08,
      weightDecay: opts.weightDecay ?? 0.0,
    };
  }

  /** 把当前 θ 写回网络 */
  applyTo(net: Mlp): void {
    net.loadVector(this.theta);
  }

  setAnchor(net: Mlp): void {
    this.anchor = net.toVector();
  }

  get population(): number { return this.opts.population; }

  /** 运行一代：返回本代统计信息。evaluate 必须对每个 θ 返回同一组种子上的平均回报 */
  async step(gen: number, evaluate: EvaluateFn, seeds: number[]): Promise<ESGenerationInfo> {
    const P = this.opts.population;
    const n = this.theta.length;
    const half = P >> 1;
    const eps: Float64Array[] = [];
    const thetas: Float32Array[] = [];
    for (let k = 0; k < half; k++) {
      const e = new Float64Array(n);
      for (let i = 0; i < n; i++) e[i] = this.rng.gaussian();
      eps.push(e);
      const tp = new Float32Array(n); const tm = new Float32Array(n);
      for (let i = 0; i < n; i++) { tp[i] = this.theta[i] + this.opts.sigma * e[i]; tm[i] = this.theta[i] - this.opts.sigma * e[i]; }
      thetas.push(tp, tm);
    }
    const fit = await evaluate(thetas, seeds);
    // 排名塑形：u ∈ [-0.5, 0.5]
    const order = Array.from({ length: P }, (_, i) => i).sort((a, b) => fit[b] - fit[a]);
    const u = new Float64Array(P);
    for (let r = 0; r < P; r++) u[order[r]] = P > 1 ? 0.5 - r / (P - 1) : 0;
    const grad = new Float64Array(n);
    for (let k = 0; k < half; k++) {
      const c = (u[2 * k] - u[2 * k + 1]) / (half * this.opts.sigma);
      const e = eps[k];
      for (let i = 0; i < n; i++) grad[i] += c * e[i];
    }
    let mean = 0; for (const f of fit) mean += f; mean /= P;
    let std = 0; for (const f of fit) std += (f - mean) ** 2; std = Math.sqrt(std / P);
    // 尺度无关的更新：沿 ES 梯度方向移动 stepRel·‖θ‖（回报噪声大时缩短），再向锚点靠拢
    let gNorm = 0; for (let i = 0; i < n; i++) gNorm += grad[i] * grad[i]; gNorm = Math.sqrt(gNorm);
    let tNorm = 0; for (let i = 0; i < n; i++) tNorm += this.theta[i] * this.theta[i]; tNorm = Math.sqrt(tNorm);
    const stepLen = this.opts.stepRel * tNorm / (1 + std / Math.max(Math.abs(mean), 5));
    if (gNorm > 1e-12) {
      const k = stepLen / gNorm;
      for (let i = 0; i < n; i++) {
        this.theta[i] += k * grad[i] - this.opts.weightDecay * this.theta[i];
        if (this.anchor) this.theta[i] += this.opts.anchorPull * (this.anchor[i] - this.theta[i]);
      }
    }
    // 扰动尺度随回报噪声自适应：噪声大 → 增大 σ 以凸显差异；平稳 → 减小 σ 精修
    this.sigma = Math.max(0.015, Math.min(0.08, this.sigma * (std < 2 ? 0.97 : std > 8 ? 1.03 : 1)));
    this.opts.sigma = this.sigma;
    const info: ESGenerationInfo = { gen, meanFitness: mean, bestFitness: fit[order[0]], sigma: this.sigma, std };
    if (this.onGeneration) await this.onGeneration(info);
    return info;
  }
}
