// 自进化脚本司机：NPC 基因组群体的选择 / 交叉 / 变异。
// 适应度由 Trainer 评估给出：对主车构成的压力（急刹、险情）减去自身违规（碰撞、闯红灯）。
import { GENE_COUNT, defaultGenome } from '../engine/npc/driver.ts';
import type { Rng } from '../engine/rng.ts';

export function randomGenome(rng: Rng, base: Float32Array, sigma: number): Float32Array {
  const g = new Float32Array(GENE_COUNT);
  for (let i = 0; i < GENE_COUNT; i++) g[i] = Math.max(0, Math.min(1, base[i] + rng.gaussian() * sigma));
  return g;
}

/** 初始群体：以默认基因组为中心的扰动 */
export function initialPopulation(rng: Rng, size: number): Float32Array[] {
  const base = defaultGenome();
  const out: Float32Array[] = [Float32Array.from(base)];
  while (out.length < size) out.push(randomGenome(rng, base, 0.2));
  return out;
}

/** 选择前一半、交叉 + 变异补齐 */
export function evolveNpc(genomes: Float32Array[], scores: number[], rng: Rng, opts: { sigma?: number; elite?: number } = {}): Float32Array[] {
  const n = genomes.length;
  if (n < 2) return genomes;
  const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => scores[b] - scores[a]);
  const keep = Math.max(1, Math.floor(n * (opts.elite ?? 0.5)));
  const sigma = opts.sigma ?? 0.12;
  const next: Float32Array[] = [];
  for (let k = 0; k < keep; k++) next.push(Float32Array.from(genomes[order[k]]));
  while (next.length < n) {
    const a = genomes[order[rng.int(keep)]];
    const child = Float32Array.from(a);
    // 70% 变异；30% 与另一个精英交叉后变异
    if (rng.next() < 0.3) {
      const b = genomes[order[rng.int(keep)]];
      for (let i = 0; i < GENE_COUNT; i++) if (rng.next() < 0.5) child[i] = b[i];
    }
    for (let i = 0; i < GENE_COUNT; i++) child[i] = Math.max(0, Math.min(1, child[i] + rng.gaussian() * sigma));
    next.push(child);
  }
  return next;
}

