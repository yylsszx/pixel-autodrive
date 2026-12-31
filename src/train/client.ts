// 浏览器端评估后端：把任务轮转分发给 Web Worker 池
import type { Evaluator, PolicyMetrics, NpcEval } from './trainer.ts';
import type { Sample } from './rollout.ts';
import { summarize, type PerSeed } from './workerCore.ts';

interface Pending { resolve: (v: unknown) => void; reject: (e: unknown) => void; }

export class BrowserEvaluator implements Evaluator {
  private pool: Worker[] = [];
  private pending = new Map<string, Pending>();
  private seq = 0;

  constructor(size?: number) {
    const n = size ?? Math.max(1, Math.min(4, (navigator.hardwareConcurrency || 2) - 1));
    for (let i = 0; i < n; i++) {
      const w = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
      w.onmessage = (e: MessageEvent<{ id: string; result?: unknown; error?: string }>) => {
        const p = this.pending.get(e.data.id);
        if (!p) return;
        this.pending.delete(e.data.id);
        if (e.data.error) p.reject(new Error(e.data.error)); else p.resolve(e.data.result);
      };
      this.pool.push(w);
    }
  }

  get size(): number { return this.pool.length; }

  private call<T>(w: number, type: string, payload: unknown): Promise<T> {
    const id = `${++this.seq}`;
    return new Promise<T>((resolve, reject) => {
      this.pending.set(id, { resolve: (v) => resolve(v as T), reject });
      this.pool[w].postMessage({ id, type, payload });
    });
  }

  private async scatter<R>(items: unknown[], type: string, extra: Record<string, unknown>): Promise<R[]> {
    const n = this.pool.length;
    const chunks: unknown[][] = Array.from({ length: n }, () => []);
    items.forEach((it, i) => chunks[i % n].push(it));
    const parts = await Promise.all(chunks.map((ch, i) => ch.length === 0 ? Promise.resolve([]) : this.call<R[]>(i, type, { ...extra, items: ch })));
    const out: R[] = []; const idx = new Array(n).fill(0);
    for (let i = 0; i < items.length; i++) { const w = i % n; out.push(parts[w][idx[w]]); idx[w]++; }
    return out;
  }

  private async scatterSeeds<R>(seeds: number[], type: string, extra: Record<string, unknown>): Promise<R[]> {
    const n = this.pool.length;
    const chunks: number[][] = Array.from({ length: n }, () => []);
    seeds.forEach((s, i) => chunks[i % n].push(s));
    const parts = await Promise.all(chunks.map((ch, i) => ch.length === 0 ? Promise.resolve([]) : this.call<R[]>(i, type, { ...extra, seeds: ch })));
    return parts.flat();
  }

  evalThetas(thetas: Float32Array[], seeds: number[], npcGenomes: Float32Array[], warMix: number): Promise<number[]> {
    return this.scatter<number>(Array.from(thetas), 'evalThetas', { seeds, npcGenomes: Array.from(npcGenomes), warMix });
  }

  evalNpc(genomes: Float32Array[], theta: Float32Array, seeds: number[], warMix: number): Promise<NpcEval[]> {
    return this.scatter<NpcEval>(Array.from(genomes), 'evalNpc', { theta, seeds, warMix });
  }

  async collect(seeds: number[], npcGenomes: Float32Array[], theta: Float32Array | undefined, warMix: number): Promise<Sample[]> {
    const parts = await this.scatterSeeds<{ obs: Float32Array; act: Float32Array; obsLen: number }>(seeds, 'collect', { npcGenomes: Array.from(npcGenomes), theta, warMix });
    const out: Sample[] = [];
    for (const p of parts) {
      for (let i = 0; i < p.act.length / 2; i++) out.push({ obs: p.obs.slice(i * p.obsLen, (i + 1) * p.obsLen), act: p.act.slice(2 * i, 2 * i + 2) });
    }
    return out;
  }

  async measure(theta: Float32Array | null, seeds: number[], npcGenomes: Float32Array[], warMix: number): Promise<PolicyMetrics> {
    const parts = await this.scatterSeeds<{ perSeed: PerSeed[] }[]>(seeds, 'measure', { theta, npcGenomes: Array.from(npcGenomes), warMix });
    return summarize(parts.flatMap((p) => p[0].perSeed));
  }

  dispose(): void {
    for (const w of this.pool) w.terminate();
    this.pool = [];
  }
}
