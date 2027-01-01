// 浏览器端评估后端：把任务轮转分发给 Web Worker 池
import type { Evaluator, PolicyMetrics, NpcEval } from './trainer.ts';
import type { Sample } from './rollout.ts';
import { summarize, type PerSeed } from './workerCore.ts';
import type { StackEvaluator } from './stackTrainer.ts';
import type { StackPlain, NetPlain } from '../engine/av/stack.ts';
import type { StackSample } from '../engine/sim.ts';
import { unpackStackSamples, packStackSamples, type StackSamplePack, type GodMetrics } from './stack.ts';

interface Pending { resolve: (v: unknown) => void; reject: (e: unknown) => void; }

export class BrowserEvaluator implements Evaluator {
  private pool: Worker[] = [];
  private pending = new Map<string, Pending>();
  private seq = 0;
  /** Worker 训练任务的进度回调（按任务 id） */
  onProgress: ((id: string, text: string) => void) | null = null;

  constructor(size?: number) {
    const n = size ?? Math.max(1, Math.min(4, (navigator.hardwareConcurrency || 2) - 1));
    for (let i = 0; i < n; i++) {
      const w = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
      w.onmessage = (e: MessageEvent<{ id: string; result?: unknown; error?: string; progress?: string }>) => {
        if (e.data.progress !== undefined && e.data.result === undefined && e.data.error === undefined) { this.onProgress?.(e.data.id, e.data.progress); return; }
        const p = this.pending.get(e.data.id);
        if (!p) return;
        this.pending.delete(e.data.id);
        if (e.data.error) p.reject(new Error(e.data.error)); else p.resolve(e.data.result);
      };
      this.pool.push(w);
    }
  }

  get size(): number { return this.pool.length; }

  call<T>(w: number, type: string, payload: unknown): Promise<T> {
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

  /** 带进度回调的 Worker 调用：训练期间 Worker 会先发若干 { progress } 消息，最后发 { result } */
  /** 带进度回调的 Worker 调用：训练期间 Worker 会先发若干 { progress } 消息，最后发 { result } */
  callWithProgress<T>(w: number, type: string, payload: unknown, transfer: Transferable[], onText: (text: string) => void): Promise<T> {
    const id = `${++this.seq}`;
    const prev = this.onProgress;
    const handler = (pid: string, text: string) => { if (pid === id) onText(text); else prev?.(pid, text); };
    this.onProgress = handler;
    return new Promise<T>((resolve, reject) => {
      this.pending.set(id, { resolve: (v) => { this.onProgress = prev; resolve(v as T); }, reject: (e) => { this.onProgress = prev; reject(e); } });
      this.pool[w].postMessage({ id, type, payload }, transfer);
    });
  }

  dispose(): void {
    for (const w of this.pool) w.terminate();
    this.pool = [];
  }
}

/** 浏览器端全栈评估后端：复用 BrowserEvaluator 的 Worker 池 */
export class BrowserStackEvaluator implements StackEvaluator {
  private pool: BrowserEvaluator;
  constructor(pool: BrowserEvaluator) { this.pool = pool; }

  /** 把种子轮转分给各 Worker，返回每个 Worker 的结果（空分片为 null） */
  private async scatterSeeds<R>(seeds: number[], type: string, extra: Record<string, unknown>): Promise<(R | null)[]> {
    const n = this.pool.size;
    const chunks: number[][] = Array.from({ length: n }, () => []);
    seeds.forEach((s, i) => chunks[i % n].push(s));
    return Promise.all(chunks.map((ch, i) => ch.length === 0 ? Promise.resolve(null) : this.pool.call<R>(i, type, { ...extra, seeds: ch })));
  }

  async collectStack(seeds: number[], npcGenomes: Float32Array[], warMix: number, stack?: { god: StackPlain['god']; pdpTheta: Float32Array }): Promise<StackSample[]> {
    const parts = await this.scatterSeeds<StackSamplePack>(seeds, 'collectStack', { npcGenomes: Array.from(npcGenomes), warMix, stack });
    const out: StackSample[] = [];
    for (const p of parts) if (p && typeof p.n === 'number') out.push(...unpackStackSamples(p));
    return out;
  }

  async evalStackPdp(thetas: Float32Array[], god: StackPlain['god'], seeds: number[], npcGenomes: Float32Array[], warMix: number): Promise<number[]> {
    const n = this.pool.size;
    const chunks: Float32Array[][] = Array.from({ length: n }, () => []);
    thetas.forEach((t, i) => chunks[i % n].push(t));
    const parts = await Promise.all(chunks.map((ch, i) => ch.length === 0 ? Promise.resolve(null) : this.pool.call<number[]>(i, 'evalStackPdp', { items: ch, god, seeds, npcGenomes: Array.from(npcGenomes), warMix })));
    const out: number[] = []; const idx = new Array(n).fill(0);
    for (let i = 0; i < thetas.length; i++) { const w = i % n; out.push(parts[w]![idx[w]++]); }
    return out;
  }

  async measureStack(god: StackPlain['god'] | null, pdpTheta: Float32Array | null, seeds: number[], npcGenomes: Float32Array[], warMix: number): Promise<PolicyMetrics> {
    const parts = await this.scatterSeeds<{ perSeed: PerSeed[] }[]>(seeds, 'measureStack', { god, pdpTheta, npcGenomes: Array.from(npcGenomes), warMix });
    return summarize(parts.filter((p): p is { perSeed: PerSeed[] }[] => !!p).flatMap((p) => p[0].perSeed));
  }

  /** GOD 监督训练在 Worker 0 里跑；样本打包后转移给 Worker（主线程保留原样本） */
  async trainGodInWorker(samples: StackSample[], valSamples: StackSample[], god: NetPlain, opts: { epochs?: number; lr?: number; batchSize?: number }, onText: (text: string) => void): Promise<{ god: NetPlain; val: GodMetrics; history: { train: number; val: number }[] }> {
    const pack = packStackSamples(samples); const valPack = packStackSamples(valSamples);
    return this.pool.callWithProgress<{ god: NetPlain; val: GodMetrics; history: { train: number; val: number }[] }>(0, 'trainGod', { pack, valPack, net: god, opts }, [pack.godIn.buffer, pack.godLabel?.buffer as ArrayBuffer, pack.pdpAct.buffer, pack.ego.buffer, pack.nav.buffer, pack.threat.buffer, valPack.godIn.buffer, valPack.godLabel?.buffer as ArrayBuffer, valPack.pdpAct.buffer, valPack.ego.buffer, valPack.nav.buffer, valPack.threat.buffer], onText);
  }

  /** PDP 行为克隆在 Worker 0 里跑（输入 / 标签平铺后转移） */
  async trainPdpInWorker(pdpIn: Float32Array[], act: Float32Array[], pdp: NetPlain, opts: { epochs?: number; lr?: number; batchSize?: number }, onText: (text: string) => void): Promise<{ pdp: NetPlain; trainLoss: number; valLoss: number }> {
    const xs = new Float32Array(pdpIn.length * pdpIn[0].length); const as = new Float32Array(act.length * act[0].length);
    pdpIn.forEach((x, i) => xs.set(x, i * x.length)); act.forEach((a, i) => as.set(a, i * a.length));
    const r = await this.pool.callWithProgress<{ net: NetPlain; trainLoss: number; valLoss: number }>(0, 'trainPdp', { pdpIn: xs, act: as, net: pdp, opts }, [xs.buffer, as.buffer], onText);
    return { pdp: r.net, trainLoss: r.trainLoss, valLoss: r.valLoss };
  }
}
