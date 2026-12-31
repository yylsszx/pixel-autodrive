// Node 训练入口：在 worker_threads 中并行评估，依次完成 行为克隆 → 进化策略（含 NPC 协同进化）→ 评估，
// 产出 public/weights/ego_policy.json 与 work/train_report.json。
// 用法：npm run train [-- --stage bc|es|all --gens 12 --bc-episodes 24 --workers 2]
import { Worker } from 'node:worker_threads';
import { mkdirSync, writeFileSync, readFileSync } from 'node:fs';
import { Trainer, type Evaluator, type NpcEval } from '../src/train/trainer.ts';
import type { Sample } from '../src/train/rollout.ts';
import { summarize, type PerSeed } from '../src/train/workerCore.ts';

const args = process.argv.slice(2);
const arg = (name: string, def: number): number => { const i = args.indexOf('--' + name); return i >= 0 ? Number(args[i + 1]) : def; };
const stageArg = (() => { const i = args.indexOf('--stage'); return i >= 0 ? args[i + 1] : 'all'; })();
const workers = Math.max(1, arg('workers', 2));
const gens = arg('gens', 12);
const bcEpisodes = arg('bc-episodes', 24);

interface Pending { resolve: (v: unknown) => void; reject: (e: unknown) => void; }
const pending = new Map<string, Pending>();
let seq = 0;
const pool: Worker[] = [];
for (let i = 0; i < workers; i++) {
  const w = new Worker(new URL('./train-worker.ts', import.meta.url), { argv: ['1'] });
  w.on('message', (m: { id: string; result: unknown; error?: string }) => {
    const p = pending.get(m.id);
    if (!p) return;
    pending.delete(m.id);
    if (m.error) p.reject(new Error(m.error)); else p.resolve(m.result);
  });
  pool.push(w);
}
function call<T>(workerIndex: number, type: string, payload: unknown): Promise<T> {
  const id = `${++seq}`;
  return new Promise<T>((resolve, reject) => {
    pending.set(id, { resolve: (v) => resolve(v as T), reject });
    pool[workerIndex].postMessage({ id, type, payload });
  });
}
/** 把数组切成分片分给各 worker，再按原顺序拼回 */
async function scatter<R>(items: unknown[], type: string, extra: Record<string, unknown>, reduce: (part: R[]) => R[]): Promise<R[]> {
  const n = pool.length;
  const chunks: unknown[][] = Array.from({ length: n }, () => []);
  items.forEach((it, i) => chunks[i % n].push(it));
  const parts = await Promise.all(chunks.map((ch, i) => ch.length === 0 ? Promise.resolve([]) : call<R[]>(i, type, { ...extra, items: ch })));
  // 轮转分配 → 轮转合并
  const out: R[] = [];
  const idx = new Array(n).fill(0);
  for (let i = 0; i < items.length; i++) { const w = i % n; out.push(parts[w][idx[w]]); idx[w]++; }
  return out;
}

const evaluator: Evaluator = {
  async evalThetas(thetas, seeds, npcGenomes, warMix) {
    return scatter<number>(Array.from(thetas), 'evalThetas', { seeds, npcGenomes: Array.from(npcGenomes), warMix }, (p) => p);
  },
  async evalNpc(genomes, theta, seeds, warMix) {
    return scatter<NpcEval>(Array.from(genomes), 'evalNpc', { theta, seeds, warMix }, (p) => p);
  },
  async collect(seeds, npcGenomes, theta, warMix) {
    const seedChunks: number[][] = Array.from({ length: pool.length }, () => []);
    seeds.forEach((s, i) => seedChunks[i % pool.length].push(s));
    const parts = await Promise.all(seedChunks.map((ch, i) => ch.length === 0 ? Promise.resolve([]) : call<Sample[]>(i, 'collect', { seeds: ch, npcGenomes: Array.from(npcGenomes), theta, warMix })));
    return parts.flat();
  },
  async measure(theta, seeds, npcGenomes, warMix) {
    const chunks: number[][] = Array.from({ length: pool.length }, () => []);
    seeds.forEach((s, i) => chunks[i % pool.length].push(s));
    const parts = await Promise.all(chunks.map((ch, i) => ch.length === 0 ? Promise.resolve<{ perSeed: PerSeed[] }[]>([]) : call<{ perSeed: PerSeed[] }[]>(i, 'measure', { theta, seeds: ch, npcGenomes: Array.from(npcGenomes), warMix })));
    return summarize(parts.flatMap((p) => p[0].perSeed));
  },
};

const trainer = new Trainer(evaluator, 2027, 8);
// 可选：从已有权重继续（--init 路径）
{ const i = args.indexOf('--init'); if (i >= 0) { const t = readFileSync(args[i + 1], 'utf8'); if (trainer.importWeights(t)) console.log(`已加载初始权重 ${args[i + 1]}（最佳 ${trainer.bestReward.toFixed(1)}）`); } }
const t0 = Date.now();
trainer.onChange((p) => { if (process.stdout.isTTY) process.stdout.write(`\r\x1b[K[${((Date.now() - t0) / 1000).toFixed(0)}s] ${p.stage}: ${p.text}`); else if (p.log.length) { /* 日志在下方输出 */ } });
trainer.onChange((p) => { const last = p.log[p.log.length - 1]; if (last && last !== (trainer as unknown as { _last?: string })._last) { (trainer as unknown as { _last?: string })._last = last; console.log(`\n[${((Date.now() - t0) / 1000).toFixed(0)}s] ${last}`); } });

const report: Record<string, unknown> = { date: new Date().toISOString(), workers, stage: stageArg };
if (stageArg === 'all' || stageArg === 'bc') {
  await trainer.runBC({ episodes: bcEpisodes });
  report.bc = { valLoss: trainer.progress.current };
}
if (stageArg === 'all' || stageArg === 'es') {
  await trainer.runES({ generations: gens, population: arg('pop', 16), seedsPerCand: arg('seeds', 6), evalSeeds: arg('evalseeds', 8), npcEvery: arg('npcevery', 3), sigma: arg('sigma', 0.02) / 1000, stepRel: arg('steprel', 30) / 1000 });
}
const ev = await trainer.evaluate();
report.eval = ev;
report.history = trainer.progress.history;
report.bestReward = trainer.bestReward;
report.log = trainer.progress.log;
mkdirSync('public/weights', { recursive: true });
mkdirSync('work', { recursive: true });
writeFileSync('public/weights/ego_policy.json', trainer.exportWeights());
writeFileSync('work/ego_policy.json', trainer.exportWeights());
writeFileSync('work/train_report.json', JSON.stringify(report, null, 2));
console.log(`\n教师：回报 ${ev.teacher.reward.toFixed(1)}，干净 ${Math.round(ev.teacher.cleanRate * 100)}%，行驶 ${ev.teacher.distance.toFixed(0)} m，原因 ${JSON.stringify(ev.teacher.doneReasons)}`);
console.log(`策略：回报 ${ev.policy.reward.toFixed(1)}，干净 ${Math.round(ev.policy.cleanRate * 100)}%，行驶 ${ev.policy.distance.toFixed(0)} m，碰撞 ${ev.policy.egoCollisions}，闯灯 ${ev.policy.redLights}，险情 ${ev.policy.nearMisses}，原因 ${JSON.stringify(ev.policy.doneReasons)}`);
console.log(`历史：${trainer.progress.history.map((h) => h.toFixed(1)).join(' → ')}`);
console.log(`总用时 ${((Date.now() - t0) / 1000).toFixed(0)} s；权重已写入 public/weights/ego_policy.json`);
for (const w of pool) await w.terminate();
