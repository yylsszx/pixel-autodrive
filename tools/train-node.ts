// Node 训练入口：在 worker_threads 中并行评估，依次完成 行为克隆 → 进化策略（含 NPC 协同进化）→ 评估，
// 产出 public/weights/ego_policy.json 与 work/train_report.json。
// 用法：npm run train [-- --stage bc|es|all|stack --gens 12 --bc-episodes 24 --workers 2]
//   --stage stack：ADS 风格全栈（GOD 大网监督训练 → PDP 行为克隆 + DAgger → 进化策略），产出 public/weights/ego_stack.json
import { Worker } from 'node:worker_threads';
import { mkdirSync, writeFileSync, readFileSync } from 'node:fs';
import { Trainer, type Evaluator, type NpcEval } from '../src/train/trainer.ts';
import type { Sample } from '../src/train/rollout.ts';
import { summarize, type PerSeed } from '../src/train/workerCore.ts';
import { StackTrainer, type StackEvaluator } from '../src/train/stackTrainer.ts';
import { unpackStackSamples, type StackSamplePack } from '../src/train/stack.ts';
import { compactStack, type StackPlain } from '../src/engine/av/stack.ts';
import type { StackSample } from '../src/engine/sim.ts';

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

const stackEvaluator: StackEvaluator = {
  async collectStack(seeds, npcGenomes, warMix, stack) {
    const chunks: number[][] = Array.from({ length: pool.length }, () => []);
    seeds.forEach((s, i) => chunks[i % pool.length].push(s));
    const parts = await Promise.all(chunks.map((ch, i) => ch.length === 0 ? Promise.resolve(null) : call<StackSamplePack>(i, 'collectStack', { seeds: ch, npcGenomes: Array.from(npcGenomes), warMix, stack })));
    const out: StackSample[] = [];
    for (const p of parts) if (p) out.push(...unpackStackSamples(p));
    return out;
  },
  async evalStackPdp(thetas, god, seeds, npcGenomes, warMix) {
    return scatter<number>(Array.from(thetas), 'evalStackPdp', { god, seeds, npcGenomes: Array.from(npcGenomes), warMix }, (p) => p);
  },
  async measureStack(god, pdpTheta, seeds, npcGenomes, warMix) {
    const chunks: number[][] = Array.from({ length: pool.length }, () => []);
    seeds.forEach((s, i) => chunks[i % pool.length].push(s));
    const parts = await Promise.all(chunks.map((ch, i) => ch.length === 0 ? Promise.resolve([]) : call<{ perSeed: PerSeed[] }[]>(i, 'measureStack', { god, pdpTheta, seeds: ch, npcGenomes: Array.from(npcGenomes), warMix })));
    return summarize(parts.flatMap((p) => p[0].perSeed));
  },
};

if (stageArg === 'stack') {
  const t0s = Date.now();
  const st = new StackTrainer(stackEvaluator, 2027, 8);
  let lastLog = '';
  st.onChange((p) => { const last = p.log[p.log.length - 1]; if (last && last !== lastLog) { lastLog = last; console.log(`[${((Date.now() - t0s) / 1000).toFixed(0)}s] ${last}`); } if (process.stdout.isTTY) process.stdout.write(`\r\x1b[K[${((Date.now() - t0s) / 1000).toFixed(0)}s] ${p.stage}: ${p.text}`); });
  const initIdx = args.indexOf('--stack-init');
  if (initIdx >= 0) { if (!st.importStack(readFileSync(args[initIdx + 1], 'utf8'))) throw new Error('无法加载 --stack-init'); console.log(`已加载全栈初始权重 ${args[initIdx + 1]}`); }
  else await st.trainGod({ godEpisodes: arg('god-episodes', 96), godValEpisodes: arg('god-val-episodes', 8), godEpochs: arg('god-epochs', 10), warMix: 0.5 });
  await st.trainPdp({ godEpisodes: arg('god-episodes', 96), daggerRounds: arg('dagger', 3), daggerEpisodes: arg('dagger-episodes', 16), epochs: arg('epochs', 12), warMix: 0.5, onCheckpoint: (json, tag) => { mkdirSync('work', { recursive: true }); writeFileSync(`work/ego_stack_${tag}.json`, json); } });
  const gensStack = arg('stack-gens', 6);
  if (gensStack > 0) await st.runEs({ generations: gensStack, population: arg('pop', 12), seedsPerCand: arg('seeds', 4), evalSeeds: arg('evalseeds', 4), warMix: 0.5 });
  const evs = await st.evaluate();
  const reportStack: Record<string, unknown> = { date: new Date().toISOString(), workers, stage: 'stack', god: st.godMetrics, eval: evs, history: st.progress.history, bestReward: st.bestReward, log: st.progress.log, params: { god: st.god.numParams, pdp: st.pdp.numParams } };
  mkdirSync('public/weights', { recursive: true });
  mkdirSync('work', { recursive: true });
  // 页面加载用 float16 + base64 紧凑形式（约 1/10 体积）；全精度检查点保留在 work/
  { const full = JSON.parse(st.exportStack()) as StackPlain; writeFileSync('public/weights/ego_stack.json', JSON.stringify(compactStack(full))); writeFileSync('work/ego_stack_full.json', JSON.stringify(full)); }
  writeFileSync('work/train_report_stack.json', JSON.stringify(reportStack, null, 2));
  console.log(`\nGOD：${JSON.stringify(st.godMetrics)}；参数量 GOD ${st.god.numParams} / PDP ${st.pdp.numParams}`);
  console.log(`教师：回报 ${evs.teacher.reward.toFixed(1)}，干净 ${Math.round(evs.teacher.cleanRate * 100)}%，行驶 ${evs.teacher.distance.toFixed(0)} m`);
  console.log(`全栈：回报 ${evs.policy.reward.toFixed(1)}，干净 ${Math.round(evs.policy.cleanRate * 100)}%，行驶 ${evs.policy.distance.toFixed(0)} m，碰撞 ${evs.policy.egoCollisions}，闯灯 ${evs.policy.redLights}，险情 ${evs.policy.nearMisses}`);
  console.log(`历史：${st.progress.history.map((h) => h.toFixed(1)).join(' → ')}`);
  console.log(`总用时 ${((Date.now() - t0s) / 1000).toFixed(0)} s；权重已写入 public/weights/ego_stack.json`);
  for (const w of pool) await w.terminate();
  process.exit(0);
}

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
