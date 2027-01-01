// 驾驶基准：教师 / 策略在固定种子上连续驾驶 T 秒的效率、准确性、安全指标，以及仿真吞吐。
// 用法：node tools/bench-drive.ts [--secs 60] [--seeds 8] [--cities 1] [--war] [--policy|--stack] [--json] [--npcs 12]
// --cities N：在 N 个不同城市（CityNet 种子 1…N）上各跑 --seeds 个回合，避免单一城市的信号相位“抽奖”影响结论
import { City } from '../src/engine/citynn.ts';
import { World } from '../src/engine/world.ts';
import { Sim } from '../src/engine/sim.ts';
import { RewardTracker } from '../src/engine/reward.ts';
import { Mlp } from '../src/engine/nn.ts';
import { CONTROL_EVERY } from '../src/engine/sim.ts';
import { pathNearestS, pathPointAt } from '../src/engine/world.ts';
import { readFileSync, existsSync } from 'node:fs';
import { stackFromPlain, type AvStack, type StackPlain } from '../src/engine/av/stack.ts';

const args = process.argv.slice(2);
const arg = (name: string, def: number): number => { const i = args.indexOf('--' + name); return i >= 0 ? Number(args[i + 1]) : def; };
const has = (name: string): boolean => args.includes('--' + name);
const SECS = arg('secs', 60); const SEEDS = arg('seeds', 8); const CITIES = arg('cities', 1); const WAR = has('war'); const NPCS = arg('npcs', 12); const POLICY = has('policy') || has('stack'); const STACK = has('stack'); const JSON_OUT = has('json');
let policy: Mlp | null = null;
let stack: AvStack | null = null;
if (STACK) {
  const p = 'public/weights/ego_stack.json';
  if (existsSync(p)) { stack = stackFromPlain(JSON.parse(readFileSync(p, 'utf8')) as StackPlain); policy = stack.pdp; }
  else { console.error('缺少 public/weights/ego_stack.json（先运行 npm run train -- --stage stack）'); process.exit(1); }
} else if (POLICY) {
  const p = 'public/weights/ego_policy.json';
  if (existsSync(p)) { const w = JSON.parse(readFileSync(p, 'utf8')); policy = Mlp.fromPlain({ sizes: w.sizes, hidden: 'tanh', out: 'tanh', w: w.w, b: w.b }); }
}
interface Acc { dist: number; time: number; moving: number; latSq: number; latN: number; stops: number; stopErrSq: number; stopN: number; stopSum: number; coll: number; npcColl: number; red: number; near: number; cps: number; reward: number; stuck: number; done: number }
let npcSpeedSum = 0; let npcN = 0; let npcStop = 0;
const acc: Acc = { dist: 0, time: 0, moving: 0, latSq: 0, latN: 0, stops: 0, stopErrSq: 0, stopN: 0, stopSum: 0, coll: 0, npcColl: 0, red: 0, near: 0, cps: 0, reward: 0, stuck: 0, done: 0 };
const t0 = performance.now(); let steps = 0; let buildMs = 0;
for (let citySeed = 1; citySeed <= CITIES; citySeed++) {
const tb = performance.now(); const city = new City(citySeed); const world = new World(city, 2000); buildMs += performance.now() - tb;
for (let seed = 0; seed < SEEDS; seed++) {
  const sim = new Sim({ city, episodeSeed: 7000 + seed, egoMode: POLICY && policy ? 'policy' : 'script', policy: POLICY ? policy : null, stack, world, npcCount: NPCS, horizon: SECS, war: WAR });
  const tr = new RewardTracker();
  let wasStopped = false; let prevS = 0; let lastDist = 0; let stuckT = 0;
  while (!sim.done) {
    sim.step(); steps++;
    if (sim.stepCount % CONTROL_EVERY === 0) tr.tick(sim);
    const ego = sim.ego;
    acc.dist += Math.hypot(ego.x - ego.px, ego.y - ego.py);
    if (sim.stepCount % 10 === 0) for (const o of sim.vehicles) { if (o.isEgo) continue; npcSpeedSum += o.speed; npcN++; if (o.speed < 0.5) npcStop++; }
    if (ego.speed > 1) acc.moving += 1 / 50;
    // 横向误差：非路口、车速 > 3 m/s 时车辆中心到规划路径（车道中心线）的距离
    const st0 = sim.egoState;
    if (!sim.egoInfo.inJunction && ego.speed > 3 && sim.egoPath.xs.length > 2 && !st0.laneChanging && !st0.plan && st0.blinker === 0 && (sim.egoInfo.distToLine < 0 || sim.egoInfo.distToLine > 25)) {
      // 参考线每个控制周期都会重建，弧长可能变短：先用上一周期的进度附近找最近点，偏差过大（> 2 m）时从头找
      let s = pathNearestS(sim.egoPath, ego.x, ego.y, Math.max(0, prevS - 1)); let p = pathPointAt(sim.egoPath, s, { x: 0, y: 0 });
      let d = Math.hypot(ego.x - p.x, ego.y - p.y);
      if (d > 2) { s = pathNearestS(sim.egoPath, ego.x, ego.y, 0); p = pathPointAt(sim.egoPath, s, { x: 0, y: 0 }); d = Math.hypot(ego.x - p.x, ego.y - p.y); }
      prevS = s; acc.latSq += d * d; acc.latN++;
    }
    // 停车精度：因红灯 / 让行停稳时，到停车线的距离
    const st = sim.egoState;
    if (ego.speed < 0.3 && (st.signal === 2 || st.yielding) && sim.egoInfo.distToLine >= 0 && (st.leadId < 0 || st.leadGap > 15)) { acc.stopErrSq += sim.egoInfo.distToLine ** 2; acc.stopN++; acc.stopSum += sim.egoInfo.distToLine; }
    if (ego.speed < 0.5) { if (!wasStopped) acc.stops++; wasStopped = true; } else wasStopped = false;
    // 卡死：连续 8 s 位移 < 1 m 且不是在等红灯
    if (sim.time - stuckT > 8) { if (Math.hypot(ego.x - lastDist, ego.y - lastDist) < 1 && st.signal !== 2 && !st.yielding) acc.stuck++; lastDist = ego.x; stuckT = sim.time; }
  }
  acc.reward += tr.total; acc.coll += sim.metrics.egoCollisions; acc.npcColl += sim.metrics.collisions - sim.metrics.egoCollisions;
  acc.red += sim.metrics.redLights; acc.near += sim.metrics.nearMisses; acc.cps += sim.metrics.checkpoints; if (sim.done) acc.done++;
}
}
const wall = (performance.now() - t0 - buildMs) / 1000; // 不含城市 / 世界构建时间
const km = acc.dist / 1000;
const out = {
  mode: STACK ? 'stack' : POLICY ? 'policy' : 'script', war: WAR, cities: CITIES, seeds: SEEDS, runs: CITIES * SEEDS, secs: SECS,
  avgSpeed_mps: acc.dist / (CITIES * SEEDS * SECS), distPerRun_m: acc.dist / (CITIES * SEEDS),
  movingFrac: acc.moving / (CITIES * SEEDS * SECS), stopsPerKm: acc.stops / km, stuckPerRun: acc.stuck / (CITIES * SEEDS),
  latRms_m: Math.sqrt(acc.latSq / Math.max(1, acc.latN)), latMean_m: acc.latN ? Math.sqrt(acc.latSq / acc.latN) : 0, stopMean_m: acc.stopSum / Math.max(1, acc.stopN), stopRms_m: Math.sqrt(acc.stopErrSq / Math.max(1, acc.stopN)),
  egoCollPerKm: acc.coll / km, npcCollPerRun: acc.npcColl / (CITIES * SEEDS), redPerKm: acc.red / km, nearPerKm: acc.near / km,
  cpsPerRun: WAR ? acc.cps / (CITIES * SEEDS) : undefined, rewardPerRun: acc.reward / (CITIES * SEEDS),
  stepsPerSec: steps / wall, npcAvgSpeed: npcN ? npcSpeedSum / npcN : 0, npcStoppedFrac: npcN ? npcStop / npcN : 0,
};
if (JSON_OUT) console.log(JSON.stringify(out)); else for (const [k, v] of Object.entries(out)) console.log(`${k.padEnd(16)} ${typeof v === 'number' ? v.toFixed(3) : v}`);
