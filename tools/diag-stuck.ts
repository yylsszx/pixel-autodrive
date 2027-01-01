// 全栈「卡住」诊断：长时间连续驾驶，把每次 ≥5 s 的长时间静止按原因分类
// （红灯 / 让行 / 前车 / 恢复倒车 / 本能层幻影占用 / 本能层真实静态物 / PDP 自身减速 / 未知），
// 并统计静止时间占比、撞静态物 / 碰撞 / 闯灯 / 恢复次数。用来定位“一直卡住”的真实原因。
// 用法：node tools/diag-stuck.ts [--seeds 6] [--secs 240] [--npcs 12] [--war]
import { readFileSync, existsSync } from 'node:fs';
import { City } from '../src/engine/citynn.ts';
import { World } from '../src/engine/world.ts';
import { Sim } from '../src/engine/sim.ts';
import { stackFromPlain, instinctSpeed, GOD_OFF, GOD_CFG, type AvStack, type StackPlain } from '../src/engine/av/stack.ts';

const args = process.argv.slice(2);
const arg = (n: string, d: number): number => { const i = args.indexOf('--' + n); return i >= 0 ? Number(args[i + 1]) : d; };
const has = (n: string): boolean => args.includes('--' + n);
const SEEDS = arg('seeds', 6); const SECS = arg('secs', 240); const NPCS = arg('npcs', 12); const WAR = has('war'); const DEEP = arg('deep', -1); const TEACHER = has('teacher');
if (!existsSync('public/weights/ego_stack.json')) { console.error('缺少 public/weights/ego_stack.json'); process.exit(1); }
const stack: AvStack = stackFromPlain(JSON.parse(readFileSync('public/weights/ego_stack.json', 'utf8')) as StackPlain);

const city = new City(1); const world = new World(city, 2000);
const causeSecs: Record<string, number> = {}; const causeCount: Record<string, number> = {};
let stopTicks = 0, allTicks = 0, dist = 0;
const ev = { hitStatic: 0, collision: 0, redLight: 0, recoveries: 0 };
const longEpisodes: string[] = [];

for (let seed = 0; seed < SEEDS; seed++) {
  const sim = new Sim({ city, episodeSeed: 7000 + seed, egoMode: TEACHER ? 'script' : 'policy', policy: TEACHER ? null : stack.pdp, stack: TEACHER ? null : stack, world, npcCount: NPCS, horizon: SECS, war: WAR });
  const lv = (sim as unknown as { lightView(): { dist: number; signal: number } | null });
  const rec = (sim as unknown as { egoRecoverT: number });
  const classify = (): string => {
    const ego = sim.ego; const st = sim.egoState;
    if (ego.backTimer > 0 || rec.egoRecoverT > 0) return '恢复/倒车';
    const l = lv.lightView();
    if (l && l.signal === 2 && l.dist >= -1 && l.dist < 6) return '红灯';
    if (st.yielding) return '让行';
    if (st.leadGap < 8) return '前车';
    const vSafe = instinctSpeed(sim.stackBuf.godIn, sim.stackBuf.godOut, ego);
    if (vSafe < 1.2) {
      const fx = Math.cos(ego.heading); const fy = Math.sin(ego.heading);
      let realVeh = false;
      for (const o of sim.vehicles) { if (o === ego) continue; const dx = o.x - ego.x; const dy = o.y - ego.y; const f = dx * fx + dy * fy; const l2 = -dx * fy + dy * fx; if (f > 0 && f < 16 && Math.abs(l2) < 2.8) { realVeh = true; break; } }
      if (realVeh) return '前车';
      let realStatic = false;
      for (let d = 2; d <= 15 && !realStatic; d += 1) for (const off of [-1, 0, 1]) { if (world.isSolid(ego.x + fx * d - fy * off, ego.y + fy * d + fx * off)) { realStatic = true; break; } }
      if (realStatic) return '本能·真静态';
      // 占用格说有东西但真值里没有 → 幻影
      const g = sim.stackBuf.godOut; const cols = GOD_CFG.gridCols;
      let phVeh = 0; let phStatic = 0;
      for (let r = 0; r < 6; r++) { const s = (r + 0.5) * GOD_CFG.cell; if (s > 15) break;
        for (let c = 0; c < cols; c++) { const l3 = (c + 0.5 - cols / 2) * GOD_CFG.cell; if (Math.abs(l3) > 1.8 + ego.spec.wid / 2) continue;
          if (g[GOD_OFF.occVehicle + r * cols + c] > 0.55) phVeh++;
          if (g[GOD_OFF.occStatic + r * cols + c] > 0.6) phStatic++;
        } }
      if (phStatic > 0) return '本能·幻影静态';
      if (phVeh > 0) return '本能·幻影车辆';
      return '未知';
    }
    if (sim.stackBuf.ctrl.accel <= -0.5) return 'PDP自身';
    if (st.stopGap >= 0 && st.stopGap < 6) return '红灯';
    return '未知';
  };
  let evSeen = 0, stopStart = -1, lastT = -1, deepLast = -1;
  const epCause = new Map<string, number>();
  while (!sim.done) {
    sim.step();
    while (evSeen < sim.events.length) { const e = sim.events[evSeen++]; if (e.a !== sim.ego.id) continue; if (e.type === 'hitStatic') ev.hitStatic++; else if (e.type === 'collision') ev.collision++; else if (e.type === 'redLight') ev.redLight++; }
    const t = sim.time;
    if (t - lastT < 0.2) continue; lastT = t;
    allTicks++;
    const stopped = sim.ego.speed < 0.3;
    if (stopped) stopTicks++;
    if (stopped && stopStart < 0) { stopStart = t; epCause.clear(); }
    if (stopped && stopStart >= 0) { const c = classify(); epCause.set(c, (epCause.get(c) ?? 0) + 0.2); }
    if (DEEP === seed && stopped && t - deepLast >= 1.0) {
      deepLast = t;
      const ego = sim.ego; const st = sim.egoState; const fx = Math.cos(ego.heading); const fy = Math.sin(ego.heading);
      let near = 99, nearV = 0;
      for (const o of sim.vehicles) { if (o === ego) continue; const dx = o.x - ego.x; const dy = o.y - ego.y; const f = dx * fx + dy * fy; const l2 = -dx * fy + dy * fx; if (f > 0 && f < 30 && Math.abs(l2) < 2.8 && f < near) { near = f; nearV = o.speed; } }
      const g = sim.stackBuf.godOut; const cols = GOD_CFG.gridCols;
      let phVeh = 0, phStatic = 0;
      for (let r = 0; r < 6; r++) { for (let c = 0; c < cols; c++) { const l3 = (c + 0.5 - cols / 2) * GOD_CFG.cell; if (Math.abs(l3) > 1.8 + ego.spec.wid / 2) continue; if (g[GOD_OFF.occVehicle + r * cols + c] > 0.55) phVeh++; if (g[GOD_OFF.occStatic + r * cols + c] > 0.6) phStatic++; } }
      const l = lv.lightView();
      const vSafe = TEACHER ? 99 : instinctSpeed(sim.stackBuf.godIn, sim.stackBuf.godOut, ego);
      console.log(`  [深挖] t=${t.toFixed(0)} v=${ego.speed.toFixed(1)} 灯=${l ? ['绿','黄','红'][l.signal] + '@' + l.dist.toFixed(1) : '—'} stopGap=${st.stopGap.toFixed(1)} 让=${st.yielding ? 1 : 0} lead=${st.leadGap.toFixed(1)}(v${st.leadSpeed.toFixed(1)}) 真前车=${near < 30 ? near.toFixed(1) + 'm v' + nearV.toFixed(1) : '—'} vSafe=${vSafe === Infinity ? '∞' : vSafe.toFixed(1)} 占用[车${phVeh}/静${phStatic}] ctrlAcc=${(TEACHER ? 0 : sim.stackBuf.ctrl.accel).toFixed(1)} 教Acc=${sim.teacherAct[1] * 3 >= 0 ? '+' : ''}${(sim.teacherAct[1] * 3).toFixed(1)} 恢复=${rec.egoRecoverT > 0 ? 1 : 0}${ego.backTimer > 0 ? ' 倒' : ''} 路口内=${sim.egoInfo.inJunction ? 1 : 0} 期望v=${st.desiredSpeed.toFixed(1)}`);
    }
    if ((!stopped || sim.done) && stopStart >= 0) {
      const dur = t - stopStart;
      if (dur >= 5) {
        let best = '未知'; let bn = -1;
        for (const [k, n] of epCause) if (n > bn) { bn = n; best = k; }
        causeCount[best] = (causeCount[best] ?? 0) + 1; causeSecs[best] = (causeSecs[best] ?? 0) + dur;
        if (dur >= 10) longEpisodes.push(`seed ${seed} t=${stopStart.toFixed(0)}-${t.toFixed(0)}s ${dur.toFixed(0)}s ${best}`);
      }
      stopStart = -1;
    }
  }
  dist += sim.metrics.distance; ev.recoveries += sim.metrics.recoveries;
}
console.log(`${SEEDS} 回合 × ${SECS}s：行驶 ${(dist / SEEDS).toFixed(0)} m，静止时间占比 ${(stopTicks / allTicks * 100).toFixed(1)}%（移动 ${(100 - stopTicks / allTicks * 100).toFixed(1)}%）`);
console.log(`事件：撞静态物 ${ev.hitStatic}，碰撞 ${ev.collision}，闯灯 ${ev.redLight}，就地恢复 ${ev.recoveries}`);
console.log('长时间静止（≥5 s）按原因分类：');
const keys = Object.keys(causeCount).sort((a, b) => (causeSecs[b] ?? 0) - (causeSecs[a] ?? 0));
for (const k of keys) console.log(`  ${k}: ${causeCount[k]} 次，共 ${causeSecs[k].toFixed(0)} s`);
if (longEpisodes.length) { console.log('超长静止（≥10 s）：'); for (const e of longEpisodes) console.log(`  ${e}`); }
else console.log('无 ≥10 s 的超长静止');
