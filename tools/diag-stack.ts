// 全栈失误诊断：逐回合记录控制周期的关键量，在主车失误（闯灯 / 碰撞 / 撞静态物）前后打印时间线，
// 用来判断失误出在感知（GOD 没看见）、规划（PDP 没减速）还是控制 / 他车切入。
// 用法：node tools/diag-stack.ts [--seeds 12] [--secs 60] [--npcs 12] [--war]
import { readFileSync, existsSync } from 'node:fs';
import { City } from '../src/engine/citynn.ts';
import { World } from '../src/engine/world.ts';
import { Sim } from '../src/engine/sim.ts';
import { stackFromPlain, GOD_OFF, type AvStack, type StackPlain } from '../src/engine/av/stack.ts';

const args = process.argv.slice(2);
const arg = (n: string, d: number): number => { const i = args.indexOf('--' + n); return i >= 0 ? Number(args[i + 1]) : d; };
const has = (n: string): boolean => args.includes('--' + n);
const SECS = arg('secs', 60); const SEEDS = arg('seeds', 12); const NPCS = arg('npcs', 12); const WAR = has('war');

const p = 'public/weights/ego_stack.json';
if (!existsSync(p)) { console.error('缺少 public/weights/ego_stack.json'); process.exit(1); }
const stack: AvStack = stackFromPlain(JSON.parse(readFileSync(p, 'utf8')) as StackPlain);

interface Snap { t: number; v: number; stopGap: number; yield: boolean; leadGap: number; light: string; godLight: string; godStop: number; accT: number; accS: number; x: number; y: number }
const city = new City(1); const world = new World(city, 2000);
const LIGHT = ['绿', '黄', '红'];
let total = { red: 0, coll: 0, static: 0 };
const tally = { redNoSee: 0, redSee: 0, collLead: 0, collSide: 0, collStatic: 0 };
for (let seed = 0; seed < SEEDS; seed++) {
  const sim = new Sim({ city, episodeSeed: 7000 + seed, egoMode: 'policy', policy: stack.pdp, stack, world, npcCount: NPCS, horizon: SECS, war: WAR });
  const snaps: Snap[] = []; let lastSnapT = -1; let nEv = 0; let evSeen = 0;
  while (!sim.done) {
    sim.step();
    // 事件：每帧检查事件列表末尾
    while (evSeen < sim.events.length) {
      const e = sim.events[evSeen++];
      if (e.a !== sim.ego.id) continue;
      if (e.type !== 'redLight' && e.type !== 'collision' && e.type !== 'hitStatic') continue;
      nEv++;
      if (e.type === 'redLight') total.red++; else if (e.type === 'collision') total.coll++; else total.static++;
      console.log(`\n== seed ${seed} ${e.type} @ t=${e.t.toFixed(1)} (x ${e.x.toFixed(0)}, y ${e.y.toFixed(0)})`);
      for (const s of snaps) console.log(`  t=${s.t.toFixed(1)} v=${s.v.toFixed(1)} stopGap=${s.stopGap.toFixed(1)} yield=${s.yield ? 1 : 0} lead=${s.leadGap.toFixed(1)} 灯=${s.light} GOD灯=${s.godLight} GOD停线=${s.godStop.toFixed(1)} acc师=${s.accT.toFixed(1)} acc栈=${s.accS.toFixed(1)}`);
      const last = snaps[snaps.length - 1];
      if (e.type === 'redLight') { if (last.godLight === '红') tally.redSee++; else tally.redNoSee++; }
      if (e.type === 'collision') { if (last.leadGap < 6) tally.collLead++; else tally.collSide++; }
      if (e.type === 'hitStatic') tally.collStatic++;
      snaps.length = 0;
    }
    if (sim.time - lastSnapT >= 0.5 && sim.stackBuf.ctrl) {
      lastSnapT = sim.time;
      const st = sim.egoState; const g = sim.stackBuf.godOut; const t = sim.teacherAct;
      let am = 0; for (let i = 1; i < 4; i++) if (g[GOD_OFF.light + i] > g[GOD_OFF.light + am]) am = i;
      const lv = (sim as unknown as { lightView(): { dist: number; signal: number } | null }).lightView();
      snaps.push({ t: sim.time, v: sim.ego.speed, stopGap: st.stopGap, yield: st.yielding, leadGap: st.leadGap, light: lv ? LIGHT[lv.signal] : '—', godLight: lv ? LIGHT[am] : '—', godStop: g[GOD_OFF.stopLine] * 48, accT: t[1] * 3, accS: sim.stackBuf.ctrl.accel, x: sim.ego.x, y: sim.ego.y });
      if (snaps.length > 8) snaps.shift();
    }
  }
  if (nEv === 0) console.log(`seed ${seed}: 干净`);
}
console.log(`\n合计：闯灯 ${total.red}（其中 GOD 看见红灯仍越线 ${tally.redSee}，未见红灯 ${tally.redNoSee}），碰撞 ${total.coll}（前车距离 <6 m ${tally.collLead}，侧向 ${tally.collSide}），撞静态物 ${total.static}`);

// 静态物碰撞的位置复盘：在碰撞时刻，按真值（world.isSolid）与 GOD 输出分别打印前方占用栅格（行 = 前向 3 m 一格）
if (has('grid')) {
  const { GOD_CFG } = await import('../src/engine/av/stack.ts');
  const gi = args.indexOf('--grid'); const gArg = gi >= 0 && args[gi + 1] && !args[gi + 1].startsWith('--') ? Number(args[gi + 1]) : NaN;
  for (const seed of Number.isNaN(gArg) ? [7, 14, 21] : [gArg]) {
    const sim = new Sim({ city, episodeSeed: 7000 + seed, egoMode: 'policy', policy: stack.pdp, stack, world, npcCount: NPCS, horizon: SECS, war: WAR });
    let ev = 0;
    while (!sim.done) {
      sim.step();
      const e = sim.events[ev]; if (!e) continue; ev++;
      // 可选：在撞上之前（前方 5 m 内出现静态物）就打印，便于看 GOD 是否提前看见
      const ego0 = sim.ego; const f0x = Math.cos(ego0.heading); const f0y = Math.sin(ego0.heading);
      const pre = has('pre') && sim.ego.speed > 3 && [4, 6, 8].some((d) => world.isSolid(ego0.x + f0x * d, ego0.y + f0y * d));
      if (!pre && (e.type !== 'hitStatic' || e.a !== sim.ego.id)) continue;
      const ego = sim.ego; const g = sim.stackBuf.godOut; const C = GOD_CFG.cell; const cols = GOD_CFG.gridCols;
      const fx = Math.cos(ego.heading); const fy = Math.sin(ego.heading);
      console.log(`\n-- seed ${seed} 撞静态物时刻的占用栅格（T=真值占据 / G=GOD 预测占据 / ·=都没有；列 = 横向 ±24 m，中间为本车道）`);
      for (let r = 0; r < 12; r++) {
        let line = `${(r * C).toFixed(0).padStart(2)} `;
        for (let c = cols / 2 - 6; c < cols / 2 + 6; c++) {
          const px = ego.x + fx * (r + 0.5) * C - fy * (c + 0.5 - cols / 2) * C; const py = ego.y + fy * (r + 0.5) * C + fx * (c + 0.5 - cols / 2) * C;
          const t = world.isSolid(px, py); const p = g[r * cols + c] > 0.5;
          line += t && p ? 'T' : t ? 't' : p ? 'g' : '·';
        }
        console.log(line);
      }
      console.log(`   航向 ${ego.heading.toFixed(2)} 车速 ${ego.speed.toFixed(1)} m/s，路面类型采样：${[0, 3, 6, 9, 12].map((d) => { const s = world.surfAt(ego.x + fx * d, ego.y + fy * d); return `${d}m:${s}`; }).join(' ')}`);
      break;
    }
  }
}
