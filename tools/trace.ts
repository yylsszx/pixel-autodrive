// 调试：跑一个回合并把轨迹画出来（work/trace.png）
// 用法：node tools/trace.ts [episodeSeed] [cx] [cy] [size] [mode]
import { mkdirSync, writeFileSync } from 'node:fs';
import { City } from '../src/engine/citynn.ts';
import { Sim } from '../src/engine/sim.ts';
import { World, CHUNK, SURF } from '../src/engine/world.ts';
import { encodePng } from './png.ts';

const seed = Number(process.argv[2] ?? 1000);
const ccx = Number(process.argv[3] ?? 15); // 区块坐标（中心 1024/64 = 16）
const ccy = Number(process.argv[4] ?? 15);
const size = Number(process.argv[5] ?? 3); // 区块数
const mode = (process.argv[6] ?? 'script') as 'script' | 'policy';
const px = Number(process.argv[7] ?? 3);

const city = new City(1);
const world = new World(city, 2000);
const sim = new Sim({ city, episodeSeed: seed, egoMode: mode, world, npcCount: 12, horizon: 45 });
const trail: { x: number; y: number; id: number; ego: boolean }[] = [];
let lastLog = -1;
while (!sim.done) {
  sim.step();
  if (sim.stepCount % 5 === 0) {
    trail.push({ x: sim.ego.x, y: sim.ego.y, id: 0, ego: true });
    for (const v of sim.vehicles) if (!v.isEgo) trail.push({ x: v.x, y: v.y, id: v.id, ego: false });
  }
  if (sim.stepCount % 10 === 0 && sim.time < 2.0) {
    const e = sim.ego;
    const v6 = sim.vehicles.find((q) => q.id === 6);
    if (v6) { const st = sim.states[sim.vehicles.indexOf(v6)]!; console.log(`  t=${sim.time.toFixed(2)} ego(${e.x.toFixed(1)},${e.y.toFixed(1)}) v=${e.speed.toFixed(1)} | npc6 (${v6.x.toFixed(1)},${v6.y.toFixed(1)}) h=${(v6.heading * 57.3).toFixed(0)} v=${v6.speed.toFixed(1)} a=${v6.accelTarget.toFixed(1)} off=${st.laneOff.toFixed(2)} lead=${st.leadId}/${st.leadGap.toFixed(1)} ${st.status} d=${Math.hypot(v6.x - e.x, v6.y - e.y).toFixed(1)}`); }
  }
  if (sim.time - lastLog >= 1) {
    lastLog = sim.time;
    const e = sim.ego;
    console.log(`t=${sim.time.toFixed(0)} ego (${e.x.toFixed(1)},${e.y.toFixed(1)}) h=${(e.heading * 57.3).toFixed(0)} v=${e.speed.toFixed(1)} a=${e.accel.toFixed(1)} steer=${(e.steer * 57.3).toFixed(1)} st=${sim.egoState.status} plan=${sim.egoState.plan ? sim.egoState.plan.turn : '-'} lead=${sim.egoState.leadId}/${sim.egoState.leadGap.toFixed(1)} pathTotal=${sim.egoPath.total.toFixed(1)} s=${sim.egoInfo.s.toFixed(1)} dLine=${sim.egoInfo.distToLine.toFixed(1)} off=${sim.egoOffRoad} npc: ${sim.vehicles.filter((v) => !v.isEgo).slice(0, 6).map((v, i) => `${v.id}:${v.speed.toFixed(0)}:${sim.states[i + 1]?.status ?? ''}`).join(' ')}`);
  }
}
console.log('done:', sim.doneReason, 'events:', sim.events.map((e) => `${e.t.toFixed(1)}:${e.type}:${e.a}-${e.b}`).join(' '));

const n = size * CHUNK * px;
const img = new Uint8Array(n * n * 3);
const colors: Record<number, [number, number, number]> = {
  [SURF.GRASS]: [150, 185, 120], [SURF.ROAD]: [95, 95, 100], [SURF.SIDEWALK]: [200, 195, 185],
  [SURF.WATER]: [60, 110, 190], [SURF.BUILDING]: [170, 120, 95], [SURF.PARK]: [95, 165, 85],
  [SURF.SAND]: [225, 210, 160], [SURF.TREE]: [40, 110, 40], [SURF.YARD]: [185, 170, 150],
};
const ox = ccx * CHUNK; const oy = ccy * CHUNK;
for (let j = 0; j < size * CHUNK; j++) {
  for (let i = 0; i < size * CHUNK; i++) {
    const wx = ox + i; const wy = oy + j;
    const s = world.surfAt(wx, wy);
    let c = colors[s] ?? [255, 0, 255];
    if (s === SURF.ROAD) c = world.junctionIdAt(wx, wy) >= 0 ? [200, 120, 160] : world.classAt(wx, wy) === 2 ? [80, 80, 90] : [95, 95, 100];
    for (let dy = 0; dy < px; dy++) for (let dx = 0; dx < px; dx++) {
      const q = ((j * px + dy) * n + (i * px + dx)) * 3;
      img[q] = c[0]; img[q + 1] = c[1]; img[q + 2] = c[2];
    }
  }
}
const put = (x: number, y: number, c: [number, number, number], r = 1): void => {
  const ix = Math.round((x - ox) * px); const iy = Math.round((y - oy) * px);
  for (let dy = -r; dy <= r; dy++) for (let dx = -r; dx <= r; dx++) {
    const X = ix + dx; const Y = iy + dy;
    if (X < 0 || Y < 0 || X >= n || Y >= n) continue;
    const q = (Y * n + X) * 3; img[q] = c[0]; img[q + 1] = c[1]; img[q + 2] = c[2];
  }
};
// 中心线
for (let cy2 = ccy - 1; cy2 <= ccy + size; cy2++) for (let cx2 = ccx - 1; cx2 <= ccx + size; cx2++) {
  const ch = world.chunkAt(cx2, cy2);
  for (const line of ch.lines) for (let k = 0; k + 1 < line.pts.length / 2; k++) {
    const ax = line.pts[2 * k]; const ay = line.pts[2 * k + 1]; const bx = line.pts[2 * k + 2]; const by = line.pts[2 * k + 3];
    const steps = Math.ceil(Math.hypot(bx - ax, by - ay) * px);
    for (let q = 0; q <= steps; q++) put(ax + (bx - ax) * q / steps, ay + (by - ay) * q / steps, [255, 255, 255], 0);
  }
}
for (const t of trail) if (!t.ego) put(t.x, t.y, [230, 170, 60]);
for (const t of trail) if (t.ego) put(t.x, t.y, [255, 40, 40]);
// 路径
for (let i = 0; i < sim.egoPath.xs.length; i++) put(sim.egoPath.xs[i], sim.egoPath.ys[i], [40, 220, 255]);
for (const e of sim.events) if (e.type === 'collision' || e.type === 'hitStatic') put(e.x, e.y, [255, 0, 255], 3);
for (const v of sim.vehicles) put(v.x, v.y, v.isEgo ? [255, 255, 255] : [0, 0, 0], 2);
mkdirSync('work', { recursive: true });
writeFileSync('work/trace.png', encodePng(n, n, img));
console.log(`wrote work/trace.png origin=(${ox},${oy}) size=${n}`);
