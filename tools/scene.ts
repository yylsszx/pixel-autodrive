// 调试：在某时刻渲染场景（车辆位置/朝向、规划路径、路口进口道）到 work/scene.png
// 用法：node tools/scene.ts [episodeSeed] [time] [cx] [cy] [size] [px]
import { writeFileSync } from 'node:fs';
import { City } from '../src/engine/citynn.ts';
import { Sim } from '../src/engine/sim.ts';
import { World, CHUNK, SURF } from '../src/engine/world.ts';
import { encodePng } from './png.ts';

const seed = Number(process.argv[2] ?? 1000);
const T = Number(process.argv[3] ?? 25);
let ccx = Number(process.argv[4] ?? 16); let ccy = Number(process.argv[5] ?? 16);
let size = Number(process.argv[6] ?? 2); const px = Number(process.argv[7] ?? 6);
// 事件模式：node tools/scene.ts seed ev:<collisions|hitStatic>:<index>
const evMode = process.argv[8] ?? '';
const city = new City(1);
const world = new World(city, 2000);
const sim = new Sim({ city, episodeSeed: seed, egoMode: 'script', world, npcCount: 12, horizon: 60 });
{
  const m = /^ev:(\w+):(\d+)$/.exec(evMode);
  if (m) {
    const want = Number(m[2]);
    while (!sim.done && sim.events.filter((q) => q.type === m[1] && q.t >= 1.0).length <= want) sim.step();
    const e = sim.events.filter((q) => q.type === m[1] && q.t >= 1.0)[want];
    if (!e) throw new Error('no such event');
    console.log('EVENT', e.type, 't=', e.t.toFixed(2), 'a=', e.a, 'b=', e.b, 'fault', e.fault);
    const va = sim.vehicles.find((q) => q.id === e.a);
    const vb = sim.vehicles.find((q) => q.id === e.b);
    const c = va ?? vb;
    if (c) { ccx = Math.floor(c.x / CHUNK); ccy = Math.floor(c.y / CHUNK); }
    size = 1;
  } else {
    while (sim.time < T && !sim.done) sim.step();
  }
}
const n = size * CHUNK * px;
const img = new Uint8Array(n * n * 3);
const colors: Record<number, [number, number, number]> = { [SURF.GRASS]: [150, 185, 120], [SURF.ROAD]: [95, 95, 100], [SURF.SIDEWALK]: [200, 195, 185], [SURF.WATER]: [60, 110, 190], [SURF.BUILDING]: [170, 120, 95], [SURF.PARK]: [95, 165, 85], [SURF.SAND]: [225, 210, 160], [SURF.TREE]: [40, 110, 40], [SURF.YARD]: [185, 170, 150] };
const ox = ccx * CHUNK; const oy = ccy * CHUNK;
for (let j = 0; j < size * CHUNK; j++) for (let i = 0; i < size * CHUNK; i++) {
  const wx = ox + i; const wy = oy + j; const s = world.surfAt(wx, wy);
  let c = colors[s] ?? [255, 0, 255];
  if (s === SURF.ROAD) c = world.junctionIdAt(wx, wy) >= 0 ? [200, 120, 160] : [95, 95, 100];
  for (let dy = 0; dy < px; dy++) for (let dx = 0; dx < px; dx++) { const q = ((j * px + dy) * n + (i * px + dx)) * 3; img[q] = c[0]; img[q + 1] = c[1]; img[q + 2] = c[2]; }
}
const put = (x: number, y: number, c: [number, number, number], r = 1): void => { const ix = Math.round((x - ox) * px); const iy = Math.round((y - oy) * px); for (let dy = -r; dy <= r; dy++) for (let dx = -r; dx <= r; dx++) { const X = ix + dx; const Y = iy + dy; if (X < 0 || Y < 0 || X >= n || Y >= n) continue; const q = (Y * n + X) * 3; img[q] = c[0]; img[q + 1] = c[1]; img[q + 2] = c[2]; } };
for (let cy2 = ccy - 1; cy2 <= ccy + size; cy2++) for (let cx2 = ccx - 1; cx2 <= ccx + size; cx2++) { const ch = world.chunkAt(cx2, cy2); for (const line of ch.lines) for (let k = 0; k + 1 < line.pts.length / 2; k++) { const ax = line.pts[2 * k]; const ay = line.pts[2 * k + 1]; const bx = line.pts[2 * k + 2]; const by = line.pts[2 * k + 3]; const steps = Math.ceil(Math.hypot(bx - ax, by - ay) * px); for (let q = 0; q <= steps; q++) put(ax + (bx - ax) * q / steps, ay + (by - ay) * q / steps, [255, 255, 255], 0); } }
// 路口进口道
const seen = new Set<number>();
for (const v of sim.vehicles) { const id = world.junctionIdAt(v.x, v.y); const j2 = v.isEgo && sim.egoInfo.junction ? sim.egoInfo.junction : null; const ids = [id, j2 ? j2.id : -1]; for (const q of ids) { if (q < 0 || seen.has(q)) continue; seen.add(q); const j = world.junction(q); if (!j) continue; put(j.x, j.y, [0, 255, 0], 2); for (const e of j.entries) { put(e.x, e.y, [255, 255, 0], 2); for (let d = 0; d < 6; d += 0.5) put(e.x + e.dx * d, e.y + e.dy * d, [255, 200, 0], 0); } } }
// 车辆：中心 + 朝向箭头 + 车身矩形
for (const v of sim.vehicles) {
  const st = sim.states[sim.vehicles.indexOf(v)]!;
  const c: [number, number, number] = v.isEgo ? [255, 60, 60] : v.speed < 0.5 ? [255, 128, 0] : [0, 200, 255];
  const fx = Math.cos(v.heading), fy = Math.sin(v.heading); const rx = -fy, ry = fx;
  for (let a = -v.spec.len / 2; a <= v.spec.len / 2; a += 0.3) for (let b = -v.spec.wid / 2; b <= v.spec.wid / 2; b += 0.3) put(v.x + fx * a + rx * b, v.y + fy * a + ry * b, c, 0);
  for (let d = v.spec.len / 2; d < v.spec.len / 2 + 3; d += 0.3) put(v.x + fx * d, v.y + fy * d, [255, 255, 255], 0);
  const p = v.isEgo ? sim.egoPath : sim.npcPaths[sim.vehicles.indexOf(v)];
  for (let i = 0; i < p.xs.length; i++) put(p.xs[i], p.ys[i], v.isEgo ? [160, 80, 255] : [120, 120, 255], 0);
  console.log(`veh ${v.id}${v.isEgo ? ' (ego)' : ''} (${v.x.toFixed(1)},${v.y.toFixed(1)}) h=${(v.heading * 57.3).toFixed(0)} v=${v.speed.toFixed(1)} st=${st.status} plan=${st.plan ? `j${st.plan.junctionId % 1000} T${st.plan.turn} s=${st.plan.s.toFixed(0)}/${st.plan.path.total.toFixed(0)} appr=${st.plan.approachLen.toFixed(0)} commit=${st.commitT.toFixed(1)}` : '-'} lead=${st.leadId}/${st.leadGap.toFixed(1)} sig=${st.signal} yield=${st.yielding} lane=${st.laneOff.toFixed(1)}`);
}
console.log('ego info', { inJ: sim.egoInfo.inJunction, dLine: sim.egoInfo.distToLine, j: sim.egoInfo.junction?.id, entry: sim.egoInfo.entry ? sim.egoInfo.junction!.entries.indexOf(sim.egoInfo.entry) : -1, sig: sim.egoSignal });
writeFileSync('work/scene.png', encodePng(n, n, img));
console.log(`wrote work/scene.png origin=(${ox},${oy}) ${n}px`);
