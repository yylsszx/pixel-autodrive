import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Rng, hash32 } from '../src/engine/rng.ts';
import { Mlp, Adam } from '../src/engine/nn.ts';
import { City, PERIOD, screenCity, CityNet, OUT } from '../src/engine/citynn.ts';
import { World, newPath, CHUNK } from '../src/engine/world.ts';
import { Sim } from '../src/engine/sim.ts';
import { OBS_DIM } from '../src/engine/sensors.ts';
import { SPECS } from '../src/engine/vehicle.ts';

test('Rng: 确定性与范围', () => {
  const a = new Rng(42); const b = new Rng(42);
  for (let i = 0; i < 1000; i++) {
    const x = a.next();
    assert.equal(x, b.next());
    assert.ok(x >= 0 && x < 1);
  }
  const c = new Rng(43);
  assert.notEqual(new Rng(42).next(), c.next());
  assert.equal(hash32(1, 2, 3), hash32(1, 2, 3));
});

test('Mlp: 前向形状、数值梯度、Adam 下降', () => {
  const rng = new Rng(1);
  const net = Mlp.random([3, 5, 2], rng);
  const out = net.forward([0.1, -0.5, 0.8]);
  assert.equal(out.length, 2);
  assert.ok(Math.abs(out[0]) <= 1 && Math.abs(out[1]) <= 1);
  // 数值梯度检查
  const cache: { a: Float32Array[] } = { a: [] };
  const x = new Float32Array([0.3, -0.2, 0.7]);
  net.forward(x, undefined, cache);
  const dout = [0.5, -0.5];
  const gW = net.W.map((w) => new Float32Array(w.length));
  const gb = net.b.map((b) => new Float32Array(b.length));
  net.backward(cache, dout, gW, gb);
  const v = net.toVector();
  const idx = [0, 7, 19, 20, v.length - 1];
  for (const k of idx) {
    const eps = 1e-4;
    const v1 = Float64Array.from(v); v1[k] += eps;
    const v2 = Float64Array.from(v); v2[k] -= eps;
    net.loadVector(v1); const o1 = net.forward(x);
    const l1 = o1[0] * dout[0] + o1[1] * dout[1];
    net.loadVector(v2); const o2 = net.forward(x);
    const l2 = o2[0] * dout[0] + o2[1] * dout[1];
    net.loadVector(v);
    let off = 0; let ana = 0;
    for (let l = 0; l < net.W.length; l++) {
      if (k < off + net.W[l].length) { ana = gW[l][k - off]; break; }
      off += net.W[l].length;
      if (k < off + net.b[l].length) { ana = gb[l][k - off]; break; }
      off += net.b[l].length;
    }
    const num = (l1 - l2) / (2 * eps);
    assert.ok(Math.abs(ana - num) < 1e-3, `梯度不一致 @${k}: 解析 ${ana} 数值 ${num}`);
  }
  // Adam 拟合一个简单函数
  const net2 = Mlp.random([2, 16, 1], rng);
  const opt = new Adam(net2, 0.01);
  const xs = [[0, 0], [0, 1], [1, 0], [1, 1], [0.5, 0.5], [-0.5, 0.3], [0.8, -0.9]];
  const ys = [0.2, -0.4, 0.6, -0.1, 0.05, 0.3, -0.7];
  let firstLoss = 0;
  for (let it = 0; it < 400; it++) {
    const gW = net2.W.map((w) => new Float32Array(w.length));
    const gb = net2.b.map((b) => new Float32Array(b.length));
    let loss = 0;
    for (let i = 0; i < xs.length; i++) {
      const c: { a: Float32Array[] } = { a: [] };
      const o = net2.forward(new Float32Array(xs[i]), undefined, c);
      const err = o[0] - ys[i];
      loss += err * err;
      net2.backward(c, [2 * err / xs.length], gW, gb);
    }
    opt.step(net2, gW, gb, 1);
    if (it === 0) firstLoss = loss;
  }
  let lastLoss = 0;
  for (let i = 0; i < xs.length; i++) { const o = net2.forward(new Float32Array(xs[i])); lastLoss += (o[0] - ys[i]) ** 2; }
  assert.ok(lastLoss < firstLoss * 0.2, `Adam 未收敛: ${firstLoss} -> ${lastLoss}`);
  // 序列化
  const plain = net.toPlain();
  const net3 = Mlp.fromPlain(plain);
  assert.deepEqual(Array.from(net3.forward([0.1, -0.5, 0.8])), Array.from(net.forward([0.1, -0.5, 0.8])));
});

test('CityNet: 场的环面周期性与筛选', () => {
  const net = new CityNet(new Rng(7));
  const a = net.forward(100.5, 200.25);
  const b = net.forward(100.5 + PERIOD, 200.25 + PERIOD);
  for (let k = 0; k < OUT.WATER + 1; k++) assert.ok(Math.abs(a[k] - b[k]) < 1e-4);
  const s = screenCity(net, 7, 7, 0);
  assert.ok(s.roadFraction > 0 && s.roadFraction < 1);
});

test('City: 默认种子通过筛选且可复现', () => {
  const c1 = new City(1); const c2 = new City(1);
  assert.equal(c1.attempt, c2.attempt);
  assert.ok(c1.stats.ok);
});

test('World: 区块确定性、车道路径在路面上、路口有进口道', () => {
  const city = new City(1);
  const w1 = new World(city); const w2 = new World(city);
  const a = w1.chunkAt(16, 16); const b = w2.chunkAt(16, 16);
  assert.deepEqual(Array.from(a.surf), Array.from(b.surf));
  assert.equal(a.buildings.length, b.buildings.length);
  // 车道路径：随机路面点，路径上的点都应是路面或路口
  const rng = new Rng(5);
  const p = newPath();
  let checked = 0; let junctions = 0; let withEntries = 0;
  const hit = { x: 0, y: 0, tx: 1, ty: 0, lateral: 0, cls: 0 as 0 | 1 | 2, lineIdx: 0, vtxIdx: 0 };
  for (let i = 0; i < 400 && checked < 25; i++) {
    const x = 1024 + rng.range(-300, 300); const y = 1024 + rng.range(-300, 300);
    if (!w1.isRoad(x, y) || w1.junctionIdAt(x, y) >= 0) continue;
    if (!w1.nearestCenterline(x, y, hit)) continue;
    const h = Math.atan2(hit.ty, hit.tx);
    if (!w1.lanePath(x, y, h, 1.75, 60, p)) continue;
    let ok = true;
    for (let k = 0; k < p.xs.length; k++) if (!w1.isRoad(p.xs[k], p.ys[k])) { ok = false; break; }
    assert.ok(ok || p.total < 8, `车道路径离开路面 @(${x.toFixed(1)},${y.toFixed(1)})`);
    checked++;
    const jid = w1.junctionIdAt(x + hit.tx * 5, y + hit.ty * 5);
    if (jid >= 0) { junctions++; const j = w1.junction(jid); if (j && j.entries.length >= 2) withEntries++; }
  }
  assert.ok(checked >= 10);
  // 抽查若干路口记录
  let seen = 0;
  for (let cx = 14; cx <= 18 && seen < 8; cx++) for (let cy = 14; cy <= 18 && seen < 8; cy++) {
    const ch = w1.chunkAt(cx, cy);
    for (let k = 0; k < ch.junction.length && seen < 8; k += 97) {
      if (ch.junction[k] === -2) {
        const i = k % (CHUNK + 32); const j = Math.floor(k / (CHUNK + 32));
        const id = w1.junctionIdAt(ch.x0 + i + 0.5, ch.y0 + j + 0.5);
        if (id < 0) continue;
        const jr = w1.junction(id);
        assert.ok(jr && jr.entries.length >= 2, `路口 ${id} 进口道不足`);
        seen++;
      }
    }
  }
  assert.ok(seen >= 3);
});

test('Sim: 确定性（同种子同步长）与观测维度', () => {
  const city = new City(1);
  const world = new World(city);
  const run = (): { x: number; y: number; n: number } => {
    const sim = new Sim({ city, episodeSeed: 77, egoMode: 'script', world, npcCount: 8, horizon: 10 });
    while (!sim.done) sim.step();
    return { x: sim.ego.x, y: sim.ego.y, n: sim.events.length };
  };
  const r1 = run(); const r2 = run();
  assert.equal(r1.x, r2.x); assert.equal(r1.y, r2.y); assert.equal(r1.n, r2.n);
  assert.ok(Number.isFinite(r1.x));
});

test('Sim: 教师主车基本安全（10 回合中至少 8 回合无主车碰撞/闯红灯）', () => {
  const city = new City(1);
  const world = new World(city);
  let clean = 0;
  for (let e = 0; e < 10; e++) {
    const sim = new Sim({ city, episodeSeed: 2000 + e, egoMode: 'script', world, npcCount: 12, horizon: 45 });
    while (!sim.done) sim.step();
    if (sim.metrics.egoCollisions === 0 && sim.metrics.redLights === 0 && sim.doneReason !== 'hitStatic') clean++;
    assert.ok(Number.isFinite(sim.ego.x) && Number.isFinite(sim.ego.speed));
  }
  assert.ok(clean >= 8, `教师干净回合 ${clean}/10`);
});

test('Sensors: 观测维度与范围', () => {
  const city = new City(1);
  const sim = new Sim({ city, episodeSeed: 3, egoMode: 'script', npcCount: 6, horizon: 2 });
  while (!sim.done) sim.step();
  assert.equal(sim.obs.length, OBS_DIM);
  assert.equal(SPECS.ego.len, 4.6);
});
