// 车端感知 / 预测 / 连续驾驶恢复 / 路口参考路径平滑性
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { City } from '../src/engine/citynn.ts';
import { World, pathNearestS, pathPointAt } from '../src/engine/world.ts';
import { Sim } from '../src/engine/sim.ts';
import { Vehicle, SPECS } from '../src/engine/vehicle.ts';
import { perceive, newPerception, SENSOR, type TrackInfo } from '../src/engine/av/perceive.ts';
import { predictAt } from '../src/engine/av/predict.ts';
import { Mlp } from '../src/engine/nn.ts';
import { readFileSync } from 'node:fs';

function simWithEgo(): Sim {
  const city = new City(1);
  return new Sim({ city, episodeSeed: 7000, egoMode: 'script', world: new World(city, 2000), npcCount: 0, horizon: 60 });
}

function trackFor(n: number): TrackInfo {
  const tr: TrackInfo = { blinkers: new Array(n).fill(0) as (0 | 1 | 2)[], yawRates: new Float32Array(n), junctionIds: new Int32Array(n).fill(-1), inJunctionSince: new Float64Array(n).fill(-1), inJunctionId: new Int32Array(n).fill(-1), junctionEntry: new Int32Array(n).fill(-1) };
  return tr;
}

/** 以主车为原点，按（前向、右向）米数放一辆静止的 NPC */
function place(ego: Vehicle, along: number, right: number): Vehicle {
  return new Vehicle(99, SPECS.sedan, ego.x + ego.fwdX * along + ego.rightX * right, ego.y + ego.fwdY * along + ego.rightY * right, ego.heading, 0);
}

test('感知：前向远距视场内的车可见，视场外 / 超出近距的不可见', () => {
  const sim = simWithEgo(); const ego = sim.ego; const world = sim.world;
  const per = newPerception();
  const cars = [place(ego, 50, 0), place(ego, 64, 0), place(ego, 40, 40), place(ego, 0, 20)];
  const track = trackFor(cars.length + 1);
  perceive(world, ego, sim.egoState.laneOff, [ego, ...cars], track, 0, per);
  const ids = per.objects.map((d) => d.vehicle.id);
  // 四辆车的 id 相同（99），用距离区分：应看到 50 m 正前方、20 m 正侧方；看不到 64 m 前方与 40 m 侧方
  const dists = per.objects.map((d) => Math.round(d.dist)).sort((a, b) => a - b);
  assert.deepEqual(dists, [20, 50]);
  assert.equal(ids.length, 2);
});

test('感知：前方同车道的车会遮挡其后的车道线，但不算车道到头', () => {
  const sim = simWithEgo(); const ego = sim.ego; const world = sim.world;
  const per = newPerception();
  const lead = place(ego, 14, 0);
  perceive(world, ego, sim.egoState.laneOff, [ego, lead], trackFor(2), 0, per);
  assert.ok(per.laneVisible <= 14 - lead.spec.len / 2 - SENSOR.occlPad + 0.5, `可见 ${per.laneVisible}`);
  assert.ok(per.laneVisible >= 8, `可见 ${per.laneVisible}`);
  assert.equal(per.laneEnds, false, '被遮挡不等于到头');
  assert.ok(per.laneTraced > per.laneVisible, '追踪长度大于可见长度');
  // 参考线在可见段之后直线推演至少 11 m，控制器有前瞻
  assert.ok(per.lane.total >= per.laneVisible + 11 || per.laneEnds || per.junction !== null, `总长 ${per.lane.total}`);
});

test('感知：主车在行驶中第一次"看到"信号路口时，到停车线的距离不超过路口可见距离', () => {
  const city = new City(1); const world = new World(city, 2000);
  const sim = new Sim({ city, episodeSeed: 7005, egoMode: 'script', world, npcCount: 0, horizon: 40 });
  let first: { d: number; signal: number; exits: number; signalized: boolean } | null = null;
  while (!sim.done && !first) {
    sim.step();
    const jv = sim.egoPerception?.junction;
    if (jv && jv.junction.signalized) first = { d: jv.distToLine, signal: jv.signal, exits: jv.exits.length, signalized: jv.junction.signalized };
  }
  assert.ok(first, '40 s 内应遇到一个信号路口');
  // 扫描沿车道线顶点进行（间距约 3–4 m），所以首次看到的距离略小于可见距离
  assert.ok(first!.d <= SENSOR.junctionSight && first!.d > SENSOR.junctionSight - 9, `首次看到时到停车线 ${first!.d.toFixed(1)} m`);
  assert.ok(first!.signal >= 0 && first!.signal <= 2, '应给出当前信号颜色');
  assert.ok(first!.exits >= 2, `可见出口 ${first!.exits}`);
});

test('预测：直线匀速外推与定转向率外推', () => {
  const v = new Vehicle(1, SPECS.sedan, 0, 0, 0, 10);
  const d = { vehicle: v, dist: 0, bearing: 0, blinker: 0 as const, yawRate: 0, junctionId: -1, inJunctionSince: -1 };
  const p = predictAt(d, 2, { x: 0, y: 0 });
  assert.ok(Math.abs(p.x - 20) < 1e-9 && Math.abs(p.y) < 1e-9);
  const d2 = { ...d, yawRate: 0.5 };
  const q = predictAt(d2, 2, { x: 0, y: 0 });
  // 定转向率：半径 v/ω = 20 m，2 s 转 1 rad
  assert.ok(Math.abs(q.x - 20 * Math.sin(1)) < 1e-6 && Math.abs(q.y - 20 * (1 - Math.cos(1))) < 1e-6);
});

test('连续驾驶：碰撞（就地恢复）后不结束回合，刹停片刻后继续前进', () => {
  const city = new City(1); const world = new World(city, 2000);
  const sim = new Sim({ city, episodeSeed: 7000, egoMode: 'script', world, npcCount: 12, horizon: 30 });
  while (sim.time < 3) sim.step();
  const ego = sim.ego;
  assert.ok(ego.speed > 3, `碰撞前应在行驶（${ego.speed.toFixed(1)} m/s）`);
  // 主车前方被撞 / 撞上（由仿真核心的碰撞检测调用 fail）
  sim.metrics.egoCollisions++;
  sim['fail']('collision');
  assert.equal(sim.done, false, '连续模式：碰撞不结束回合');
  assert.equal(sim.metrics.recoveries, 1);
  // 恢复期间刹停（取随后 3 s 内的最低车速），之后从停止状态重新规划起步
  let vMin = Infinity;
  for (let i = 0; i < 150; i++) { sim.step(); if (ego.speed < vMin) vMin = ego.speed; }
  assert.ok(vMin < 0.5, `恢复期间应刹停（最低 ${vMin.toFixed(2)} m/s）`);
  const d0 = sim.metrics.distance;
  for (let i = 0; i < 500; i++) sim.step();
  assert.ok(ego.speed > 2 || sim.metrics.distance - d0 > 5, `恢复后应重新起步（v=${ego.speed.toFixed(1)}，位移 ${(sim.metrics.distance - d0).toFixed(1)} m）`);
  assert.equal(sim.done, false);
});

test('连续驾驶：闯红灯只记失误，回合继续', () => {
  const city = new City(1); const world = new World(city, 2000);
  const sim = new Sim({ city, episodeSeed: 7002, egoMode: 'script', world, npcCount: 0, horizon: 20 });
  assert.equal(sim.continuous, true);
  sim['recordRedLight'](sim.ego, { id: 0 });
  assert.equal(sim.metrics.redLights, 1);
  assert.equal(sim.done, false);
  assert.equal(sim.metrics.recoveries, 1);
});

test('规划：路口参考路径与进口车道相切连续，没有折角', () => {
  const city = new City(1); const world = new World(city, 2000);
  let worst = 0; let plans = 0;
  for (const seed of [7000, 7005, 7013, 7026]) {
    const sim = new Sim({ city, episodeSeed: seed, egoMode: 'script', world, npcCount: 0, horizon: 40 });
    let lastPlan: unknown = null;
    while (!sim.done) {
      sim.step();
      const p = sim.egoState.plan;
      if (p && p !== lastPlan) {
        lastPlan = p; plans++;
        const path = p.path;
        // 进口段末端 → 贝塞尔段的相邻点方向变化应 < 20°
        const i = Math.max(1, path.xs.findIndex((_, k) => path.cum[k] >= p.approachLen) - 1);
        const h0 = Math.atan2(path.ys[i] - path.ys[i - 1], path.xs[i] - path.xs[i - 1]);
        const h1 = Math.atan2(path.ys[i + 1] - path.ys[i], path.xs[i + 1] - path.xs[i]);
        let dh = Math.abs(h1 - h0); if (dh > Math.PI) dh = Math.PI * 2 - dh;
        if (dh > worst) worst = dh;
      }
    }
  }
  assert.ok(plans >= 3, `应至少规划过 3 次路口（${plans}）`);
  assert.ok(worst < 20 * Math.PI / 180, `停车线处最大折角 ${(worst * 180 / Math.PI).toFixed(1)}°`);
});

test('驾驶基准：无其他车辆时主车平均车速明显高于限速的 60%，且横向误差很小', () => {
  const city = new City(1); const world = new World(city, 2000);
  let dist = 0; let latSq = 0; let n = 0;
  for (const seed of [7000, 7004, 7007]) {
    const sim = new Sim({ city, episodeSeed: seed, egoMode: 'script', world, npcCount: 0, horizon: 40 });
    let prevS = 0;
    while (!sim.done) { sim.step(); const e = sim.ego; if (!sim.egoInfo.inJunction && e.speed > 8 && !sim.egoState.laneChanging && !sim.egoState.plan && sim.egoPath.xs.length > 2) { const s = pathNearestS(sim.egoPath, e.x, e.y, Math.max(0, prevS - 1)); prevS = s; const pt = pathPointAt(sim.egoPath, s, { x: 0, y: 0 }); const d = Math.hypot(e.x - pt.x, e.y - pt.y); latSq += d * d; n++; } }
    dist += sim.metrics.distance;
  }
  const avg = dist / 120;
  assert.ok(avg > 8, `自由流平均车速 ${avg.toFixed(1)} m/s`);
  assert.ok(Math.sqrt(latSq / Math.max(1, n)) < 0.3, `横向 RMS ${(Math.sqrt(latSq / Math.max(1, n))).toFixed(2)} m`);
});

test('连续驾驶：策略模式在路口内就地恢复后重新规划，路径与观测保持有限（无 NaN）', () => {
  const city = new City(1); const world = new World(city, 2000);
  const w = JSON.parse(readFileSync(new URL('../public/weights/ego_policy.json', import.meta.url), 'utf8'));
  const policy = Mlp.fromPlain({ sizes: w.sizes, hidden: 'tanh', out: 'tanh', w: w.w, b: w.b });
  const sim = new Sim({ city, episodeSeed: 7023, egoMode: 'policy', policy, world, npcCount: 12, horizon: 60 });
  let recoveries = 0;
  while (!sim.done) {
    sim.step();
    const e = sim.ego;
    assert.ok(Number.isFinite(e.x) && Number.isFinite(e.y) && Number.isFinite(e.speed), `t=${sim.time.toFixed(2)} 车辆状态出现 NaN`);
    for (let i = 48; i < 63; i++) assert.ok(Number.isFinite(sim.obs[i]), `t=${sim.time.toFixed(2)} 观测第 ${i} 维出现 NaN`);
    recoveries = sim.metrics.recoveries;
  }
  // 该种子会在路口内失误就地恢复；旧实现在恢复后的第一个规划周期产生 NaN（进口段为空）。信号相位修复后换用仍会触发恢复的种子
  assert.ok(recoveries >= 1, '该场景应触发过就地恢复');
  assert.ok(sim.metrics.distance > 50, `恢复后应继续行驶（里程 ${sim.metrics.distance.toFixed(0)} m）`);
});
