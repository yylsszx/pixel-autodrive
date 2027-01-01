// ADS 风格全栈（GOD 大网 → PDP → 本能安全网络）：传感器 / 标签构造、监督训练可收敛、轨迹控制、回合确定性
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { City } from '../src/engine/citynn.ts';
import { World, newPath, pathPush } from '../src/engine/world.ts';
import { Sim, type StackSample } from '../src/engine/sim.ts';
import { Rng } from '../src/engine/rng.ts';
import { rollout } from '../src/train/rollout.ts';
import { GOD_IN, GOD_OUT, GOD_OCC, GOD_OFF, GOD_CFG, newGod, newPdp, godForward, godSensors, decodeTrajectory, trackTrajectory, teacherTrajectory, instinctSpeed, fuseVehicleOccupancy, PDP_IN, PDP_OUT, type TrajPoint } from '../src/engine/av/stack.ts';
import { evalGod, trainGod, toPdpSamples, trainPdp, packStackSamples, unpackStackSamples } from '../src/train/stack.ts';
import { Vehicle, SPECS } from '../src/engine/vehicle.ts';

function samples(seeds: number[]): StackSample[] {
  const city = new City(1); const world = new World(city, 2000);
  const out: StackSample[] = [];
  for (const seed of seeds) out.push(...rollout(world, city, seed, null, { npcCount: 12, horizon: 20, recordStack: true, war: false }).stackSamples);
  return out;
}

test('全栈：GOD 传感器输入与自动标注标签的维度、取值范围', () => {
  const ss = samples([9100]);
  assert.ok(ss.length > 100, `样本数 ${ss.length}`);
  for (const s of ss.slice(0, 20)) {
    assert.equal(s.godIn.length, GOD_IN);
    assert.ok(s.godLabel && s.godLabel.length === GOD_OUT);
    assert.equal(s.pdpAct.length, PDP_OUT);
    for (let i = 0; i < GOD_IN; i++) assert.ok(Number.isFinite(s.godIn[i]) && s.godIn[i] >= -1 && s.godIn[i] <= 1.001, `输入第 ${i} 维 ${s.godIn[i]}`);
    for (let i = 0; i < GOD_OUT; i++) assert.ok(Number.isFinite(s.godLabel[i]));
    // 红绿灯 one-hot 恰好一个 1
    let ones = 0; for (let i = 0; i < 4; i++) ones += s.godLabel[GOD_OFF.light + i];
    assert.equal(ones, 1);
    // 教师轨迹标签：方向分量在 [-1, 1]，速度编码在 [-1, 1]
    for (let k = 0; k < s.pdpAct.length; k++) assert.ok(Math.abs(s.pdpAct[k]) <= 1);
  }
});

test('全栈：GOD 大网在自动标注上监督训练后，静态占用 IoU 与道路结构误差明显优于随机初始化', () => {
  const all = samples([9101, 9102, 9103]);
  const train = all.filter((_, i) => i % 6 !== 0); const val = all.filter((_, i) => i % 6 === 0);
  const rng = new Rng(7); const god = newGod(rng);
  const before = evalGod(val, god);
  trainGod(train, val, god, rng, { epochs: 8, lr: 5e-4, batchSize: 64 });
  const after = evalGod(val, god);
  assert.ok(after.iouStatic > 0.5 && after.iouStatic > before.iouStatic + 0.2, `静态占用 IoU ${before.iouStatic.toFixed(2)} → ${after.iouStatic.toFixed(2)}`);
  assert.ok(after.roadRmse < 3 && after.roadRmse < before.roadRmse, `道路结构 RMSE ${before.roadRmse.toFixed(2)} → ${after.roadRmse.toFixed(2)} m`);
  assert.ok(after.loss < before.loss * 0.6, `损失 ${before.loss.toFixed(1)} → ${after.loss.toFixed(1)}`);
});

test('全栈：PDP 行为克隆在轨迹标签上损失下降，输入输出维度正确', () => {
  const city = new City(1); const world = new World(city, 2000);
  const all: StackSample[] = [];
  for (const seed of [9104, 9105, 9106]) all.push(...rollout(world, city, seed, null, { npcCount: 12, horizon: 40, recordStack: true, war: false }).stackSamples);
  const rng = new Rng(3); const god = newGod(rng); const pdp = newPdp(rng);
  const { pdpIn, act } = toPdpSamples(all, god);
  assert.ok(pdpIn.length > 500 && pdpIn.length === act.length);
  assert.equal(pdpIn[0].length, PDP_IN); assert.equal(act[0].length, PDP_OUT);
  // 训练前的验证损失（随机初始化）
  const rand = newPdp(new Rng(99));
  const valIdx = pdpIn.map((_, i) => i).filter((i) => i % 10 === 0);
  const valLossOf = (net: typeof pdp): number => { let l = 0; for (const i of valIdx) { const o = net.forward(pdpIn[i]); for (let d = 0; d < PDP_OUT; d++) l += (o[d] - act[i][d]) ** 2; } return l / valIdx.length / PDP_OUT; };
  trainPdp(pdpIn, act, pdp, rng, { epochs: 5, lr: 3e-3 });
  const before = valLossOf(rand); const after = valLossOf(pdp);
  assert.ok(after < before * 0.6 && after < 0.15, `验证损失 ${before.toFixed(3)} → ${after.toFixed(3)}`);
});

test('全栈：轨迹解码与运动控制——直行轨迹转向约为 0，减速剖面给出制动，输出有限', () => {
  const v = new Vehicle(1, SPECS.ego, 100, 100, 0, 10);
  const straight = new Float32Array(PDP_OUT); const pts: TrajPoint[] = [];
  for (let k = 0; k < PDP_OUT / 3; k++) { straight[3 * k] = 1; straight[3 * k + 1] = 0; straight[3 * k + 2] = 0.5; } // 22.5 m/s
  decodeTrajectory(straight, v, pts);
  const ctrl = { steer: 0, accel: 0 };
  trackTrajectory(v, pts, ctrl);
  assert.ok(Math.abs(ctrl.steer) < 1e-6 && ctrl.accel > 0, `直行 steer=${ctrl.steer} accel=${ctrl.accel}`);
  // 各站允许车速依次降到 0：现在必须制动
  const braking = new Float32Array(PDP_OUT);
  for (let k = 0; k < PDP_OUT / 3; k++) { braking[3 * k] = 1; braking[3 * k + 2] = k < 2 ? -1 : -1; }
  decodeTrajectory(braking, v, pts);
  trackTrajectory(v, pts, ctrl);
  assert.ok(ctrl.accel < -2, `减速 accel=${ctrl.accel}`);
  // 标签构造有限且在范围内
  const p = newPath(); for (let i = 0; i <= 12; i++) pathPush(p, 100 + i * 5, 100);
  const lab = new Float32Array(PDP_OUT);
  teacherTrajectory(v, p, 0, 12, 20, Infinity, 0, 7, lab);
  for (let k = 0; k < PDP_OUT; k++) assert.ok(Number.isFinite(lab[k]) && Math.abs(lab[k]) <= 1);
});

test('全栈：本能安全网络——静态占用格与静态射线命中都会限制车速；车辆格不参与', () => {
  const v = new Vehicle(1, SPECS.ego, 0, 0, 0, 8);
  const gi = new Float32Array(GOD_IN); const go = new Float32Array(GOD_OUT);
  assert.equal(instinctSpeed(gi, go, v), Infinity);
  go[GOD_OFF.occVehicle + 2 * GOD_CFG.gridCols + GOD_CFG.gridCols / 2] = 0.9; // 幻影车辆格：不参与
  assert.equal(instinctSpeed(gi, go, v), Infinity);
  go[GOD_OFF.occStatic + 2 * GOD_CFG.gridCols + GOD_CFG.gridCols / 2] = 0.9;  // 前方 7.5 m 有静态格
  const byCell = instinctSpeed(gi, go, v);
  assert.ok(byCell >= 0 && byCell < 8, `占用格安全车速 ${byCell}`);
  const gi2 = new Float32Array(GOD_IN); // 正前方 7.5 m 的静态射线命中（格子为空）
  gi2[4 * 32 + 1] = 1 - 7.5 / 45; gi2[4 * 32 + 2] = 7.5 / 45; gi2[4 * 32 + 3] = 0;
  const byRay = instinctSpeed(gi2, new Float32Array(GOD_OUT), v);
  assert.ok(byRay >= 0 && byRay < 8, `射线安全车速 ${byRay}`);
});

test('全栈：车辆占用融合——未被感知对象证实的车辆格被压低，被证实的保留', () => {
  const v = new Vehicle(1, SPECS.ego, 0, 0, 0, 8); // 航向 0：前方 +x
  const other = new Vehicle(2, SPECS.compact, 9, 1, 0, 0); // 前方 9 m、右侧 1 m 的真车
  const g = new Float32Array(GOD_OUT);
  const cell = GOD_OFF.occVehicle + 3 * GOD_CFG.gridCols + GOD_CFG.gridCols / 2; // 第 3 行（≈10.5 m）中间列
  g[cell] = 0.9;
  fuseVehicleOccupancy(g, [], v);
  assert.ok(g[cell] <= 0.12, `无感知对象时应压低（现为 ${g[cell]}`);
  g[cell] = 0.9;
  fuseVehicleOccupancy(g, [{ vehicle: other, dist: 9, bearing: 0.1, blinker: 0, yawRate: 0, junctionId: -1, inJunctionSince: -1 }], v);
  assert.ok(g[cell] > 0.5, `有真车证实时应保留（现为 ${g[cell]}`);
});

test('全栈：样本打包 / 解包往返一致', () => {
  const ss = samples([9106]).slice(0, 7);
  const back = unpackStackSamples(packStackSamples(ss));
  assert.equal(back.length, ss.length);
  for (let i = 0; i < ss.length; i++) {
    assert.deepEqual(Array.from(back[i].godIn), Array.from(ss[i].godIn));
    assert.deepEqual(Array.from(back[i].godLabel!), Array.from(ss[i].godLabel!));
    assert.deepEqual(Array.from(back[i].pdpAct), Array.from(ss[i].pdpAct));
  }
});

test('全栈：策略模式 + 全栈驾驶回合保持有限、确定性，GOD 输出经 sigmoid 后为概率', () => {
  const city = new City(1); const world = new World(city, 2000);
  const rng = new Rng(11); const stack = { god: newGod(rng), pdp: newPdp(rng) };
  const run = (): number => rollout(world, city, 9200, stack.pdp, { npcCount: 12, horizon: 30, stack }).reward;
  const r1 = run(); const r2 = run();
  assert.ok(Number.isFinite(r1), `回报 ${r1}`);
  assert.equal(r1, r2, '同种子应逐位一致');
  const sim = new Sim({ city, episodeSeed: 9200, egoMode: 'policy', policy: stack.pdp, stack, world, npcCount: 12, horizon: 5 });
  while (!sim.done) { sim.step(); assert.ok(Number.isFinite(sim.ego.x) && Number.isFinite(sim.ego.speed), `t=${sim.time.toFixed(2)} 车辆状态 NaN`); }
  const g = godForward(stack.god, sim.stackBuf.godIn, sim.stackBuf.godOut);
  for (let i = 0; i < GOD_OCC * 2 + 2 + 4; i++) assert.ok(g[i] >= 0 && g[i] <= 1, `概率通道 ${i}=${g[i]}`);
});

test('全栈：GOD 传感器输入布局——红绿灯识别维度位于向量末尾且与识别结果一致', () => {
  const city = new City(1); const world = new World(city, 2000);
  const sim = new Sim({ city, episodeSeed: 9300, egoMode: 'script', world, npcCount: 4, horizon: 3 });
  sim.step(); sim.step();
  const out = new Float32Array(GOD_IN);
  godSensors(world, sim.ego, sim.vehicles, null, 0, 0, { dist: 12, signal: 2 }, out);
  const tail = Array.from(out.slice(-4));
  assert.ok(Math.abs(tail[0] - (1 - 12 / 48)) < 1e-6 && tail[1] === 0 && tail[2] === 0 && tail[3] === 1, `红灯输入 ${tail}`);
  godSensors(world, sim.ego, sim.vehicles, null, 0, 0, null, out);
  assert.deepEqual(Array.from(out.slice(-4)), [0, 0, 0, 0], '不可见时红绿灯维度全 0');
  // 自车状态：速度归一化在 [0, 1]
  assert.ok(out[GOD_IN - 10] >= 0 && out[GOD_IN - 10] <= 1);
});
