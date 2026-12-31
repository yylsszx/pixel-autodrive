import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Rng } from '../src/engine/rng.ts';
import { Mlp } from '../src/engine/nn.ts';
import { trainBC } from '../src/train/bc.ts';
import { EvolutionStrategy } from '../src/train/es.ts';
import { initialPopulation, evolveNpc } from '../src/train/npcEvo.ts';
import { rollout, newPolicy, POLICY_SIZES } from '../src/train/rollout.ts';
import { City } from '../src/engine/citynn.ts';
import { World } from '../src/engine/world.ts';
import { OBS_DIM } from '../src/engine/sensors.ts';

test('训练: 行为克隆能拟合教师的简单映射', () => {
  const rng = new Rng(3);
  const net = Mlp.random([OBS_DIM, 32, 16, 2], rng);
  // 合成教师：转向 = 路径横向偏移，加速 = 1 − 2·车速
  const samples = Array.from({ length: 300 }, () => {
    const obs = new Float32Array(OBS_DIM);
    for (let i = 0; i < OBS_DIM; i++) obs[i] = rng.range(-1, 1);
    obs[50] = rng.range(-1, 1); obs[53] = rng.range(0, 1);
    return { obs, act: new Float32Array([obs[50], 1 - 2 * obs[53]]) };
  });
  const res = trainBC(samples, net, rng, { epochs: 24, lr: 1e-2, noise: 0 });
  assert.ok(res.history.length === 24);
  assert.ok(res.history[res.history.length - 1].val < res.history[0].val, `验证损失未下降: ${JSON.stringify(res.history.map((h) => h.val))}`);
  assert.ok(res.history[res.history.length - 1].val < 0.05, `验证损失过大: ${res.history[res.history.length - 1].val}`);
});

test('训练: 进化策略一步更新有限且确定', async () => {
  const net = Mlp.random([OBS_DIM, 16, 2], new Rng(5));
  const rng = new Rng(5);
  const es = new EvolutionStrategy(net, rng, { population: 8, sigma: 0.05, stepRel: 0.05 });
  const before = Float64Array.from(es.theta);
  const fake = (thetas: Float32Array[]): number[] => thetas.map((t) => t[0] + 0.5 * t[1]);
  const info = await es.step(0, fake, [1]);
  let moved = 0; for (let i = 0; i < before.length; i++) moved += (es.theta[i] - before[i]) ** 2;
  moved = Math.sqrt(moved);
  let norm = 0; for (let i = 0; i < before.length; i++) norm += before[i] ** 2; norm = Math.sqrt(norm);
  assert.ok(moved > 0 && moved <= 0.06 * norm + 1e-6, `步长异常: ${moved} vs ‖θ‖=${norm}`);
  assert.ok(Number.isFinite(info.meanFitness));
  // 确定性：同样种子重复得到相同 θ
  const es2 = new EvolutionStrategy(Mlp.random([OBS_DIM, 16, 2], new Rng(5)), new Rng(5), { population: 8, sigma: 0.05, stepRel: 0.05 });
  await es2.step(0, fake, [1]);
  assert.deepEqual(Array.from(es.theta).map((v) => v.toFixed(9)), Array.from(es2.theta).map((v) => v.toFixed(9)));
});

test('训练: NPC 群体进化保留精英并维持规模与取值范围', () => {
  const rng = new Rng(7);
  const pop = initialPopulation(rng, 8);
  assert.equal(pop.length, 8);
  const scores = [1, 9, 2, 8, 3, 7, 4, 6];
  const next = evolveNpc(pop, scores, rng);
  assert.equal(next.length, 8);
  assert.deepEqual(Array.from(next[0]), Array.from(pop[1])); // 最优者被保留
  for (const g of next) for (const v of g) assert.ok(v >= 0 && v <= 1);
});

test('训练: 策略回合可运行并返回奖励分解', () => {
  const city = new City(1);
  const world = new World(city, 2000);
  const net = newPolicy(new Rng(11));
  assert.deepEqual(net.sizes, [...POLICY_SIZES]);
  const r = rollout(world, city, 77, net, { horizon: 6 });
  assert.ok(Number.isFinite(r.reward));
  assert.ok(r.parts.progress >= 0);
  assert.ok(r.steps > 0);
});
