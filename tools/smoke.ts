// 冒烟测试：教师（脚本）模式跑若干回合，输出安全性与用时
import { City } from '../src/engine/citynn.ts';
import { Sim } from '../src/engine/sim.ts';
import { World } from '../src/engine/world.ts';

const seed = Number(process.argv[2] ?? 1);
const episodes = Number(process.argv[3] ?? 10);
const city = new City(seed);
console.log(`city seed ${city.seed} attempt ${city.attempt}: road=${city.stats.roadFraction.toFixed(3)} conn=${city.stats.largestComponent.toFixed(3)}`);
const world = new World(city, 2000);
let collisions = 0; let egoColl = 0; let statics = 0; let reds = 0; let near = 0; let dist = 0; let stuck = 0; let off = 0;
const reasons: Record<string, number> = {};
const t0 = Date.now();
for (let e = 0; e < episodes; e++) {
  const sim = new Sim({ city, episodeSeed: 1000 + e, egoMode: 'script', world, npcCount: 12, horizon: 45 });
  let ticks = 0;
  while (!sim.done) { sim.step(); ticks++; if (!Number.isFinite(sim.ego.x)) { console.log('NaN!'); break; } }
  reasons[sim.doneReason] = (reasons[sim.doneReason] ?? 0) + 1;
  collisions += sim.metrics.collisions; egoColl += sim.metrics.egoCollisions; statics += sim.metrics.hitStatic; reds += sim.metrics.redLights; near += sim.metrics.nearMisses; dist += sim.metrics.distance; off += sim.metrics.offRoadTicks;
  if (sim.doneReason === 'stuck') stuck++;
  console.log(`ep ${e}: ${sim.doneReason} t=${sim.time.toFixed(1)} v=${sim.ego.speed.toFixed(1)} dist=${sim.metrics.distance.toFixed(0)} coll=${sim.metrics.collisions} egoColl=${sim.metrics.egoCollisions} static=${sim.metrics.hitStatic} red=${sim.metrics.redLights} npcRed=${sim.metrics.npcRedLights} near=${sim.metrics.nearMisses} off=${sim.metrics.offRoadTicks} pos=(${sim.ego.x.toFixed(0)},${sim.ego.y.toFixed(0)}) status=${sim.egoState.status}`);
}
const ms = Date.now() - t0;
console.log(`TOTAL: episodes=${episodes} collisions=${collisions} egoColl=${egoColl} static=${statics} red=${reds} near=${near} offTicks=${off} dist=${dist.toFixed(0)} stuck=${stuck} reasons=${JSON.stringify(reasons)} time=${ms}ms (${(ms / episodes).toFixed(0)} ms/ep)`);
