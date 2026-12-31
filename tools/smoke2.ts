import { City } from '../src/engine/citynn.ts';
import { Sim } from '../src/engine/sim.ts';
import { World } from '../src/engine/world.ts';
const city = new City(1);
const world = new World(city, 2000);
for (let e = 0; e < 10; e++) {
  const sim = new Sim({ city, episodeSeed: 2000 + e, egoMode: 'script', world, npcCount: 12, horizon: 45 });
  while (!sim.done) sim.step();
  const ev = sim.events.filter((q) => (q.type === 'collision' || q.type === 'redLight' || q.type === 'hitStatic') && (q.a === 1 || q.b === 1));
  console.log(`ep ${e}: ${sim.doneReason} egoEv=${ev.map((q) => `${q.t.toFixed(1)}:${q.type}:fault${q.fault}`).join(' ')} coll(all)=${sim.metrics.collisions} static=${sim.metrics.hitStatic} npcRed=${sim.metrics.npcRedLights}`);
}
