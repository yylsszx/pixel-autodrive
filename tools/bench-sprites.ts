// 精灵生成微基准：建筑 / 车辆 / 树在多个朝向下各生成一次的耗时（Node）
import { City } from '../src/engine/citynn.ts';
import { World } from '../src/engine/world.ts';
import { buildingSprite, treeSprite, vehicleSprite, clearSpriteCaches } from '../src/render/sprites.ts';
import { SPECS } from '../src/engine/vehicle.ts';

const city = new City(1);
const world = new World(city, 2000);
const buildings: import('../src/engine/world.ts').Building[] = [];
for (let j = 14; j <= 18; j++) for (let i = 14; i <= 18; i++) buildings.push(...world.chunkAt(i, j).buildings);
console.log(`建筑 ${buildings.length} 栋`);
let total = 0; const bins = 8; const t0 = performance.now();
for (let b = 0; b < bins; b++) {
  const view = { S: 4, yaw: (b / bins) * Math.PI / 2, k: 0.5 };
  for (const bd of buildings) buildingSprite(bd, view, false);
}
total = performance.now() - t0;
console.log(`建筑：${bins} 个朝向 × ${buildings.length} 栋 = ${total.toFixed(0)} ms（每朝向 ${(total / bins).toFixed(1)} ms，每栋 ${(total / bins / buildings.length).toFixed(2)} ms）`);
clearSpriteCaches();
const tv = { S: 4, yaw: 0, k: 0.5 };
let t1 = performance.now();
for (let d = 0; d < 32; d++) for (const s of Object.values(SPECS)) for (let c = 0; c < 4; c++) vehicleSprite(s, c, (d / 32) * Math.PI * 2, tv, false);
console.log(`车辆：32 向 × ${Object.keys(SPECS).length} 型 × 4 色 = ${(performance.now() - t1).toFixed(0)} ms`);
t1 = performance.now();
for (let v = 0; v < 6; v++) for (let sz = 0; sz < 4; sz++) treeSprite(v, 0.8 + sz * 0.2, 4, false);
console.log(`树：${(performance.now() - t1).toFixed(1)} ms`);
