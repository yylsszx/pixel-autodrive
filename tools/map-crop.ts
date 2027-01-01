// 调试：打印某位置周围路网的 ASCII 裁片（# 路面，. 非路面，E 为给定中心点）。用法：node tools/map-crop.ts <x> <y> [半径 m]
import { City } from '../src/engine/citynn.ts';
import { World } from '../src/engine/world.ts';
const [x, y, r] = [Number(process.argv[2] ?? 1024), Number(process.argv[3] ?? 1024), Number(process.argv[4] ?? 40)];
const world = new World(new City(1), 2000);
for (let yy = y + r; yy >= y - r; yy -= 2) {
  let line = '';
  for (let xx = x - r; xx <= x + r; xx += 2) line += Math.abs(xx - x) < 1 && Math.abs(yy - y) < 1 ? 'E' : world.surfAt(xx, yy) === 1 ? '#' : world.surfAt(xx, yy) === 2 ? ':' : '.';
  console.log(line);
}
