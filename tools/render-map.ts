// 调试工具：把某个种子的城市画成俯视图 PNG（work/map_<seed>.png）
// 用法：node tools/render-map.ts [seed] [chunksPerSide]
import { mkdirSync, writeFileSync } from 'node:fs';
import { City, PERIOD } from '../src/engine/citynn.ts';
import { World, CHUNK, P, HALO, SURF } from '../src/engine/world.ts';
import { encodePng } from './png.ts';

const seed = Number(process.argv[2] ?? 1);
const side = Number(process.argv[3] ?? 20); // 区块数（每边）
const t0 = Date.now();
const city = new City(seed, 60, (s) => {
  console.log(`attempt ${s.attempt}: road=${s.roadFraction.toFixed(3)} water=${s.waterFraction.toFixed(3)} conn=${s.largestComponent.toFixed(3)} junctions=${s.junctionCells} park=${s.parkFraction.toFixed(3)} ${s.ok ? 'OK' : s.reasons.join(',')}`);
});
console.log(`seed ${seed} -> attempt ${city.attempt}, screening ${Date.now() - t0}ms`);
const world = new World(city, 2000);
const t1 = Date.now();
const c0 = Math.floor((PERIOD / CHUNK - side) / 2);
const img = new Uint8Array(side * CHUNK * side * CHUNK * 3);
const colors: Record<number, [number, number, number]> = {
  [SURF.GRASS]: [120, 170, 90], [SURF.ROAD]: [70, 70, 75], [SURF.SIDEWALK]: [190, 185, 175],
  [SURF.WATER]: [60, 110, 190], [SURF.BUILDING]: [140, 90, 70], [SURF.PARK]: [80, 150, 70],
  [SURF.SAND]: [220, 205, 150], [SURF.TREE]: [40, 100, 40],
};
for (let cy = 0; cy < side; cy++) {
  for (let cx = 0; cx < side; cx++) {
    const ch = world.chunkAt(c0 + cx, c0 + cy);
    for (let j = 0; j < CHUNK; j++) {
      for (let i = 0; i < CHUNK; i++) {
        const k = (j + HALO) * P + (i + HALO);
        const s = ch.surf[k];
        let c = colors[s] ?? [255, 0, 255];
        if (ch.junction[k] >= 0) c = [230, 60, 60];
        if (s === SURF.ROAD && ch.junction[k] < 0) {
          c = ch.cls[k] === 2 ? [50, 50, 60] : ch.cls[k] === 1 ? [65, 65, 72] : [85, 85, 92];
        }
        const px = (cy * CHUNK + j) * side * CHUNK + cx * CHUNK + i;
        img[px * 3] = c[0]; img[px * 3 + 1] = c[1]; img[px * 3 + 2] = c[2];
      }
    }
  }
}
const n = side * CHUNK;
// 中心线：白色
for (let cy = 0; cy < side; cy++) {
  for (let cx = 0; cx < side; cx++) {
    const ch = world.chunkAt(c0 + cx, c0 + cy);
    for (const line of ch.lines) {
      const cnt = line.pts.length / 2;
      for (let k = 0; k + 1 < cnt; k++) {
        const ax = line.pts[2 * k] - (c0 + cx) * CHUNK;
        const ay = line.pts[2 * k + 1] - (c0 + cy) * CHUNK;
        const bx = line.pts[2 * k + 2] - (c0 + cx) * CHUNK;
        const by = line.pts[2 * k + 3] - (c0 + cy) * CHUNK;
        const steps = Math.ceil(Math.hypot(bx - ax, by - ay)) * 2;
        for (let q = 0; q <= steps; q++) {
          const t = q / steps;
          const x = Math.round(ax + (bx - ax) * t);
          const y = Math.round(ay + (by - ay) * t);
          if (x < 0 || y < 0 || x >= n || y >= n) continue;
          const px = (y * n + x) * 3;
          img[px] = 255; img[px + 1] = 255; img[px + 2] = 255;
        }
      }
    }
  }
}
console.log(`generated ${side * side} chunks in ${Date.now() - t1}ms`);
mkdirSync('work', { recursive: true });
writeFileSync(`work/map_${seed}.png`, encodePng(n, n, img));
console.log(`wrote work/map_${seed}.png (${n}x${n})`);
