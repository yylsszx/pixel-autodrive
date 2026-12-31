// Node 端预览：把当前仿真画面渲染成 PNG（work/preview.png），用于离线检查渲染效果
// 用法：node tools/preview.ts [episodeSeed] [time] [S] [out]
import { mkdirSync, writeFileSync } from 'node:fs';
import { City } from '../src/engine/citynn.ts';
import { Sim } from '../src/engine/sim.ts';
import { World } from '../src/engine/world.ts';
import { Camera } from '../src/render/projection.ts';
import { renderGroundTile } from '../src/render/ground.ts';
import { collectScene } from '../src/render/scene.ts';
import { Pix, rgb } from '../src/render/raster.ts';
import { encodePng } from './png.ts';
import { clearSpriteCaches } from '../src/render/sprites.ts';

const seed = Number(process.argv[2] ?? 1000);
const T = Number(process.argv[3] ?? 12);
const S = Number(process.argv[4] ?? 3);
const out = process.argv[5] ?? 'work/preview.png';
const city = new City(1);
const world = new World(city, 2000);
const sim = new Sim({ city, episodeSeed: seed, egoMode: 'script', world, npcCount: 12, horizon: 60 });
while (sim.time < T && !sim.done) sim.step();
const cam = new Camera();
cam.S = S; cam.w = 960; cam.h = 560; cam.cx = sim.ego.x; cam.cy = sim.ego.y;
cam.begin();
const img = new Pix(cam.w, cam.h, rgb(60, 120, 80));
const t0 = Date.now();
type GroundTileLite = ReturnType<typeof renderGroundTile>;
const tiles = new Map<string, GroundTileLite>();
function groundCache(i: number, j: number): GroundTileLite {
  const key = `${((i % 32) + 32) % 32},${((j % 32) + 32) % 32}`;
  let t = tiles.get(key);
  if (!t) { t = renderGroundTile(world, ((i % 32) + 32) % 32, ((j % 32) + 32) % 32, S); tiles.set(key, t); }
  return t;
}
const wrap = (v: number): number => ((v % 32) + 32) % 32;
const scene = collectScene(world, cam, sim.vehicles.map((v) => ({ x: v.x, y: v.y, heading: v.heading, vehicle: v })), (i, j) => groundCache(i, j).junctionIds, sim.time);
for (const c of scene.chunks) {
  const t = groundCache(wrap(c.i), wrap(c.j));
  const ox = t.originSx + (c.i - wrap(c.i)) * 64 * S + cam.offsetX; const oy = t.originSy + (c.j - wrap(c.j)) * 32 * S + cam.offsetY;
  blit(img, t.pix, Math.round(ox), Math.round(oy), false);
}
const shadowC = rgb(20, 24, 40, 110);
for (const sh of scene.shadows) {
  if (sh.ellipse) { const e = sh.ellipse; img.fillEllipseBlend(e.x, e.y, e.rx, e.ry, shadowC); }
  else if (sh.pts) img.fillPolyBlend(sh.pts, shadowC);
}
for (const it of scene.items) blit(img, it.sprite.pix, Math.round(it.x) - it.sprite.ax, Math.round(it.y) - it.sprite.ay, true);
console.log(`render ${Date.now() - t0} ms, ${scene.items.length} items, ${tiles.size} tiles`);
mkdirSync('work', { recursive: true });
const rgba = img.toRGBA();
const rgbx = new Uint8Array(img.w * img.h * 3);
for (let i = 0; i < img.w * img.h; i++) { rgbx[3 * i] = rgba[4 * i]; rgbx[3 * i + 1] = rgba[4 * i + 1]; rgbx[3 * i + 2] = rgba[4 * i + 2]; }
writeFileSync(out, encodePng(img.w, img.h, rgbx));
console.log('wrote', out);

function blit(dst: Pix, src: Pix, x: number, y: number, alpha: boolean): void {
  for (let j = 0; j < src.h; j++) {
    const dy = y + j; if (dy < 0 || dy >= dst.h) continue;
    for (let i = 0; i < src.w; i++) {
      const dx = x + i; if (dx < 0 || dx >= dst.w) continue;
      const v = src.data[j * src.w + i];
      if ((v >>> 24) === 0) continue;
      if (alpha && (v >>> 24) < 255) dst.blend(dx, dy, v); else dst.data[dy * dst.w + dx] = v;
    }
  }
}
void clearSpriteCaches;
