// 战争之城的视觉数据（确定性，由哈希决定）：哪些建筑是废墟、弹坑 / 残骸 / 烟点的位置。
// 这些只影响表现与粒子，不改变道路可通行性（弹坑与残骸都放在车道之外）。
import type { World, Chunk, Building } from '../engine/world.ts';
import { SURF, CHUNK, HALO, P } from '../engine/world.ts';
import { hash2 } from './raster.ts';

export interface Ruin { ruined: boolean; heightFactor: number; burn: number; jag: number; }

export function ruinOf(b: Building): Ruin {
  const r1 = hash2(b.seed, 1, 1);
  const ruined = r1 < 0.48;
  return {
    ruined,
    heightFactor: ruined ? 0.4 + hash2(b.seed, 2, 2) * 0.4 : 1,
    burn: ruined ? 0.45 + hash2(b.seed, 3, 3) * 0.5 : hash2(b.seed, 3, 3) * 0.25,
    jag: ruined ? 0.5 + hash2(b.seed, 4, 4) * 0.5 : 0,
  };
}

export function isRuined(b: Building): boolean { return hash2(b.seed, 1, 1) < 0.48; }

export interface Crater { x: number; y: number; r: number; seed: number; }

/** 弹坑：8 m 网格上的哈希采样，只落在人行道 / 院落 / 草地 / 公园 / 沙滩 */
export function cratersOf(world: World, chunk: Chunk): Crater[] {
  const out: Crater[] = [];
  const X0 = chunk.x0 + HALO; const Y0 = chunk.y0 + HALO;
  for (let gj = 0; gj < CHUNK / 8; gj++) for (let gi = 0; gi < CHUNK / 8; gi++) {
    const h = hash2(gi + chunk.cx * 8, gj + chunk.cy * 8, 501);
    if (h > 0.42) continue;
    const cx = X0 + gi * 8 + 1.5 + hash2(gi, gj + chunk.cy, 502) * 5;
    const cy = Y0 + gj * 8 + 1.5 + hash2(gi + chunk.cx, gj, 503) * 5;
    const li = Math.floor(cx) - chunk.x0; const lj = Math.floor(cy) - chunk.y0;
    if (li < 0 || lj < 0 || li >= P || lj >= P) continue;
    const s = chunk.surf[lj * P + li];
    if (s === SURF.ROAD || s === SURF.BUILDING || s === SURF.WATER || s === SURF.TREE) continue;
    out.push({ x: cx, y: cy, r: 1.8 + hash2(gi, gj, 504) * 1.8, seed: Math.floor(h * 1e6) });
  }
  return out;
}

export interface Wreck { x: number; y: number; heading: number; kind: number; seed: number; }

/** 烧毁的车辆残骸：人行道与院落上，稀疏 */
export function wrecksOf(world: World, chunk: Chunk): Wreck[] {
  const out: Wreck[] = [];
  const X0 = chunk.x0 + HALO; const Y0 = chunk.y0 + HALO;
  for (let gj = 0; gj < CHUNK / 12; gj++) for (let gi = 0; gi < CHUNK / 12; gi++) {
    const h = hash2(gi + chunk.cx * 6, gj + chunk.cy * 6, 601);
    if (h > 0.5) continue;
    const cx = X0 + gi * 12 + 2 + hash2(gi, gj + chunk.cy, 602) * 8;
    const cy = Y0 + gj * 12 + 2 + hash2(gi + chunk.cx, gj, 603) * 8;
    const li = Math.floor(cx) - chunk.x0; const lj = Math.floor(cy) - chunk.y0;
    if (li < 1 || lj < 1 || li >= P - 1 || lj >= P - 1) continue;
    const s = chunk.surf[lj * P + li];
    if (s !== SURF.SIDEWALK && s !== SURF.YARD) continue;
    // 周围 5×5 内不能有路面（避免残骸压到车道）
    let nearRoad = false;
    for (let dj = -2; dj <= 2 && !nearRoad; dj++) for (let di = -2; di <= 2; di++) if (chunk.surf[(lj + dj) * P + li + di] === SURF.ROAD) { nearRoad = true; break; }
    if (nearRoad) continue;
    out.push({ x: cx, y: cy, heading: hash2(gi, gj, 604) * Math.PI * 2, kind: Math.floor(hash2(gi, gj, 605) * 3), seed: Math.floor(h * 1e6) });
  }
  return out;
}

/** 烟点：废墟楼顶（部分）与残骸 */
export function smokeSourcesOf(world: World, chunk: Chunk): { x: number; y: number; z: number; size: number; fire: boolean }[] {
  const out: { x: number; y: number; z: number; size: number; fire: boolean }[] = [];
  for (const b of chunk.buildings) {
    const r = ruinOf(b);
    if (!r.ruined) continue;
    if (hash2(b.seed, 5, 5) < 0.55) out.push({ x: (b.x0 + b.x1) / 2 + (hash2(b.seed, 6, 6) - 0.5) * (b.x1 - b.x0) * 0.5, y: (b.y0 + b.y1) / 2 + (hash2(b.seed, 7, 6) - 0.5) * (b.y1 - b.y0) * 0.5, z: b.h * r.heightFactor, size: 1.4, fire: hash2(b.seed, 8, 6) < 0.4 });
  }
  for (const w of wrecksOf(world, chunk)) out.push({ x: w.x, y: w.y, z: 0.8, size: 0.7, fire: true });
  return out;
}

/** 路口是否设有检查站（沙袋 / 路障）：战争之城的氛围道具，按路口 id 哈希 */
export function hasCheckpointProps(junctionId: number): boolean {
  return hash2(junctionId, 3, 701) < 0.3;
}

export const WAR = { CHUNK };
