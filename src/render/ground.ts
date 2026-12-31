// 地面区块瓦片：把 64×64 m 的区块核心光栅化为等距菱形（128S × 64S 逻辑像素），含路面、标线、人行道砖缝、
// 水面波纹、斑马线与停车线。瓦片按 (cx, cy, S) 缓存；区块之间因为采样同一世界格而无缝。
import { World, SURF, CHUNK, HALO, P, type Chunk, type Junction } from '../engine/world.ts';
import { HALF_WIDTH, LANES_PER_DIR } from '../engine/citynn.ts';
import { Pix, rgb, mix, hash2, type PixColor } from './raster.ts';
import { PAL } from './projection.ts';

export interface GroundTile {
  pix: Pix;
  /** 瓦片左上角对应的世界屏幕点（未含相机平移）：sx = (x − y)·S − originSx */
  originSx: number;
  originSy: number;
  /** 本区块内出现的路口 id 列表（去重） */
  junctionIds: number[];
}

const col = (c: readonly number[] | number[]): PixColor => rgb(c[0], c[1], c[2]);

export function renderGroundTile(world: World, cx: number, cy: number, S: number): GroundTile {
  const chunk = world.chunkAt(cx, cy);
  const W = 128 * S; const H = 64 * S;
  const pix = new Pix(W, H);
  const X0 = cx * CHUNK; const Y0 = cy * CHUNK;
  const originSx = (X0 - Y0 - 64) * S; const originSy = (X0 + Y0) * S * 0.5;
  const data = pix.data;
  const surf = chunk.surf; const cls = chunk.cls; const junc = chunk.junction;
  const hx = chunk.x0; const hy = chunk.y0;
  // 基础色表
  const C = {
    grass: col(PAL.grass), grassDark: col(PAL.grassDark), grassLight: col(PAL.grassLight),
    park: col(PAL.park), parkDark: col(PAL.parkDark), flowerA: rgb(236, 196, 200), flowerB: rgb(240, 226, 150), flowerC: rgb(232, 232, 224),
    road: col(PAL.road), roadDark: col(PAL.roadDark), roadLight: col(PAL.roadLight), junction: col(PAL.junction),
    sidewalk: col(PAL.sidewalk), sidewalkLine: col(PAL.sidewalkLine),
    water: col(PAL.water), waterLight: col(PAL.waterLight), waterDark: col(PAL.waterDark),
    sand: col(PAL.sand), sandDark: col(PAL.sandDark), yard: col(PAL.yard), yardLine: col(PAL.yardLine),
  };
  for (let py = 0; py < H; py++) {
    const v = 2 * (py + 0.5) / S + (X0 + Y0);
    for (let px = 0; px < W; px++) {
      const u = (px + 0.5) / S + (X0 - Y0 - 64);
      const x = (u + v) / 2; const y = (v - u) / 2;
      const ix = Math.floor(x); const iy = Math.floor(y);
      const li = ix - hx; const lj = iy - hy;
      let s: number; let cIdx = 0;
      if (li >= 0 && lj >= 0 && li < P && lj < P) { const k = lj * P + li; s = surf[k]; cIdx = cls[k]; if (junc[k] === -2) s = 100; }
      else { s = world.surfAt(x, y); cIdx = world.classAt(x, y); if (world.junctionIdAt(x, y) >= 0) s = 100; }
      const n = hash2(ix, iy, 17);
      let c: PixColor;
      switch (s) {
        case SURF.GRASS: case SURF.TREE:
          c = n < 0.5 ? C.grass : n < 0.78 ? C.grassDark : C.grassLight; break;
        case SURF.PARK: {
          c = n < 0.6 ? C.park : C.parkDark;
          const f = hash2(ix, iy, 91);
          if (f < 0.035) c = f < 0.012 ? C.flowerA : f < 0.024 ? C.flowerB : C.flowerC;
          break;
        }
        case SURF.ROAD: case 100: {
          const base = s === 100 ? C.junction : C.road;
          c = n < 0.42 ? base : n < 0.84 ? C.roadDark : C.roadLight;
          break;
        }
        case SURF.SIDEWALK: case SURF.BUILDING:
          c = ((ix & 1) === 0 || (iy & 1) === 0) ? C.sidewalkLine : C.sidewalk; break;
        case SURF.WATER: {
          // 斜向波纹 + 岸边浅水
          const wave = ((ix + iy) % 7 + 7) % 7;
          c = wave === 0 && n > 0.35 ? C.waterLight : n < 0.15 ? C.waterDark : C.water;
          if (li >= 1 && lj >= 1 && li < P - 1 && lj < P - 1) {
            const nb = surf[(lj - 1) * P + li] !== SURF.WATER || surf[(lj + 1) * P + li] !== SURF.WATER || surf[lj * P + li - 1] !== SURF.WATER || surf[lj * P + li + 1] !== SURF.WATER;
            if (nb) c = C.waterLight;
          }
          break;
        }
        case SURF.SAND: c = n < 0.7 ? C.sand : C.sandDark; break;
        case SURF.YARD: c = (ix % 4 === 0 || iy % 4 === 0) ? C.yardLine : C.yard; break;
        default: c = C.grass;
      }
      void cIdx;
      data[py * W + px] = c;
    }
  }
  // 世界坐标 → 瓦片像素
  const plot = (x: number, y: number, c: PixColor, roadOnly: boolean, skipJunction: boolean): void => {
    const sx = Math.round((x - y) * S - originSx); const sy = Math.round((x + y) * S * 0.5 - originSy);
    if (sx < 0 || sy < 0 || sx >= W || sy >= H) return;
    const li = Math.floor(x) - hx; const lj = Math.floor(y) - hy;
    if (li < 0 || lj < 0 || li >= P || lj >= P) return;
    const k = lj * P + li;
    if (roadOnly && surf[k] !== SURF.ROAD) return;
    if (skipJunction && junc[k] === -2) return;
    data[sy * W + sx] = c;
  };
  // 标线：沿中心线采样（虚线相位按世界坐标投影计算，跨区块连续）
  const white = col(PAL.markWhite); const yellow = col(PAL.markYellow);
  const half = HALF_WIDTH;
  for (const line of chunk.lines) {
    const pts = line.pts; const n = pts.length / 2;
    for (let i = 0; i + 1 < n; i++) {
      const ax = pts[2 * i]; const ay = pts[2 * i + 1]; const bx = pts[2 * i + 2]; const by = pts[2 * i + 3];
      const l = Math.hypot(bx - ax, by - ay);
      if (l < 1e-6) continue;
      const dx = (bx - ax) / l; const dy = (by - ay) / l;
      const nx = -dy; const ny = dx;
      const c = line.cls[i] ?? 0;
      const lanes = LANES_PER_DIR[c];
      const period = c === 0 ? 7 : c === 1 ? 6 : 5; const dash = period * 0.45;
      const steps = Math.ceil(l / 0.2);
      for (let q = 0; q <= steps; q++) {
        const s = Math.min(l, q * 0.2);
        const x = ax + dx * s; const y = ay + dy * s;
        const phase = ((x * dx + y * dy) % period + period) % period;
        if (phase < dash) plot(x, y, c === 0 ? yellow : white, true, true);
        if (c >= 1) {
          // 车道分隔线（大道每向 2 车道）与边线
          if (lanes > 1) {
            const phaseL = ((x * dx + y * dy) % 4 + 4) % 4;
            if (phaseL < 2.2) { plot(x + nx * half[c] * 0.5, y + ny * half[c] * 0.5, white, true, true); plot(x - nx * half[c] * 0.5, y - ny * half[c] * 0.5, white, true, true); }
          }
          const e = half[c] - 0.35;
          plot(x + nx * e, y + ny * e, white, true, true);
          plot(x - nx * e, y - ny * e, white, true, true);
        }
      }
    }
  }
  // 路口：停车线（进口道右侧半幅、线前 3 m）与斑马线（信号路口，横跨整幅路）
  const junctionIds = collectJunctionIds(world, chunk);
  for (const id of junctionIds) {
    const j = world.junction(id);
    if (!j) continue;
    for (const e of j.entries) {
      const ix = -e.dx; const iy = -e.dy; // 进口道内向
      const rx = e.dy; const ry = -e.dx; // 行驶方向右侧
      const hw = e.halfWidth - 0.3;
      // 停车线
      for (let o = 0.3; o <= hw; o += 0.15) {
        for (let t = -0.25; t <= 0.25; t += 0.2) plot(e.x - ix * 3 + rx * o + ix * t, e.y - iy * 3 + ry * o + iy * t, white, true, false);
      }
      if (j.signalized) {
        // 斑马线：进口道边界前 4.5–6.5 m，条纹与行驶方向平行、间距 1 m
        for (let o = -hw; o <= hw; o += 0.15) {
          const stripe = ((Math.round(o * 10) % 10) + 10) % 10;
          if (stripe >= 5) continue;
          for (let d = 4.5; d <= 6.5; d += 0.2) plot(e.x - ix * d + rx * o, e.y - iy * d + ry * o, col(PAL.crosswalk), true, false);
        }
      }
    }
  }
  return { pix, originSx, originSy, junctionIds };
}

function collectJunctionIds(world: World, chunk: Chunk): number[] {
  const ids: number[] = [];
  const seen = new Set<number>();
  for (let j = HALO_SCAN; j < HALO_SCAN + CHUNK; j += 4) {
    for (let i = HALO_SCAN; i < HALO_SCAN + CHUNK; i += 4) {
      const k = j * P + i;
      if (chunk.junction[k] !== -2) continue;
      const id = world.junctionIdAt(chunk.x0 + i + 0.5, chunk.y0 + j + 0.5);
      if (id < 0 || seen.has(id)) continue;
      seen.add(id); ids.push(id);
    }
  }
  return ids;
}
const HALO_SCAN = HALO;

/** 路口列表（供渲染信号灯 / 标记） */
export function junctionList(world: World, chunk: Chunk, ids: number[]): Junction[] {
  const out: Junction[] = [];
  for (const id of ids) { const j = world.junction(id); if (j) out.push(j); }
  return out;
}

export function mixColor(a: PixColor, b: PixColor, t: number): PixColor { return mix(a, b, t); }
