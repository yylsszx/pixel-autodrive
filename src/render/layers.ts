// 静态物体分层缓存：每个区块的静态物（建筑 / 树 / 路灯 / 信号灯杆 / 残骸 / 路障）按等距深度分成若干"带"（16 m），
// 每带烘焙到一张 canvas。绘制时按带顺序：先画所有区块的该带图层，再画落在该带内的动态物体（车辆、灯头），
// 这样静态物每帧只需少量 drawImage，而车辆与建筑的前后遮挡关系仍然正确。
import { World, CHUNK, CHUNKS_PER_SIDE, type Chunk, type Building } from '../engine/world.ts';
import { Camera } from './projection.ts';
import { buildingSprite, buildingSpriteNear, treeSprite, lampSprite, signalPoleSprite, wreckSprite, barrierSprite, type Sprite, type View } from './sprites.ts';
import { wrecksOf, hasCheckpointProps } from './war.ts';

export const BAND = 16;

export type StaticKind = 'building' | 'tree' | 'lamp' | 'pole' | 'wreck' | 'barrier';

export interface StaticDesc {
  kind: StaticKind;
  x: number; y: number;
  /** 深度参考点（建筑取四个角的最小深度） */
  dx: number; dy: number;
  /** 建筑：四角（相对） */
  corners?: number[];
  variant: number;
  /** 附加参数：建筑对象 / 树大小 / 残骸朝向 */
  b?: unknown;
  /** 信号灯杆所属路口 id 与进口道序号（灯头动态） */
  jId?: number; entry?: number;
}

interface ChunkStatic { descs: StaticDesc[]; junctionIds: number[] }

export interface BandLayer { band: number; canvas: HTMLCanvasElement | null; pix: { w: number; h: number; ox: number; oy: number } | null; }

export interface ChunkLayer {
  key: string;
  bands: Map<number, HTMLCanvasElement>;
  /** 各带图层左上角相对区块锚点的偏移 */
  offsets: Map<number, { ox: number; oy: number }>;
  complete: boolean;
  /** 烘焙时的相机参数与整数平移：用于把缓存图层重投影到当前视角（追尾 / 小幅手势时免重烘） */
  yaw: number; k: number; offX: number; offY: number;
  /** 区块锚点（核心左上角）烘焙时的屏幕位置 */
  ax: number; ay: number;
}

const wrap = (v: number): number => ((v % CHUNKS_PER_SIDE) + CHUNKS_PER_SIDE) % CHUNKS_PER_SIDE;

/** 区块静态物描述（与视角无关，缓存在 chunk.ground） */
export function chunkStatics(world: World, ci: number, cj: number, war: boolean): ChunkStatic {
  const chunk = world.chunkAt(wrap(ci), wrap(cj));
  const g = chunk.ground as (ChunkStatic & { war?: boolean }) | null;
  if (g && g.war === war) return g;
  const descs: StaticDesc[] = [];
  const ox = (ci - wrap(ci)) * CHUNK; const oy = (cj - wrap(cj)) * CHUNK;
  for (const b of chunk.buildings) {
    const x0 = b.x0 + ox; const y0 = b.y0 + oy; const x1 = b.x1 + ox; const y1 = b.y1 + oy;
    descs.push({ kind: 'building', x: x1, y: y1, dx: x0, dy: y0, corners: [x0 - x0, y0 - y0, x1 - x0, y0 - y0, x1 - x0, y1 - y0, x0 - x0, y1 - y0], variant: 0, b });
  }
  for (const t of chunk.trees) descs.push({ kind: 'tree', x: t.x + ox, y: t.y + oy, dx: t.x + ox, dy: t.y + oy, variant: t.variant, b: t.size });
  for (const l of chunk.lamps) descs.push({ kind: 'lamp', x: l.x + ox, y: l.y + oy, dx: l.x + ox, dy: l.y + oy, variant: 0 });
  if (war) for (const w of wrecksOf(world, chunk)) descs.push({ kind: 'wreck', x: w.x + ox, y: w.y + oy, dx: w.x + ox, dy: w.y + oy, variant: w.kind, b: w.heading });
  const junctionIds: number[] = [];
  const seen = new Set<number>();
  for (let j = 16; j < 80; j += 4) for (let i = 16; i < 80; i += 4) {
    if (chunk.junction[j * 96 + i] !== -2) continue;
    const id = world.junctionIdAt(chunk.x0 + i + 0.5, chunk.y0 + j + 0.5);
    if (id < 0 || seen.has(id)) continue;
    seen.add(id); junctionIds.push(id);
  }
  for (const id of junctionIds) {
    const j = world.junction(id);
    if (!j) continue;
    if (j.signalized) {
      for (let e = 0; e < j.entries.length; e++) {
        const en = j.entries[e];
        const px = en.x + en.dy * (en.halfWidth + 1.2) + en.dx * 1.0 + ox;
        const py = en.y - en.dx * (en.halfWidth + 1.2) + en.dy * 1.0 + oy;
        descs.push({ kind: 'pole', x: px, y: py, dx: px, dy: py, variant: 0, jId: id, entry: e });
      }
    }
    if (war && hasCheckpointProps(id)) {
      // 检查站：路口外侧两个路障 / 沙袋
      const en = j.entries[0];
      const px = en.x + en.dx * 9 + en.dy * (en.halfWidth + 2.5) + ox; const py = en.y + en.dy * 9 - en.dx * (en.halfWidth + 2.5) + oy;
      descs.push({ kind: 'barrier', x: px, y: py, dx: px, dy: py, variant: (id % 2) });
      const qx = en.x + en.dx * 9 - en.dy * (en.halfWidth + 2.5) + ox; const qy = en.y + en.dy * 9 + en.dx * (en.halfWidth + 2.5) + oy;
      descs.push({ kind: 'barrier', x: qx, y: qy, dx: qx, dy: qy, variant: 1 - (id % 2) });
    }
  }
  const out: ChunkStatic & { war?: boolean } = { descs, junctionIds, war };
  chunk.ground = out;
  return out;
}

export function viewKey(cam: Camera, war: boolean): string {
  return `${cam.S}|${Math.round(cam.yaw / (Math.PI * 2) * 72) % 72}|${Math.round(cam.k * 40)}|${war ? 1 : 0}`;
}

/** 某静态物在当前视角下的精灵 */
export function spriteFor(d: StaticDesc, view: View, war: boolean): Sprite {
  switch (d.kind) {
    case 'building': return buildingSprite(d.b as Building, view, war);
    case 'tree': return treeSprite(d.variant, d.b as number, view.S, war);
    case 'lamp': return lampSprite(view.S);
    case 'pole': return signalPoleSprite(view.S);
    case 'wreck': return wreckSprite(d.variant, d.b as number, view);
    case 'barrier': return barrierSprite(d.variant, view);
  }
}

/** 回退绘制用：手势期间（gen = false）建筑只取已缓存 / 相邻朝向的精灵、不现场生成；
 *  非手势时建筑在生成预算内可以生成，超出预算则只查缓存，避免一帧内生成数百个精灵造成卡顿。 */
export function spriteForFallback(d: StaticDesc, view: View, war: boolean, genUntil: number): Sprite | null {
  switch (d.kind) {
    case 'building': return buildingSpriteNear(d.b as Building, view, war) ?? (performance.now() < genUntil ? buildingSprite(d.b as Building, view, war) : null);
    case 'tree': return treeSprite(d.variant, d.b as number, view.S, war);
    case 'lamp': return lampSprite(view.S);
    case 'pole': return signalPoleSprite(view.S);
    case 'wreck': return performance.now() < genUntil ? wreckSprite(d.variant, d.b as number, view) : null;
    case 'barrier': return performance.now() < genUntil ? barrierSprite(d.variant, view) : null;
    default: return null;
  }
}

/** 烘焙一个区块的所有带图层 */
export function bakeChunk(world: World, ci: number, cj: number, cam: Camera, war: boolean): ChunkLayer {
  const cs = chunkStatics(world, ci, cj, war);
  const view: View = { S: cam.S, yaw: cam.yaw, k: cam.k };
  // 区块锚点：核心左上角 (X0, Y0) 的屏幕位置
  const X0 = ci * CHUNK; const Y0 = cj * CHUNK;
  const [axS, ayS] = cam.toScreen(X0, Y0, 0);
  const ax = Math.round(axS); const ay = Math.round(ayS);
  interface Item { d: StaticDesc; sp: Sprite; depth: number; sx: number; sy: number }
  const items: Item[] = [];
  for (const d of cs.descs) {
    let depth: number;
    if (d.kind === 'building' && d.corners) {
      depth = Infinity;
      for (let q = 0; q < 4; q++) depth = Math.min(depth, cam.depth(d.dx + d.corners[2 * q], d.dy + d.corners[2 * q + 1]));
    } else depth = cam.depth(d.dx, d.dy);
    const [sx, sy] = cam.toScreen(d.x, d.y, 0);
    items.push({ d, sp: spriteFor(d, view, war), depth, sx, sy });
  }
  const byBand = new Map<number, Item[]>();
  for (const it of items) {
    const band = Math.floor(it.depth / BAND);
    let arr = byBand.get(band);
    if (!arr) { arr = []; byBand.set(band, arr); }
    arr.push(it);
  }
  const layer: ChunkLayer = { key: viewKey(cam, war), bands: new Map(), offsets: new Map(), complete: true, yaw: cam.yaw, k: cam.k, offX: cam.offsetX, offY: cam.offsetY, ax, ay };
  for (const [band, arr] of byBand) {
    arr.sort((p, q) => p.depth - q.depth || p.sx - q.sx);
    let x0 = Infinity; let y0 = Infinity; let x1 = -Infinity; let y1 = -Infinity;
    for (const it of arr) {
      const x = Math.round(it.sx) - it.sp.ax; const y = Math.round(it.sy) - it.sp.ay;
      if (x < x0) x0 = x; if (y < y0) y0 = y; if (x + it.sp.pix.w > x1) x1 = x + it.sp.pix.w; if (y + it.sp.pix.h > y1) y1 = y + it.sp.pix.h;
    }
    const w = Math.max(1, x1 - x0); const h = Math.max(1, y1 - y0);
    if (typeof document === 'undefined') continue;
    const canvas = document.createElement('canvas');
    canvas.width = w; canvas.height = h;
    const g = canvas.getContext('2d')!;
    g.imageSmoothingEnabled = false;
    for (const it of arr) {
      const img = pixToCanvas(it.sp.pix);
      g.drawImage(img, Math.round(it.sx) - it.sp.ax - x0, Math.round(it.sy) - it.sp.ay - y0);
    }
    layer.bands.set(band, canvas);
    layer.offsets.set(band, { ox: x0 - ax, oy: y0 - ay });
  }
  return layer;
}

const spriteCanvasCache = new WeakMap<{ pix: { data: Uint32Array; w: number; h: number } }, HTMLCanvasElement>();

/** Pix → canvas（按精灵缓存） */
export function pixToCanvas(pix: { data: Uint32Array; w: number; h: number }): HTMLCanvasElement {
  let c = spriteCanvasCache.get(pix as never);
  if (c) return c;
  c = document.createElement('canvas');
  c.width = pix.w; c.height = pix.h;
  c.getContext('2d')!.putImageData(new ImageData(new Uint8ClampedArray(pix.data.buffer as ArrayBuffer, pix.data.byteOffset, pix.data.byteLength), pix.w, pix.h), 0, 0);
  spriteCanvasCache.set(pix as never, c);
  // 像素已转入 canvas（非 JS 堆）：释放精灵缓存占用的大量堆内存，避免大堆导致的主 GC 长暂停
  pix.data = new Uint32Array(0);
  return c;
}

export type { Chunk };
