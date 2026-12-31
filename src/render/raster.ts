// 软件光栅化：在 Uint32Array（ABGR 小端，可直接作为 ImageData）上画像素图形。
// 所有坐标为逻辑像素（整数化后写入），保证经典像素风的硬边效果。

export type PixColor = number; // 0xAABBGGRR

export function rgb(r: number, g: number, b: number, a = 255): PixColor {
  return ((a << 24) | (b << 16) | (g << 8) | r) >>> 0;
}

export function red(c: PixColor): number { return c & 255; }
export function green(c: PixColor): number { return (c >> 8) & 255; }
export function blue(c: PixColor): number { return (c >> 16) & 255; }
export function alpha(c: PixColor): number { return (c >>> 24) & 255; }

/** 按比例调明暗（>1 变亮，<1 变暗），带轻微的向暖/向冷偏移 */
export function shade(c: PixColor, f: number): PixColor {
  const warm = f > 1 ? 6 : -4;
  return rgb(
    clampByte(red(c) * f + warm),
    clampByte(green(c) * f + warm * 0.5),
    clampByte(blue(c) * f - warm * 0.5),
    alpha(c),
  );
}

export function mix(a: PixColor, b: PixColor, t: number): PixColor {
  return rgb(
    red(a) + (red(b) - red(a)) * t,
    green(a) + (green(b) - green(a)) * t,
    blue(a) + (blue(b) - blue(a)) * t,
    alpha(a) + (alpha(b) - alpha(a)) * t,
  );
}

function clampByte(v: number): number {
  return v < 0 ? 0 : v > 255 ? 255 : v | 0;
}

/** 可索引像素缓冲 */
export class Pix {
  readonly w: number;
  readonly h: number;
  /** 像素（ABGR 小端）。转入 canvas 后会被释放以减轻 GC 压力（见 pixToCanvas） */
  data: Uint32Array;
  constructor(w: number, h: number, fill = 0) {
    this.w = w; this.h = h;
    this.data = new Uint32Array(w * h);
    if (fill) this.data.fill(fill);
  }

  set(x: number, y: number, c: PixColor): void {
    if (x < 0 || y < 0 || x >= this.w || y >= this.h) return;
    this.data[y * this.w + x] = c;
  }

  /** 带透明度混合的像素写入 */
  blend(x: number, y: number, c: PixColor): void {
    if (x < 0 || y < 0 || x >= this.w || y >= this.h) return;
    const a = alpha(c) / 255;
    if (a >= 1) { this.data[y * this.w + x] = c; return; }
    const d = this.data[y * this.w + x];
    this.data[y * this.w + x] = rgb(
      red(d) + (red(c) - red(d)) * a,
      green(d) + (green(c) - green(d)) * a,
      blue(d) + (blue(c) - blue(d)) * a,
      Math.max(alpha(d), alpha(c)),
    );
  }

  get(x: number, y: number): PixColor {
    if (x < 0 || y < 0 || x >= this.w || y >= this.h) return 0;
    return this.data[y * this.w + x];
  }

  fillRect(x: number, y: number, w: number, h: number, c: PixColor): void {
    const x0 = Math.max(0, x); const y0 = Math.max(0, y);
    const x1 = Math.min(this.w, x + w); const y1 = Math.min(this.h, y + h);
    for (let yy = y0; yy < y1; yy++) this.data.fill(c, yy * this.w + x0, yy * this.w + x1);
  }

  /** 水平线段（用于扫描线填充） */
  hline(x0: number, x1: number, y: number, c: PixColor): void {
    if (y < 0 || y >= this.h) return;
    if (x0 > x1) { const t = x0; x0 = x1; x1 = t; }
    x0 = Math.max(0, x0); x1 = Math.min(this.w - 1, x1);
    for (let x = x0; x <= x1; x++) this.data[y * this.w + x] = c;
  }

  hlineBlend(x0: number, x1: number, y: number, c: PixColor): void {
    if (y < 0 || y >= this.h) return;
    if (x0 > x1) { const t = x0; x0 = x1; x1 = t; }
    for (let x = Math.max(0, x0); x <= Math.min(this.w - 1, x1); x++) this.blend(x, y, c);
  }

  /** 凸多边形填充（顶点为 [x, y] 数组，浮点坐标；按像素中心采样） */
  fillPoly(pts: ArrayLike<number>, c: PixColor, outline?: PixColor): void {
    this.fillPolyImpl(pts, c, false);
    if (outline !== undefined) this.polyOutline(pts, outline);
  }

  /** 半透明多边形（阴影） */
  fillPolyBlend(pts: ArrayLike<number>, c: PixColor): void {
    this.fillPolyImpl(pts, c, true);
  }

  /** 任意简单多边形填充（扫描线 + 偶奇规则，可凹多边形），可选半透明 */
  fillPolyScan(pts: ArrayLike<number>, c: PixColor, blend = false): void {
    const n = pts.length / 2;
    if (n < 3) return;
    let y0 = Infinity; let y1 = -Infinity;
    for (let i = 0; i < n; i++) { const y = pts[2 * i + 1]; if (y < y0) y0 = y; if (y > y1) y1 = y; }
    const ya = Math.max(0, Math.floor(y0)); const yb = Math.min(this.h - 1, Math.ceil(y1));
    const xs: number[] = [];
    for (let py = ya; py <= yb; py++) {
      const cy = py + 0.5;
      xs.length = 0;
      for (let i = 0; i < n; i++) {
        const j = (i + 1) % n;
        const ay = pts[2 * i + 1]; const by = pts[2 * j + 1];
        if ((ay <= cy && by > cy) || (by <= cy && ay > cy)) xs.push(pts[2 * i] + ((cy - ay) / (by - ay)) * (pts[2 * j] - pts[2 * i]));
      }
      if (xs.length < 2) continue;
      xs.sort((a, b) => a - b);
      for (let q = 0; q + 1 < xs.length; q += 2) {
        const xa = Math.max(0, Math.round(xs[q])); const xb = Math.min(this.w - 1, Math.round(xs[q + 1]) - 1);
        if (blend) this.hlineBlend(xa, xb, py, c); else this.hline(xa, xb, py, c);
      }
    }
  }

  private fillPolyImpl(pts: ArrayLike<number>, c: PixColor, blend: boolean): void {
    const n = pts.length / 2;
    if (n < 3) return;
    let minY = Infinity; let maxY = -Infinity; let minX = Infinity; let maxX = -Infinity;
    for (let i = 0; i < n; i++) {
      const x = pts[2 * i]; const y = pts[2 * i + 1];
      if (y < minY) minY = y; if (y > maxY) maxY = y;
      if (x < minX) minX = x; if (x > maxX) maxX = x;
    }
    const y0 = Math.max(0, Math.floor(minY)); const y1 = Math.min(this.h - 1, Math.ceil(maxY));
    const x0 = Math.max(0, Math.floor(minX)); const x1 = Math.min(this.w - 1, Math.ceil(maxX));
    // 顶点顺序任意：按有向面积决定内侧符号
    let area = 0;
    for (let i = 0; i < n; i++) {
      const j = (i + 1) % n;
      area += pts[2 * i] * pts[2 * j + 1] - pts[2 * j] * pts[2 * i + 1];
    }
    const sign = area >= 0 ? 1 : -1;
    for (let py = y0; py <= y1; py++) {
      const cy = py + 0.5;
      for (let px = x0; px <= x1; px++) {
        const cx = px + 0.5;
        let inside = true;
        for (let i = 0; i < n && inside; i++) {
          const ax = pts[2 * i]; const ay = pts[2 * i + 1];
          const bx = pts[2 * ((i + 1) % n)]; const by = pts[2 * ((i + 1) % n) + 1];
          if (((bx - ax) * (cy - ay) - (by - ay) * (cx - ax)) * sign < 0) inside = false;
        }
        if (inside) {
          if (blend) this.blend(px, py, c);
          else this.data[py * this.w + px] = c;
        }
      }
    }
  }

  /** 多边形描边（Bresenham） */
  polyOutline(pts: ArrayLike<number>, c: PixColor): void {
    const n = pts.length / 2;
    for (let i = 0; i < n; i++) {
      const j = (i + 1) % n;
      this.line(pts[2 * i], pts[2 * i + 1], pts[2 * j], pts[2 * j + 1], c);
    }
  }

  line(x0: number, y0: number, x1: number, y1: number, c: PixColor): void {
    let ix0 = Math.round(x0); let iy0 = Math.round(y0);
    const ix1 = Math.round(x1); const iy1 = Math.round(y1);
    const dx = Math.abs(ix1 - ix0); const dy = -Math.abs(iy1 - iy0);
    const sx = ix0 < ix1 ? 1 : -1; const sy = iy0 < iy1 ? 1 : -1;
    let err = dx + dy;
    for (let guard = 0; guard < 4096; guard++) {
      this.set(ix0, iy0, c);
      if (ix0 === ix1 && iy0 === iy1) break;
      const e2 = 2 * err;
      if (e2 >= dy) { err += dy; ix0 += sx; }
      if (e2 <= dx) { err += dx; iy0 += sy; }
    }
  }

  /** 轴对齐椭圆填充 */
  fillEllipse(cx: number, cy: number, rx: number, ry: number, c: PixColor): void {
    const y0 = Math.max(0, Math.floor(cy - ry)); const y1 = Math.min(this.h - 1, Math.ceil(cy + ry));
    for (let y = y0; y <= y1; y++) {
      const dy = (y + 0.5 - cy) / ry;
      const half = rx * Math.sqrt(Math.max(0, 1 - dy * dy));
      if (half <= 0) continue;
      this.hline(Math.round(cx - half), Math.round(cx + half) - 1, y, c);
    }
  }

  fillEllipseBlend(cx: number, cy: number, rx: number, ry: number, c: PixColor): void {
    const y0 = Math.max(0, Math.floor(cy - ry)); const y1 = Math.min(this.h - 1, Math.ceil(cy + ry));
    for (let y = y0; y <= y1; y++) {
      const dy = (y + 0.5 - cy) / ry;
      const half = rx * Math.sqrt(Math.max(0, 1 - dy * dy));
      if (half <= 0) continue;
      this.hlineBlend(Math.round(cx - half), Math.round(cx + half) - 1, y, c);
    }
  }

  /** 转为 RGBA 字节（Node 端导出 PNG 用） */
  toRGBA(): Uint8ClampedArray {
    const out = new Uint8ClampedArray(this.w * this.h * 4);
    const view = new DataView(this.data.buffer, this.data.byteOffset, this.data.byteLength);
    for (let i = 0; i < this.data.length; i++) {
      const v = view.getUint32(i * 4, true);
      out[4 * i] = v & 255; out[4 * i + 1] = (v >> 8) & 255; out[4 * i + 2] = (v >> 16) & 255; out[4 * i + 3] = (v >>> 24) & 255;
    }
    return out;
  }
}

/** 简单的 2D 哈希噪声（0..1） */
export function hash2(x: number, y: number, seed = 0): number {
  let h = (x * 374761393 + y * 668265263 + seed * 1442695041) | 0;
  h = (h ^ (h >>> 13)) * 1274126177 | 0;
  h = h ^ (h >>> 16);
  return (h >>> 0) / 4294967296;
}
