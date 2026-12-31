// 相机与投影：世界先绕 z 轴旋转 yaw，再做 2:1 等距（俯仰系数 k 可调：0.5 经典等距，1.0 俯视，0.35 低角度）。
// sx = (x' − y')·S，sy = (x' + y')·S·k − z·S·h。相机平移取整，保证像素网格稳定。

export type CamMode = 'iso' | 'chase' | 'top' | 'low';

export interface ViewParams {
  S: number;
  yaw: number;
  k: number;
}

/** 高度的屏幕缩放：俯视时压低建筑高度避免遮挡 */
export function heightScale(k: number): number {
  return k <= 0.5 ? 1 : 1 - 0.65 * ((k - 0.5) / 0.5);
}

export class Camera {
  /** 每米逻辑像素数 */
  S = 4;
  /** 绕 z 轴旋转角（弧度） */
  yaw = 0;
  /** 俯仰系数：0.35 低角度 … 0.5 等距 … 1.0 俯视 */
  k = 0.5;
  mode: CamMode = 'iso';
  /** 相机中心的世界坐标 */
  cx = 1024;
  cy = 1024;
  /** 是否锁定跟随主车 */
  follow = true;
  /** 追尾模式下主车在屏幕中的纵向位置（0 顶部 … 1 底部） */
  chaseAnchor = 0.68;
  w = 960;
  h = 540;
  cos = 1;
  sin = 0;
  /** 高度的屏幕缩放 */
  hz = 1;
  private offX = 0;
  private offY = 0;
  /** 屏幕震动（像素） */
  shake = 0;
  private shakeT = 0;

  /** 每帧开始：同步三角函数并计算整数平移 */
  begin(): void {
    this.cos = Math.cos(this.yaw); this.sin = Math.sin(this.yaw);
    this.hz = heightScale(this.k);
    const [sx, sy] = this.raw(this.cx, this.cy, 0);
    this.offX = Math.round(this.w / 2 - sx);
    this.offY = Math.round(this.h / 2 - sy);
    if (this.shake > 0.1) {
      this.shakeT += 0.6;
      this.offX += Math.round(Math.sin(this.shakeT * 1.7) * this.shake);
      this.offY += Math.round(Math.cos(this.shakeT * 2.3) * this.shake * 0.6);
      this.shake *= 0.9;
    } else this.shake = 0;
  }

  /** 不含平移的投影 */
  raw(x: number, y: number, z: number): [number, number] {
    const xr = x * this.cos - y * this.sin;
    const yr = x * this.sin + y * this.cos;
    return [(xr - yr) * this.S, (xr + yr) * this.S * this.k - z * this.S * this.hz];
  }

  /** 世界 → 画布逻辑像素（浮点） */
  toScreen(x: number, y: number, z: number): [number, number] {
    const xr = x * this.cos - y * this.sin;
    const yr = x * this.sin + y * this.cos;
    return [(xr - yr) * this.S + this.offX, (xr + yr) * this.S * this.k - z * this.S * this.hz + this.offY];
  }

  /** 画布逻辑像素 → 世界地面坐标（z = 0） */
  toWorld(px: number, py: number): [number, number] {
    const u = (px - this.offX) / this.S;
    const v = (py - this.offY) / (this.S * this.k);
    const xr = (u + v) / 2;
    const yr = (v - u) / 2;
    return [xr * this.cos + yr * this.sin, -xr * this.sin + yr * this.cos];
  }

  /** 等距深度（旋转坐标系下的 x' + y'），越大越靠近观察者 */
  depth(x: number, y: number): number {
    return x * (this.cos + this.sin) + y * (this.cos - this.sin);
  }

  get offsetX(): number { return this.offX; }
  get offsetY(): number { return this.offY; }

  /** 把地面平移到指定屏幕位置（拖拽 / 惯性用） */
  panBy(dxPx: number, dyPx: number): void {
    const [wx, wy] = this.toWorld(this.w / 2 + dxPx, this.h / 2 + dyPx);
    this.cx = wx; this.cy = wy;
  }

  /** 以某屏幕点为中心缩放：保持该点下的世界坐标不动 */
  zoomAt(px: number, py: number, newS: number): void {
    const [wx, wy] = this.toWorld(px, py);
    this.S = newS;
    const [sx, sy] = this.raw(wx, wy, 0);
    this.offX = Math.round(px - sx);
    this.offY = Math.round(py - sy);
    const [cx, cy] = this.toWorld(this.w / 2, this.h / 2);
    this.cx = cx; this.cy = cy;
  }

  /** 以某屏幕点为中心改变朝向 / 俯仰：保持该点下的世界坐标不动 */
  rotateAt(px: number, py: number, yaw: number, k: number): void {
    const [wx, wy] = this.toWorld(px, py);
    this.yaw = yaw; this.k = k;
    this.cos = Math.cos(yaw); this.sin = Math.sin(yaw); this.hz = heightScale(k);
    const [sx, sy] = this.raw(wx, wy, 0);
    this.offX = Math.round(px - sx);
    this.offY = Math.round(py - sy);
    const [cx, cy] = this.toWorld(this.w / 2, this.h / 2);
    this.cx = cx; this.cy = cy;
  }

  /** 可见世界范围包围盒（单位 m），带余量 */
  visibleBounds(margin = 8): { x0: number; y0: number; x1: number; y1: number } {
    const pts = [this.toWorld(-margin, -margin), this.toWorld(this.w + margin, -margin), this.toWorld(-margin, this.h + margin), this.toWorld(this.w + margin, this.h + margin)];
    let x0 = Infinity; let y0 = Infinity; let x1 = -Infinity; let y1 = -Infinity;
    for (const p of pts) { if (p[0] < x0) x0 = p[0]; if (p[1] < y0) y0 = p[1]; if (p[0] > x1) x1 = p[0]; if (p[1] > y1) y1 = p[1]; }
    return { x0, y0, x1, y1 };
  }
}

/** 把按 (yaw0, k0) 投影得到的屏幕图像重投影到 (yaw1, k1)：返回 2×2 线性部分 [a, b, c, d]（供 setTransform 用）。
 *  投影对世界坐标是线性的（M = S·[[c−s, −(s+c)], [k(c+s), k(c−s)]]），因此 T = M1·M0⁻¹，S 相互抵消。 */
export function reproj(yaw0: number, k0: number, yaw1: number, k1: number): [number, number, number, number] {
  const c0 = Math.cos(yaw0); const s0 = Math.sin(yaw0); const c1 = Math.cos(yaw1); const s1 = Math.sin(yaw1);
  const a = c0 - s0; const b = -(s0 + c0); const cc = k0 * (c0 + s0); const d = k0 * (c0 - s0);
  const det = a * d - b * cc;
  const ia = d / det; const ib = -b / det; const ic = -cc / det; const id = a / det;
  const A = c1 - s1; const B = -(s1 + c1); const C = k1 * (c1 + s1); const D = k1 * (c1 - s1);
  return [A * ia + B * ic, A * ib + B * id, C * ia + D * ic, C * ib + D * id];
}

/** 两角度之差（折叠到 [−π, π]） */
export function angleDiff(a: number, b: number): number {
  let d = a - b;
  while (d > Math.PI) d -= Math.PI * 2;
  while (d < -Math.PI) d += Math.PI * 2;
  return d;
}

/** 相机预设 */
export const VIEW_PRESETS: { id: CamMode; label: string; k: number; chase: boolean }[] = [
  { id: 'iso', label: '等距', k: 0.5, chase: false },
  { id: 'low', label: '低角', k: 0.36, chase: false },
  { id: 'top', label: '俯视', k: 0.95, chase: false },
  { id: 'chase', label: '追尾', k: 0.42, chase: true },
];

/** 经典像素风调色板（RGB 元组便于调色） */
export const PAL = {
  grass: [112, 168, 88], grassDark: [102, 156, 82], grassLight: [124, 180, 94],
  park: [86, 146, 72], parkDark: [78, 134, 66],
  road: [74, 76, 86], roadDark: [66, 68, 78], roadLight: [82, 84, 94], junction: [70, 72, 82],
  markWhite: [236, 236, 224], markYellow: [236, 198, 84], crosswalk: [220, 220, 210],
  sidewalk: [196, 192, 182], sidewalkLine: [176, 172, 156],
  water: [58, 118, 178], waterLight: [88, 150, 200], waterDark: [46, 100, 158],
  sand: [228, 210, 160], sandDark: [214, 194, 142],
  yard: [178, 168, 152], yardLine: [162, 152, 138],
  shadow: [20, 24, 40],
  tree: [[52, 118, 56], [44, 104, 60], [64, 130, 60], [50, 110, 70], [58, 124, 50], [40, 96, 56]],
  treeLight: [96, 166, 82], trunk: [104, 76, 50],
  lamp: [96, 98, 104], lampLight: [255, 226, 140],
  ego: [236, 72, 68],
  carColors: [
    [232, 228, 220], [214, 212, 214], [72, 78, 92], [40, 44, 54], [196, 60, 56], [60, 112, 176], [88, 146, 96], [214, 164, 70],
    [150, 92, 140], [120, 176, 196], [230, 150, 70], [170, 120, 90],
  ],
  walls: [
    [196, 122, 98], [224, 204, 168], [170, 172, 178], [206, 178, 140], [132, 150, 170], [166, 124, 98],
  ],
  window: [96, 128, 162], windowLit: [244, 214, 130], roof: [150, 140, 134],
  signal: [44, 46, 52], redOn: [240, 64, 56], yellowOn: [244, 208, 64], greenOn: [84, 220, 120], lampOff: [58, 60, 66],
  glass: [70, 92, 120], tire: [30, 30, 34], headlight: [255, 240, 190], taillight: [220, 50, 44], blinker: [255, 170, 60],
  // 战争之城
  ruinWall: [92, 84, 78], ruinWallDark: [70, 62, 58], soot: [36, 34, 34], rubble: [120, 112, 104], rubbleDark: [96, 88, 82],
  crater: [48, 44, 42], craterRim: [104, 96, 88], scorch: [30, 28, 28],
  olive: [96, 102, 72], oliveDark: [74, 80, 56], camo: [118, 112, 84],
  wreck: [58, 52, 48], fire: [255, 150, 48], fireHot: [255, 224, 120], smoke: [70, 68, 66],
  beacon: [90, 230, 255], danger: [255, 72, 56], checkpoint: [255, 214, 80],
} as const;
