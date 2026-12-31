// 等距投影（2:1）：sx = (x − y)·S，sy = (x + y)·S/2 − z·S。相机只做整数平移，保证像素网格稳定。

export const ISO = {
  /** 世界坐标 → 逻辑屏幕坐标（浮点，相对于相机原点） */
  project(x: number, y: number, z: number, S: number): [number, number] {
    return [(x - y) * S, (x + y) * S * 0.5 - z * S];
  },
  /** 屏幕坐标 → 世界地面坐标（z = 0） */
  unproject(sx: number, sy: number, S: number): [number, number] {
    const u = sx / S; const v = 2 * sy / S;
    return [(u + v) / 2, (v - u) / 2];
  },
};

export class Camera {
  /** 每米逻辑像素数（整数缩放档位） */
  S = 3;
  /** 相机中心的世界坐标（浮点，平滑跟随） */
  cx = 1024;
  cy = 1024;
  /** 是否锁定跟随主车 */
  follow = true;
  /** 画布逻辑尺寸 */
  w = 960;
  h = 540;
  /** 本帧使用的整数平移（像素） */
  private offX = 0;
  private offY = 0;

  /** 每帧开始时根据中心点计算整数平移 */
  begin(): void {
    const [sx, sy] = ISO.project(this.cx, this.cy, 0, this.S);
    this.offX = Math.round(this.w / 2 - sx);
    this.offY = Math.round(this.h / 2 - sy);
  }

  /** 世界 → 画布逻辑像素（浮点） */
  toScreen(x: number, y: number, z: number): [number, number] {
    return [(x - y) * this.S + this.offX, (x + y) * this.S * 0.5 - z * this.S + this.offY];
  }

  /** 画布逻辑像素 → 世界地面坐标 */
  toWorld(px: number, py: number): [number, number] {
    return ISO.unproject(px - this.offX, py - this.offY, this.S);
  }

  get offsetX(): number { return this.offX; }
  get offsetY(): number { return this.offY; }

  /** 可见世界范围（粗略包围盒，单位 m） */
  visibleBounds(): { x0: number; y0: number; x1: number; y1: number } {
    const a = this.toWorld(0, 0); const b = this.toWorld(this.w, 0); const c = this.toWorld(0, this.h); const d = this.toWorld(this.w, this.h);
    return {
      x0: Math.min(a[0], b[0], c[0], d[0]) - 4, y0: Math.min(a[1], b[1], c[1], d[1]) - 4,
      x1: Math.max(a[0], b[0], c[0], d[0]) + 4, y1: Math.max(a[1], b[1], c[1], d[1]) + 4,
    };
  }
}

/** 经典像素风调色板（RGB 元组便于调色） */
export const PAL = {
  grass: [112, 168, 88], grassDark: [102, 156, 82], grassLight: [124, 180, 94],
  park: [86, 146, 72], parkDark: [78, 134, 66],
  road: [74, 76, 86], roadDark: [66, 68, 78], roadLight: [82, 84, 94], junction: [70, 72, 82],
  markWhite: [236, 236, 224], markYellow: [236, 198, 84], crosswalk: [220, 220, 210],
  sidewalk: [196, 192, 182], sidewalkLine: [176, 172, 162],
  water: [58, 118, 178], waterLight: [88, 150, 200], waterDark: [46, 100, 158],
  sand: [228, 210, 160], sandDark: [214, 194, 142],
  yard: [178, 168, 152], yardLine: [162, 152, 138],
  shadow: [20, 24, 40],
  tree: [[52, 118, 56], [44, 104, 60], [64, 130, 60], [50, 110, 70], [58, 124, 50], [40, 96, 56]],
  treeLight: [96, 166, 82], trunk: [104, 76, 50],
  lamp: [96, 98, 104], lampLight: [255, 226, 140],
  ego: [236, 72, 68], egoRoof: [255, 236, 236],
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
  hudBg: [22, 24, 36], hudFg: [236, 236, 224], hudAccent: [236, 198, 84],
} as const;
