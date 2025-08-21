# sat_green_builder.py
# turns a SATELLITE picture into our 2D grid and stores it in SQLite
# legend: 0=pin, 1=green, 2=fairway, 3=rough, 4=bunker, 5=penalty (water)

import io, json, time, zlib, sqlite3, argparse, math
from dataclasses import dataclass, asdict
from typing import Optional, Tuple, Dict
import numpy as np
from PIL import Image
from matplotlib import pyplot as plt

# optional: only needed for click calibration / picking pin


# --------------------- tiny utils ---------------------

def _compress_np(arr: np.ndarray) -> bytes:
    bio = io.BytesIO()
    np.save(bio, arr)
    return zlib.compress(bio.getvalue())

def _decompress_np(blob: bytes) -> np.ndarray:
    data = zlib.decompress(blob)
    return np.load(io.BytesIO(data), allow_pickle=False)

def _rgb_to_hsv(img: np.ndarray) -> np.ndarray:
    # img: HxWx3 in [0..255]
    f = img.astype(np.float32) / 255.0
    r, g, b = f[...,0], f[...,1], f[...,2]
    cmax = np.max(f, axis=-1)
    cmin = np.min(f, axis=-1)
    diff = cmax - cmin + 1e-6
    # hue
    h = np.zeros_like(cmax)
    mask = cmax == r
    h[mask] = (60 * ((g[mask] - b[mask]) / diff[mask]) + 360) % 360
    mask = cmax == g
    h[mask] = (60 * ((b[mask] - r[mask]) / diff[mask]) + 120) % 360
    mask = cmax == b
    h[mask] = (60 * ((r[mask] - g[mask]) / diff[mask]) + 240) % 360
    s = diff / (cmax + 1e-6)
    v = cmax
    return np.stack([h, s, v], axis=-1)

def _rgb_to_lab(img: np.ndarray) -> np.ndarray:
    # lightweight sRGB->Lab (good enough for clustering)
    f = img.astype(np.float32) / 255.0
    def gamma(u):
        return np.where(u <= 0.04045, u/12.92, ((u+0.055)/1.055)**2.4)
    r, g, b = gamma(f[...,0]), gamma(f[...,1]), gamma(f[...,2])
    X = 0.4124*r + 0.3576*g + 0.1805*b
    Y = 0.2126*r + 0.7152*g + 0.0722*b
    Z = 0.0193*r + 0.1192*g + 0.9505*b
    Xn, Yn, Zn = 0.95047, 1.00000, 1.08883
    x, y, z = X/Xn, Y/Yn, Z/Zn
    def ffun(t):
        eps = 216/24389
        k = 24389/27
        return np.where(t > eps, np.cbrt(t), (k*t + 16)/116)
    fx, fy, fz = ffun(x), ffun(y), ffun(z)
    L = 116*fy - 16
    a = 500*(fx - fy)
    b = 200*(fy - fz)
    return np.stack([L, a, b], axis=-1)

def _kmeans(data: np.ndarray, k: int, iters: int = 20, seed: int = 42):
    rng = np.random.default_rng(seed)
    idx = rng.choice(data.shape[0], size=k, replace=False)
    centroids = data[idx]
    for _ in range(iters):
        d2 = ((data[:,None,:] - centroids[None,:,:])**2).sum(axis=2)
        labels = d2.argmin(axis=1)
        for j in range(k):
            mask = labels == j
            if np.any(mask):
                centroids[j] = data[mask].mean(axis=0)
    return labels, centroids

def _downscale_max_side(img: Image.Image, max_side=1024) -> Image.Image:
    w, h = img.size
    m = max(w, h)
    if m <= max_side:
        return img
    scale = max_side / m
    return img.resize((int(w*scale), int(h*scale)), Image.BILINEAR)

# --------------------- storage ---------------------

@dataclass
class GreenMeta:
    name: str
    width: int
    height: int
    cell_size_ft: float
    ft_per_pixel: float
    pin_rc: Tuple[int,int]
    notes: Optional[str] = None

class GreenDB:
    def __init__(self, path="greens.db"):
        self.path = path
        self._ensure()

    def _ensure(self):
        con = sqlite3.connect(self.path)
        c = con.cursor()
        c.execute("""
        CREATE TABLE IF NOT EXISTS greens(
          id INTEGER PRIMARY KEY,
          name TEXT,
          width INT,
          height INT,
          cell_size_ft REAL,
          created_at REAL,
          meta_json TEXT,
          image BLOB
        )""")
        c.execute("""CREATE TABLE IF NOT EXISTS matrices(
          green_id INT,
          matrix_npz BLOB
        )""")
        con.commit()
        con.close()

    def save(self, matrix: np.ndarray, meta: GreenMeta, raw_image_path: Optional[str]) -> int:
        img_blob = None
        if raw_image_path:
            with open(raw_image_path, "rb") as f:
                img_blob = f.read()
        con = sqlite3.connect(self.path)
        c = con.cursor()
        c.execute("INSERT INTO greens(name,width,height,cell_size_ft,created_at,meta_json,image) VALUES (?,?,?,?,?,?,?)",
            (meta.name, meta.width, meta.height, meta.cell_size_ft, time.time(), json.dumps(asdict(meta)), img_blob))
        gid = c.lastrowid
        c.execute("INSERT INTO matrices(green_id, matrix_npz) VALUES (?,?)", (gid, _compress_np(matrix)))
        con.commit()
        con.close()
        return gid

    def load(self, green_id: int):
        con = sqlite3.connect(self.path)
        c = con.cursor()
        c.execute("SELECT name,width,height,cell_size_ft,created_at,meta_json,image FROM greens WHERE id=?", (green_id,))
        row = c.fetchone()
        if not row:
            con.close()
            raise KeyError("green id not found")
        c.execute("SELECT matrix_npz FROM matrices WHERE green_id=?", (green_id,))
        row2 = c.fetchone()
        con.close()
        matrix = _decompress_np(row2[0])
        meta = GreenMeta(**json.loads(row[5]))
        return matrix, meta, row[6]

# --------------------- main pipeline ---------------------

class SatelliteToGrid:
    # simple color hints for mapping clusters -> golf codes
    # tweak if your imagery has different tones
    HINTS = {
        "water_h": (180, 260),  # blue hue range in degrees
        "water_s_min": 0.2,
        "bunker_L_min": 70.0,   # bright-ish sand in Lab
        "bunker_S_max": 0.35,   # low saturation
        "green_h": (60, 160),   # green-ish hue range
    }

    def __init__(self, ft_per_pixel: Optional[float], known_distance_ft: Optional[float]):
        self.ft_per_pixel = ft_per_pixel
        self.known_distance_ft = known_distance_ft

    def _calibrate_by_clicks(self, img_path: str) -> float:
        img = Image.open(img_path).convert("RGB")
        arr = np.array(img)
        plt.imshow(arr); plt.title("Click two points with known distance (ft)"); pts = plt.ginput(2); plt.close()
        if len(pts) != 2: raise ValueError("need 2 clicks")
        (x1,y1),(x2,y2) = pts
        px = float(np.hypot(x2-x1, y2-y1))
        if px <= 0: raise ValueError("zero pixel distance")
        return self.known_distance_ft / px

    def _pick_pin(self, mode: str, img: Image.Image, label_img: np.ndarray) -> Tuple[int,int]:
        # mode: center | click
        if mode == "click":
            arr = np.array(img)
            plt.imshow(arr); plt.title("Click the pin"); pt = plt.ginput(1); plt.close()
            if len(pt) != 1: raise ValueError("need 1 click")
            x,y = pt[0]
            return int(round(y)), int(round(x))  # row, col
        # center of main green-ish blob
        mask_greenish = np.isin(label_img, [1,2])  # green or fairway
        ys, xs = np.where(mask_greenish)
        if len(ys) == 0:
            # fallback: center of image
            h, w = label_img.shape
            return h//2, w//2
        r = int(np.median(ys)); c = int(np.median(xs))
        return r, c

    def _segment_kmeans(self, img_arr: np.ndarray, k=6):
        hsv = _rgb_to_hsv(img_arr)
        lab = _rgb_to_lab(img_arr)
        feats = np.concatenate([lab, hsv], axis=-1).reshape(-1, 6)
        labels, cents = _kmeans(feats, k=k, iters=25, seed=123)
        return labels.reshape(img_arr.shape[:2]), cents

    def _map_clusters_to_codes(self, img_arr: np.ndarray, labels: np.ndarray, cents: np.ndarray) -> np.ndarray:
        H, W = labels.shape
        out = np.zeros((H,W), dtype=np.uint8)
        # find mean RGB/HSV/Lab per cluster for rules
        means_rgb = []
        hsv = _rgb_to_hsv(img_arr)
        lab = _rgb_to_lab(img_arr)
        for j in range(cents.shape[0]):
            m = labels == j
            if not np.any(m):
                means_rgb.append((np.array([0,0,0.]), np.array([0,0,0.]), np.array([0,0,0.])))
                continue
            means_rgb.append((img_arr[m].mean(axis=0), hsv[m].mean(axis=0), lab[m].mean(axis=0)))

        # pick clusters
        water_ids = set()
        bunker_ids = set()
        greenish_ids = set()
        # rules
        for j, (mRGB, mHSV, mLAB) in enumerate(means_rgb):
            # water (blue): hue in range + decent saturation
            if self.HINTS["water_h"][0] <= mHSV[0] <= self.HINTS["water_h"][1] and mHSV[1] >= self.HINTS["water_s_min"]:
                water_ids.add(j); continue
            # bunker: bright and low saturation
            if mLAB[0] >= self.HINTS["bunker_L_min"] and mHSV[1] <= self.HINTS["bunker_S_max"]:
                bunker_ids.add(j); continue
            # green-ish hue band
            if self.HINTS["green_h"][0] <= mHSV[0] <= self.HINTS["green_h"][1]:
                greenish_ids.add(j); continue

        # assign defaults: everything else -> rough
        out[:] = 3

        # mark water/bunker
        for j in water_ids:  out[labels == j] = 5
        for j in bunker_ids: out[labels == j] = 4

        # split greenish clusters into green vs fairway by brightness
        greenish_list = list(greenish_ids)
        if greenish_list:
            # brighter -> fairway, darker -> roughy green; we want 1=green, 2=fairway
            # use Lab L channel
            Ls = []
            for j in greenish_list:
                m = labels == j
                Ls.append((_rgb_to_lab(img_arr[m]).mean(axis=0)[0], j))
            # sort by L
            Ls.sort()  # dark -> light
            # bottom half -> "green" (1), top half -> "fairway" (2)
            split = max(1, len(Ls)//2)
            green_ids = {j for _, j in Ls[:split]}
            fairway_ids = {j for _, j in Ls[split:]}
            for j in green_ids:   out[labels == j] = 1
            for j in fairway_ids: out[labels == j] = 2

        return out

    def _rasterize(self, label_img: np.ndarray, ft_per_pixel: float, cell_size_ft: float) -> Tuple[np.ndarray, float]:
        # if pixels per cell < 1, we just keep per-pixel resolution (effective cell size = ft_per_pixel)
        ppc = int(round(cell_size_ft / ft_per_pixel))
        if ppc <= 1:
            return label_img.copy(), float(ft_per_pixel)
        H, W = label_img.shape
        h2, w2 = H // ppc, W // ppc
        out = np.zeros((h2, w2), dtype=np.uint8)
        for i in range(h2):
            for j in range(w2):
                block = label_img[i*ppc:(i+1)*ppc, j*ppc:(j+1)*ppc]
                vals, counts = np.unique(block, return_counts=True)
                out[i, j] = vals[counts.argmax()]
        return out, cell_size_ft

    def build(self, image_path: str, name: str, cell_size_ft: float,
              pin_mode: str = "center") -> Tuple[np.ndarray, GreenMeta]:
        # load + gently downscale for speed
        img = Image.open(image_path).convert("RGB")
        img = _downscale_max_side(img, max_side=1200)
        arr = np.array(img)

        # scale
        if self.ft_per_pixel is not None:
            ft_per_pixel = float(self.ft_per_pixel)
        else:
            ft_per_pixel = self._calibrate_by_clicks(image_path)

        # kmeans segmentation
        labels, cents = self._segment_kmeans(arr, k=6)
        relabeled = self._map_clusters_to_codes(arr, labels, cents)

        # raster
        mat, eff_cell = self._rasterize(relabeled, ft_per_pixel, cell_size_ft)

        # pin
        pin_rc = self._pick_pin(pin_mode, img, relabeled)
        # map pin to raster cell
        ppc = max(1, int(round(cell_size_ft / ft_per_pixel)))
        pr = int(round(pin_rc[0] / ppc)); pc = int(round(pin_rc[1] / ppc))
        pr = max(0, min(mat.shape[0]-1, pr))
        pc = max(0, min(mat.shape[1]-1, pc))
        mat[pr, pc] = 0

        meta = GreenMeta(
            name=name,
            width=int(mat.shape[1]),
            height=int(mat.shape[0]),
            cell_size_ft=float(eff_cell),
            ft_per_pixel=float(ft_per_pixel),
            pin_rc=(pr, pc),
            notes="satellite->grid"
        )
        return mat, meta

# --------------------- CLI ---------------------

def main():
    ap = argparse.ArgumentParser(description="Build 2D green matrix from SAT image and store to SQLite")
    ap.add_argument("image", help="path to satellite image (top-down)")
    ap.add_argument("name", help="name for this green (e.g., 'Pebble-7')")
    ap.add_argument("--db", default="greens.db", help="sqlite db path")
    ap.add_argument("--cell-ft", type=float, default=1.0, help="target cell size in feet (default 1.0)")
    ap.add_argument("--ft-per-pixel", type=float, default=None, help="feet per pixel (if known)")
    ap.add_argument("--known-distance-ft", type=float, default=None, help="click-calibrate using this real distance in feet")
    ap.add_argument("--pin", choices=["center","click"], default="center", help="how to set pin (satellite usually center)")
    args = ap.parse_args()

    builder = SatelliteToGrid(ft_per_pixel=args.ft_per_pixel, known_distance_ft=args.known_distance_ft)
    mat, meta = builder.build(args.image, args.name, cell_size_ft=args.cell_ft, pin_mode=args.pin)

    db = GreenDB(args.db)
    gid = db.save(mat, meta, raw_image_path=args.image)

    print("Saved green id:", gid)
    print("Matrix size (HxW):", mat.shape)
    print("Pin (r,c):", meta.pin_rc)
    # quick sanity print of class counts
    vals, cnts = np.unique(mat, return_counts=True)
    print("Class counts:", dict(zip(map(int,vals), map(int,cnts))))

if __name__ == "__main__":
    main()