from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.filters import threshold_otsu
from skimage.segmentation import watershed

COLUMNS = ("centroid_x", "centroid_y", "area_px",
           "major_axis_px", "minor_axis_px", "orientation_deg")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


@dataclass(frozen=True)
class Params:
    """Isti parametri vaze za sve slike; duzine su u pikselima."""
    blur_sigma: float = 2.5      # potiskuje sum i ogrebotine od poliranja
    green_weight: float = 0.10   # udio zelenog kanala u mapi metalnosti
    otsu_scale: float = 1.0      # mnozilac globalnog praga
    local_window: int = 151      # prozor lokalnog praga
    local_weight: float = 0.10   # udio lokalnog praga u konacnom
    crack_green: float = 0.15    # udio zelenog kanala u mapi za pukotine
    crack_width: int = 21        # najveca sirina pukotine
    crack_depth: float = 0.20    # relativni pad osvijetljenosti u pukotini
    open_radius: int = 3         # prekida tanke mostove medju cesticama
    mask_open: int = 2           # blaze otvaranje pune maske
    grow_radius: float = 4.0     # koliko se jezgro siri nazad do ivice cestice
    hole_area: int = 2000        # manje rupe u cestici se popunjavaju
    dist_sigma: float = 3.0      # glacanje transformacije rastojanja
    neck_ratio: float = 0.35     # suzenje ispod ovog odnosa razdvaja cestice
    contact_ratio: float = 0.50  # dug zajednicki rub u odnosu na manju cesticu -> ista cestica
    crack_snap: float = 2.0      # koliko granice regiona prate tamne linije
    crack_power: float = 6.0     # koliko tamna granica otezava spajanje
    min_area: int = 60           # manji regioni se smatraju sumom


def metal_maps(image: np.ndarray, p: Params) -> tuple[np.ndarray, np.ndarray]:
    #Vraca (mapa za prag, mapa za pukotine).
    smooth = cv2.GaussianBlur(image, (0, 0), p.blur_sigma).astype(np.float32)
    _, green, red = cv2.split(smooth)
    return ((1 - p.green_weight) * red + p.green_weight * green,
            (1 - p.crack_green) * red + p.crack_green * green)


def clean(mask: np.ndarray, radius: int, hole_area: int) -> np.ndarray:
    if radius:
        size = 2 * radius + 1
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(1 - mask, connectivity=4)
    small = stats[:, cv2.CC_STAT_AREA] < hole_area
    small[0] = False
    mask[small[labels]] = 1
    return mask


def foreground(metal: np.ndarray, crack: np.ndarray, p: Params) -> tuple[np.ndarray, ...]:
    otsu = threshold_otsu(metal) * p.otsu_scale
    local = cv2.blur(metal, (p.local_window, p.local_window))
    threshold = (1 - p.local_weight) * otsu + p.local_weight * local
    raw = (metal > threshold).astype(np.uint8)

    # pukotina: tamna linija u odnosu na svijetlu okolinu, i kad je iznad praga
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (p.crack_width, p.crack_width))
    closed = cv2.morphologyEx(crack, cv2.MORPH_CLOSE, kernel)
    relative = crack / np.maximum(closed, 1)
    core = raw & (relative >= 1 - p.crack_depth).astype(np.uint8)
    return (clean(raw, p.mask_open, p.hole_area),
            clean(core, p.open_radius, p.hole_area), relative)


def grow(labels: np.ndarray, mask: np.ndarray, p: Params) -> np.ndarray:
    distance, (iy, ix) = ndi.distance_transform_edt(labels == 0, return_indices=True)
    near = (labels == 0) & (mask > 0) & (distance <= p.grow_radius)
    grown = labels.copy()
    grown[near] = labels[iy[near], ix[near]]
    return grown


def split_touching(mask: np.ndarray, relative: np.ndarray, p: Params) -> np.ndarray:
    # rub slike ne smije da se ponasa kao ivica cestice
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_REPLICATE)
    dist = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
    dist = cv2.GaussianBlur(dist, (0, 0), p.dist_sigma)
    components, _ = ndi.label(mask)
    peaks = peak_local_max(dist, min_distance=4, labels=components, exclude_border=False)
    markers = np.zeros(mask.shape, np.int32)
    markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    # granice regiona treba da prate tamne linije
    lightness = cv2.erode(relative, np.ones((5, 5), np.uint8))
    labels = watershed(-dist * lightness ** p.crack_snap, markers, mask=mask.astype(bool))
    n = labels.max() + 1

    # za svaki par susjeda: sedlo (najveca vrijednost rastojanja duz granice),
    # duzina zajednicke granice i njena svjetlina
    pairs, values, lights = [], [], []
    for a, b, da, db, light in (
            (labels[:, :-1], labels[:, 1:], dist[:, :-1], dist[:, 1:], lightness[:, 1:]),
            (labels[:-1], labels[1:], dist[:-1], dist[1:], lightness[1:])):
        touch = (a != b) & (a > 0) & (b > 0)
        lo, hi = np.minimum(a[touch], b[touch]), np.maximum(a[touch], b[touch])
        pairs.append(lo.astype(np.int64) * n + hi)
        values.append(np.minimum(da[touch], db[touch]))
        lights.append(light[touch])
    keys, inverse, contact = np.unique(
        np.concatenate(pairs), return_inverse=True, return_counts=True)
    saddle = np.zeros(len(keys))
    np.maximum.at(saddle, inverse, np.concatenate(values))

    # koliko je granica tamnija od unutrasnjosti susjednih regiona (1 = nimalo)
    edge = np.bincount(inverse, np.concatenate(lights)) / contact
    inside = np.ones(n)
    inside[1:] = ndi.mean(lightness, labels, np.arange(1, n))
    fade = np.minimum(1, edge / np.minimum(inside[keys // n], inside[keys % n]))
    link = fade ** p.crack_power
    peak = np.zeros(n)
    peak[1:] = ndi.maximum(dist, labels, np.arange(1, n))
    parent = np.arange(n)

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for k in np.argsort(-saddle * link):          # od najsirih veza ka najuzim
        a, b = find(keys[k] // n), find(keys[k] % n)
        if a != b and (
                link[k] * saddle[k] > p.neck_ratio * min(peak[a], peak[b])
                or link[k] * contact[k] > p.contact_ratio * 2 * min(peak[a], peak[b])):
            if peak[a] < peak[b]:
                a, b = b, a
            parent[b] = a
    return np.array([find(i) for i in range(n)])[labels]


def measure(labels: np.ndarray, p: Params) -> list[tuple[float, ...]]:
    rows = []
    for index, window in enumerate(ndi.find_objects(labels), start=1):
        if window is None:
            continue
        region = (labels[window] == index).astype(np.uint8)
        area = int(region.sum())
        if area < p.min_area:
            continue
        contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        (x, y), (w, h), angle = cv2.minAreaRect(np.vstack(contours))
        # +1: konture prolaze kroz centre piksela
        w, h = w + 1, h + 1
        if w < h:
            w, h, angle = h, w, angle + 90
        rows.append((x + window[1].start, y + window[0].start, area, w, h, angle % 180))
    return rows


def detect(image: np.ndarray, p: Params = Params()) -> list[tuple[float, ...]]:
    mask, core, relative = foreground(*metal_maps(image, p), p)
    return measure(grow(split_touching(core, relative, p), mask, p), p)


def write_csv(path: Path, rows: list[tuple[float, ...]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        for x, y, area, major, minor, angle in rows:
            angle = round(angle, 2) % 180
            writer.writerow([f"{x:.2f}", f"{y:.2f}", area,
                             f"{major:.2f}", f"{minor:.2f}", f"{angle:.2f}"])


def draw(image: np.ndarray, rows: list[tuple[float, ...]]) -> np.ndarray:
    canvas = image.copy()
    for x, y, _, major, minor, angle in rows:
        box = cv2.boxPoints(((x, y), (major, minor), angle))
        cv2.polylines(canvas, [np.int32(np.round(box))], True, (102, 255, 102), 2)
    return canvas


def main() -> int:
    parser = argparse.ArgumentParser(description="Detekcija cestica -> CSV po slici.")
    parser.add_argument("images", type=Path, help="folder sa ulaznim slikama")
    parser.add_argument("output", type=Path, help="folder za izlazne CSV fajlove")
    parser.add_argument("--viz", type=Path, help="opciono: folder za slike sa ucrtanim okvirima")
    args = parser.parse_args()

    paths = sorted(f for f in args.images.iterdir() if f.suffix.lower() in EXTENSIONS)
    if not paths:
        parser.error(f"nema slika u folderu {args.images}")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.viz:
        args.viz.mkdir(parents=True, exist_ok=True)
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            parser.error(f"ne mogu da procitam sliku {path}")
        rows = detect(image)
        write_csv(args.output / f"{path.stem}.csv", rows)
        if args.viz:
            cv2.imwrite(str(args.viz / f"{path.stem}.jpg"), draw(image, rows))
        print(f"{path.name}: {len(rows)} cestica ({image.shape[1]}x{image.shape[0]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
