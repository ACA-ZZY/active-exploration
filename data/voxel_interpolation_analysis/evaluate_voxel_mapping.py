#!/usr/bin/env python3
"""Crossing-voxel mapping evaluation for 3D random-field slope meshes.

Implements the Supplementary Fig. 6b evaluation protocol:
  1. Classify each grid-point-centered voxel [i-0.5, i+0.5]^3 against 8-node
     hexahedral finite elements using isoparametric Newton inversion of both
     the voxel center and its eight corners. Voxels enclosed within a single
     element inherit that element's value under all four methods; voxels that
     cross element boundaries (or lie partly outside) are evaluated on their
     grid centers by the four mapping methods:
       - nearest: nearest element center
       - linear:  Delaunay tetrahedral linear interpolation with nearest-center
                  fallback outside the convex hull or inside elongated
                  tetrahedra whose longest edge exceeds 2x the maximum element
                  edge among its four vertex elements
       - tps:     thin-plate-spline RBF (64 neighbors, degree 1, smoothing 0)
       - cubic:   cubic RBF (64 neighbors, degree 1, smoothing 0)
  2. Compute the 4x4x4 in-slope sub-volume weighted reference for crossing
     voxels from element face planes.
  3. Report crossing-voxel NRMSE normalized by the element-volume-weighted
     standard deviation of each finite-element field (friction angle and
     cohesion), decomposed into interior crossing, surface crossing (26-
     neighborhood boundary voxels), and all crossing voxels.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.interpolate import LinearNDInterpolator, RBFInterpolator, griddata
from scipy.ndimage import binary_erosion
from scipy.spatial import Delaunay, cKDTree

METHODS = ("nearest", "linear", "tps", "cubic")
NAT = np.array(
    [
        [-1, -1, -1],
        [1, -1, -1],
        [1, 1, -1],
        [-1, 1, -1],
        [-1, -1, 1],
        [1, -1, 1],
        [1, 1, 1],
        [-1, 1, 1],
    ],
    dtype=np.float64,
)
FACES = (
    (0, 1, 2, 3),
    (4, 5, 6, 7),
    (0, 1, 5, 4),
    (1, 2, 6, 5),
    (2, 3, 7, 6),
    (3, 0, 4, 7),
)
HEX_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)
TET_PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
TETS = ((0, 1, 3, 4), (1, 2, 3, 6), (1, 4, 5, 6), (3, 4, 6, 7), (1, 3, 4, 6))


def hex_shape(xi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Trilinear 8-node hexahedral shape functions and derivatives."""
    a = 1.0 + xi[:, None, :] * NAT[None, :, :]
    n = a.prod(axis=2) / 8.0
    dn = np.empty((len(xi), 8, 3), dtype=np.float64)
    dn[..., 0] = NAT[None, :, 0] * a[..., 1] * a[..., 2] / 8.0
    dn[..., 1] = NAT[None, :, 1] * a[..., 0] * a[..., 2] / 8.0
    dn[..., 2] = NAT[None, :, 2] * a[..., 0] * a[..., 1] / 8.0
    return n, dn


def natural_coords(
    xe: np.ndarray,
    points: np.ndarray,
    *,
    iters: int = 30,
) -> tuple[np.ndarray, np.ndarray]:
    """Invert isoparametric map for points inside candidate hexahedral elements."""
    xi = np.zeros_like(points, dtype=np.float64)
    for _ in range(iters):
        n, dn = hex_shape(xi)
        residual = np.einsum("pn,pnd->pd", n, xe) - points
        jac = np.einsum("pnd,pne->pde", xe, dn)
        good = np.abs(np.linalg.det(jac)) > 1e-12
        dxi = np.zeros_like(xi)
        if np.any(good):
            dxi[good] = np.linalg.solve(jac[good], -residual[good][..., None])[..., 0]
        xi = np.clip(xi + dxi, -5.0, 5.0)
        if np.max(np.abs(dxi)) < 1e-12:
            break
    n, _ = hex_shape(xi)
    converged = np.linalg.norm(np.einsum("pn,pnd->pd", n, xe) - points, axis=1) < 1e-7
    return xi, converged


def classify_voxels(
    nodes: np.ndarray,
    elems: np.ndarray,
    centers: np.ndarray,
    grid: np.ndarray,
    *,
    k_candidates: int = 8,
    tol: float = 1e-6,
    chunk: int = 400_000,
) -> tuple[np.ndarray, np.ndarray, dict[str, float | int]]:
    """Classify grid-point-centered unit voxels into enclosed (0) vs crossing (1)."""
    nodes = np.asarray(nodes, dtype=np.float64)
    elems = np.asarray(elems, dtype=np.int64)
    centers = np.asarray(centers, dtype=np.float64)
    grid_f = np.asarray(grid, dtype=np.float64)
    xall = nodes[elems]
    k = min(int(k_candidates), len(centers))
    _, cand = cKDTree(centers).query(grid_f, k=k)
    if k == 1:
        cand = cand[:, None]

    n_vox = len(grid_f)
    count = np.zeros(n_vox, dtype=np.int64)
    owner = np.full(n_vox, -1, dtype=np.int64)
    pts = np.repeat(grid_f, k, axis=0)
    ce = cand.reshape(-1)
    vox_all = np.repeat(np.arange(n_vox), k)

    for start in range(0, len(pts), chunk):
        end = start + chunk
        e = ce[start:end]
        xi, conv = natural_coords(xall[e], pts[start:end])
        inside = conv & np.all(np.abs(xi) <= 1.0 + tol, axis=1)
        vox = vox_all[start:end]
        np.add.at(count, vox[inside], 1)
        owner[vox[inside]] = e[inside]

    center_cls = np.where(count == 1, 0, np.where(count >= 2, 1, 2))
    cand_vox = np.flatnonzero(center_cls == 0)
    corner_offs = np.array(
        [[dx, dy, dz] for dx in (-0.5, 0.5) for dy in (-0.5, 0.5) for dz in (-0.5, 0.5)],
        dtype=np.float64,
    )
    whole = np.zeros(n_vox, dtype=bool)
    step = max(1, chunk // 8)
    for start in range(0, len(cand_vox), step):
        v = cand_vox[start:start + step]
        corners = (grid_f[v][:, None, :] + corner_offs[None, :, :]).reshape(-1, 3)
        e = np.repeat(owner[v], 8)
        xi, conv = natural_coords(xall[e], corners)
        ok = (conv & np.all(np.abs(xi) <= 1.0 + tol, axis=1)).reshape(-1, 8).all(axis=1)
        whole[v[ok]] = True

    cls = np.where(whole, 0, 1).astype(np.int8)
    summary = {
        "voxels": int(n_vox),
        "enclosed_share": float(whole.mean()),
        "crossing_share": float((~whole).mean()),
        "center_in_one_element_but_voxel_crosses": float(((center_cls == 0) & ~whole).mean()),
        "center_on_element_interface": float((center_cls == 1).mean()),
        "center_outside_all_elements": float((center_cls == 2).mean()),
    }
    return cls, owner, summary


def element_face_planes(nodes: np.ndarray, elems: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Outward unit normals and face centers for each hexahedral element."""
    xe = nodes[elems]
    cen = xe.mean(axis=1)
    normals, points = [], []
    for face in FACES:
        q = xe[:, face]
        n = np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1])
        n = n / np.linalg.norm(n, axis=1, keepdims=True)
        p = q.mean(axis=1)
        flip = np.einsum("ed,ed->e", n, cen - p) > 0
        n[flip] *= -1.0
        normals.append(n)
        points.append(p)
    return np.stack(normals, axis=1), np.stack(points, axis=1)


def compute_volume_reference(
    nodes: np.ndarray,
    elems: np.ndarray,
    centers: np.ndarray,
    grid: np.ndarray,
    vals: np.ndarray,
    cls: np.ndarray,
    owner: np.ndarray,
    *,
    n_sub: int = 4,
    k_candidates: int = 40,
    chunk: int = 8000,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute N x N x N in-slope sub-volume weighted reference for all voxels."""
    nodes = np.asarray(nodes, dtype=np.float64)
    elems = np.asarray(elems, dtype=np.int64)
    centers = np.asarray(centers, dtype=np.float64)
    grid_f = np.asarray(grid, dtype=np.float64)
    vals_2d = np.asarray(vals, dtype=np.float64)
    squeeze = vals_2d.ndim == 1
    if squeeze:
        vals_2d = vals_2d[:, None]

    nrm, pts = element_face_planes(nodes, elems)
    off = (np.arange(n_sub) + 0.5) / n_sub - 0.5
    sub = np.array([[a, b, c] for a in off for b in off for c in off], dtype=np.float64)
    cross = np.flatnonzero(cls != 0)
    k = min(int(k_candidates), len(centers))

    ref = vals_2d[np.maximum(owner, 0)].copy()
    inside_frac = np.ones(len(grid_f), dtype=np.float64)
    if len(cross) > 0:
        _, cand = cKDTree(centers).query(grid_f[cross], k=k)
        if k == 1:
            cand = cand[:, None]
        for start in range(0, len(cross), chunk):
            v = cross[start:start + chunk]
            p = grid_f[v][:, None, :] + sub[None]
            elem = np.full(p.shape[:2], -1, dtype=np.int64)
            for j in range(k):
                e = cand[start:start + chunk, j]
                d = (
                    np.einsum("nmd,nfd->nmf", p, nrm[e])
                    - np.einsum("nfd,nfd->nf", pts[e], nrm[e])[:, None, :]
                )
                hit = (d <= 1e-9).all(axis=2) & (elem < 0)
                elem[hit] = np.broadcast_to(e[:, None], elem.shape)[hit]
            ok = elem >= 0
            cnt = ok.sum(axis=1)
            inside_frac[v] = cnt / sub.shape[0]
            w = np.where(ok, 1.0, 0.0)
            ve = vals_2d[np.maximum(elem, 0)]
            ref[v] = (ve * w[..., None]).sum(axis=1) / np.maximum(cnt, 1)[:, None]

    return (ref[:, 0] if squeeze else ref), inside_frac


def element_max_edge(nodes: np.ndarray, elems: np.ndarray) -> np.ndarray:
    """Maximum edge length of each 8-node hexahedral element."""
    xe = nodes[elems]
    return np.max([np.linalg.norm(xe[:, a] - xe[:, b], axis=1) for a, b in HEX_EDGES], axis=0)


def element_volumes(nodes: np.ndarray, elems: np.ndarray) -> np.ndarray:
    """Hexahedral element volumes via five-tetrahedron decomposition."""
    xe = nodes[elems]
    return sum(
        np.abs(
            np.einsum(
                "ed,ed->e",
                xe[:, b] - xe[:, a],
                np.cross(xe[:, c] - xe[:, a], xe[:, d] - xe[:, a]),
            )
        )
        / 6.0
        for a, b, c, d in TETS
    )


def map_crossing_voxels(
    method: str,
    nodes: np.ndarray,
    elems: np.ndarray,
    centers: np.ndarray,
    grid: np.ndarray,
    vals: np.ndarray,
    cls: np.ndarray,
    owner: np.ndarray,
    *,
    long_tet_factor: float = 2.0,
    rbf_neighbors: int = 64,
) -> tuple[np.ndarray, dict[str, float]]:
    """Map element-centered parameters onto the voxel grid under one method."""
    if method not in METHODS:
        raise ValueError(f"unsupported mapping method: {method}")
    vals_2d = np.asarray(vals, dtype=np.float64)
    squeeze = vals_2d.ndim == 1
    if squeeze:
        vals_2d = vals_2d[:, None]
    centers = np.asarray(centers, dtype=np.float64)
    grid_f = np.asarray(grid, dtype=np.float64)

    single = cls == 0
    out = np.empty((len(cls), vals_2d.shape[1]), dtype=np.float64)
    out[single] = vals_2d[owner[single]]
    query = grid_f[~single]
    meta: dict[str, float] = {}

    t0 = time.perf_counter()
    if len(query) > 0:
        if method == "nearest":
            out[~single] = griddata(centers, vals_2d, query, method="nearest")
        elif method == "linear":
            h = element_max_edge(nodes, elems)
            tri = Delaunay(centers)
            simplices = tri.simplices
            longest = np.max(
                [np.linalg.norm(centers[simplices[:, a]] - centers[simplices[:, b]], axis=1) for a, b in TET_PAIRS],
                axis=0,
            )
            long_tet = longest > float(long_tet_factor) * h[simplices].max(axis=1)
            lin = LinearNDInterpolator(tri, vals_2d)(query)
            outside = np.any(~np.isfinite(lin), axis=1)
            simplex_id = tri.find_simplex(query)
            is_long = ~outside & (simplex_id >= 0) & long_tet[np.maximum(simplex_id, 0)]
            fallback = outside | is_long
            if np.any(fallback):
                lin[fallback] = griddata(centers, vals_2d, query[fallback], method="nearest")
            out[~single] = lin
            meta["long_tet_share_of_crossing"] = float(np.mean(is_long))
            meta["outside_hull_share_of_crossing"] = float(np.mean(outside))
            meta["long_tet_share_of_all"] = float(np.sum(is_long) / len(cls))
        else:
            kernel = {"tps": "thin_plate_spline", "cubic": "cubic"}[method]
            k_eff = min(int(rbf_neighbors), len(centers))
            rbf = RBFInterpolator(
                centers, vals_2d, kernel=kernel, degree=1, neighbors=k_eff, smoothing=0.0
            )
            out[~single] = rbf(query)
    meta["runtime_s"] = float(time.perf_counter() - t0)
    return (out[:, 0] if squeeze else out), meta


def compute_crossing_nrmse(
    mapped: np.ndarray,
    reference: np.ndarray,
    nodes: np.ndarray,
    elems: np.ndarray,
    vals: np.ndarray,
    grid: np.ndarray,
    cls: np.ndarray,
    shape: tuple[int, int, int] | None = None,
) -> dict[str, dict[str, float]]:
    """Compute crossing-voxel NRMSE normalized by element-volume-weighted SD."""
    mapped_2d = np.asarray(mapped, dtype=np.float64)
    ref_2d = np.asarray(reference, dtype=np.float64)
    vals_2d = np.asarray(vals, dtype=np.float64)
    if mapped_2d.ndim == 1:
        mapped_2d = mapped_2d[:, None]
        ref_2d = ref_2d[:, None]
        vals_2d = vals_2d[:, None]

    vol = element_volumes(nodes, elems)
    w = vol / vol.sum()
    sds = []
    for j in range(vals_2d.shape[1]):
        mu = float((w * vals_2d[:, j]).sum())
        sds.append(float(np.sqrt((w * (vals_2d[:, j] - mu) ** 2).sum())))

    grid_i = np.asarray(grid, dtype=np.int64)
    if shape is None:
        shape = tuple(int(grid_i[:, d].max()) + 1 for d in range(3))
    mask = np.zeros(shape, dtype=bool)
    mask[grid_i[:, 0], grid_i[:, 1], grid_i[:, 2]] = True
    surface = (
        mask & ~binary_erosion(np.pad(mask, 1), structure=np.ones((3, 3, 3)))[1:-1, 1:-1, 1:-1]
    )[grid_i[:, 0], grid_i[:, 1], grid_i[:, 2]]

    crossing = cls != 0
    regions = {
        "interior": crossing & ~surface,
        "surface": crossing & surface,
        "all_crossing": crossing,
    }
    report: dict[str, dict[str, float]] = {}
    for name, sel in regions.items():
        if not np.any(sel):
            report[name] = {"share": 0.0, "mean": float("nan")}
            continue
        per_ch = [
            float(np.sqrt(np.mean((mapped_2d[sel, j] - ref_2d[sel, j]) ** 2)) / sds[j])
            for j in range(vals_2d.shape[1])
        ]
        entry: dict[str, float] = {"share": float(sel.mean()), "mean": float(np.mean(per_ch))}
        for j, val in enumerate(per_ch, start=1):
            entry[f"p{j}"] = val
        report[name] = entry
    return report


def evaluate_single_case(
    *,
    nodes: np.ndarray,
    elems: np.ndarray,
    centers: np.ndarray,
    grid: np.ndarray,
    vals: np.ndarray,
    methods: Iterable[str] = METHODS,
    shape: tuple[int, int, int] | None = None,
    n_sub: int = 4,
    long_tet_factor: float = 2.0,
    rbf_neighbors: int = 64,
) -> dict[str, object]:
    """Run voxel classification, sub-volume reference, and NRMSE evaluation."""
    cls, owner, cls_summary = classify_voxels(nodes, elems, centers, grid)
    ref, inside_frac = compute_volume_reference(
        nodes, elems, centers, grid, vals, cls, owner, n_sub=n_sub
    )
    results: dict[str, object] = {}
    for method in methods:
        mapped, meta = map_crossing_voxels(
            method,
            nodes,
            elems,
            centers,
            grid,
            vals,
            cls,
            owner,
            long_tet_factor=long_tet_factor,
            rbf_neighbors=rbf_neighbors,
        )
        metrics = compute_crossing_nrmse(mapped, ref, nodes, elems, vals, grid, cls, shape=shape)
        results[method] = {"metrics": metrics, "meta": meta}
    return {
        "classification": cls_summary,
        "mean_crossing_inside_fraction": float(np.mean(inside_frac[cls != 0])) if np.any(cls != 0) else 1.0,
        "methods": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate 3D crossing-voxel mapping methods on one FE mesh.")
    parser.add_argument("--nodes", type=Path, required=True, help=".npy array of node coordinates (N, 3) in voxel units")
    parser.add_argument("--elems", type=Path, required=True, help=".npy array of 0-based hexahedral node indices (E, 8)")
    parser.add_argument("--centers", type=Path, required=True, help=".npy array of element centers (E, 3) in voxel units")
    parser.add_argument("--grid", type=Path, required=True, help=".npy array of in-slope voxel indices (M, 3)")
    parser.add_argument("--vals", type=Path, required=True, help=".npy array of element material parameters (E, C)")
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    parser.add_argument("--n-sub", type=int, default=4, help="Sub-volume divisions per voxel edge (default: 4)")
    parser.add_argument("--out", type=Path, required=True, help="Output JSON report path")
    args = parser.parse_args(argv)

    summary = evaluate_single_case(
        nodes=np.load(args.nodes),
        elems=np.load(args.elems),
        centers=np.load(args.centers),
        grid=np.load(args.grid),
        vals=np.load(args.vals),
        methods=args.methods,
        n_sub=args.n_sub,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
