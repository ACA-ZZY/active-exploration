# Crossing-voxel mapping analysis (Supplementary Fig. 6b)

This directory contains the summary tables, metadata, vector figures, held-out finite-element material points, and reference evaluation script for the four-method voxel-mapping comparison across all ten 3D slope geometries (slope ratios `1:0.75` to `1:3.00`, 0.5 m voxel edge).

## Protocol summary

- Each voxel `(i, j, k)` is represented as the unit cube `[i - 0.5, i + 0.5]^3` centered on its grid point (0.5 m edge).
- Voxels fully enclosed inside a single hexahedral finite element (`27.7%–36.4%` across the ten slopes) inherit that element's value identically under all four methods.
- Crossing voxels (`63.6%–72.3%` of in-slope voxels; `54.6%–61.4%` interior crossing and `8.9%–11.5%` 26-connected surface crossing) are evaluated at their grid centers by:
  1. `nearest`: nearest element center
  2. `linear`: Delaunay tetrahedral linear interpolation, falling back to nearest element center outside the convex hull or inside elongated tetrahedra whose longest edge exceeds twice the longest edge of its four vertex elements
  3. `tps`: thin-plate-spline RBF (64 nearest neighbors, degree-1 polynomial, zero smoothing)
  4. `cubic`: cubic RBF (64 nearest neighbors, degree-1 polynomial, zero smoothing)
- Reference values on crossing voxels are volume-weighted averages over `4 x 4 x 4` sub-volumes lying inside the slope domain.
- Channel errors for friction angle (`p1`, degrees) and cohesion (`p2`, Pa) are normalized by the element-volume-weighted standard deviation of each finite-element field, averaged across both channels, and then averaged across the ten slope ratios.

## Files

| File | Description |
|---|---|
| `summary_crossing_voxel_nrmse.csv` | Mean crossing-voxel NRMSE (`all_crossing`, `interior`, `surface`) for all four methods and single-slope `1:2` runtime |
| `voxel_classification_by_slope.csv` | Per-slope voxel counts, enclosed/crossing shares, and Delaunay elongated-tetrahedron fallback shares (`1:0.75` to `1:3.00`) |
| `summary_crossing_sigma.json` | Full precision NRMSE summary, parameter SD ranges, and crossing-voxel share ranges |
| `timing_slope_1_2.json` | Mapping wall-clock timings on the `1:2` slope (`325,920` voxels, `226,110` crossing voxels, both channels) |
| `avgnorm_info_slope200.json` | Common normalized range used for the 3D `1:2` slope visualization panels |
| `data_units.json` | Units, voxel convention, and normalization metadata |
| `evaluate_voxel_mapping.py` | Standalone implementation of voxel classification, `4 x 4 x 4` sub-volume reference, four mapping methods, and crossing-voxel NRMSE |
| `heldout_material_points/` | Held-out finite-element material-point CSVs for the ten slope geometries |
| `scene_sources/` | Vector source figures (`voxel_mapping_3d_en.svg`, `voxel_interpolation_comparison.svg`) |
