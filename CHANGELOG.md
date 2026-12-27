# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.7](https://github.com/OxideAV/oxideav-raster/compare/v0.1.6...v0.1.7) - 2026-12-27

### Other

- Require oxideav-core 0.3

## [0.1.6](https://github.com/OxideAV/oxideav-raster/compare/v0.1.5...v0.1.6) - 2026-11-20

### Added

- *(gradient)* conic (sweep) gradients through the gradient-paint route

### Fixed

- *(renderer)* group, soft-mask and cached-bitmap blits follow the compositing space
- *(filter)* displacement-map and image-source bilinear samplers work on premultiplied samples
- *(filter)* bilinear feOffset interpolates premultiplied samples
- *(cache)* lookups no longer serialise scene-band workers
- *(cache)* every budget-limited keyed group uses the cached bitmap's frame
- *(filter)* Gaussian blur and graph morphology run on premultiplied samples
- *(fill)* cancellation-free boundary-cell area for steep edges
- *(cache)* uncacheable keyed groups render in the cached bitmap's frame
- *(filter)* Gaussian kernel for a deviation whose square underflows is the identity
- *(stroke)* shared chord budget for round joins and caps, merged round dashes drawn solid
- total edge order in the supersampled kernel, explicit chord budgets, typed scene validation

### Other

- resolve the rustdoc link warnings; Send + Sync contract test
- r491 throughput tables, accuracy table, text-page cache verification
- stroke joins and hairlines at their extremes, flattening accuracy up to 10^7x
- *(fill)* strip chains stay in left-to-right order across strips and rows
- recycle scan, edge-table and contour buffers through per-thread scratch sets
- *(composite)* per-row blend dispatch, shared blit kernel, exact colour over transparent
- *(fill)* deliver each row as spans of covered pixels, skip the gaps
- *(parallel)* render_node shape bands against serial; trim the scene-band matrix
- *(renderer)* soft-mask windows render only the rows their scene band owns
- *(renderer)* scene-band parallelism under ExecutionContext, byte-identical at every budget
- *(cache)* cold-cache cost bound; GroupCache Debug prints statistics, not pixels
- *(clip)* windowed clip masks, nested clips intersect over their overlap
- *(cache)* bounded group offscreens, translation-independent keys, shareable byte-budgeted cache

### Added

- `ConicGradient` (stops laid out by angle around a centre: `t = ((θ − start_angle) mod 2π) / sweep`, a partial `sweep` completed by the spread method) with `eval_conic_gradient` / `_in` / `_lut`, `GradientGeometry::Conic` and `GradientPaint::conic`, painted through `fill_path_with_gradient` / `stroke_path_with_gradient` with `gradientUnits` and `gradientTransform` like the other paint servers. `oxideav-core`'s `Paint` has no such variant, so scenes cannot carry it yet.
- `tests/stroke_extremes.rs`: miter / bevel / round joins from 0.5° to 179.5° with miter limits from 1 to 100 (including 2 % either side of the limit each angle needs), pens from 5 px to 1/50 px hairlines and all three caps, against a point-membership reference on a 512-point lattice per pixel: worst pixel 3.4 of 255 levels (round joins, chord tolerance), 2.3 for hairlines.
- `tests/coverage_exact.rs::flattening_error_does_not_grow_with_scale`: a cubic magnified 60× to 10⁷× (device extents up to 10⁷ px) against the true curve clipped per pixel — worst boundary pixel 4.8 / 7.1 / 7.9 / 6.7 / 4.8 levels, mean 0.8 – 3.6, i.e. the 1/32 px chord tolerance at every zoom.
- `tests/text_cache.rs`: a 6 000-glyph page through the keyed-group cache under a counting allocator — a cold frame makes exactly one canvas-scale allocation (the output) and no other above 9 216 bytes; the cache holds at most (glyphs × sub-pixel phases) bitmaps however the page is scrolled; a budget a twelfth of the page's needs stays within its bytes, evicts, and renders the same picture.
- `Renderer::try_render` / `validate_frame`: a typed `RenderError::NonFiniteGeometry` (naming the offending part of the scene) for callers that want a NaN / ±∞ coordinate, transform, stroke parameter, gradient or opacity rejected at the API boundary instead of rendered with the affected segments dropped.

- `GroupCache`: a shareable, byte-budgeted (`DEFAULT_CACHE_BYTES` = 32 MiB, `with_max_bytes` / `set_max_bytes` / `with_max_entries`) LRU handle for `Group::cache_key` bitmaps, with `stats` / `reset_stats` / `clear`. `Renderer::with_group_cache` / `group_cache` keep one cache across frames and renderers; `Renderer::with_cache_bytes` sizes a private one; `CacheStats` gains `bytes`, `max_bytes`, `evictions`.
- `Renderer::cache_subpixel_grid` (`with_cache_subpixel_grid`, default `DEFAULT_CACHE_SUBPIXEL_GRID` = 4): keyed groups are placed on a ¼ px lattice so one bitmap serves every position with the same sub-pixel phase.
- `group_cache` fuzz target and `group_cache` bench.

### Changed

- `with_compositing_space(LinearRgb)` now also governs the blits of group-opacity offscreens, soft-masked subtrees and cached bitmaps (they used to mix encoded sRGB values whatever the setting): a keyed glyph and the same glyph without a key have the same weight in linear light (a half-covered black-on-white edge pixel read 128 keyed and 188 unkeyed), and a 50 % translucent black group over white reads 188. The default sRGB space is unaffected; non-normal blend modes still mix in sRGB.
- source-over onto a **fully transparent** destination pixel stores the source colour as given with the folded alpha, instead of rounding it through an 8-bit premultiplied value and back (which kept only log2(alpha) bits of it: a (20, 20, 24) edge pixel at alpha 10 came out as (26, 26, 26)). Paths, images, patterns, group / cached-bitmap / soft-mask blits all follow the rule. Anti-aliased edges drawn on a transparent canvas — and therefore every glyph bitmap, group offscreen and soft-mask window — now carry exact colour; pixels over a non-transparent destination are unchanged.
- group cache keys no longer include the whole-pixel part of the translation, and are compared structurally (key, linear transform bits, sub-pixel phase, pixel-affecting renderer settings) instead of through a 64-bit hash. A keyed group is drawn at its translation snapped to the sub-pixel grid (≤ ⅛ px per axis at the default; none on the grid) and is always composited as an isolated group, cached or not.
- the default cache is bounded by bytes, not by 256 entries; `Renderer::with_cache_capacity` still adds an entry limit. `CacheStats::capacity` reports `usize::MAX` without one.
- group-opacity and soft-mask offscreen images are rasterised at a window origin instead of the canvas origin, which can move a handful of anti-aliased pixels by one 8-bit coverage step (f32 rounding of device coordinates; measured on six nested clipped / translucent / masked 160 × 120 scenes: 1 differing byte in total with the exact-area kernel).

### Performance

Measured over the round on the `pipeline` scene set (1920 × 1080, Apple M5 Max, release; the baseline and the new build run alternately seven times on a machine shared with nine other builds, five frames per case and run; figures are the median over the runs of each run's median frame): 5 000 unkeyed glyphs 16.0 → 12.4 ms, keyed cold 11.2 → 8.5 ms, keyed warm 1.77 → 1.14 ms (4 workers: 8.5 → 1.0 ms); one 60 000-edge outline 30.6 → 20.8 ms; 20 000 shapes of 3–10 px 23.6 → 19.2 ms; 3 000 translucent discs 48.1 → 41.4 ms (under `Multiply`: 86.7 → 53.9 ms); 600 polylines stroked 1.5 px wide 59.0 → 40.7 ms, as 0.35 px hairlines 54.9 → 37.6 ms, dashed 173.6 → 138.3 ms; 300 wide curved strokes 116.3 → 94.7 ms; a translucent full-canvas linear gradient 16.3 → 9.3 ms; 120 three-level translucent group stacks 40.7 → 24.7 ms; 60 soft masks 23.8 → 18.7 ms; 150 doubly clipped groups 19.0 → 16.4 ms. Opaque gradients, images and pattern fills are within noise (1.01–1.04×). Full table in the README.

- exact-area scan, strip bookkeeping: the chains crossing a strip are kept in the previous strip's left-to-right order (across strips and across rows), chains that start inside a row wait in a list of their own and chains that end leave for good — instead of filtering every active chain and sorting the survivors from scratch for each strip. The strip order itself is now a function of the set of chains alone (top x, ties by chain index, runs of coincident tops stably by bottom x), so a row's coverage is independent of where the scan started. An insertion sort on the almost-sorted list replaces the general sort; it falls back to the standard sort under the same order when its move budget runs out. A fuzz-found outline with 7 500 chord chains inside one pixel row renders 2.4× faster (3 renders of 20 × 20: 0.79 → 0.33 s).
- per-shape allocations: the scan's row accumulators and work lists, the edge table's vertex / slope / chain arrays and the flattened contours' point buffers are recycled through per-thread scratch sets instead of being allocated, zeroed and freed for every path (a cold 6 000-glyph page requested 15 MB of small allocations besides its canvas). Output unchanged.
- source-over kernels: the blend mode and the compositing space are resolved once per row instead of once per pixel (a non-normal mode runs a straight-line instance of its formula; same arithmetic, same bytes), and group / cached-bitmap / soft-mask blits share the path compositor's kernel (reciprocal-table un-premultiply instead of three integer divisions per pixel).
- exact-area scan: a row's coverage is resolved and delivered as one span per separate piece of the shape (clusters of edges with outside between them, under the fill rule — an even-odd ring is two spans) instead of one range from the leftmost to the rightmost edge, so the zero pixels between the pieces of a wandering stroke, a dashed line or a hollow outline are neither converted nor composited; spans are trimmed of zero ends. Coverage values are unchanged apart from the accumulator no longer carrying its rounding residue from one piece into the next.
- `pipeline` bench: one workload per rasteriser stage (text through the group cache, many-edge and many-shape fills, thin / hairline / wide / dashed strokes, linear and radial gradients, images, patterns, nested clips, soft masks, nested group opacity, blend modes) on 1920 × 1080, ten of them also under a four-worker budget.
- group cache miss: the offscreen bitmap is the size of the group's analytic bounds (control-point hull, stroke reach, clip) instead of the canvas, with no bounding-box scan; hits share the bitmap instead of copying it. 300 keyed 16 px glyph groups on a 1206 × 2622 canvas: first frame 1 245 → 1.1 ms, steady state 1 227 → 0.26 ms (0.18 ms with a renderer per frame around a shared cache); four ~600 px keyed panels: first frame 24.1 → 6.9 ms, steady 2.2 → 1.1 ms (`BENCHMARKS.md`).
- group opacity and soft masks render into bounds ∩ canvas windows instead of canvas-sized buffers.
- scene-band parallelism under `Renderer::with_execution_context`: with a thread budget the canvas is cut into horizontal bands and each worker walks the whole scene in canvas coordinates (same outlines, same edge tables, same offscreen windows), restricted to its rows and skipping nodes whose bounds miss them — so scenes made of many small shapes scale too, not just single large fills. Byte-identical to the serial render at every budget (tested at 2 / 3 / 7 / 16 workers over nested clips, translucent and keyed groups, soft masks, images, dashed strokes, both coverage kernels, linear compositing, ordered dither and scene supersampling). 1080p illustration, 4 workers: 166–208 → 68 ms (serial: 166–197 ms).
- clip masks are windowed coverages (the clip path's own pixel box) instead of canvas-sized masks, and nested clips intersect over the overlap of their windows rather than over the whole canvas; output is byte-identical. 200 disc-clipped groups under an inherited clip on 1206 × 2622: 19.4 → 9.7 ms (`group_cache/clipped_groups200_nested`).

### Fixed

- group cache under a thread budget: every scene-band worker looked every keyed group up in the shared cache behind one mutex, each lookup also relinking the LRU list, bumping shared counters and a reference count — so a warm page of text got *slower* with every worker (5 000 keyed glyphs, 1920 × 1080: 1.8 ms serial, 8.5 ms with 4 workers). Lookups now take a shared lock and stamp the entry from an atomic clock (eviction reads the stamps: least recently used, exactly, through a sorted snapshot that tolerates entries used since); the workers of a frame read the entries that existed when it began from a published read-only copy of the map (no lock, bitmap borrowed, stamp written once per frame) and keep what the frame adds in a private map. Same page: 1.1 ms serial, 1.0 ms with 4 workers (the text occupies the top third of the canvas, i.e. mostly one band). `CacheStats` and eviction order are unchanged for serial rendering; within a threaded frame the bitmaps it used are equally recent.
- `gaussian_blur` / `gaussian_blur_edge` (and therefore `feGaussianBlur` in a `FilterGraph` and CSS `blur()`) blurred straight-alpha bytes channel by channel, so every soft edge next to transparent pixels was mixed with those pixels' colour bytes: an orange (255, 40, 0) shape on a transparent background got an edge of (85, 13, 0) at one-third alpha — a dark halo once composited. The blur now runs on premultiplied samples (Filter Effects 1 §9.1) and returns straight alpha: the colour is preserved and only alpha spreads. Opaque images are unchanged; `edgeMode = none` fades an image's border to transparent instead of to translucent black. `feMorphology` in a `FilterGraph` is likewise evaluated on premultiplied samples, and the bilinear samplers of `offset`, `displacement_map` and `image_source` interpolate premultiplied samples (a half-pixel shift of an opaque red edge gives red at half alpha, where it gave a half-dark red at half alpha — or a mix with whatever colour bytes the transparent neighbour held).
- exact-area kernel, steep edges: the area of a pixel cell left of an edge was evaluated as a difference of two antiderivative values divided by the edge's horizontal run; for an edge drifting a small fraction of a pixel per row the two values agree to six or seven digits, and single precision lost up to **5 of 255 coverage levels** per boundary pixel (600 long quadrilaterals with drifts of 10⁻¹ … 10⁻⁶ px per row, against polygon-clipping ground truth). The integral is now a sum of non-negative pieces (exact for an edge that stays inside one cell column); the same sweep is within the 0.5-level quantisation limit. `tests/coverage_exact.rs` checks the kernel against closed-form clipped-polygon areas on needles and ribbons down to 3 · 10⁻⁴ px wide, edges a hair from horizontal / vertical, sub-pixel specks, star polygons and half-pixel-lattice polygons.
- a keyed group that could not be cached (cache disabled with a zero budget, or a bitmap over a quarter of the budget) was rasterised in a canvas-clipped window at another origin than the cached bitmap, so the same scene could differ by one 8-bit coverage step in a few anti-aliased pixels depending on the cache budget (6 000-glyph page, `with_cache_bytes(0)` against the default). Such a group is now rasterised into a transient bitmap in the cached bitmap's own frame (only the rows on the canvas), which makes the picture independent of the budget bit for bit (`tests/text_cache.rs`). A group whose box exceeds four times its visible part is never cached at any budget and keeps using the clipped window.
- `gaussian_blur`: a standard deviation whose square underflows to zero (≈ 10⁻²³ and below) evaluated the centre tap as 0 / 0 and filled the image with NaN-derived pixels (assertion failure in debug builds; found by the scheduled `parse_filter_css` fuzz run through `drop-shadow()`). It is now the identity, the limit of the kernel.
- a cached bitmap could be reused by a renderer whose pixel-affecting settings (coverage kernel, blend mode, …) had changed since it was made.
- supersampled fill kernel: edges with a non-finite endpoint or slope are dropped before the edge sort, and both sorts compare with `total_cmp` — a path mixing NaN and `f32::MAX`-scale coordinates used to hand the standard library's sort a comparison that was not a total order (panic found by the scheduled `render_paths` fuzz run).
- curve flattening: the per-curve chord cap is now an explicit budget. It used to hold only in exact arithmetic — under a 10⁷⁶ px pen, rounding noise in the turning angles of sub-curves re-inflated every subdivision leaf to the maximum step count (2²⁸ points, out of memory).
- stroke outlines: the round joins and caps of one stroked contour share a chord budget (2²² chords; strokes with fewer than 4 096 vertices and dash ends are unaffected), and round-capped dashes whose caps merge within the flattening tolerance (gap² ≤ 4 · half-width / 32) are drawn as one solid round-joined stroke once there are more than 1 024 periods of them — 100 000 zero-length round dashes under a 2 · 10⁶ px pen used to build 3 GB of outline.
- stroked curves get their own chord budget (4 096 per curve): a 10¹⁰ px round-joined pen around an 8 px cubic rendered 20 × 20 pixels in 18 s, now 0.09 s.

## [0.1.5](https://github.com/OxideAV/oxideav-raster/compare/v0.1.4...v0.1.5) - 2026-11-07

### Added

- *(renderer)* linear-light compositing and scene supersampling options
- *(renderer)* band-parallel scan under the core ExecutionContext
- *(gradient)* exact row-wise gradient evaluation, optional ordered dither

### Fixed

- work bounds for huge pens and sub-pixel dashes; render_paths fuzz target
- *(stroke)* zero-length subpath caps, straddling arc polygons, join tests

### Other

- r484 benchmark tables, kernel algorithm docs, CHANGELOG summary
- monotone-chain scan converter, exact thick strokes
- *(composite)* stream path rows into exact integer source-over
- tolerance-bounded flattening, windowed coverage, user-space strokes
- *(gradient)* pin the full #6 transform stack against rsvg-convert ([#6](https://github.com/OxideAV/oxideav-raster/pull/6))
- API hygiene: non_exhaustive renderer / filter records and growable enums

### Changed

- `#[non_exhaustive]`: the enums `BlendMode`, `BlendFilterMode`, `CompositeOp`, `FilterColorSpace`, `InterpolationSpace`, `OffsetSampling`, `DisplacementSampling`, `ImageSourceSampling`, `ImageFilter`, `FilterFunction`, `FilterInput`, `FilterPrimitive` and `FilterParseError`; the records `Renderer`, `Pattern`, `ExtendedStroke`, `FilterStep`, `ComponentTransfer`, `ConvolveMatrix`, `Turbulence`, `DiffuseLighting`, `SpecularLighting`, `RasterizedSubtree` and `CacheStats`. Code outside the crate builds the records through their existing constructors / `Default` and `with_*` setters (fields stay public and assignable) and needs a `_ =>` arm when matching the enums. Enums whose value set the SVG filter / painting model fixes (`MorphologyOp`, `ColorMatrixOp`, `TransferFunc`, `ConvolveEdgeMode`, `TurbulenceType`, `StitchTiles`, `DisplacementChannel`, `LightSource`, `AspectRatioAlign`, `MeetOrSlice`, `ExtendedLineJoin`) and the value types (`AlphaMask`, `Subregion`, `PreserveAspectRatio`, `FlatContour`, `FocalRadialGradient`) are unchanged.

### Performance

- net for the round (`BENCHMARKS.md`): 1080p illustration 769 → 166 ms, 1080p text page 91 → 14 ms, 20 000 small shapes on 4K 731 → 29 ms, 4K linear / radial gradient 55 / 63 → 33 / 47 ms (9 ms with 4 workers), 256² star stroke 131 → 1.9 ms.
- curve flattening is driven by a rigorous device-pixel error bound (1/32 px, from the second-difference bound on the cubic's second derivative) instead of a 0.5 px chord-length rule: a radius-1000 px circle drops from ~12 600 to a few hundred segments while staying facet-free at any zoom. Curves whose control hull lies wholly beyond one side of the canvas are replaced by their chord (exact for fills; strokes use a reach-grown rectangle, dashed strokes are never culled).
- the exact-area kernel rasterizes into a window clipped to the shape's bounding box instead of a canvas-sized mask per path, so per-shape cost no longer scales with the canvas: 20 000 small shapes on a 4K canvas 731 → 26 ms, a 1080p text page 91 → 16 ms, a 1080p path-heavy illustration 769 → 275 ms (`benches/scenes.rs`, new).
- paths are painted straight from the scan converter, one coverage row at a time (no per-shape mask), and source-over is evaluated with exact integer shortcuts: rounding division by 255 via shift-add, the un-premultiply division by a reciprocal table (exhaustively tested equal), an opaque-backdrop path with no division, and for solid paints a 256-entry coverage table plus plain fills of fully covered runs. Output bytes are unchanged; the 1080p illustration goes 275 → 197 ms.
- linear / radial gradient paints are evaluated a row at a time: `t` is affine in the device position (set up in `f64`), and the stops are interpolated exactly per pixel from a precomputed segment list rather than through a 256-entry table (linearRGB re-encodes through a 4096-interval transfer table, < 0.01 level error). 4K full-canvas fills: linear 55 → 32 ms, radial 63 → 46 ms.
- the exact-area scan converter walks **y-monotone chains** instead of single edges: polyline vertices inside a chain no longer cut every pixel row into sub-strips. A strip whose chains are provably in a fixed left-to-right order (disjoint x-extents, or no sign change of their piecewise-linear x difference) is integrated per boundary as `Σ s_k · area-left-of-chain`, where boundaries between two inside (or two outside) regions cost nothing; only clusters of actually crossing chains fall back to vertex-and-crossing subdivision. Round / bevel joins trim their inner corner at the offset lines' intersection wherever both segments have room, so curve outlines stay crossing-free. The 1080p illustration goes 197 → 168 ms while now also building exact thick strokes (below).

### Fixed

- strokes are built in user space (SVG 2 §13.5) and mapped by the CTM: a 90° rotation no longer collapses the stroke width to zero (the width used the mean of the matrix diagonal), a 45° rotation no longer thins it by 1/√2, a non-uniform scale stretches the pen into the correct ellipse, and `stroke-dasharray` / `stroke-dashoffset` lengths are user units instead of device pixels.
- the strip-sort comparator used a tolerance rule that is not a total order, which the standard library may answer with a panic on large strips; the tolerance is now applied as a second pass over runs of coincident edges.
- edges are clipped to the raster window in double precision before they are stored, so vertices millions of pixels off-canvas no longer shift the visible part of their edges by a fraction of a pixel; the path transform is applied in double precision too.
- hard gradient stops (two stops at one offset) stay a one-pixel edge at any gradient length; the 256-entry stop table interpolated across them, smearing a red|blue stop on a 2 560 px gradient over ~10 px of purple.
- thick strokes on tight geometry: the offset outline (right side forward, left side back) cancels part of the stroke wherever the pen sweeps backwards over area nothing else covers — a stroke wider than a small closed loop rendered with a hole in its middle (a 233-level error), short segments between sharp turns lost coverage. Each segment is now checked against a sufficient condition for the outline to be exact; failing segments are emitted as positively wound pieces (segment rectangle, outer join wedge, cap) unioned by the non-zero fill. Round-joined strokes match the brute-force distance field within the reference's sampling error.
- round joins and caps are tessellated to the curve flattener's 1/32 px instead of 0.2 px, which under-covered the chord midpoints of thick caps by up to 51 levels.
- zero-length subpaths (`M x y L x y`, `M x y Z`, zero-length dashes such as `stroke-dasharray: 0 10`) paint their cap shape per SVG 2 §13.5.4 — a full circle for `round`, a stroke-width square for `square` — instead of nothing, so dotted lines work. Round joins, caps and dots place their polygon vertices so the polygon straddles the circle (half the deviation of an inscribed polygon, no systematic area loss).
- a thick miter-joined zig-zag with segments shorter than the half-width lost up to 178 levels of coverage at its inner corners (now pinned against a brute-force union-of-pieces reference for bevel / miter joins at turns from 10° to 179°).
- work bounds found by the new `render_paths` fuzz target: one curve is flattened into at most 65 536 chords (the tolerance relaxes past that — a stroke pen of astronomical width used to allocate gigabytes), a round join / cap arc into at most 1 024 chords, and a dash pattern into at most four periods per device pixel of path (a sub-pixel pattern under an anisotropic transform took 4 s); past the dash bound the stroke is drawn solid.

### Added

- `render_paths` cargo-fuzz target: raw-`f32` paths, strokes, dashes and transforms through both coverage kernels, both compositing spaces and the band-parallel path (which must equal the serial render), with seed corpus.
- `Renderer::compositing_space` / `Renderer::with_compositing_space`: `InterpolationSpace::LinearRgb` composites painted paths, strokes, images and patterns (normal blend) in linear light — a half-covered black-on-white edge pixel reads sRGB 188 (half the light) instead of 128, translucent colours mix like light. Default stays `Srgb`, the SVG / CSS compositing model (group-opacity, soft-mask and cache blits and non-normal blend modes stay sRGB).
- `Renderer::scene_supersampling` / `Renderer::with_scene_supersampling(k)` (`1..=8`, default 1): renders the whole scene at `k×` per axis and box-filters it down in premultiplied space, bounding conflation seams between abutting shapes (per-shape AA lets up to 25 % of the background through a shared edge) by `1/(4k)`, at `k²` cost.
- `Renderer::threads` / `Renderer::with_execution_context(&ExecutionContext)`: following the `oxideav-core` threading contract (serial by default, fan-out bounded by `effective_workers`), large fills and strokes (window ≥ 256 Ki px) are scanned and composited in concurrent row bands. Output is byte-identical to the serial render (the scan carries no cross-row state beyond the chain cursors, which each band re-derives). 4 workers: 4K linear gradient 35 → 11 ms, radius-1000 circle fill + stroke 18 → 6 ms.
- `GradientDither` (`None` default, `Ordered`) and `Renderer::gradient_dither` / `Renderer::with_gradient_dither`: optional 8×8 Bayer ordered dither for gradient quantisation (wide low-contrast ramps lose their 1-level bands; every 8×8 block's mean tracks the exact ramp within 1/16 level). Off by default because the fixed ±½-level texture costs downstream video encoders bits.
- `DiffuseLighting::with_*` and `SpecularLighting::with_*` setters for every field (start from `Default`).
- two more `rsvg-convert` reference fixtures pinning the #6 gradient case end to end (#6): a `userSpaceOnUse` reflected linear gradient with `gradientTransform="skewX(20)"` under a `viewBox` scale, a rotated group and the element's own `transform`, and an `objectBoundingBox` focal radial gradient with a rotated `gradientTransform` under a `viewBox` scale and a non-uniform group. Interiors agree within 1 level (the linear one byte-identical).

## [0.1.4](https://github.com/OxideAV/oxideav-raster/compare/v0.1.3...v0.1.4) - 2026-10-24

### Added

- *(gradient)* GradientPaint with gradientUnits + gradientTransform ([#6](https://github.com/OxideAV/oxideav-raster/pull/6))
- *(fill)* exact-area anti-aliasing kernel, new default ([#6](https://github.com/OxideAV/oxideav-raster/pull/6))

### Fixed

- *(gradient)* sample gradient paints through the inverse CTM ([#6](https://github.com/OxideAV/oxideav-raster/pull/6))

### Other

- *(gradient)* pin the oxideav-svg local-space paint contract ([#6](https://github.com/OxideAV/oxideav-raster/pull/6))
- edition 2024, MSRV 1.95
- README examples use the current registry API

### Added

- `GradientPaint` (#6): a gradient paint server with its own coordinate
  system — `GradientGeometry` (linear / radial / two-circle focal
  radial), `GradientUnits` (`UserSpaceOnUse` | `ObjectBoundingBox`, SVG 2
  §8.11) and a post-multiplied `gradientTransform` (§14.2.2.1 /
  §14.2.3.1). `GradientPaint::sampler(ctm, bbox, space)` resolves it to a
  `GradientSampler` mapping device pixels back into gradient space;
  `Renderer::fill_path_with_gradient` / `stroke_path_with_gradient`
  paint a path with one; `path_bounding_box` gives the §8.11 geometry
  box; `GradientPaint::from_paint` lifts a user-space core gradient.
  A zero-extent box under `objectBoundingBox` or a singular matrix paints
  nothing (§8.11). All records `#[non_exhaustive]` with builders; the
  contract is documented in the README for decoders to adopt. Verified
  against rsvg-convert on `gradientTransform` + `objectBoundingBox`
  fixtures (linear skew, elliptical off-focus radial) within 1 level.
- exact-area anti-aliasing (#6): `CoverageMode::Analytic` /
  `rasterize_fill_analytic` — a sparse scan converter that cuts each
  pixel row into sub-strips at vertices and edge crossings and integrates
  trapezoid spans per pixel cell in closed form. Coverage equals the
  exact pixel area inside the outline (±1 level against the closed form,
  verified against dense point sampling on self-intersecting and
  overlapping outlines), with no sampling grid in either axis. It is the
  new `Renderer` default; `CoverageMode::Supersampled` keeps the previous
  vertically supersampled kernel (`Renderer::supersampling`) byte-stable
  for callers who want it. `Renderer::with_coverage` selects the mode.
- black-box pixel-diff suite against `rsvg-convert` rasters
  (`tests/fixtures/`, regenerated by `tests/fixtures/gen.sh`): six
  anti-aliasing fixtures (circle, rotated square, near-horizontal edge,
  thin strokes, even-odd / non-zero star) and gradient fixtures under
  viewBox scale, group transform and non-uniform scale. Interiors agree
  within 3 levels (radial byte-identical); edge alpha within 16 levels
  (the reference's own coverage is quantised in steps of ≈ 1/30), the
  4× supersampled kernel was at 39.

### Fixed

- fill implicitly closes open subpaths (SVG 2 §13.4.1 "as if an
  additional closepath command were added"), in both coverage kernels.
- gradient paints follow the painted node's CTM (#6): linear / radial
  gradient geometry is defined in the element's user space (SVG 2
  §14.2.2.1 / §14.2.3.1 `userSpaceOnUse`), so the renderer now maps each
  device pixel through the inverse current transformation matrix before
  sampling — the `viewBox` → viewport scale, group transforms and the
  element's own transform (including the isolated group-opacity and
  bitmap-cache paths) no longer misplace or mis-scale gradients, and a
  radial gradient under a non-uniform transform renders elliptical rings
  as the spec describes. Consumers that pre-transformed gradient points
  into device space as a workaround should stop doing so.

### Changed

- edition 2024, MSRV 1.95

## [0.1.3](https://github.com/OxideAV/oxideav-raster/compare/v0.1.2...v0.1.3) - 2026-08-20

### Fixed

- *(release-plz)* stop ignoring the tracked fuzz corpus seeds
- *(clippy)* use slice::from_ref in shorthand identity tests
- *(clippy)* avoid doc_lazy_continuation in lib.rs provenance note

### Other

- baselines for the remaining unbenched filter kernels
- r449 before/after benchmark tables + README round summary
- *(pattern+mask)* axis-aligned tile-tap caching; soft-mask composite bounded by content-and-mask alpha bbox — byte-exact
- *(filter)* LUT component-transfer, O(1)-radius morphology, byte-LUT colorspace, gaussian interior loop — byte-exact
- *(image)* per-axis tap caching for axis-aligned separable sampling — byte-exact
- *(fill)* row-block coverage, touched-bounds composite scan, opaque-pixel overwrite — byte-exact
- r449 baselines for resampling, pattern, stroke, soft-mask, gradient, cache paths
- Criterion baselines for filter kernels + rasteriser hot loops
- track only curated corpus seeds, not the generated corpus
- cargo-fuzz harness (parse + graph targets); fix fuzzer-found extreme-shift overflows
- box-blur passes O(1) in window width via prefix sums (hostile-stdDeviation hardening)
- CSS filter property value parser (Filter Effects 1 §5 / §6.1)
- CSS filter shorthand functions (Filter Effects 1 §6 / §13.1)
- filter primitive tree evaluation (Filter Effects 1 §9.2 / §9.3)
- drop the stale feDropShadow Deferred entries
- add CI / crates.io / docs.rs / MIT-license badges
- extend to full Compositing-1 16-mode set (Filter Effects 1 §9.13)
- add Porter-Duff `lighter` operator (Filter Effects 1 §9.8)
- regression test — adjacent fractional-boundary spans stay exact
- interpolate between stops-LUT entries instead of nearest-index
- analytic horizontal anti-aliasing in the scanline rasterizer
- radius-adaptive round-join / round-cap arc tessellation
- end-to-end tests + README for SVG 2 miter-clip / arcs joins
- SVG 2 miter-clip + arcs line joins (§13.5.5)
- property-based rendering-invariant suite (dependency-free LCG)
- top-level viewBox preserveAspectRatio viewport fitting (SVG 1.1 §7.8 / §8.2 / §8.6)
- group opacity is an isolated offscreen composite (SVG 2 §3.4)
- filter primitive subregion hard-clip (Filter Effects 1 §9.4)
- color-interpolation-filters working space (Filter Effects 1 §10)
- feGaussianBlur edgeMode (Filter Effects 1 §9.14): duplicate/wrap/none
- refresh to current status, drop per-round changelog cruft
- join dashed closed-subpath dashes across the start/end seam (SVG 1.1 §11.4 / SVG 2 §13.5.6)
- two-circle radial gradient with focal radius fr (SVG 2 §13.2.4 / CSS Images 3)
- restate lib.rs provenance note from first principles
- feDropShadow shorthand drop-shadow primitive (Filter Effects 1 §9.12)
- pattern viewBox + preserveAspectRatio tile fitting (SVG 2 §14.3.2 / §8.2)
- <pattern> tiled fill/stroke paint server (SVG 2 §14.3)
- feImage raster placement + §7.8 preserveAspectRatio fitting (SVG 1.1 §15.18)
- feSpecularLighting Phong-specular + 3 light sources (SVG 1.1 §15.22)
- drop release-plz.toml — use release-plz defaults across the workspace
- feDiffuseLighting + 3 light sources (SVG 1.1 §15.14 / §15.8)
- feBlend 5-mode pixel-wise blend (SVG 1.1 §15.9)
- feDisplacementMap channel-driven warp (SVG 1.1 §15.15)
- feTile periodic tiled-pattern primitive (SVG 1.1 §15.23)
- feFlood / feOffset / feMerge (SVG 1.1 §15.16 / §15.21 / §15.19)
- feTurbulence Perlin / fractalNoise (SVG 1.1 §15.24)
- move feConvolveMatrix out of the # Deferred header
- feConvolveMatrix general 2-D convolution (SVG 1.1 §15.13)

### Added

- **Benchmark coverage for the previously unbenched hot surfaces**
  (r449 depth pass): a new `sampling` Criterion harness (the seven
  `ImageFilter` resampling kernels at 4× magnification, bilinear +
  Lanczos3 at 2× minification, and pattern fill through both tile
  samplers) plus six `render`-harness scenarios (stroke geometry,
  caption-density 400-blob scene, luminance soft mask, linear/radial
  gradient fills through the stops LUT, warm bitmap-cache hit), and
  five `filter`-harness baselines for the previously unbenched
  primitive kernels (general convolve-matrix, bilinear displacement
  map, diffuse + specular lighting, drop shadow). Baselines recorded
  in `BENCHMARKS.md`.

### Changed

- **Scanline fill + composite pipeline made allocation- and
  scan-proportional to the shape, not the canvas — output bytes
  identical.** Three coordinated changes, each proven byte-exact:
  the fill rasteriser accumulates coverage in a single
  `width × supersample`-row block (reused per destination row) instead
  of materialising the full `width × height × supersample` grid, and
  reports the touched-pixel bounding box; the renderer's paint /
  image / pattern composites restrict their mask scan to that box
  (outside it the mask is all-zero by construction); and the
  source-over composite / cached-bitmap blit take a plain-overwrite
  shortcut for fully-opaque source pixels (algebraically the general
  path collapses to the source bytes when the combined alpha is 255).
  Proven identical by a new 1600-case randomised differential test
  against the full-grid reference formulation
  (`tests/fill_reference_equivalence.rs`), the existing
  pixel-pinning suites, and a 31-scene whole-frame hash A/B against
  the previous commit. Representative wins on the Criterion
  harnesses: `render_glyphlike_400_256` 58.9 ms → 1.80 ms,
  `render_scene_256` 3.74 ms → 0.40 ms, `render_softmask_256`
  0.95 ms → 0.49 ms, `render_cached_group_hit_256` 148 µs → 53 µs.

- **Axis-aligned `Node::Image` sampling caches per-axis filter taps —
  output bytes identical.** When the image transform has no rotation /
  shear component (`b == c == 0`), the texture coordinate `u` depends
  only on the destination column and `v` only on the row, so the
  clamped tap positions and (re-normalised) kernel weights of the
  separable samplers are now computed once per column / row instead of
  once per covered pixel — eliminating the per-pixel kernel
  evaluations (including the Lanczos `sin` calls) and the redundant
  per-pixel frame validation. The cached values are produced by the
  same arithmetic in the same order as the per-pixel samplers, and the
  W×W accumulation walks taps identically; rotated / sheared
  transforms keep the original per-pixel path (which also no longer
  deep-copies the source frame per draw). Proven identical by the
  existing per-filter suites plus the 31-scene whole-frame hash A/B
  (all seven filters, axis-aligned + fractionally-scaled + rotated).
  Measured on the `sampling` harness: Lanczos3 6.56 ms → 3.48 ms
  (up-scale) / 7.79 ms → 3.28 ms (down-scale), Lanczos2 4.04 ms →
  1.71 ms, BC cubics ~1.6×, bilinear 1.31 ms → 0.95 ms, nearest
  0.73 ms → 0.56 ms; pattern fills gain 1.7–2.0× from the
  touched-bounds composite scan.

- **Filter-kernel hot loops sped up with byte-exact rewrites** (all
  pinned by new differential tests in
  `tests/filter_kernel_equivalence.rs` plus the existing suites):
  `feComponentTransfer` builds four 256-entry LUTs with the exact
  per-pixel normalise → apply → quantise pipeline (548 µs → 131 µs on
  the 256² bench); `feMorphology`'s 1-D passes use the block
  prefix/suffix extremum decomposition (van Herk 1992 / Gil & Werman
  1993) for `O(1)`-per-pixel cost independent of radius (dilate r=15:
  2.28 ms → 0.64 ms) — which also bounds a hostile radius at `O(len)`
  per line (the effective radius is clamped to `len − 1`, past which
  the clamp-to-edge window already covers the whole line); the
  linearRGB entry/exit transforms use byte→byte LUTs built with the
  identical transfer-function + quantiser pipeline (graph chain in
  linearRGB: 643 µs → 488 µs); and the direct small-`stdDeviation`
  Gaussian convolution walks interior pixels without per-tap edge
  resolution.

- **Axis-aligned pattern sampling caches per-axis wrap taps, and the
  soft-mask composite is restricted to the content∩mask alpha
  bounding box — output bytes identical.** The pattern paint's
  inverse-transform, tile-coordinate, and wrap/tap arithmetic moves
  from per-pixel to per-column/row under an axis-aligned
  `transform ∘ patternTransform` (same expressions, same order;
  rotated / skewed transforms keep the per-pixel path):
  `pattern_fill_256_bilinear` 1.57 ms → 0.65 ms, `_nearest` 0.83 ms →
  0.29 ms. The soft-mask path scans both offscreen buffers for their
  touched-alpha boxes and converts coverage / blits only inside the
  intersection — outside it either the content alpha or the coverage
  is provably zero, so the full scan skipped those pixels anyway;
  small masked content on a large canvas no longer pays
  canvas-proportional coverage conversion.

### Fixed

- **Fuzzer-found: extreme `feOffset` / `feDropShadow` /
  `feDisplacementMap` shifts overflowed integer arithmetic.** A CSS
  `drop-shadow()` offset around `-7.1e32px` — finite, so the parser
  correctly admits it — rounds to `i64::MIN` in `offset`'s nearest
  path, and `x - idx` then overflowed (debug panic / UB-adjacent wrap
  in release). The bilinear paths in `offset` and `displacement_map`
  had the matching `x0 + 1` overflow after their saturating
  `f32 → i64` floor casts. All three now use saturating arithmetic so
  an out-of-extent shift lands on the §15.7.3 transparent-black rule
  like any other; the crashing input is pinned as a corpus seed and a
  unit regression.

- **Hostile `stdDeviation` hardening: box-blur passes are now O(1) in
  the window width (prefix sums), byte-exact.** The three-box Gaussian
  approximation derived its box width `d` from `stdDeviation`
  saturating at `u32::MAX`; the clamp-to-edge arm primed its rolling
  sum with an O(d) loop, the wrap / none arm summed O(d) **per
  pixel**, and the `u32` accumulator overflowed past `d ≈ 16.8M` — so
  a parsed `blur(1e30px)` was an effective hang. Each edge-mode arm
  now reads its fixed-width window sum out of a per-line `u64` prefix
  table: clamp-to-edge counts the duplicated border samples in closed
  form, wrap decomposes the window into whole-line cycles plus at most
  two prefix ranges, and none takes the in-range prefix slice. Proven
  byte-identical to a direct per-sample reference across all three
  edge modes × both axes × centred/offset kinds × widths from
  sub-line to several-times-the-line, and `stdDeviation = 1e30` now
  completes instantly (`Centered(d + 1)` also no longer overflows at
  the saturation point).

### Added

- **Criterion benchmarks (`benches/filter.rs`, `benches/render.rs`).**
  Self-contained A/B baselines for the kernel hot loops (LCG pixel
  soup + procedural scenes, no fixtures). Filter side: both Gaussian
  branches, morphology, colour-matrix, component-transfer, composite,
  soft-light blend, turbulence, the §9.3 example chain through
  `FilterGraph::evaluate`, and CSS parse→apply. Render side: de
  Casteljau flattening, scanline fill at 1×/4× supersampling, and an
  end-to-end `Renderer::render` scene. Landing baselines
  (aarch64-darwin): `gaussian_box_256` 1.72 ms vs
  `gaussian_box_huge_std_256` (stdDeviation 1e6) 2.27 ms — the
  prefix-sum rewrite's cost-independent-of-window-width property,
  measured; `render_scene_256` 3.79 ms; `css_parse_apply_64` 225 µs.
- **cargo-fuzz harness (`fuzz/`) with two targets.**
  `parse_filter_css` feeds arbitrary bytes through
  `parse_filter_value_list` and, when they parse, on through
  `apply_filter_functions` on an 8×8 canvas — closing the
  parse→evaluate loop so §6.1-legal numeric extremes reach the §13.1
  shorthand expansion and the kernels behind it (this target found the
  extreme-offset overflow above within its first minutes).
  `filter_graph` drives structured `FilterGraph` construction:
  fuzzer-chosen primitives, `in`/`in2` wiring including dangling /
  forward / duplicate-`result` references, raw-f32-bit subregion
  rectangles into the §9.4 disabled-region logic, and all three
  working colour spaces. ~16M parse + ~3.6M graph executions clean at
  landing; daily CI job added.
- **Filter primitive tree evaluation (Filter Effects 1 §9.2 / §9.3).**
  New `FilterGraph` / `FilterStep` / `FilterPrimitive` / `FilterInput`
  types connect the crate's standalone filter primitives into the
  spec's filter structure: ordered steps mirror a `filter` element's
  primitive children, `in` / `in2` resolve per §9.2 (`SourceGraphic`,
  `SourceAlpha`, named `result` back-references with the
  closest-preceding rule, forward/dangling references degrading to the
  unspecified-`in` rule, and unspecified `in` reading the previous
  result — or `SourceGraphic` on the first step). The graph returns
  the last step's result (the §9.3 primary filter primitive tree); an
  empty graph renders nothing (transparent black). Each step can carry
  a §9.4 subregion hard-clip and the graph runs in one
  `color-interpolation-filters` working space — `SourceGraphic` is
  linearised once on entry, intermediates stay linear, the final
  result is re-encoded, and specified sRGB colours entering mid-chain
  (`feFlood` / `feDropShadow` flood colour, `feImage` pixels) are
  linearised at the step that introduces them. `feTile` inside a graph
  gets the anchored §9.20 semantics (tiles at `(x + i·w, y + j·h)`)
  via a Euclidean-remainder sampler. Both §9.3 worked examples are
  reproduced verbatim as golden integration tests.
- **CSS `filter` property value parser (Filter Effects 1 §5 / §6.1).**
  `parse_filter_value_list` (and the `_with_color` variant that
  substitutes `currentColor` into a colour-less `drop-shadow()`, per
  §6.1) parses a `<filter-value-list>` into `FilterFunction`s: all ten
  functions with their §6.1 omitted-value defaults (`grayscale()` /
  `sepia()` / `invert()` → 1 per the spec note; `blur()` → 0px;
  `hue-rotate()` → 0deg), `<number-percentage>` with negative-value
  rejection, `<angle>` in deg/grad/rad/turn plus the `<zero>`
  production (negative angles legal, never normalised), pixel
  `<length>`s (unresolvable CSS units rejected, unitless non-zero
  rejected), `drop-shadow()`'s `<color>? && <length>{2,3}` combinator
  (colour before or after the length run; hex / rgb[a]() / keyword
  colours), `none`, and `url()` reported as unresolvable at buffer
  level. Hostile-input hardening: no panics on arbitrary input
  (20 000-string deterministic byte-soup sweep + structured
  paren-bomb / 10 000-function / overflow cases), every number checked
  finite (`1e999` and `NaN`/`inf` spellings rejected — Rust's
  `f32::from_str` accepts them, the CSS grammar does not), and all
  errors carry byte offsets.
- **CSS filter shorthand functions (Filter Effects 1 §6 / §13.1).**
  New `FilterFunction` enum covering all ten `<filter-function>`s
  (`grayscale` / `sepia` / `saturate` / `hue-rotate` / `invert` /
  `opacity` / `brightness` / `contrast` / `blur` / `drop-shadow`),
  each expanded to its §13.1 filter-element equivalent as
  `FilterGraph` steps — the §13.1.1 / §13.1.2 grayscale and sepia
  matrices are transcribed exactly (rows built from `x = 1 − amount`),
  invert/opacity use the spec's two-entry `table` transfer functions,
  brightness/contrast the `linear` slope/intercept forms, and blur
  runs `feGaussianBlur` with `edgeMode` `none` per §13.1.9.
  `apply_filter_functions` evaluates a `<filter-value-list>` in
  document order pinned to the sRGB working space (§10: the
  `color-interpolation-filters` property "has no affect on Filter
  Functions, which operate in the sRGB color space"). §6.1 value
  handling: over-100% amounts clamp to 1 for grayscale / sepia /
  invert / opacity and pass through for saturate / brightness /
  contrast; `hue-rotate` is not normalised; hostile non-finite
  amounts are defensively collapsed so they cannot reach the
  primitives.
- **`gaussian_blur_edge` re-exported.** The §9.14 `edgeMode`-aware
  blur entry point was `pub` in the private `filter` module but
  missing from the crate-root re-export list, making it unreachable
  for downstream users; it now sits alongside `gaussian_blur`.
- **`feBlend` extended to the full Compositing-1 mode set (Filter
  Effects 1 §9.13).** SVG 1.1 §15.9 defined five `<feBlend>` modes
  (`normal` / `multiply` / `screen` / `darken` / `lighten`);
  Filter-Effects-1 §9.13 widens `mode` to the entire Compositing-1
  `<blend-mode>` production. `BlendFilterMode` now carries all sixteen
  modes — the eleven additions are `overlay`, `color-dodge`,
  `color-burn`, `hard-light`, `soft-light`, `difference`, `exclusion`,
  `hue`, `saturation`, `color`, and `luminosity`. The five original
  modes keep their byte-stable §15.9 closed-form premultiplied
  evaluation; the eleven extensions evaluate the Compositing-1
  mix-with-Source-Over formula through the shared
  `blend::blend_over` per-channel library (the same `B(Cb, Cs)` set
  the renderer's `mix-blend-mode` path uses), with input `in` as the
  source `Cs` and `in2` as the backdrop `Cb`. The two paths were
  verified algebraically identical for the shared five modes, so the
  enum is one coherent set. New unit + integration tests cover the
  Source-Over pass-through invariants, the `difference` inversion, the
  typed-vs-byte agreement across all eleven extensions, and pairwise
  mode distinctness across the full sixteen.

- **`feComposite` `lighter` operator (Filter Effects 1 §9.8).** The
  `<feComposite>` operator set referenced by SVG 1.1 §15.12 is extended
  by Filter-Effects-1 §9.8 with the additive Porter-Duff `lighter`
  (`plus`) operator pulled in from Compositing-1. `CompositeOp::Lighter`
  uses the blend-factor pair `Fa = Fb = 1`, so premultiplied source and
  backdrop add directly with the per-channel and alpha sums clamped to
  `[0, 1]`: disjoint opaque regions union, identical-colour overlap
  saturates, and the result equals the `arithmetic` operator with
  `k2 = k3 = 1`. Commutative by construction. New unit + integration
  tests cover union/saturation, the arithmetic equivalence, and
  commutativity.

### Changed

- **Gradient stops LUT now interpolates between entries.** The 256-entry
  pre-baked stops LUT (`StopsLut`) was queried by nearest-index rounding,
  quantising every gradient that went through the fast path into 256
  discrete colour steps — visible banding on a large fill, and a needless
  divergence from the exact (non-LUT) `sample_stops_in` path that
  interpolates continuously. `StopsLut::sample` now linearly blends the
  two bracketing entries by the sub-entry fraction, turning the table
  into a piecewise-linear approximation of the true stop ramp. The
  per-pixel cost rises by one lerp (no stop scan); banding disappears and
  the LUT output tracks the exact path to within rounding. The existing
  ±1-LSB LUT-vs-exact agreement tests still hold (interpolation is
  strictly closer); two new tests assert sub-entry blending and a smooth,
  monotone, jump-free ramp across `[0, 1]`.

- **Analytic horizontal anti-aliasing in the scanline fill.** The fill
  rasterizer previously combined vertical supersampling with a *binary*
  horizontal span fill: each pixel a span touched was set fully covered,
  with the span boundaries rounded out to whole pixels (`floor`/`ceil`).
  Vertical and near-vertical edges therefore received no horizontal
  anti-aliasing within a scanline — only the Y supersample smoothed them,
  and a perfectly vertical edge stayed hard-stepped at any supersample
  factor. `fill_span` now accumulates **fractional** coverage: interior
  pixels gain `1.0`, and the two boundary pixels gain the exact fraction
  of their unit width the span overlaps. The supersample accumulator is
  now `f32` coverage in `[0, 1]` rather than a 0/1 byte, and the
  down-average takes the mean fractional coverage. The result is true 2D
  anti-aliasing: a half-pixel-wide span reads ~128, a slanted edge shows
  a graded ramp across its boundary column. Pixel-aligned fills are
  unaffected (a whole-pixel span still yields exactly `1.0`). Three new
  fill unit tests cover half-pixel coverage, split fractional boundaries,
  and the near-vertical-edge ramp.

- **Radius-adaptive round-join / round-cap tessellation.** Round line
  joins and round line caps previously flattened their circular arcs at a
  fixed angular step (~12° per chord for joins, a hardcoded 8 chords per
  half-turn cap), independent of the stroke width. At large widths the
  fixed step left visible faceting under the anti-aliased silhouette; at
  hairline widths it over-tessellated. Both arc emitters now choose the
  chord count from a sagitta bound: for an arc of radius `r` flattened
  into chords each subtending `δ` radians, the chord's worst-case
  deviation from the true arc is `r·(1 − cos(δ/2))`, so the largest
  admissible per-chord angle is `δ_max = 2·acos(1 − tol/r)` and the chord
  count is `⌈|sweep| / δ_max⌉`. The tolerance is fixed at 0.2 output
  pixels — a fifth of a pixel, comfortably inside the AA ramp — so a
  hairline join collapses to one or two chords while a thick round cap
  subdivides finely enough to read as smooth. New `arc_chord_count`
  helper drives both `arc_polyline` (joins) and `arc_polyline_long`
  (caps); five unit tests cover the sagitta bound, radius-monotone chord
  growth, degenerate inputs, and end-to-end vertex-count growth on wide
  vs. hairline strokes.

### Added

- **SVG 2 `stroke-linejoin: miter-clip` and `arcs` corner joins**
  (SVG 2 §13.5.5 / the stroke "line join shape" implementation notes).
  `oxideav_core::LineJoin` only models the three SVG 1.1 / PDF 1.4 join
  shapes (`Miter`, `Round`, `Bevel`); the two values **new in SVG 2**
  have no core variant, so they are modelled crate-locally with the same
  extension pattern `FocalRadialGradient` uses for the SVG 2 `fr` focal
  radius. New public `ExtendedLineJoin` enum (the full five-value set),
  `ExtendedStroke` wrapper (a `Stroke` whose `join` is overridden by an
  `ExtendedLineJoin`), and `stroke_to_fill_path_ext` entry point that
  honours the full value set; the existing `stroke_to_fill_path` is
  unchanged and now lifts its core join through
  `ExtendedLineJoin::from_core`. `miter-clip` keeps the miter direction
  but, once `1/sin(θ/2) > stroke-miterlimit`, clips the apex with a line
  perpendicular to the corner bisector at `stroke-miterlimit/2 ·
  stroke-width` from the join — a flat-topped corner whose width stays
  stable across a multi-join path, instead of `miter`'s collapse to a
  bevel. `arcs` builds its corner from circles matching the incident
  edge curvature; the curvatures are defined in user space "before any
  transforms are applied", and the renderer flattens every curve to a
  polyline (zero curvature) before stroking, so per the spec's "If both
  curvatures are zero fall through to miter-clip" rule `arcs` evaluates
  exactly as `miter-clip` on the flattened path. Seven new unit tests
  cover the core round-trip, miter-clip-equals-miter within the limit,
  the clipped-apex geometry (clip points on the limit line, nearer than
  the apex, past the offset ring), arcs ≡ miter-clip, the
  shared-join equivalence between the two entry points, and a
  well-formed-outline guard.

- **Top-level `preserveAspectRatio` viewport fitting** (SVG 1.1 §7.8 /
  §8.2 / §8.6). `Renderer::render` previously mapped a frame's `viewBox`
  onto the output canvas with an unconditional non-uniform stretch
  (independent X / Y scale factors), equivalent to a hard-wired
  `preserveAspectRatio="none"`. It now fits the viewBox into the
  `(0, 0, width, height)` viewport under a configurable
  `Renderer::preserve_aspect_ratio` (`PreserveAspectRatio`), reusing the
  spec-exact §8.2 equivalent-transform routine (`view_box_fit_transform`,
  all 10 alignments × meet / slice) already used for `<pattern>`
  viewBox fitting. The default is `xMidYMid meet` — the SVG §7.8 / §15.18
  default ("If attribute `preserveAspectRatio` is not specified, then the
  effect is as if a value of xMidYMid meet were specified"): the viewBox
  is scaled uniformly to fit entirely inside the canvas and centred
  (letterboxing transparent bands when the aspect ratios differ). A
  `slice` value instead covers the whole canvas, with the overflow
  cropped at the canvas edge (§8.6 `overflow: hidden`, enforced for free
  by the fixed-size output buffer); `AspectRatioAlign::None` reproduces
  the legacy non-uniform stretch byte-for-byte. A degenerate (zero /
  negative / non-finite) viewBox extent now disables rendering and
  returns the cleared canvas (§8.6) instead of producing a NaN-transform
  smear. Builder entry point `Renderer::with_preserve_aspect_ratio`.
  Seven new unit tests cover meet-letterbox, `xMinYMin` top-left
  alignment, slice-cover, none-stretch, the zero-extent guard, and
  policy-invariance when the viewBox aspect already matches the canvas.

- **Filter primitive subregion clip** (Filter Effects Module Level 1
  §9.4). Every `fe*` filter primitive carries `x` / `y` / `width` /
  `height` attributes that define its *filter primitive subregion*,
  which "acts as a hard clip clipping rectangle on the filter primitive
  result." New `clip_to_subregion` / `clip_to_subregion_pixels` apply a
  resolved `Subregion` rectangle in place: pixels outside the rectangle
  are set to transparent black (the §15.7.3 undefined-pixel value),
  while any pixel that **even partly intersects** the subregion is kept
  (half-open `[px, px+1)` overlap test, so a subregion edge that falls
  mid-pixel retains the straddling pixel, matching the §9.4 rule that
  offscreens accommodate "any pixels which even partly intersect"). A
  subregion with a non-positive (or NaN) width or height disables the
  whole primitive — §9.4: "If the filter primitive subregion has a
  negative or zero width or height, the effect of the filter primitive
  is disabled" — clearing the entire result to transparent black. The
  caller resolves `primitiveUnits` and percentage-against-the-filter-
  region semantics into the `Subregion`'s device-pixel fields before
  the clip, the same pre-resolution convention `flood` / `tile` use.

- **`color-interpolation-filters` working space** (Filter Effects
  Module Level 1 §10). The property selects the colour space in which
  a filter primitive's per-pixel arithmetic is carried out, with
  **initial value `linearRGB`** — so unless an author opts out, blurs,
  blends, composites, lighting and component transfers combine
  light-linear samples, not gamma-encoded sRGB bytes. New
  `FilterColorSpace` enum (`LinearRgb` / `Srgb` / `Auto`, with `auto`
  resolving to the `linearRGB` initial value) plus the
  `in_filter_space` / `in_filter_space_pixels` wrappers that linearise
  the source, run the primitive, and re-encode to sRGB. Standalone
  `to_linear_rgb` / `to_srgb` (+ `_pixels`) buffer converters and the
  full-precision `srgb_to_linear_f32` / `linear_to_srgb_f32` transfer
  functions (IEC 61966-2-1 / SVG 2 §13.9). Alpha is coverage, not
  colour, and is preserved across the conversion. An 8-bit linear
  intermediate loses a few dark-end codes on round trip (≤6); the f32
  path is exact.

- **`<feGaussianBlur>` `edgeMode` attribute** (Filter Effects Module
  Level 1 §9.14). The spec adds an `edgeMode` to the Gaussian-blur
  primitive — the same `duplicate | wrap | none` choice the
  convolution primitive already exposes — that "determines how to
  extend the input image […] when the kernel is positioned at or near
  the edge of the input image":
  - `duplicate` — extend each border by duplicating its edge color
    values (clamp-to-edge); this was the only prior behaviour.
  - `wrap` — extend by taking color values from the opposite edge
    (toroidal blur).
  - `none` — extend with pixel values of zero for R, G, B and A. This
    is the spec's **initial value**, so an unattributed
    `feGaussianBlur` darkens toward transparent black at the image
    border.
  - New `gaussian_blur_edge(src, w, h, std_x, std_y, edge)` public
    entry takes the `ConvolveEdgeMode`; the existing
    `gaussian_blur(...)` is now a thin shim that passes `Duplicate`,
    so every existing caller is byte-for-byte unchanged. The chosen
    mode applies uniformly to both separable passes and to both the
    direct-kernel (`s < 2.0`) and three-box-blur (`s ≥ 2.0`) code
    paths. The box path keeps its O(W·H) rolling sum under
    `duplicate` and falls back to a fixed-width windowed sum under
    `wrap` / `none` (where the rolling subtract/add is ill-defined),
    with the divisor held at the full window width so a `none` border
    pixel averages the in-range samples against the implicit zero
    border. 7 new tests (shim≡duplicate parity, none-border darkening
    across both paths, wrap uniform-preservation, wrap seam-bleed vs.
    none, determinism, and a `resolve_line_index` truth table).

### Fixed

- **Group opacity is now an isolated offscreen composite — overlapping
  children no longer double-darken.** SVG 2 §3.4 ("Simple Alpha
  Compositing") defines `opacity` on a group as a post-process: the
  group "is rendered into an RGBA offscreen image[;] the offscreen image
  as [a] whole is then blended into the canvas with the specified
  opacity value used uniformly." The renderer previously took a cheaper
  direct path for partially-transparent groups, multiplying each child's
  alpha by `g.opacity` and compositing the children one-by-one onto the
  canvas. For two overlapping children this accumulated extra alpha in
  the overlap region (e.g. two opaque rects under `opacity = 0.5`
  reached alpha ≈ 192 in the overlap versus ≈ 128 elsewhere — a visible
  seam). A group with `opacity < 1` now renders its children to a
  temporary RGBA image at full opacity (with the group's own clip baked
  in) and blits that image as a single unit with `opacity` applied
  uniformly and the inherited parent clip intersected at blit time. The
  `cache_key` fast path is harmonised: cached group bitmaps are now
  stored at full opacity and have `opacity` applied at blit time too, so
  an opacity change no longer invalidates the cache and the cached and
  non-cached paths produce identical pixels. New
  `composite_group::group_opacity_does_not_double_darken_overlapping_children`
  test pins the overlap == single-cover invariant.

- **Dashed closed subpaths now join across the start/end seam.** SVG 1.1
  §11.4 / SVG 2 §13.5.6 require the stroke (and its dash pattern) to
  start at the path's first point and progress along one continuous
  outline. When the dash pattern was in its "on" phase as it crossed the
  closing seam, the dasher previously emitted the trailing dash and the
  leading dash as two separate *capped* sub-polylines, producing two
  abutting line-caps and a visible notch at the start vertex instead of
  one continuous, *joined* dash. The dash walker now detects the
  seam-crossing case and splices the trailing and leading runs into a
  single sub-polyline that passes *through* the seam vertex, so the
  configured line-join (not a cap) is applied there. A dash run that
  spans the entire perimeter is recognised and emitted as a closed
  contour (both offset loops, joins all round). Open contours are
  unaffected. 5 new tests.

### Added

- Two-circle radial gradient with a non-zero **focal radius** (`fr`),
  the SVG 2 §13.2.4 / CSS Images Level 3 §3.3 model. The classical
  radial gradient treats the focal point as an infinitesimal point
  (`fr = 0`); the two-circle form interpolates between a *focal circle*
  (centre `focal`, radius `fr`) at `t = 0` and an *end circle* (centre
  `center`, radius `radius`) at `t = 1`. Each iso-contour at parameter
  `t` is the circle `centre = focal + t·(center − focal)`,
  `radius = fr + t·(radius − fr)`.
  - New crate-local `FocalRadialGradient` paint type
    (`oxideav-core`'s `RadialGradient` has no `fr` field) plus
    `eval_focal_radial_gradient` / `…_in` / `…_lut` evaluators sharing
    the existing `StopsLut`, spread-method, and interpolation-space
    machinery.
  - The parameter `t` is solved from first principles: the pixel lies
    on the `t`-iso-contour when `|P − C(t)|² = R(t)²`, giving the
    quadratic `A·t² − 2·B·t + C₀ = 0` with `A = c·c − Δr²`,
    `B = d·c + fr·Δr`, `C₀ = d·d − fr²` (`c = center − focal`,
    `d = pixel − focal`, `Δr = radius − fr`). The larger root with a
    non-negative iso-contour radius is selected (CSS outward-growing
    rule). With `fr = 0` this reduces exactly to the existing
    point-focal evaluator.
  - 8 new tests: fr=0 agreement with the point-focal path, inner/outer
    circle = first/last stop, midway iso-contour = mid colour, displaced
    focal-circle rim, LUT-vs-direct parity over a 20×20 grid, Repeat
    spread wrap, and determinism.

- `<feDropShadow>` shorthand drop-shadow filter primitive (Filter
  Effects Module Level 1 §9.12). The spec defines the primitive purely
  as an equivalent chain, implemented verbatim:
  `feGaussianBlur(alpha-channel-of-in) → feOffset(dx, dy) →
  feFlood(flood-color, flood-opacity) → feComposite(in2=offsetblur,
  operator="in") → feMerge(shadow, source-graphic)`.
  - New public `drop_shadow(src, width, height, std_x, std_y, dx, dy,
    flood_r, flood_g, flood_b, flood_opacity, sampling)` (with the
    typed-pixel wrapper `drop_shadow_pixels`). The shadow is built from
    the input's alpha channel only (RGB zeroed), blurred, offset,
    coloured by the flood, and the source graphic is composited on top.
  - `sampling` selects the `feOffset` reconstruction policy
    (`OffsetSampling::Nearest` / `Bilinear`) for fractional `(dx, dy)`.
    Presentation-attribute defaults (`dx`/`dy`/`stdDeviation` = 2,
    `flood-color` = black, `flood-opacity` = 1) are resolved by the
    caller, matching every other primitive entry point.
  - This completes the full set of 17 SVG 1.1 §15 / Filter Effects
    Module Level 1 filter primitives.
- Pattern `viewBox` / `preserveAspectRatio` tile fitting (SVG 2
  §14.3.2 — content "fitted into the region … using the standard rules
  for ‘viewBox’ and ‘preserveAspectRatio’").
  - New `Pattern` fields `view_box: Option<ViewBox>` /
    `preserve_aspect_ratio: PreserveAspectRatio` with builders
    `with_view_box` / `with_preserve_aspect_ratio`. With a `viewBox`,
    content coordinates live in viewBox space and reach the tile
    through the §8.2 "equivalent transform of an SVG viewport"
    algorithm (all 10 alignments × meet / slice; `align=none`
    stretches non-uniformly). The `slice` overhang is clipped by the
    tile (`overflow: hidden`).
  - New public `view_box_fit_transform(vb, e_x, e_y, e_width,
    e_height, par) -> Transform2D` implementing the §8.2 algorithm,
    reusable by front-ends for any viewport-establishing element.
  - A zero / negative / non-finite viewBox `width` / `height` disables
    painting (§8.6), folded into `Pattern::is_degenerate`.
- `<pattern>` paint server (SVG 2 §14.3 / SVG 1.1 §13.3) — tiled
  fill and stroke paint.
  - New public `Pattern` type: a user-space tile rectangle
    (`x`/`y`/`width`/`height`, `patternUnits="userSpaceOnUse"`
    semantics), an optional `patternTransform` (post-multiplied onto
    the user→device transform per §14.3.1), and tile content as
    tile-origin-relative `Node`s (the §14.3.2 "new coordinate system
    has its origin at `(x, y)`" rule). Zero / negative / non-finite
    tile extents disable painting per §14.3.1
    (`Pattern::is_degenerate`).
  - New `Renderer::fill_path_with_pattern(path, fill_rule, pattern,
    transform)` and `Renderer::stroke_path_with_pattern(path, stroke,
    pattern, transform)` endpoints, returning a full-canvas RGBA
    `VideoFrame` (the stroke variant takes its geometry — width, caps,
    joins, miter limit, dashes — from the `Stroke` and ignores its
    `paint`).
  - Rasterisation: the tile content is rendered once into an offscreen
    RGBA buffer at device resolution (sized from the affine's column
    norms, capped at 4096 px per axis; the tile-sized canvas realises
    the §14.3.2 `overflow: hidden` user-agent clip), then every
    covered destination pixel is inverse-mapped through
    `transform ∘ patternTransform` into pattern space and reduced
    modulo the tile extent — the §14.3 "tiles at
    `(x + m·width, y + n·height)` for all integers m, n" rule — so
    rotated / skewed pattern transforms resolve exactly.
  - Tile sampling is periodic (wrap-around): nearest-neighbour under
    `ImageFilter::Nearest`, otherwise a seam-free torus bilinear whose
    2×2 footprint wraps to the opposite tile edge instead of clamping
    (premultiplied-alpha filtering, mirroring the bounded-image
    sampler). Composite honours the renderer's `blend_mode`.
  - Still pending: pattern `viewBox` / `preserveAspectRatio` tile
    fitting, and a `Paint`-level pattern variant once `oxideav-core`
    grows one (patterns currently paint through the direct `Renderer`
    endpoints).
- `feImage` filter primitive (SVG 1.1 §15.18) — places an
  already-decoded straight-alpha RGBA raster into the filter chain,
  fitted to the filter-primitive subregion with the full SVG 1.1 §7.8
  `preserveAspectRatio` algebra. This completes all 16 `<feXxx>`
  filter primitives of SVG 1.1 Chapter 15.
  - `image_source(src, sw, sh, ow, oh, par, sampling) -> Vec<u8>` plus
    the typed-pixel wrapper `image_source_pixels(...) -> Vec<Rgba>`.
    New types: `PreserveAspectRatio { align, meet_or_slice }` (with
    `Default` = `xMidYMid meet` per the §15.18 attribute table),
    `AspectRatioAlign` (all ten §7.8 `<align>` values),
    `MeetOrSlice::{Meet, Slice}`, and
    `ImageSourceSampling::{Nearest, Bilinear}` (the bilinear route
    follows the §15.18 "high quality viewers make use of appropriate
    interpolation techniques, for example bilinear or bicubic" note).
  - Fitting per §7.8: `align = none` scales each axis independently
    so the source exactly fills the target; the nine uniform
    alignments force a single scale factor — per-axis minimum under
    `meet`, maximum under `slice` — then anchor the scaled source at
    the min / midpoint / max of each axis. Target pixels the fitted
    source does not cover emit the §15.7.3 transparent-black value.
  - 12 unit tests (default attribute value, identity copy under both
    samplers, non-uniform `none` stretch, matching-aspect upscale,
    centred meet bands, min/max anchors, centred slice crop, bilinear
    interior weights, degenerate zero-extent source and target, panic
    guard, typed/byte-path parity) + 7 integration tests
    (`tests/filter_image.rs`: realistic-extent meet/slice geometry,
    all anchor placements, ×8 nearest block upscale, bilinear
    midpoint arithmetic, `feMerge` chain composition, typed parity).
- `feSpecularLighting` filter primitive (SVG 1.1 §15.22) — Phong-specular
  reflectance computed from the same §15.14 surface-normal Sobel kernel
  and §15.8 light-source descriptor as `feDiffuseLighting`.
  - `specular_lighting(src, width, height, &params) -> Vec<u8>` plus
    the typed-pixel wrapper
    `specular_lighting_pixels(...) -> Vec<Rgba>`. Parameters bundled in
    `SpecularLighting { surface_scale, specular_constant,
    specular_exponent, kernel_unit_length, light_color, light_source }`
    with a `Default` impl encoding the §15.22 attribute defaults
    (`surface_scale = 1`, `specular_constant = 1`,
    `specular_exponent = 1`, `kernel_unit_length = (1, 1)`,
    `light_color = white`, distant light at
    `azimuth = 0` / `elevation = 0`).
  - Algorithm follows §15.22 verbatim: form
    `H = (L + E) / Norm(L + E)` with the constant eye vector
    `E = (0, 0, 1)`, then emit
    `Sc = ks · pow(max(N·H, 0), specularExponent) · L_color` per RGB
    channel with `Sa = max(Sr, Sg, Sb)` (the §15.22 "non-opaque
    image" property distinguishing specular from diffuse, where
    diffuse sets `Da = 1.0` everywhere). The `max(N·H, 0)` clamp
    handles the §15.22 degenerate case `L = −E` and surfaces facing
    away from the halfway direction.
  - 15 unit tests covering: overhead-distant ⇒ full-white + full
    alpha; grazing distant ⇒ half-intensity; zero
    `specular_constant` ⇒ transparent black; coloured light ⇒
    `Sa = max-channel` (not 255); position-invariance under distant
    lights; back-of-surface light ⇒ zero; exponent monotonicity at a
    grazing angle; point-light directly overhead; spot-light
    outside the §15.8.4 limiting cone ⇒ zero; default-attribute
    smoke test; three negative-input panic paths; typed-pixel-
    wrapper equivalence with the byte-buffer path.

- `feDiffuseLighting` filter primitive (SVG 1.1 §15.14) — Phong-diffuse
  lighting of an image's alpha channel treated as a bump-map height
  field `Z(x, y) = surfaceScale · I(x, y)`. Supports all three §15.8
  light-source kinds.
  - `diffuse_lighting(src, width, height, &params) -> Vec<u8>` plus
    the typed-pixel wrapper `diffuse_lighting_pixels(...) -> Vec<Rgba>`.
    Parameters are bundled in `DiffuseLighting { surface_scale,
    diffuse_constant, kernel_unit_length, light_color, light_source }`
    with a `Default` impl encoding the §15.14 / §15.8.2 attribute
    defaults (`surface_scale = 1`, `diffuse_constant = 1`,
    `kernel_unit_length = (1, 1)`, `light_color = white`, distant
    light at `azimuth = 0`, `elevation = 0`).
  - `LightSource` enum mirrors the three SVG 1.1 light-source
    elements: `Distant { azimuth_deg, elevation_deg }` for §15.8.2,
    `Point { x, y, z }` for §15.8.3, and `Spot { x, y, z,
    points_at_x, points_at_y, points_at_z, specular_exponent,
    limiting_cone_angle_deg }` for §15.8.4 — the cone-angle field is
    `Option<f32>` matching §15.8.4's "if no value is supplied, there
    is no limiting cone".
  - Surface-normal computation follows §15.14's nine-region Sobel
    table verbatim: one kernel variant per corner / edge / interior
    cell, with the §15.14 `FACTORx / FACTORy` normalising constants
    tracked per region (`2/(3·d)`, `1/(2·d)`, `1/(3·d)`, `1/(4·d)`).
    The kernel returns `N = (Nx, Ny, 1) / Norm(Nx, Ny, 1)` per the
    §15.14 unit-vector formula.
  - Light-direction `L` is computed per the §15.14 closed forms: a
    constant `(cos(az)·cos(el), sin(az)·cos(el), sin(el))` for
    distant sources; `(light_pos − sample_pos) / Norm(…)` for point
    and spot sources where `Z(x, y) = surfaceScale · I(x, y)` is the
    sample's height-field value. Spot sources additionally scale the
    inherited `lighting-color` by `pow(−L·S, specularExponent)` per
    §15.14, where `S` is the unit vector from the spot source toward
    its `pointsAt` target; the §15.14 cut-offs (`−L·S ≤ 0` ⇒ no
    light; `−L·S < cos(limitingConeAngle)` ⇒ no light) zero the
    emission outside the cone.
  - Output formula `D = kd · max(N · L, 0) · L_color` reproduces
    §15.14's `D = kd · (N · L) · Light` with the standard Phong
    `max(·, 0)` clamp implied by "the standard diffuse component of
    the Phong lighting model"; `Da = 1.0` everywhere per the §15.14
    "alpha = 1.0 everywhere" statement.
  - `kernel_unit_length.0 <= 0` and `kernel_unit_length.1 <= 0` panic
    per §15.14's "A negative or zero value is an error".
  - 22 new tests across `src/filter.rs::diffuse_lighting_tests` and
    `tests/filter_diffuse_lighting.rs` covering: flat surface
    overhead-distant produces the light colour; flat surface grazing
    distant emits opaque black; `diffuse_constant = 0` collapses
    every pixel to opaque black; distant light is position-invariant
    on a flat surface and quantitatively matches `light_color ·
    sin(elevation)`; a step-function bump-map lights its facing side
    only; point light is brightest directly under the source on a
    flat plate; spot light with 5° cone illuminates the on-axis
    centre and dark-clamps the corners; `specular_exponent`
    concentrates emission toward the axis; no-cone spot illuminates
    the full hemisphere; default parameters match the §15.14 /
    §15.8.2 attribute defaults; `light_color` and `diffuse_constant`
    scale the output linearly; typed-pixel wrapper byte-equivalence;
    `Da = 1.0` invariant across all three light-source kinds; empty
    extent short-circuit; length-mismatch panic; `kernel_unit_length`
    zero / negative panics.
- `feBlend` filter primitive (SVG 1.1 §15.9) — per-pixel combination of
  two equally-sized inputs through one of five spec-listed modes.
  - `blend_filter(in1, in2, width, height, mode) -> Vec<u8>` plus the
    typed-pixel wrapper `blend_filter_pixels(...) -> Vec<Rgba>`. The
    `mode` argument takes a `BlendFilterMode` (`Normal | Multiply |
    Screen | Darken | Lighten`); the §15.9 attribute table lists
    `Normal` as the default (`BlendFilterMode::default()` returns it).
  - Result alpha follows the §15.9 mode-independent rule
    `qr = 1 − (1 − qa) · (1 − qb)` — evaluated once per pixel and
    shared across the three colour channels.
  - The five per-mode colour formulas operate on premultiplied RGB,
    matching the §15.9 statement that the `ca` / `cb` quantities are
    "premultiplied" in the formula table:
    `normal: cr = (1 − qa) · cb + ca`;
    `multiply: cr = (1 − qa) · cb + (1 − qb) · ca + ca · cb`;
    `screen: cr = cb + ca − ca · cb`;
    `darken: cr = Min((1 − qa) · cb + ca, (1 − qb) · ca + cb)`;
    `lighten: cr = Max((1 − qa) · cb + ca, (1 − qb) · ca + cb)`.
    The straight-alpha `u8` inputs are converted to premultiplied
    `[0, 1]` floats at the buffer boundary and the premultiplied
    result is converted back to straight-alpha bytes for output —
    the convention used elsewhere in the filter module
    (`composite_filter`, `merge`).
  - When `qr <= 0` (both operands fully transparent) the §15.7.3
    transparent-black value `(0, 0, 0, 0)` is emitted directly to
    avoid the undefined `0 / 0` un-premultiply division. The
    `cr / qr` colour division is otherwise clamped to `[0, 1]`
    before quantisation to absorb floating-point drift on the
    `screen` and `lighten` paths.
  - Per the §15.9 note, `normal` mode is the pixel-wise equivalent
    of `feComposite` operator `"over"`; the integration suite
    cross-checks the two routines on opaque pairs and confirms
    bit-exact agreement.
  - 22 new tests across `src/filter.rs::blend_filter_tests` and
    `tests/filter_blend.rs` covering: default mode is `Normal`;
    transparent-top yields bottom under `Normal`; opaque-top yields
    top under `Normal`; `Normal` opaque-pair matches `composite_filter`
    `Over`; `Multiply` opaque-pair is the component-wise product;
    `Screen` opaque-pair follows the `ca + cb − ca·cb` formula;
    `Darken` / `Lighten` opaque-pair reduce to component-wise min /
    max; result-alpha invariance across all five modes; typed-pixel
    wrapper byte-equivalence; full-transparent collapse to
    transparent black across modes; modes diverge on a general
    mixed-alpha pair (no enum-arm aliasing); empty-extent
    short-circuit; length-mismatch panics on `in1`, `in2`.
- `feDisplacementMap` filter primitive (SVG 1.1 §15.15) — per-pixel
  channel-driven warp of `in1` by the §15.15 algorithm
  `P'(x, y) = P(x + scale · (XC(x, y) − 0.5),
                y + scale · (YC(x, y) − 0.5))`,
  where `XC` / `YC` are the `[0, 1]` channel values of `in2` selected
  by `xChannelSelector` / `yChannelSelector`.
  - `displacement_map(in1, in2, width, height, scale, x_channel,
    y_channel, sampling) -> Vec<u8>` plus the typed-pixel wrapper
    `displacement_map_pixels(...) -> Vec<Rgba>`. The `XC` / `YC`
    arguments take a `DisplacementChannel` (`R | G | B | A`); both
    attributes default to `A` per the §15.15 attribute table
    (`DisplacementChannel::default()` returns `A`).
  - The §15.15 paragraph "the calculations using the pixel values
    from `in2` are performed using non-premultiplied color values"
    matches the straight-alpha convention used throughout the
    filter module, so the selected channel byte divided by `255`
    is `XC` / `YC` directly without an explicit un-premultiply.
  - Two sample-reconstruction policies are wired in
    (`DisplacementSampling`): `Nearest` rounds the warped source
    coordinate to the nearest integer and copies the source byte
    triple verbatim (round-half-away-from-zero, matching the
    `OffsetSampling::Nearest` convention so the two integer-rounding
    policies stay consistent across the filter module); `Bilinear`
    resamples the four-pixel neighbourhood around the fractional
    source coordinate, the §15.15 "high quality viewers apply an
    interpolent on the surrounding pixels, for example bilinear or
    bicubic" route. Out-of-bounds source positions and out-of-bounds
    members of the bilinear footprint emit the §15.7.3
    transparent-black value `(0, 0, 0, 0)`, naturally fading the
    warped image at the displacement-induced edges. The bilinear
    path coincides bit-exactly with the nearest path when the
    per-pixel warped coordinate is integer-valued.
  - `scale = 0` reduces the operation to a copy of `in1`
    (§15.15 attribute table: "When the value of this attribute is 0,
    this operation has no effect on the source image").
    Negative `scale` is permitted — the formula is linear in `scale`
    so a sign flip inverts the per-axis shift direction, which is a
    common authoring shortcut for the §15.15 example pipelines.
  - 24 new tests across `src/filter.rs::displacement_map_tests` and
    `tests/filter_displacement_map.rs` covering: `scale = 0` identity
    under both sampling policies; half-grey (XC = YC ≈ 0.5) shift
    rounds to zero under nearest; XC = 1.0 / scale = 10 pulls source
    column `x + 5`; XC = 0.0 / scale = 10 pulls column `x − 5`; the
    §15.7.3 OOB → transparent-black rule for partial and full extent
    misses; `DisplacementChannel::default()` reads the alpha channel;
    `x_channel` and `y_channel` are independently wired (swapping
    them produces a different warp); negative `scale` inverts the
    direction; uniform-channel warps respect the analytic per-axis
    shift formula; the warp is purely local — no synthesised
    colours; integer-shift bilinear-equals-nearest invariant on a
    multi-row source; fractional-shift bilinear blends adjacent
    pixels with the correct interpolation weights; typed-pixel
    wrapper byte-equivalence under both sampling policies and an
    arbitrary 6×6 map; empty-extent (`0×N` / `N×0`) short-circuit to
    an empty `Vec`; length-mismatch panics on `in1`, `in2`;
    NaN-`scale` panic guard.
- `feTile` filter primitive (SVG 1.1 §15.23) — periodic replication of
  a reference tile across a target rectangle.
  - `tile(src, src_width, src_height, out_width, out_height) -> Vec<u8>`
    plus the typed-pixel wrapper `tile_pixels(...) -> Vec<Rgba>`. The
    §15.23 statement "i and j can be any integer value" reduces, per
    output pixel `(ox, oy)`, to the Euclidean remainder lookup
    `(ox mod src_width, oy mod src_height)` into the source — the
    analytical form of the integer-shift family applied at every
    output sample. Source and target rectangles are aligned at the
    origin (the i = 0, j = 0 copy of the tile lands with its top-left
    at the target top-left); callers that need a different alignment
    shift the input through `offset` before tiling.
  - 15 new tests across `src/filter.rs::tile_tests` and
    `tests/filter_tile.rs` covering: identity when extents match;
    4×4 from 2×2 verbatim replication; 3×2 partial-period truncation
    on the trailing column; 1×1 constant-fill degenerate case; 2×2
    crop from a 4×4 reference; zero-extent target shortcut; 9×9
    triple replication of a 3×3 reference; typed-wrapper round-trip
    parity; wrong-source-length panic; empty-source-with-non-empty-
    target panic; empty-source-with-empty-target shortcut; integration
    tests for 64×64 tiling of an 8×8 gradient, 20×13 from a 7×5
    non-multiple source, alpha preservation, 1×4 strip extension, and
    the "shift-then-tile is tile" invariant.
- `feFlood` / `feOffset` / `feMerge` filter primitives (SVG 1.1
  §15.16 / §15.21 / §15.19) — the three "drop-shadow building
  blocks" that compose into the §15.2 example pipeline.
  - `flood(width, height, r, g, b, flood_opacity) -> Vec<u8>` plus
    the typed-pixel wrapper `flood_pixels(...) -> Vec<Rgba>`. Emits
    a `width × height` packed-RGBA buffer in which every pixel
    carries the resolved `flood-color` triple modulated by
    `flood-opacity` (straight-alpha form, with `flood_opacity`
    clamped to `[0, 1]` and quantised half-up to `u8`).
  - `offset(src, width, height, dx, dy, sampling) -> Vec<u8>` plus
    the typed-pixel wrapper `offset_pixels(...) -> Vec<Rgba>`.
    Translates the packed-RGBA source by `(dx, dy)`; output pixels
    whose source position falls outside the input extent are set to
    transparent black per the §15.7.3 "undefined pixels are set to
    transparent black" rule. Two `OffsetSampling` policies are
    wired in: `Nearest` (rounds `(dx, dy)` to the nearest integer
    via `f32::round` and copies source pixels verbatim — the
    default, exact for the common case of integer shifts produced
    by user-space `dx` / `dy` attributes on an untransformed
    primitive) and `Bilinear` (resamples the four-pixel
    neighbourhood for fractional shifts — the §15.21 "high quality
    viewer should make use of appropriate interpolation techniques,
    for example bilinear or bicubic" route; out-of-bounds samples
    contribute transparent black, naturally fading the offset
    image at the edges). The bilinear path coincides exactly with
    the nearest path for integer `(dx, dy)`.
  - `merge(width, height, &[&[u8]]) -> Vec<u8>` plus the
    typed-pixel wrapper `merge_pixels(width, height, &[&[Rgba]])
    -> Vec<Rgba>`. Composites N input layers bottom-to-top using
    the §14.2 simple-alpha-compositing `over` algebra
    `αo = αs + αd · (1 − αs)`,
    `co = (cs · αs + cd · αd · (1 − αs)) / αo`. With zero layers
    the result is transparent black (the filter-effects-region
    initial value per §15.1). With a single layer the result is
    that layer verbatim. With N ≥ 2 layers the canonical n − 1
    `feComposite` reduction is recovered transparently, matching
    `((L0 over L1) … over LN)` composition.
  - 31 new tests across `src/filter.rs::flood_offset_merge_tests`
    and `tests/filter_flood_offset_merge.rs` covering: flood
    extent / opacity quantisation / range clamping / NaN-panic
    guard / empty-extent shortcut; offset integer shift in both
    directions / undefined-pixel transparent-black rule / zero
    identity / nearest rounding / bilinear half-pixel split /
    bilinear-integer-equals-nearest identity / NaN-panic guard /
    length mismatch panic; merge zero-layer transparent-black
    canvas / single-layer identity / opaque-over-anything /
    transparent-over-anything / half-alpha 50/50 average /
    three-layer associativity / typed wrapper round-trip /
    extent mismatch panic. The end-to-end §15.2 drop-shadow
    pipeline shape (`SourceAlpha → feGaussianBlur → feOffset →
    feMerge(shadow, source)`) is exercised, including the
    `feFlood + feComposite-In` shadow-tint variant.
- `feTurbulence` filter primitive (SVG 1.1 §15.24) — Perlin-noise
  source primitive, exposed as
  `pub fn turbulence_filter(width, height, &params) -> Vec<u8>` plus
  the typed-pixel wrapper `turbulence_filter_pixels(width, height,
  &params) -> Vec<Rgba>`. Implements the §15.24 algorithm verbatim:
  the Park–Miller minimum-standard LCG (`a = 16807`, `m = 2^31 − 1`)
  seeds a permutation table and four channel-specific gradient
  tables; `noise2(x, y)` applies a `t² · (3 − 2t)` smoothstep to a
  bilinear interpolation between four surrounding lattice gradients;
  the `turbulence` accumulator sums `num_octaves` `noise2` terms with
  geometrically-doubling frequency and halving amplitude. Both
  `type` arms are wired in: `Turbulence` (`SUM |noise2|`, aim
  `[0, 1]`, quantised as `value · 255`) and `FractalNoise`
  (`SUM noise2`, aim `[-1, 1]`, quantised as `(value · 255 + 255) /
  2`). The `Turbulence` parameter block exposes the full §15.24
  attribute set: `base_frequency_x` / `base_frequency_y`,
  `num_octaves`, `seed`, `kind` (`TurbulenceType`), `stitch_tiles`
  (`StitchTiles`), and the `(tile_x, tile_y, tile_width,
  tile_height)` filter-primitive subregion. `Turbulence::new(fx, fy)`
  applies the §15.24 defaults (`num_octaves = 1`, `seed = 0`,
  `kind = Turbulence`, `stitch_tiles = NoStitch`, zero-extent tile);
  builder-style `with_num_octaves` / `with_seed` / `with_kind` /
  `with_stitch_tiles` / `with_tile_region` set individual attributes.
  `setupSeed` from §15.24 — `if (lSeed <= 0) lSeed = -(lSeed %
  (RAND_M − 1)) + 1; if (lSeed > RAND_M − 1) lSeed = RAND_M − 1;` —
  is implemented as `turb_setup_seed` and clamps non-positive and
  out-of-range inputs back into the positive `[1, RAND_M − 1]`
  window. The `stitchTiles="stitch"` path rounds the base
  frequencies to the nearer of `floor(width · frequency) / width`
  vs. `ceil(width · frequency) / width` (and the same for `height`)
  so the tile rectangle contains an integral number of first-octave
  Perlin tiles, and wraps the lattice indices at the right and
  bottom edges of the active area so the output tiles seamlessly.
  Each octave doubles `stitchWidth` / `stitchHeight` so the
  higher-octave lattices wrap on their own period. Output channels
  are clamped to `[0, 255]` and re-quantised half-up. Complexity is
  `O(W · H · num_octaves)`. 19 new tests in the `src/filter.rs`
  `turbulence_tests` suite, including the §15.24 self-check
  (`turb_setup_seed(1)` followed by 10000 LCG iterations yields
  `1043618065`), the `setupSeed` clamp for positive, zero, and
  negative inputs, deterministic byte-for-byte output for repeated
  invocations at the same seed, divergent output for different
  seeds, divergent output across the four channels (independent
  gradient tables), `turbulence` aim into `[0, 255]` (per-channel
  mean strictly inside `(1, 254)`), `fractalNoise` aim around the
  signed centre 128 (per-channel mean within ±48 of 128 over a
  48×48 grid), zero base-frequency produces a per-channel constant,
  the typed-pixel wrapper agrees with the byte API, empty extent
  returns an empty buffer, output length matches `width · height ·
  4`, `num_octaves = 1` differs from `num_octaves > 1`, the
  `stitchTiles="stitch"` path produces seam-continuous output across
  the tile boundary, and 3 `#[should_panic]` guards for non-positive
  base-frequency components and `num_octaves = 0`. Math cited to
  `docs/image/svg/svg11-second-edition.pdf` §15.24.

- `feConvolveMatrix` filter primitive (SVG 1.1 §15.13) — general 2-D
  matrix convolution over a packed-RGBA buffer, exposed as
  `pub fn convolve_matrix(src, width, height, &cm) -> Vec<u8>` plus the
  typed-pixel wrapper `convolve_matrix_pixels(&[Rgba], …)`. Implements
  the §15.13 formula verbatim:
  `COLOR_{X,Y} = (SUM_I SUM_J SOURCE_{X−targetX+J, Y−targetY+I} ·
  kernelMatrix[orderX−J−1, orderY−I−1]) / divisor + bias`,
  including the spec-mandated 180° kernel rotation ("the values in
  the kernel matrix are applied such that the kernel matrix is rotated
  180 degrees relative to the source and destination images"). The
  `ConvolveMatrix` parameter block exposes the full spec attribute set:
  `order_x` × `order_y` kernel dimensions, `kernel` row-major weights,
  `divisor`, `bias`, `target_x` / `target_y` anchor positioning,
  `edge_mode`, and `preserve_alpha`. `ConvolveMatrix::new(ox, oy, k)`
  applies the §15.13 defaults — `divisor = sum(k)` (falling back to
  `1.0` when the sum is zero), `bias = 0`, `target = (floor(ox/2),
  floor(oy/2))`, `edge_mode = Duplicate`, `preserve_alpha = false`.
  Builder-style setters `with_bias` / `with_divisor` / `with_target` /
  `with_edge_mode` / `with_preserve_alpha` apply the corresponding spec
  attributes. All three §15.13 edge-mode policies are implemented in
  the new `ConvolveEdgeMode` enum: `Duplicate` clamps out-of-bounds
  reads to the nearest in-range coordinate; `Wrap` uses toroidal
  addressing (`x.rem_euclid(width)` / `y.rem_euclid(height)`); `None`
  returns `(0, 0, 0, 0)` for out-of-bounds samples. `preserve_alpha =
  true` (§15.13 wording: "the filter will temporarily unpremultiply the
  color component values, apply the kernel, and then re-premultiply at
  the end") convolves only the RGB channels of the straight-alpha
  source — alpha is taken from the un-convolved target pixel
  (`ALPHA_{X,Y} = SOURCE_{X,Y}` per the spec's preserveAlpha=true
  branch). Output channels are clamped to `[0, 255]` and re-quantised
  half-up. Complexity is `O(W · H · orderX · orderY)` — `feConvolveMatrix`
  is the catch-all arbitrary-2-D-kernel primitive; the existing
  separable Gaussian path (`feGaussianBlur`) stays the right choice
  for that common case. 17 new tests: 16 unit tests in the `src/filter.rs`
  `convolve_matrix_tests` suite (identity 3×3 kernel byte-for-byte
  round-trip on a pseudo-random pattern; box-blur 3×3 solid-image
  invariance across all three edge modes; the spec's §15.13 worked
  example reproduces the spec-listed `(9·0 + 8·20 + 7·40 + 6·100 +
  5·120 + 4·140 + 3·200 + 2·220 + 1·240) / 45 = 3480 / 45 = 77.333…`
  to a byte (77) at the (1, 1) target pixel, demonstrating the 180°
  kernel rotation; `preserve_alpha = true` leaves the
  source alpha byte-identical while the RGB channels blur;
  `edge_mode = "none"` zeroes out-of-bounds reads exactly; 1×1 image
  under any kernel + `Duplicate` is identity; `Wrap` smoke test on a
  solid 2×2; `bias = 0.25` shifts every channel by `+64`; `bias =
  -1.0` clamps every output to 0; the Sobel-X kernel produces a
  byte-exact-zero high-pass response on a constant image; the
  §15.13 180° kernel-rotation property is asserted by an asymmetric
  delta-impulse fixture; the typed-pixel wrapper agrees with the
  byte API on an asymmetric kernel + bias + wrap edge mode; empty
  image returns empty buffer; non-square 5×1 kernel only blurs the X
  axis; non-default `target` shifts the kernel anchor; 5 `#[should_panic]`
  guards for wrong input length, zero divisor, wrong kernel length,
  zero order, and out-of-range target) plus 1 integration test in
  `tests/filter_convolve_matrix.rs` exercising the public re-exports.
  Math cited to `docs/image/svg/svg11-second-edition.pdf` §15.13; no
  `image` / `imageproc` / `opencv` / `cairo` / `skia` / `resvg` /
  `librsvg` source consulted.

## [0.1.2](https://github.com/OxideAV/oxideav-raster/compare/v0.1.1...v0.1.2) - 2026-05-29

### Other

- feComposite Porter-Duff + arithmetic (SVG 1.1 §15.12)
- feComponentTransfer 5-mode per-channel transfer function (SVG 1.1 §15.11)
- feGaussianBlur separable Gaussian blur (SVG 1.1 §15.17)
- feColorMatrix (SVG 1.1 §15.10) — matrix / saturate / hueRotate / luminanceToAlpha
- feMorphology erode/dilate filter primitive (SVG 1.1 §15.20)
- Catmull–Rom round-trip + PSNR regression coverage
- add ImageFilter::Lanczos3 (6×6 windowed-sinc image resampling)
- add ImageFilter::BSpline cubic B-spline image resampling
- Catmull–Rom bicubic image filter (B=0, C=1/2)
- pre-baked 256-entry stops LUT for linear / radial paints
- 4 non-separable HSL blend modes (PDF §11.3.5.3 / W3C §11)
- 11 PDF §11.3.5 standard separable blend modes
- Mitchell–Netravali bicubic image filter + linear-RGB gradient interpolation

### Added

- `feComposite` filter primitive (SVG 1.1 §15.12) — pixel-wise
  combination of two equal-sized packed-RGBA buffers, exposed as
  `pub fn composite_filter(in1, in2, width, height, op) -> Vec<u8>` plus
  the typed-pixel wrapper `composite_filter_pixels(&[Rgba], &[Rgba], …)`,
  selected by the new `CompositeOp` enum. `in1` maps to the spec's `in`
  / `i1` operand and `in2` to `in2` / `i2`. The compositing algebra runs
  in the premultiplied-alpha domain fixed by §14.2 ("all color values
  use premultiplied alpha"): each straight-alpha input is converted to
  premultiplied `[0, 1]`, the operator is evaluated, then the result is
  un-premultiplied back to straight-alpha `u8`.
  - The five Porter–Duff operators (`Over` / `In` / `Out` / `Atop` /
    `Xor`, referenced by §15.12) are expressed through the standard
    blend-factor pair `(Fa, Fb)`: `co = ca·Fa + cb·Fb`,
    `αo = αa·Fa + αb·Fb`, derived from the §14.2 simple-alpha formula
    `Cr' = (1 − Ea)·Cr + Er` already used by `composite_rgba_premultiplied`.
    Factors: `over` `(1, 1−αa)`; `in` `(αb, 0)`; `out` `(1−αb, 0)`;
    `atop` `(αb, 1−αa)`; `xor` `(1−αb, 1−αa)`.
  - The `Arithmetic { k1, k2, k3, k4 }` operator evaluates the §15.12
    per-channel formula `result = k1·i1·i2 + k2·i1 + k3·i2 + k4` on the
    premultiplied channels, clamping each result channel to `[0, 1]`.
  - Re-quantisation uses the same half-up `round(x · 255)` rule
    (`quantise_unit`) as the rest of the filter module; a fully
    transparent result normalises to `(0, 0, 0, 0)`.
- `feComponentTransfer` filter primitive (SVG 1.1 §15.11) — per-pixel,
  per-channel transfer function over a packed-RGBA buffer, exposed as
  `pub fn component_transfer(src, width, height, &ct) -> Vec<u8>` plus
  the typed-pixel wrapper `component_transfer_pixels(&[Rgba], …)`. The
  §15.11 spec defines five `type=` modes per channel, applied
  independently to R / G / B / A on un-premultiplied channel values
  normalised to `[0, 1]`, with the result clamped to `[0, 1]` before
  re-quantising back to `u8`:
  - `identity` — `C' = C` (the no-op default).
  - `table` — piecewise-linear interpolation across `N + 1`
    `tableValues`. For `C ∈ [0, 1]` let `s = C · N`, `k = floor(s)`,
    `f = s - k`; then `C' = v_k + f · (v_{k+1} - v_k)`. At the `C = 1`
    boundary the interpolation pins to `v_N`. An empty
    `tableValues` (or a list of fewer than 2 entries) collapses to
    `identity` per §15.11's fall-back wording.
  - `discrete` — step function across `N` `tableValues`. For
    `C ∈ [0, 1]` let `k = floor(C · N)` clamped to `[0, N-1]`; then
    `C' = v_k`. An empty list collapses to `identity`.
  - `linear` — affine transform `C' = slope · C + intercept`.
  - `gamma` — `C' = amplitude · C^exponent + offset`. `exponent` must
    be strictly positive (§15.11 error processing); a non-positive or
    NaN exponent panics. Negative channel inputs are floored to zero
    before the `powf` to keep the spec's "evaluate then clamp"
    ordering well-defined.
  Public surface: `pub enum TransferFunc { Identity, Table(Vec<f32>),
  Discrete(Vec<f32>), Linear { slope, intercept }, Gamma { amplitude,
  exponent, offset } }` with an inherent `apply(c) -> f32` helper, plus
  `pub struct ComponentTransfer { r, g, b, a }` of four
  `TransferFunc` values with an `::identity()` constructor and
  `with_r` / `with_g` / `with_b` / `with_a` builder-style setters.
  `ComponentTransfer::default()` is the identity. All-identity hits a
  byte-copy fast path that skips the f32 round-trip entirely. 15 new
  tests in the `src/filter.rs` unit-suite (all-identity fast-path
  passthrough; `Linear { slope: -1, intercept: 1 }` inverts R only;
  `Gamma { exp: 2.2 }` ∘ `Gamma { exp: 1/2.2 }` round-trips within
  ±1 LSB across an 8×8 sampler; `Discrete(vec![0, 0.5, 1])` step
  boundaries at `1/3` and `2/3` of the unit interval;
  `Table(vec![0, 1])` reduces to identity; `Table(vec![0, 0.5])`
  halves the value; empty image returns empty buffer; solid image
  under identity is invariant; `Linear` on alpha leaves RGB
  byte-exact; `Linear { slope: 0, intercept: 1 }` saturates to 255;
  typed-pixel wrapper agrees with byte API across a mixed-mode
  configuration; empty `Table` / `Discrete` fall back to identity;
  `#[should_panic]` guards for wrong input length, zero-exponent
  gamma, and negative-exponent gamma) plus 8 in
  `tests/filter_component_transfer.rs` (public-API all-identity
  byte passthrough; `Linear` invert on R only; `Table(vec![0, 1])`
  identity on G; `Discrete(vec![0, 1])` threshold at `0.5`; gamma
  2.2 round-trip via inverse on R/G/B; pixels-wrapper / byte-API
  agreement on a mixed-mode configuration; `default()` ==
  `identity()`; `Linear { 0, 1 }` saturates every byte to 255;
  `Linear { 1, -1 }` clamps every byte to 0). Math cited to
  `docs/image/svg/svg11-second-edition.pdf` §15.11; no `image` /
  `imageproc` / `opencv` / `cairo` / `skia` / `resvg` / `librsvg`
  source consulted.

- `feGaussianBlur` filter primitive (SVG 1.1 §15.17) — separable
  Gaussian blur over a packed-RGBA buffer, exposed as
  `pub fn gaussian_blur(src, width, height, std_x, std_y) -> Vec<u8>`
  plus the typed-pixel wrapper
  `gaussian_blur_pixels(&[Rgba], ...)`. The spec defines the kernel as
  the normalised separable Gaussian `G(x, y) = H(x) · I(y)` with
  `H(x) = exp(-x²/(2s²)) / sqrt(2π·s²)` and `I(y) = exp(-y²/(2t²)) /
  sqrt(2π·t²)`, and explicitly permits a "separable convolution"
  implementation. Two branches mirror the two performance regimes
  the spec calls out:
  - **Direct discrete kernel** for `std_x < GAUSSIAN_BLUR_BOX_THRESHOLD`
    (= `2.0`): build the 1-D Gaussian on `[-ceil(3·s) .. ceil(3·s)]`
    (capturing ≈99.7% of the analytical mass), renormalise so the
    discrete row sum equals exactly `1.0` in `f32` (removes the DC
    drift that would otherwise creep in from truncating the tails),
    then run one X-pass over rows and one Y-pass over columns with
    clamp-to-edge boundary handling.
  - **Three-box-blur approximation** for `s >= 2.0`: the spec's
    `d = floor(s · 3·sqrt(2π)/4 + 0.5)` formula picks the box size;
    if `d` is odd we compose three centred box-blurs of size `d`, if
    `d` is even we compose two box-blurs of size `d` (centred half a
    pixel to the left and to the right respectively, per the spec
    paragraph) with one centred box-blur of size `d + 1`. Each box
    pass is an O(W·H) rolling-sum per channel.
  Both branches are pure separable (X-pass then Y-pass) so the public
  `(std_x, std_y)` argument pair selects per-axis blur independently;
  zero on either axis disables the effect on that axis; zero on both
  returns the input unchanged; negative or NaN panics per the spec's
  error-processing rules. Mass conservation is exact at the
  analytical level and bounded-loss at `u8` quantisation (far-tail
  samples round to zero). 21 new tests: 12 in the `src/filter.rs`
  unit suite (zero-stddev identity; solid-image invariance across
  nine `(sx, sy)` configurations spanning both branches; impulse-
  response symmetry / monotonicity / centre-dominance on a small
  canvas for the direct branch; impulse-response axis-aligned
  monotonicity on a 21×21 canvas for the box branch; separability
  identity `blur(sx, sy) ≡ blur(sx, 0) ∘ blur(0, sy)` on
  pseudo-random content for both branches; axis-only blur preserves
  the orthogonal axis exactly; typed-pixel wrapper agreement with
  the byte API across both branches; empty image returns empty
  buffer; `box_sizes_for_std` table reproduces the spec formula at
  `s = 2.0 / 3.0 / 4.0 / 5.0`; kernel normalisation sum, centre
  dominance, and symmetry for the direct branch; `#[should_panic]`
  guards for negative `std_x` and wrong input length) plus 9 in
  `tests/filter_gaussian_blur.rs` (public-API zero-stddev identity;
  `GAUSSIAN_BLUR_BOX_THRESHOLD` constant value; solid-image
  byte-exact invariance across nine `(sx, sy)` configurations;
  SourceAlpha-style input keeps RGB at zero; impulse-response
  four-fold mirror symmetry at four standard deviations; bounded
  mass conservation; pixels-wrapper / byte-API agreement across
  branches; X-only blur leaves Y-axis untouched; box-branch blur is
  monotone across a vertical step edge). Math cited to
  `docs/image/svg/svg11-second-edition.pdf` §15.17; no `image` /
  `imageproc` / `opencv` / `cairo` / `skia` source consulted.
- `feColorMatrix` filter primitive (SVG 1.1 §15.10) — per-pixel
  4×5 colour-matrix transform on packed-RGBA buffers. The §15.10
  spec defines the operation on un-premultiplied normalised channel
  values: `(R', G', B', A')ᵀ = M · (R, G, B, A, 1)ᵀ`, with the
  trailing `1` acting as a bias-column multiplier so a matrix row
  can encode a constant offset. Output is clamped to `[0, 1]` and
  re-quantised to `u8`. Exposed as
  `pub fn color_matrix(src, w, h, &m) -> Vec<u8>` plus the typed-
  pixel convenience wrapper `color_matrix_pixels(&[Rgba], ...)`,
  the `ColorMatrix([[f32; 5]; 4])` row-major 4×5 matrix type, and
  the `color_matrix_op(src, w, h, op, &user)` dispatcher driven by
  the `ColorMatrixOp { Matrix, Saturate(f32), HueRotate(f32),
  LuminanceToAlpha }` enum (mirroring the SVG `type=` attribute).
  The three parameterised matrices are reproduced verbatim from
  §15.10's coefficient tables:
  - `ColorMatrix::saturate(s)` — desaturation/saturation factor `s`
    (clamped to `[0, ∞)`; `s = 1` is identity, `s = 0` collapses
    RGB to the spec's `(0.213, 0.715, 0.072)` BT.709 luminance
    scalar).
  - `ColorMatrix::hue_rotate(degrees)` — rotation around the
    achromatic axis, built as
    `const_matrix + cos(θ)·cos_matrix + sin(θ)·sin_matrix` from the
    three §15.10 coefficient blocks; alpha row stays identity.
  - `ColorMatrix::luminance_to_alpha()` — fixed matrix producing
    transparent black RGB and alpha equal to
    `0.2125·R + 0.7154·G + 0.0721·B` (the §15.10 luminance triple,
    distinct from the rounded saturate set above — we follow the
    spec literally for each operator). Used as the matrix back-end
    for SVG `mask-type="luminance"` / PDF `SMask` `Luminosity`.
  - `ColorMatrix::identity()` and `ColorMatrix::from_op(op, user)`
    constructors for callers that want to inspect / cache /
    compose the matrix before applying it.
  21 new tests: 13 in the `src/filter.rs` unit suite (identity
  byte-for-byte round-trip on a pseudo-random pattern; saturate(1)
  ≈ identity within 1 LSB; saturate(0) collapses RGB to the
  analytic luminance scalar; hueRotate(0) ≈ identity; hueRotate
  preserves grey-axis pixels across 6 angles; hueRotate(360°) ≈
  identity; luminanceToAlpha zeros RGB and writes the §15.10
  luminance to alpha at the analytic value; `color_matrix_op`
  dispatches byte-exactly against `ColorMatrix::from_op`; positive
  + negative out-of-gamut matrix entries clamp at 255/0 rather than
  wrap; bias column adds a constant offset across all pixels;
  typed-pixel wrapper round-trips through the byte API across all
  four operator families; zero-area image returns an empty buffer;
  `#[should_panic]` guard for wrong-length input) plus 8 integration
  tests in `tests/filter_color_matrix.rs` (public-API identity
  byte-exact; saturate(0) greyscale invariant across every pixel of
  an 8×5 buffer; hueRotate preserves alpha and grey-axis brightness
  across 6 angles; luminanceToAlpha analytic check across 5
  representative pixels including pure primaries; typed-pixel
  wrapper agreement across all four operator families; user-supplied
  matrix branch halves every channel correctly; hueRotate(180°) on
  pure red clamps R to 0 and lifts G to the analytic `0.426·255`
  value; zero-area image returns empty across every operator). Math
  cited to `docs/image/svg/svg11-second-edition.pdf` §15.10; no
  `image` / `imageproc` / `opencv` / `cairo` / `skia` source
  consulted.
- `feMorphology` filter primitive (SVG 1.1 §15.20) — erosion and
  dilation of a packed-RGBA buffer by an axis-aligned rectangular
  structuring element of half-extents `(rx, ry)`, exposed as
  `pub fn morphology(src, w, h, rx, ry, op) -> Vec<u8>` plus the
  typed-pixel convenience wrapper `morphology_pixels(&[Rgba], ...)`
  and the `MorphologyOp { Erode, Dilate }` enum. Per the spec the
  output is the component-wise min (erode) or max (dilate) of the
  RGBA values inside the kernel rectangle, with the discrete kernel
  realised as a `(2·rx + 1) × (2·ry + 1)` window inclusive of the
  centre (the standard "ball of radius r" in discrete morphology).
  Boundary handling is clamp-to-edge. The implementation exploits the
  classical separability of flat rectangular structuring elements
  (`f ⊖ B = (f ⊖ Bx) ⊖ By`, `f ⊕ B = (f ⊕ Bx) ⊕ By` — Serra,
  *Image Analysis and Mathematical Morphology*, 1982 §I.4 Theorem 4.1
  / Gonzalez & Woods, *Digital Image Processing*, 3rd ed. 2008 §9.4.1)
  to run one horizontal 1-D sliding-window pass followed by one
  vertical 1-D pass, dropping per-pixel work from `O(rx · ry)` to
  `O(rx + ry)`. 16 new tests: 9 in the `src/filter.rs` unit suite
  (zero-radius identity, solid-image invariance under both operators
  across 6 radii, dilation footprint of an isolated bright pixel
  matches the 25-pixel 5×5 kernel exactly, erosion shaves a 7×7
  block down to 5×5 at `rx = ry = 1`, the duality
  `erode(f) = ¬dilate(¬f)` byte-exact across 5 radii on a noisy
  pattern, the separable H-then-V pipeline matches the naive 2-D
  reference across 5 radii × 2 operators on a 11×9 pseudo-random
  field, per-pixel extensivity
  `erode(f) ≤ f ≤ dilate(f)` across 5 radii, the typed-pixel wrapper
  round-trips through the byte API, and a `#[should_panic]` guard
  for wrong-length input) plus 7 integration tests in
  `tests/filter_morphology.rs` (public-API zero-radius identity,
  isolated-pixel dilation paints exactly 7×3 = 21 bright pixels for
  `rx = 3, ry = 1`, a 1-pixel-wide line is fully erased by
  `rx = 1, ry = 0` erosion, closing is idempotent on the interior of
  a 9×9 block, opening with a 3×3 SE removes a detached noise pixel
  while preserving a 5×5 block, axis-decoupled `ry = 0` dilation
  does not smear vertically, and the typed-pixel wrapper matches the
  byte API across 4 radii × 2 operators). Math cited to
  `docs/image/svg/svg11-second-edition.pdf` §15.20 + Serra (1982) +
  Gonzalez & Woods (2008); no `image` / `imageproc` / `opencv` /
  `cairo` / `skia` source consulted.
- Catmull–Rom round-trip regression tests in `tests/image_catmull_rom.rs`:
  a 1:1-scale identity check on a smooth synthetic plate (asserts
  PSNR ≈ ∞ — the interpolation property `k(0)=1, k(±n)=0` implies
  pixel-perfect reproduction at unit scale), a downsample→upsample
  chain bound (32×32 → 16×16 → 32×32 must clear 30 dB; measured
  56.33 dB at HEAD), and a head-to-head sanity assertion that
  Catmull–Rom beats nearest-neighbour by >5 dB on the same chain
  (measured margin 24 dB: 56.33 vs 32.32). Cites Catmull & Rom
  (1974) and Mitchell & Netravali (1988) for the underlying math —
  no external image-library source consulted.
- `ImageFilter::Lanczos3` — windowed-sinc image resampling at `a = 3`,
  the wider sibling of the existing `Lanczos2`. The kernel is
  `lanczos3(x) = sinc(π·x) · sinc(π·x/3)` for `|x| < 3` (zero elsewhere)
  — the standard high-quality reconstruction filter of the image-
  processing literature (Duchon, "Lanczos filtering in one and two
  dimensions", 1979; Turkowski, "Filters for Common Resampling Tasks",
  1990). The 2-D filter is the separable product `lanczos3(x) * lanczos3(y)`
  evaluated over a 6×6 footprint (36 taps vs Lanczos2's 16), so it
  captures more of the underlying sinc main lobe and a piece of the
  first negative side-lobe — sharper than Lanczos2 with a less abrupt
  impulse-response truncation, at the cost of 2.25× the per-pixel
  work and a stronger secondary side-lobe that can overshoot further.
  Identical bookkeeping to the Lanczos2 path: premultiplied-alpha
  accumulation, clamp-to-edge for footprints that extend past the
  texture boundary, per-axis weight re-normalisation, and a final
  per-channel `[0, 255]` clamp before the un-premultiply. The
  refactor extracts a shared const-generic `sample_image_lanczos_a::<N, W>`
  (`N` is the half-window in source pixels, `W = 2·N` the per-axis
  tap count) so the Lanczos2 and Lanczos3 samplers are byte-identical
  apart from `a` and the kernel pointer. Selectable via
  `Renderer::image_filter`; the renderer default stays `Bilinear`. 10
  new tests (4 kernel unit tests in `renderer.rs` covering unit-at-zero
  / vanishing at non-zero integers / even symmetry / negative side-lobe
  presence vs the cubic B-spline / wider window than Lanczos2, plus 6
  integration tests in `tests/image_lanczos3.rs` covering solid-colour
  centre + clamped-corner preservation, seam blending, in-gamut clamp,
  sharper-than-Lanczos2 step edge, and the unchanged renderer default).
- `ImageFilter::BSpline` — cubic B-spline image resampling, the `B = 1,
  C = 0` *approximating* member of the Mitchell–Netravali (1988) BC
  reconstruction-filter family and the third canonical point alongside
  Mitchell (`B = C = 1/3`) and Catmull–Rom (`B = 0, C = 1/2`). It is the
  smoothest of the three: the kernel is everywhere non-negative, so it
  cannot ring or overshoot (nothing to clamp), at the cost of the
  strongest blur. Unlike Catmull–Rom it does not pass through the source
  samples (`k(0) = 4/6`, `k(±1) = 1/6`), so it smooths rather than
  interpolates — the right choice for halo-free, monotone-preserving
  *downscaling* / minification. Reuses the shared `sample_image_bc_cubic`
  4×4 separable premultiplied-alpha sampler via a new `b_spline(x)`
  kernel wrapper over the existing generic `bc_cubic(x, B, C)` evaluator,
  so the boundary clamp, weight re-normalisation, and un-premultiply are
  byte-identical across the family. Selectable via
  `Renderer::image_filter`; the renderer default stays `Bilinear`. 10 new
  tests (5 kernel unit tests in `renderer.rs` covering the approximating
  property `k(0) = 4/6` / even symmetry / everywhere-non-negative (no
  ringing) / partition-of-unity / generic-vs-named agreement, plus 5
  integration tests in `tests/image_b_spline.rs` covering solid-colour
  preservation, seam blending, pixel-aligned smoothing, in-gamut step
  edges, and the unchanged default).
- `ImageFilter::CatmullRom` — Catmull–Rom bicubic image resampling, the
  `B = 0, C = 1/2` interpolating member of the Mitchell–Netravali (1988)
  BC reconstruction-filter family. Unlike Mitchell (`B = C = 1/3`),
  Catmull–Rom passes exactly through the source samples (`k(0) = 1`,
  `k(±1) = k(±2) = 0`), so it preserves crisp edges with no blur term —
  a better default for *upscaling* line art / UI than Mitchell, which
  trades sharpness for reduced ringing. The 4×4 separable Mitchell
  sampler was refactored into a shared `sample_image_bc_cubic` taking a
  per-axis kernel function and a generic `bc_cubic(x, B, C)` evaluator;
  `mitchell_netravali` and the new `catmull_rom` are thin wrappers, so
  the premultiplied-alpha accumulation, boundary clamp, weight
  re-normalisation, and un-premultiply are byte-identical across the
  family. Selectable via `Renderer::image_filter`; the renderer default
  stays `Bilinear`. 10 new tests (5 kernel unit tests in `renderer.rs`
  covering interpolation property / even symmetry / partition-of-unity /
  negative side-lobe / generic-vs-named agreement, plus 5 integration
  tests in `tests/image_catmull_rom.rs` covering solid-colour
  preservation, seam blending, pixel-aligned exact reproduction,
  in-gamut step edges, and the unchanged default).
- Pre-baked stops look-up table for gradient paints. `StopsLut::build`
  pre-computes a 256-entry `Rgba` table once per fill in the active
  `InterpolationSpace`; per-pixel evaluation reduces to a clamped index
  + load (no `srgb_to_linear` / `linear_to_srgb` `powf` evaluation in
  the hot loop, no stops-window scan). `eval_linear_gradient_lut` and
  `eval_radial_gradient_lut` are the LUT-aware sampler entry points;
  the existing `eval_*_in` per-pixel evaluators remain for callers
  that don't have a LUT in hand. The `Renderer::composite_with_paint`
  fast path builds a LUT once per gradient fill, then dispatches the
  per-pixel closure through `sample_paint_with_lut` — gradient renders
  in `LinearRgb` mode see the largest improvement (the LUT collapses
  6× `powf` per pixel down to one read), but `sRGB` interpolation
  also benefits from the eliminated stops scan. Wired transparently;
  no public-facing API change for callers using `Renderer::render`.
  13 new tests (6 `gradient.rs` unit + 7 integration in
  `tests/gradient_lut.rs`) verify LUT/per-pixel agreement within ±1
  LSB, endpoint exactness, empty-stops transparency, NaN-safety, and
  end-to-end Renderer parity.
- 4 non-separable HSL blend modes from PDF 32000-1:2008 §11.3.5.3 /
  W3C Compositing-1 §11: Hue, Saturation, Color, Luminosity. Composed
  from the spec's auxiliary helpers `Lum(C) = 0.30·R + 0.59·G + 0.11·B`
  (PDF coefficients — *not* Rec. 709), `SetLum`, `ClipColor`,
  `Sat = max(R,G,B) − min(R,G,B)`, and `SetSat`. The four formulas
  from Table 137 are wired into [`BlendMode::blend_rgb`] which now
  dispatches non-separable modes per-RGB-triple and falls through to
  the existing per-channel `blend_channel` path for the 12 separable
  modes. `BlendMode::is_separable()` is added for introspection;
  `blend_channel` panics with a clear message if called with a
  non-separable mode (those require the full triple). Composite path
  is unchanged: any non-`Normal` mode routes through `blend_over`,
  which now correctly evaluates the HSL modes. Brings the
  `Renderer::blend_mode` enum to the full 16-mode PDF / W3C surface.
- 11 standard separable blend modes from PDF 32000-1:2008 §11.3.5 /
  W3C Compositing-1 §10: Normal (default, fast source-over path
  unchanged), Multiply, Screen, Overlay, Darken, Lighten, ColorDodge,
  ColorBurn, HardLight, SoftLight, Difference, Exclusion. Selected via
  the new `Renderer::blend_mode` field (defaults to `BlendMode::Normal`,
  so existing renders are bit-identical); applied uniformly to fill,
  stroke, and image paints. Per-pixel `B(Cb, Cs)` evaluated in
  normalised f32 then folded into the spec's basic compositing formula
  `Cr = (1 − αs/αr)·Cb + (αs/αr)·[(1 − αb)·Cs + αb·B(Cb, Cs)]`. The
  Normal path retains the existing premultiplied-integer fast path so
  the dispatch cost is one branch per pixel for legacy callers. A
  free-standing `blend_over(cb, cs, mode)` helper and the lower-level
  `blend_channel` / `composite_rgba_premultiplied_blend` entry points
  are also re-exported. Per-element SVG-2 `mix-blend-mode` override on
  individual nodes deferred to a future round (would need a
  `Node::BlendMode` enum on `oxideav-core`).
- Mitchell–Netravali bicubic image resampling (`ImageFilter::Mitchell`).
  Standard `B = 1/3, C = 1/3` parameter pair from Mitchell & Netravali's
  1988 reconstruction-filter paper; 4×4 separable kernel sampled in
  premultiplied-alpha space. Smoother than Lanczos2 (no visible halo
  banding on hard step edges) and sharper than bilinear; useful as the
  default for downscaling photographic content. Joins the existing
  Nearest / Bilinear / Lanczos2 entries on `Renderer::image_filter`.
- `Renderer::color_interpolation` selects between SVG 2 §13.9
  `color-interpolation: sRGB` (the default, matches the historic SVG 1.1
  default) and `color-interpolation: linearRGB`. Linear-RGB
  interpolation converts each gradient stop through the IEC 61966-2-1
  sRGB transfer function (`(C + 0.055) / 1.055)^2.4` above 0.04045 /
  linear `÷ 12.92` below), interpolates in the light-energy-linear
  domain, and encodes back to sRGB for the output frame. Eliminates the
  "ugly grey midpoint" artefact where complementary primaries (e.g.
  black↔white, red↔green) appear too dark in the middle of a naive
  sRGB-space gradient. Wired through `sample_paint_in` →
  `eval_{linear,radial}_gradient_in` so consumers can also evaluate
  paints standalone.

### Fixed

- *(clippy)* inline Group opacity into struct literal
- *(clippy)* rewrite stroke algorithm doc as nested bullets
- *(clippy)* clear the 1.95 lint sweep (cast/checked/match/dead/doc)

### Other

- Lanczos2 (4×4 windowed sinc) image resampling
- store touched-pixel bbox crop instead of full canvas
- enlarge unit-circle arc test radius so polyline assertion holds
- re-land Node::SoftMask render path
- Revert "renderer: implement Node::SoftMask render path"
- implement Node::SoftMask render path
- off-centre focal radial gradients
- bilinear image resampling for Node::Image
- bitmap cache for Group::cache_key subtrees

### Added

- `Node::SoftMask` render path — luminance + alpha mask kinds. The
  `mask` subtree is rasterised to its own offscreen RGBA buffer and
  reduced to a per-pixel coverage byte (BT.709 luminance for
  `MaskKind::Luminance`, the mask's own alpha for `MaskKind::Alpha`);
  the `content` subtree is then blitted onto the destination with
  that coverage as a per-pixel alpha modulator. Covers SVG `<mask>`
  and PDF `SMask` (subtype `Luminosity` vs. `Alpha`). Requires the
  `Node::SoftMask` variant + `MaskKind` enum landed alongside in
  `oxideav-core`.
- Off-centre focal radial gradients (SVG 1.1 §13.2.4 / PDF Type 3
  axial radial). `eval_radial_gradient` now solves the standard
  quadratic in `t` for the unique circle (centre on the focal→centre
  line, parameterised by `t`) that contains the sample point;
  degenerates correctly to the centred-radial formula when
  `focal == center`. SVG-mandated focal-clamp-inside-boundary is
  applied so the equation always has a real positive root.
- Bilinear image resampling for `Node::Image`. Selectable via
  `Renderer::image_filter: ImageFilter`; defaults to
  `ImageFilter::Bilinear` (matching CSS `image-rendering: auto` and the
  SVG spec). `ImageFilter::Nearest` retains the round-1 block-replication
  behaviour for callers that want pixel-perfect sprite rendering.
  Bilinear samples in premultiplied-alpha space and uses clamp-to-edge
  for the 2×2 footprint at texture boundaries. Lanczos2 is queued for
  round 3+.
- Bitmap cache for memoised group subtrees. When a
  [`Group`](oxideav_core::Group) carries `cache_key: Some(k)`, the
  rendered children are stored under `mix64(k, transform_signature)`
  so a re-render at the same effective transform returns the cached
  bitmap. Capacity-bounded LRU (default 256 entries; configurable via
  `Renderer::with_cache_capacity`); thread-safe behind `Arc<Mutex<…>>`
  so the cache survives `Renderer::clone()`. Cache hits / misses /
  occupancy are observable through `Renderer::cache_stats()`. Designed
  to consume scribe's `Group { cache_key: Some(deterministic_hash(face,
  glyph, size, subpixel)) }` glyph wrappers (#357).

### Initial release

- Initial release: pure-Rust vector→raster rendering kernel.
- Path flattening: quadratic + cubic de Casteljau subdivision; SVG
  elliptic-arc → cubic-Bezier conversion (Appendix F.6.5).
- Scanline AA fill: active-edge list, even-odd / non-zero rules,
  configurable 1/2/4/8× supersampling (default 4×).
- Stroke geometry: real offset polygon (not dilation) — Butt / Round /
  Square caps, Miter / Round / Bevel joins, dash pattern.
- Gradient evaluation: linear + radial, Pad / Reflect / Repeat spread.
- Single-path clip; group opacity; premultiplied-alpha composite onto
  an `Rgba` `VideoFrame`.
- `Renderer { width, height, supersampling, background }` + free
  `rasterize(&VectorFrame)` convenience function.
