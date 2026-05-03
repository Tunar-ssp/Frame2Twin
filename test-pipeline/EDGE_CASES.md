# Real-World Edge Cases & Failure Modes

Every problem that can happen when reconstructing actual rooms from photos.

---

## 1. Lighting Problems

### Mixed lighting within one shot
- Half the room lit by daylight (window), other half by warm bulb
- DA3 depth head handles this ok, but color consistency across chunks is broken
- **Impact**: Point clouds merge geometrically but colors clash → visual artifacts
- **Detection**: Compute mean brightness per frame. If std > 40% of mean across a chunk → flag
- **Mitigation**: Normalize brightness per frame before export (histogram equalization)

### Lighting changes between shots
- You photograph room A with lights on, come back to room A later with lights off
- Same geometry but completely different appearance
- **Impact**: DA3 feature matching within a chunk degrades. BUFFER-X descriptors fail because MiniSpinNet uses point positions only (no color) — so this actually affects DA3 more than BUFFER-X
- **Detection**: Compare average brightness of overlap frames. If ratio > 2x → warning
- **Mitigation**: Group images by lighting condition. Process each group separately

### Overexposed areas (bright windows, lamps)
- Pixels clamp to 255 → no texture information → DA3 backbone gets blank patches
- Depth in overexposed regions is unreliable — often estimates "infinity" or "wall behind window"
- **Impact**: Phantom geometry outside windows, holes in point cloud
- **Detection**: Count pixels at max value (255). If > 15% of frame → flag that region
- **Mitigation**: Set confidence = 0 for overexposed pixels. Use `conf_thresh_percentile` aggressively

### Underexposed areas (dark corners, under furniture)
- Very noisy RGB → noisy backbone features → unreliable depth
- **Impact**: Bumpy/noisy depth → spiky point cloud
- **Detection**: Count pixels < 20 brightness. If > 20% of frame → flag
- **Mitigation**: Confidence filtering handles most of this. Could also add noise-based rejection

### Shadows
- Hard shadows from direct sunlight change between frames (sun moves, clouds)
- Shadow edges create false depth discontinuities
- **Impact**: DA3 might interpret shadow boundaries as geometric edges
- **Detection**: Difficult. Look for high depth gradient where color gradient is also high but geometry is flat
- **Mitigation**: Trust confidence maps — DA3 usually assigns lower confidence to shadow edges

---

## 2. Reflective & Transparent Surfaces

### Mirrors
- **This is the #1 failure mode in indoor reconstruction**
- DA3 sees the reflection and estimates depth TO THE REFLECTED SCENE, not to the mirror surface
- Creates a "phantom room" behind the mirror
- **Impact**: Entire duplicate geometry floating behind the mirror plane
- **Detection**: Hard to auto-detect. Manual: check for geometry that extends behind walls. Auto: detect depth discontinuity at mirror edges where surrounding wall depth is consistent
- **Mitigation**: No good automated fix. Options:
  1. Mask mirrors manually before processing
  2. Post-processing: detect planar surfaces with geometry extending behind them
  3. Use confidence — DA3 sometimes gives lower confidence for reflections

### Glass windows / glass doors
- DA3 may estimate depth of objects OUTSIDE the window, or depth of the glass surface
- Inconsistent — sometimes correct (glass surface), sometimes wrong (outdoor scene)
- **Impact**: Outdoor geometry poking through walls
- **Detection**: Check for points that fall outside the room bounding box
- **Mitigation**: Depth capping with `max_depth` parameter. If room is ~5m max, set `max_depth=8`

### Glossy floors / polished surfaces
- Reflections on floor create depth ambiguity
- Depth might alternate between floor surface and reflected ceiling
- **Impact**: Wavy/noisy floor surface
- **Detection**: Look for bimodal depth distribution in known-flat regions
- **Mitigation**: Confidence filtering. RANSAC plane fitting in post-processing

### Shiny metallic objects (appliances, fixtures)
- Specular highlights move with viewpoint → different depth per frame
- **Impact**: Smeared/fuzzy geometry around shiny objects
- **Detection**: High depth variance across frames for same physical point
- **Mitigation**: Use multi-frame median depth in overlap regions

---

## 3. Texture Problems

### White walls (texture-less)
- DinoV2 backbone needs texture/features to produce good features
- White wall → nearly uniform feature maps → uncertain depth
- DA3 poses rely on visual features too — uniform walls give nothing to match
- **Impact**: Flat wall gets wavy/bent depth. Poses between frames staring at white wall are unreliable
- **Detection**: Compute image gradient magnitude. If mean gradient < threshold → "texture-less"
- **Mitigation**: 
  1. Ensure each chunk has at least some textured content (furniture, door, etc.)
  2. If a frame is >60% texture-less → weight its contribution lower in cloud merging
  3. Increase overlap so texture-less frames are anchored by textured neighbors

### Repetitive patterns (tiles, bookshelves, brick walls)
- DA3 and BUFFER-X can get confused — "which tile am I looking at?"
- Feature matching becomes ambiguous → wrong correspondences → wrong pose
- **Impact**: Geometry "jumps" or doubles — you get two copies of the same wall shifted
- **Detection**: Check for periodic patterns in image frequency domain (FFT peaks)
- **Mitigation**: Use more overlap frames (increase overlap to 9-10). Repetitive scenes need more geometric constraints

### Carpet / uniform flooring
- Similar to white walls but worse — floor is often a large portion of the frame
- **Impact**: Floor depth is noisy, inconsistent between frames
- **Mitigation**: Same as white walls. Confidence filtering helps

---

## 4. Geometric Edge Cases

### Flying pixels (depth discontinuity edges)
- At object boundaries (edge of table, doorframe), depth transitions sharply from foreground to background
- Pixels at the boundary get interpolated/averaged depth → points that "float" in mid-air
- **Impact**: Noisy halo around every object edge
- **Detection**: Compute depth gradient magnitude. Pixels where `|∇depth| > threshold` are edge pixels
- **Mitigation**: Mask out pixels where depth gradient exceeds N × median gradient. Or erode the valid depth mask by 1-2 pixels at depth discontinuities

### Thin structures (chair legs, wires, lamp stands)
- DA3 resolution (294px processing) is too coarse to capture thin structures accurately
- Depth "bleeds" from background through the thin object
- **Impact**: Thin structures disappear or become fat blobs
- **Detection**: Not easily detectable automatically
- **Mitigation**: Higher `process_res` (costs more VRAM). Accept this as a limitation at 294px

### Very close objects (< 10cm from camera)
- DA3's depth prediction is calibrated for typical room distances (0.5-10m)
- Objects very close to the camera get unreliable depth
- **Impact**: Distorted geometry for near-field objects
- **Detection**: `depth < min_depth` filter
- **Mitigation**: Set `min_depth = 0.1` (10cm). Reject closer points

### Very far objects (> 15m, large rooms)
- Depth accuracy degrades with distance (relative error stays constant but absolute error grows)
- **Impact**: Far walls become wavy/noisy
- **Detection**: `depth > max_depth` filter
- **Mitigation**: Set `max_depth` based on expected room size. Use confidence filtering

### Ceiling-only or floor-only views
- If several frames look straight up/down, the point cloud is very thin (nearly planar)
- BUFFER-X needs 3D structure to register — a flat plane has rotation ambiguity around the normal
- **Impact**: Registration fails or produces 180° flip
- **Detection**: Compute point cloud planarity (PCA λ3/λ1 ratio). If < 0.05 → nearly planar
- **Mitigation**: Ensure diverse viewpoints in each chunk. If a chunk is planar, merge it with adjacent chunks

---

## 5. Camera Motion / Photo Taking Problems

### Motion blur
- Shaky hands, low light → blurred frames
- DA3 backbone features are garbage for blurred images → wrong depth and pose
- **Impact**: Frame contributes noisy/wrong geometry. Can corrupt entire chunk's poses
- **Detection**: Laplacian variance of image. Sharp images have high variance, blurry ones low
- **Mitigation**: Detect and **remove** blurry frames before chunking. Threshold: Laplacian variance < 100

### Insufficient overlap between frames
- If photographer skips too far between shots, adjacent frames share no visible content
- DA3 pose estimation fails for that pair → chunk poses are wrong
- **Impact**: Point cloud for that chunk is geometrically wrong
- **Detection**: DA3 pose confidence (if available). Or: compute feature match count between frames using ORB/SIFT
- **Mitigation**: Sort images by visual similarity before chunking. Reject frames with < N feature matches to neighbors

### Extreme viewpoint change within a chunk
- Frame 1 looks north, frame 2 looks south (180° rotation)
- DA3 can handle moderate viewpoint changes but 180° is too much
- **Impact**: Pose estimation fails
- **Detection**: Compute visual overlap ratio between consecutive frames
- **Mitigation**: Sort frames by viewpoint continuity. Ensure consecutive frames share >30% visual content

### Non-sequential photography
- Photographer jumps around: shoot room A, then room C, then back to room A
- Raw frame order doesn't match spatial order
- **Impact**: Chunks contain spatially distant images → DA3 can't estimate poses
- **Detection**: Feature matching between consecutive frames gives zero matches
- **Mitigation**: **Critical**: Sort images by visual similarity/overlap BEFORE chunking. Use GPS/EXIF data if available, or compute a feature-based ordering

---

## 6. Scene Content Problems

### Moving objects (people, pets, curtains)
- Object is in position X in frame 5, position Y in frame 10
- DA3 assigns depth to the object in both positions → two copies in the point cloud
- **Impact**: Ghost duplicates of moving objects
- **Detection**: Multi-frame consistency check — if a 3D point is visible in 3+ frames but at different positions → moving object
- **Mitigation**: 
  1. Ask user to photograph empty rooms
  2. Detect and mask humans with a segmentation model (SAM, etc.)
  3. Use temporal median filtering for overlap regions

### Doors opening/closing between shots
- Room geometry actually changes between frames
- **Impact**: Double door, or door-shaped hole, or wall/door hybrid
- **Detection**: Depth inconsistency in overlap frames specifically in localized regions
- **Mitigation**: Accept as noise. Confidence filtering reduces impact

### Furniture that's been moved
- Like moving objects but permanent — rearranged furniture between photo sessions
- **Impact**: Duplicate furniture in different positions
- **Detection**: Hard to detect automatically
- **Mitigation**: Process each session separately, fuse at the end

---

## 7. Multi-Room / Transition Problems

### Doorway transitions
- Chunk A is entirely in room 1, chunk B is entirely in room 2, connected by a narrow doorway
- The overlap frames show the doorway — very narrow field of shared geometry
- **Impact**: BUFFER-X registration has minimal overlap → low inliers → unreliable transform
- **Detection**: `num_inliers < min_inliers` after BUFFER-X
- **Mitigation**: 
  1. Ensure overlap frames include the doorway AND some of both rooms
  2. Increase overlap (use overlap=10 instead of 7 for multi-room scenes)
  3. If registration fails, try registering with chunk B+1 or B+2 instead

### Long corridors
- Very elongated geometry → BUFFER-X sees mostly walls (planar)
- Rotation ambiguity around corridor axis
- **Impact**: Chunks can slide along the corridor axis
- **Detection**: PCA analysis shows highly elongated shape (λ1 >> λ2, λ3)
- **Mitigation**: Use floor/ceiling features as constraints. More overlap frames

### Separate buildings / disconnected spaces
- No physical path between area A and area B
- **Impact**: Pose chain breaks — no way to register them together
- **Detection**: Missing pairwise transforms in the chain
- **Mitigation**: Export as separate PLY files. Warn user that disconnected regions were found

### Stairs / multi-floor
- Vertical transitions between floors
- Overlap is typically very narrow (just the staircase)
- DA3 depth may struggle with the unusual geometry of stairs
- **Impact**: Floor alignment fails or floors are at wrong heights
- **Detection**: Large Z-axis translation between consecutive chunks
- **Mitigation**: More overlap in stairway regions. Accept larger error tolerance for floor transitions

---

## 8. Scale & Metric Consistency (THE BIG ONE)

### Per-chunk scale drift (already discussed)
- Each DA3 chunk estimates depth independently → different metric scale per chunk
- **Impact**: Clouds don't align even with correct rotation/translation
- **Detection**: Compare depth values for same pixels in overlap frames
- **Mitigation**: Overlap-based scale calibration (Phase 2.5)

### Scale drift accumulation
- Even with pairwise scale calibration, errors compound: chunk 1→2 has 2% error, 2→3 has 3%, ..., by chunk 50 the accumulated error is 50%+
- **Impact**: Far end of reconstruction is at totally wrong scale
- **Detection**: Monitor cumulative scale factor. Plot it — should stay near 1.0
- **Mitigation**: 
  1. Normalize all chunks to chunk 0's scale (chain the scale factors)
  2. If loop closure is available, use it to correct drift
  3. If scale drift > 20%, warn user and suggest reference objects of known size

### DA3 depth accuracy vs distance
- DA3's metric prediction is more accurate for near objects than far ones
- A wall at 2m might be accurate to ±5cm, but at 8m it's ±30cm
- **Impact**: Far geometry is noisy, registration of far-away features is unreliable
- **Detection**: Per-point distance weighting during registration
- **Mitigation**: Weight near points higher in BUFFER-X registration (not directly supported, but can subsample with distance-based probability)

---

## 9. Computational Edge Cases

### RAM exhaustion during fusion (Phase 5)
- 1000 frames × 50k points = 50M points × 3 floats × 8 bytes = 1.2 GB just for XYZ
- With colors: 2.4 GB. With intermediate buffers: 5+ GB
- **Impact**: Python process killed by OOM
- **Detection**: ResourceMonitor RAM check
- **Mitigation**: Tile-based fusion — divide world space into spatial tiles, process each independently

### Very large point clouds for BUFFER-X
- If a chunk has 15 frames × 50k points = 750k points, and we voxel downsample to 30k, that's fine
- But if `voxel_downsample` is too small, we exceed 30k → OOM in BUFFER-X
- **Detection**: Check point count after downsampling
- **Mitigation**: Adaptive voxel size — increase until count < `max_points`

### Disk space
- 1000 .npz files at ~2MB each = 2GB
- 100 chunk clouds at ~10MB each = 1GB
- Scale factors, transforms, logs = negligible
- Final PLY = 500MB-2GB depending on density
- **Total**: ~5-6 GB of working disk space needed
- **Detection**: Check free disk space before starting each phase
- **Mitigation**: Clean intermediate files after later phases complete (optional, off by default)

---

## 10. Threshold Summary

| Parameter | Value | Why |
|-----------|-------|-----|
| `min_depth` | 0.01m | Reject near-field noise |
| `max_depth` | 100.0m (outdoor) / 10.0m (indoor) | Reject far-field noise |
| `conf_threshold_coef` | 0.5 × mean | Balanced: keeps ~60-70% of pixels |
| `blur_threshold` (Laplacian var) | 100 | Below = blurry, reject frame |
| `overexposure_threshold` | 15% pixels at 255 | Flag frame region |
| `underexposure_threshold` | 20% pixels below 20 | Flag frame |
| `depth_gradient_max` | 5 × median gradient | Reject flying pixels at edges |
| `min_feature_matches` | 30 | Between consecutive frames, below = no overlap |
| `scale_ratio_clamp` | [0.5, 2.0] | Reject extreme scale estimates |
| `min_inliers_registration` | 10 | Below = registration failed |
| `planarity_threshold` | λ3/λ1 < 0.05 | Nearly planar → registration risky |
| `max_cumulative_drift` | 5.0m | Warn if chain drifts more than this |
| `texture_gradient_min` | mean(|∇I|) < 5 | Frame is texture-less |
