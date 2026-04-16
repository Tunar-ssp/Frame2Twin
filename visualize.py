import argparse
import os
import sys
import numpy as np

try:
    import open3d as o3d
except ImportError:
    print("Error: Open3D is required. Install with: pip install open3d")
    sys.exit(1)

def print_rich_stats(name, geometry):
    """Calculates and prints professional metrics for a loaded 3D model."""
    print(f"\n[{name}] Analytics:")
    bounds = geometry.get_axis_aligned_bounding_box()
    extent = bounds.get_extent()
    center = bounds.get_center()
    print(f"  ├─ Dimensions : {extent[0]:.2f}m × {extent[1]:.2f}m × {extent[2]:.2f}m (W×H×D)")
    print(f"  ├─ Center     : ({center[0]:.2f}, {center[1]:.2f}, {center[2]:.2f})")
    
    if isinstance(geometry, o3d.geometry.TriangleMesh):
        print(f"  ├─ Vertices   : {len(geometry.vertices):,}")
        print(f"  ├─ Faces      : {len(geometry.triangles):,}")
        try:
            import trimesh
            print("  ├─ Validating Topology with Trimesh...")
            # We convert O3D to Trimesh to get advanced watertight checks
            t_mesh = trimesh.Trimesh(vertices=np.asarray(geometry.vertices), faces=np.asarray(geometry.triangles))
            is_watertight = t_mesh.is_watertight
            print(f"  ├─ Watertight : {'✅ YES' if is_watertight else '❌ NO (Contains holes)'}")
            if is_watertight:
                print(f"  └─ Volume     : {t_mesh.volume:,.2f} cubic meters")
            else:
                print(f"  └─ Volume     : N/A (Mesh is not closed)")
        except ImportError:
             print("  └─ Volume     : To calculate volume, run: pip install trimesh")
        except Exception:
             print("  └─ Volume     : Failed to calculate.")
    else:
        print(f"  └─ Points     : {len(geometry.points):,}")

def create_floor_grid(global_bounds, padding=3.0, step=0.5):
    """Generates an architectural CAD-style floor grid beneath the entire model."""
    min_b = global_bounds.get_min_bound()
    max_b = global_bounds.get_max_bound()
    
    # Ground plane slightly below the lowest point
    z = min_b[2] - 0.05 
    
    x_min, x_max = min_b[0] - padding, max_b[0] + padding
    y_min, y_max = min_b[1] - padding, max_b[1] + padding
    
    points = []
    lines = []
    colors = []
    
    # Align grid lines to the nearest step perfectly
    x_coords = np.arange(np.floor(x_min/step)*step, np.ceil(x_max/step)*step + step, step)
    y_coords = np.arange(np.floor(y_min/step)*step, np.ceil(y_max/step)*step + step, step)
    
    for x in x_coords:
        points.append([x, y_min, z])
        points.append([x, y_max, z])
        lines.append([len(points)-2, len(points)-1])
        if abs(x) < 1e-4:
            colors.append([0.7, 0.3, 0.3]) # Red center line
        else:
            colors.append([0.3, 0.3, 0.33]) # Grid line

    for y in y_coords:
        points.append([x_min, y, z])
        points.append([x_max, y, z])
        lines.append([len(points)-2, len(points)-1])
        if abs(y) < 1e-4:
            colors.append([0.3, 0.7, 0.3]) # Green center line
        else:
            colors.append([0.3, 0.3, 0.33]) # Grid line

    grid = o3d.geometry.LineSet()
    grid.points = o3d.utility.Vector3dVector(points)
    grid.lines = o3d.utility.Vector2iVector(lines)
    grid.colors = o3d.utility.Vector3dVector(colors)
    return grid

def load_smart_geometry(path):
    """Loads mesh/point cloud with Trimesh fallbacks."""
    ext = os.path.splitext(path)[1].lower()
    
    if ext in ['.pcd', '.ply', '.pts', '.xyz']:
        pcd = o3d.io.read_point_cloud(path)
        if not pcd.is_empty():
            return pcd
            
    elif ext in ['.obj', '.glb', '.gltf', '.stl', '.fbx']:
        mesh = o3d.io.read_triangle_mesh(path, enable_post_processing=True)
        if mesh.is_empty() or len(mesh.vertices) == 0:
            try:
                import trimesh
                t_mesh = trimesh.load(path, force='mesh') 
                mesh = o3d.geometry.TriangleMesh()
                mesh.vertices = o3d.utility.Vector3dVector(t_mesh.vertices)
                mesh.triangles = o3d.utility.Vector3iVector(t_mesh.faces)
                if hasattr(t_mesh.visual, 'vertex_colors') and len(t_mesh.visual.vertex_colors) > 0:
                    colors = t_mesh.visual.vertex_colors[:, :3] / 255.0
                    mesh.vertex_colors = o3d.utility.Vector3dVector(colors)
            except Exception:
                return None
        mesh.compute_vertex_normals()
        return mesh
    return None

def main():
    parser = argparse.ArgumentParser(description="Digital Twin Studio Viewer - Professional Engine")
    parser.add_argument("inputs", nargs='*', help="Paths to files (.glb, .obj, .pcd, .ply)")
    
    # Pro Configuration Options
    parser.add_argument("--auto-center", action="store_true", help="Automatically center models to origin")
    parser.add_argument("--show-bbox", action="store_true", help="Draw tight bounding boxes around models")
    parser.add_argument("--unlit", action="store_true", help="Use raw colors (no shadows/lighting)")
    parser.add_argument("--bg", default="dark", choices=["dark", "slate", "light", "white"], help="Background theme")
    parser.add_argument("--pt-size", type=int, default=3, help="Point cloud dot size")
    
    args = parser.parse_args()
    files_to_load = args.inputs
    
    if not files_to_load:
        print("[System] No input specified. Establishing Automatic Discovery...")
        possible_paths = [
            "digital_twin_output/digital_twin_cleaned.ply",
            "digital_twin_output/digital_twin.ply",
            "digital_twin_output/digital_twin.glb",
            "../digital_twin_output/digital_twin_cleaned.ply",
            "myroom_output_3/digital_twin_cleaned.ply"
        ]
        
        for dp in possible_paths:
            if os.path.exists(dp):
                files_to_load = [dp]
                print(f"[System] Discovered: {dp}")
                break
                
    if not files_to_load:
        print("Error: No 3D files found. Generate a twin first!")
        sys.exit(1)

    loaded_items = []
    
    print("\n" + "═"*70)
    print(" DIGITAL TWIN STUDIO - LOADING ENGING")
    print("═"*70)

    for f in files_to_load:
        if not os.path.exists(f): continue
        geom = load_smart_geometry(f)
        if geom is not None:
            if args.auto_center:
                geom.translate(-geom.get_axis_aligned_bounding_box().get_center())
            loaded_items.append({'name': os.path.basename(f), 'geometry': geom})
            print_rich_stats(os.path.basename(f), geom)

    if not loaded_items:
        print("\n[Error] No 3D models could be loaded. Ensure the file path is correct, or wait for the Digital Twin pipeline to finish processing the video before viewing.")
        sys.exit(1)

    print("\n" + "═"*70)
    print(" UI CONTROLS & NAVIGATION")
    print("═"*70)
    print(" Left Click  : Orbit Camera")
    print(" Right Click : Pan/Slide Camera")
    print(" Middle Mouse: Zoom In/Out")
    print(" UI Panel    : Tweak Sun Direction, Materials, Post-Processing (Right Side)")
    print("═"*70 + "\n")

    # Calculate global bounding box for the floor grid
    global_bbox = loaded_items[0]['geometry'].get_axis_aligned_bounding_box()
    for item in loaded_items[1:]:
        global_bbox += item['geometry'].get_axis_aligned_bounding_box()

    draw_geoms = []
    
    # 1. Add CAD Floor Grid
    grid = create_floor_grid(global_bbox)
    grid_mat = o3d.visualization.rendering.MaterialRecord()
    grid_mat.shader = "unlitLine"
    grid_mat.line_width = 1.0
    draw_geoms.append({"name": "CAD Floor Grid", "geometry": grid, "material": grid_mat})

    # 2. Add Main Geometries
    for item in loaded_items:
        g = item['geometry']
        mat = o3d.visualization.rendering.MaterialRecord()
        mat.point_size = args.pt_size
        
        if args.unlit:
             mat.shader = "defaultUnlit"
        else:
             mat.shader = "defaultLit"
             mat.base_metallic = 0.2
             mat.base_roughness = 0.6
             mat.base_reflectance = 0.4
             
        draw_geoms.append({"name": item['name'], "geometry": g, "material": mat})
        
        if args.show_bbox:
            bbox = g.get_axis_aligned_bounding_box()
            bbox.color = [1.0, 0.5, 0.0] # Orange BBox
            draw_geoms.append({"name": f"{item['name']} Bounds", "geometry": bbox})

    # 3. Setup Beautiful Background
    themes = {
        "dark":  [0.10, 0.10, 0.12, 1.0],
        "slate": [0.18, 0.20, 0.25, 1.0],
        "light": [0.85, 0.85, 0.87, 1.0],
        "white": [1.00, 1.00, 1.00, 1.0],
    }
    
    try:
        o3d.visualization.draw(
            draw_geoms,
            show_ui=True,
            bg_color=themes[args.bg],
            show_skybox=False
        )
    except AttributeError:
        print("[Warning] Legacy Open3D detected. Running fallback viewer.")
        vis = o3d.visualization.Visualizer()
        vis.create_window(window_name="Digital Twin Viewer")
        for d in draw_geoms:
            vis.add_geometry(d['geometry'])
        vis.run()
        vis.destroy_window()

if __name__ == "__main__":
    main()
