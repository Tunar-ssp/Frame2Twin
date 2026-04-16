import argparse
import os
import sys
import numpy as np

try:
    import open3d as o3d
except ImportError:
    print("Error: Open3D is required. Install with: pip install open3d")
    sys.exit(1)

def load_geometry(path):
    ext = os.path.splitext(path)[1].lower()
    
    # POINT CLOUDS
    if ext in ['.pcd', '.ply', '.pts', '.xyz', '.xyzn', '.xyzrgb']:
        pcd = o3d.io.read_point_cloud(path)
        if pcd.is_empty():
            print(f"Error: Could not load point cloud from {path}")
            return None
        print(f"Loaded Point Cloud [{os.path.basename(path)}]: {len(pcd.points):,} points")
        return pcd
        
    # MESHES
    elif ext in ['.obj', '.glb', '.gltf', '.stl', '.fbx', '.off']:
        mesh = o3d.io.read_triangle_mesh(path, enable_post_processing=True)
        
        # Open3D's GLB loader can sometimes fail silently or return 0 vertices
        if mesh.is_empty() or len(mesh.vertices) == 0:
            print(f"[Viewer] Open3D native loader failed for {path}. Attempting Trimesh fallback...")
            try:
                import trimesh
                # force='mesh' merges it into a single Trimesh object if it's a Scene
                t_mesh = trimesh.load(path, force='mesh') 
                mesh = o3d.geometry.TriangleMesh()
                mesh.vertices = o3d.utility.Vector3dVector(t_mesh.vertices)
                mesh.triangles = o3d.utility.Vector3iVector(t_mesh.faces)
                
                # Transfer vertex colors if available
                if hasattr(t_mesh.visual, 'vertex_colors') and len(t_mesh.visual.vertex_colors) > 0:
                    colors = t_mesh.visual.vertex_colors[:, :3] / 255.0
                    mesh.vertex_colors = o3d.utility.Vector3dVector(colors)
            except ImportError:
                print("Trimesh is not installed. Install with: pip install trimesh")
                return None
            except Exception as e:
                print(f"Error: Trimesh fallback failed: {e}")
                return None
            
        mesh.compute_vertex_normals()
        print(f"Loaded Mesh [{os.path.basename(path)}]: {len(mesh.vertices):,} vertices, {len(mesh.triangles):,} triangles")
        return mesh

    else:
        print(f"Error: Unsupported file extension '{ext}'")
        return None

def apply_custom_transform(geometry, scale=1.0, center=False):
    """Utility to normalize or scale the geometry"""
    if center:
        centroid = geometry.get_center()
        geometry.translate(-centroid)
    if scale != 1.0:
        geometry.scale(scale, center=geometry.get_center())
    return geometry

def main():
    parser = argparse.ArgumentParser(
        description="Universal Advanced 3D Digital Twin Viewer",
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("inputs", nargs='*', help="Paths to .glb, .obj, .pcd, .ply, etc. (Can provide multiple files to view together)")
    
    # Rendering Options
    group = parser.add_argument_group('Visualization Options')
    group.add_argument("--pt-size", type=int, default=3, help="Default point size for point clouds")
    group.add_argument("--bg-color", type=str, default="dark", choices=["dark", "light", "white", "black"], 
                       help="Background color of the viewer")
    group.add_argument("--unlit", action="store_true", help="Use unlit shader (ignores lighting, shows raw RGB colors)")
    group.add_argument("--wireframe", action="store_true", help="Show meshes in wireframe mode initially")
    
    # Geometry Options
    geom_group = parser.add_argument_group('Geometry Modifications')
    geom_group.add_argument("--center", action="store_true", help="Center all loaded geometries at the origin (0,0,0)")
    geom_group.add_argument("--scale", type=float, default=1.0, help="Scale factor for the geometries")
    geom_group.add_argument("--axis", action="store_true", help="Add a coordinate frame axis to the scene")

    args = parser.parse_args()
    
    files_to_load = args.inputs
    
    # Auto-detect if no inputs provided
    if not files_to_load:
        default_search_paths = [
            "myroom_output_2/digital_twin.glb",
            "digital_twin_output/digital_twin.glb",
            "myroom_output_2/raw_cloud.pcd",
            "digital_twin_output/raw_cloud.pcd"
        ]
        for dp in default_search_paths:
            if os.path.exists(dp):
                print(f"No specific input provided. Auto-detected recent output: {dp}")
                files_to_load = [dp]
                break
                
    if not files_to_load:
        print("Error: No input files provided and no default pipeline outputs found.")
        parser.print_help()
        sys.exit(1)
        
    loaded_items = []
    for f in files_to_load:
        if not os.path.exists(f):
            print(f"Warning: File not found: {f}")
            continue
            
        geom = load_geometry(f)
        if geom is not None:
            geom = apply_custom_transform(geom, scale=args.scale, center=args.center)
            loaded_items.append({'name': os.path.basename(f), 'geometry': geom})
            
    if not loaded_items:
        print("No valid 3D models were loaded. Exiting.")
        sys.exit(1)

    print("\n" + "="*60)
    print("Launching Universal Multi-Model 3D Viewer")
    print("="*60)
    print("Controls:")
    print(" - [Left Click + Drag]   Rotate Camera")
    print(" - [Right Click + Drag]  Pan Camera")
    print(" - [Scroll Wheel]        Zoom")
    print(" - Right-Side GUI Panel  Adjust settings (lighting, materials, visibility)")
    print("="*60 + "\n")

    try:
        # Use Open3D's advanced UI Engine (o3d.visualization.draw)
        # This gives you a full collapsible side-panel GUI automatically
        draw_geoms = []
        for item in loaded_items:
            g = item['geometry']
            name = item['name']
            
            # Setup initial material
            mat = o3d.visualization.rendering.MaterialRecord()
            mat.point_size = args.pt_size
            
            if args.unlit:
                mat.shader = "defaultUnlit"
            else:
                mat.shader = "defaultLit"
                
            if args.wireframe and isinstance(g, o3d.geometry.TriangleMesh):
                mat.shader = "unlitLine"
                mat.line_width = 1.0

            draw_geoms.append({"name": name, "geometry": g, "material": mat})
            
        # Add a coordinate frame if requested
        if args.axis:
            axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=1.0, origin=[0, 0, 0])
            axis_mat = o3d.visualization.rendering.MaterialRecord()
            axis_mat.shader = "defaultUnlit"
            draw_geoms.append({"name": "Coordinate Axis", "geometry": axis, "material": axis_mat})
            
        # Determine background color
        if args.bg_color == "dark":
            bg_rgb = [0.15, 0.15, 0.15, 1.0]
        elif args.bg_color == "black":
            bg_rgb = [0.0, 0.0, 0.0, 1.0]
        elif args.bg_color == "light":
            bg_rgb = [0.85, 0.85, 0.85, 1.0]
        else: # white
            bg_rgb = [1.0, 1.0, 1.0, 1.0]
            
        # Launch the advanced UI
        o3d.visualization.draw(
            draw_geoms,
            show_ui=True,
            bg_color=bg_rgb,
            point_size=args.pt_size,
            show_skybox=False
        )
        
    except AttributeError:
        # Fallback to the classic viewer if running an extremely old Open3D version
        print("[Warning] Advanced GUI not available. Falling back to classic viewer.")
        vis = o3d.visualization.Visualizer()
        title = " | ".join([g['name'] for g in loaded_items])
        vis.create_window(window_name=f"Digital Twin Viewer - {title}", width=1280, height=720)
        
        for item in loaded_items:
            vis.add_geometry(item['geometry'])

        if args.axis:
            axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=1.0, origin=[0, 0, 0])
            vis.add_geometry(axis)
            
        opt = vis.get_render_option()
        
        if args.bg_color in ["dark", "black"]:
            opt.background_color = np.asarray([0.1, 0.1, 0.1])
        else:
            opt.background_color = np.asarray([0.9, 0.9, 0.9])
            
        opt.point_size = float(args.pt_size)
        opt.mesh_show_back_face = True
        opt.mesh_show_wireframe = args.wireframe
        
        if args.unlit:
            opt.light_on = False
            
        vis.run()
        vis.destroy_window()

if __name__ == "__main__":
    main()
