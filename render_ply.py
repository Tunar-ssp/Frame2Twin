import open3d as o3d
pcd = o3d.io.read_point_cloud("digital_twin_output/digital_twin_cleaned.ply")
vis = o3d.visualization.Visualizer()
vis.create_window(visible=False)
vis.add_geometry(pcd)
vis.poll_events()
vis.update_renderer()
vis.capture_screen_image("ply_render.png")
vis.destroy_window()
