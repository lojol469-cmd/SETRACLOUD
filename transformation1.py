import gradio as gr
import open3d as o3d
import numpy as np
import matplotlib.cm as cm
import trimesh
import os
import zipfile
import tempfile
from pathlib import Path

def process_3d_model(input_ply, poisson_depth, density_threshold):
    # 1. Création d'un dossier temporaire pour l'export
    tmp_dir = Path(tempfile.mkdtemp())
    obj_dir = tmp_dir / "export_obj"
    obj_dir.mkdir(parents=True, exist_ok=True)
    
    # 2. Lecture du nuage de points
    pcd = o3d.io.read_point_cloud(input_ply.name)
    
    # 3. Nettoyage et normales
    pcd.remove_non_finite_points()
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.05, max_nn=30))
    pcd.orient_normals_consistent_tangent_plane(100)

    # 4. Reconstruction Poisson
    # poisson_depth (9 par défaut) contrôle la précision
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=poisson_depth)
    densities_np = np.asarray(densities)

    # 5. Classification intérieur/extérieur (Coloration)
    # On utilise le curseur density_threshold pour ajuster la limite gris/couleur
    threshold = np.quantile(densities_np, density_threshold / 100)
    normed = (densities_np - densities_np.min()) / (densities_np.max() - densities_np.min())
    colors = np.zeros((len(densities_np), 3))

    # Extérieur : viridis
    viridis_rgb = cm.get_cmap("viridis")(normed)[:, :3]
    colors[densities_np >= threshold] = viridis_rgb[densities_np >= threshold]
    # Intérieur : gris
    colors[densities_np < threshold] = [0.8, 0.8, 0.8]

    # 6. Nettoyage des vertices aberrants
    vertices_to_remove = densities_np < np.quantile(densities_np, 0.005)
    mesh.remove_vertices_by_mask(vertices_to_remove)

    # 7. Finalisation du Mesh
    mesh.vertex_colors = o3d.utility.Vector3dVector(colors)
    bbox = pcd.get_axis_aligned_bounding_box()
    mesh = mesh.crop(bbox)
    mesh.compute_vertex_normals()
    mesh = mesh.filter_smooth_simple(number_of_iterations=3)

    # 8. Exports
    glb_path = str(tmp_dir / "reconstruction_color.glb")
    o3d.io.write_triangle_mesh(glb_path, mesh)

    # Conversion Trimesh pour OBJ
    mesh_trimesh = trimesh.Trimesh(
        vertices=np.asarray(mesh.vertices),
        faces=np.asarray(mesh.triangles),
        vertex_colors=(np.asarray(mesh.vertex_colors) * 255).astype(np.uint8)
    )
    
    obj_path = str(obj_dir / "model_export.obj")
    mesh_trimesh.export(obj_path)

    # Création du ZIP
    zip_path = str(tmp_dir / "export_complet.zip")
    with zipfile.ZipFile(zip_path, 'w') as zipf:
        for root, _, files in os.walk(obj_dir):
            for file in files:
                zipf.write(os.path.join(root, file), arcname=file)

    return glb_path, zip_path

# --- Interface Gradio ---
with gr.Blocks(title="Poisson Mesh Studio") as demo:
    gr.Markdown("# 🏺 Poisson Reconstruction Studio")
    gr.Markdown("Transformez vos nuages de points (.ply) en Mesh 3D colorés.")
    
    with gr.Row():
        with gr.Column():
            file_input = gr.File(label="Upload Point Cloud (.ply)")
            depth_slider = gr.Slider(minimum=5, maximum=12, value=9, step=1, label="Profondeur Poisson (Détails)")
            threshold_slider = gr.Slider(minimum=0, maximum=20, value=5, step=1, label="Seuil Intérieur/Gris (%)")
            btn = gr.Button("🔥 Lancer la Reconstruction", variant="primary")
            
        with gr.Column():
            model_view = gr.Model3D(label="Prévisualisation 3D (GLB)")
            zip_output = gr.File(label="Télécharger Pack OBJ/MTL (ZIP)")

    btn.click(
        fn=process_3d_model, 
        inputs=[file_input, depth_slider, threshold_slider], 
        outputs=[model_view, zip_output]
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0") # Accessible via ton navigateur Windows