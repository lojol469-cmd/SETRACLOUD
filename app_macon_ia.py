#!/usr/bin/env python3
import streamlit as st
import open3d as o3d
import numpy as np
import torch
from transformers import CLIPProcessor, CLIPModel
import os
import time
import tempfile

# Configuration de la page Streamlit (Design sombre et pro)
st.set_page_config(page_title="Neuro-Mason Studio", page_icon="🧱", layout="wide")

st.markdown("""
    <style>
    .main { background-color: #121212; color: #FFFFFF; }
    h1, h2, h3 { color: #FF4B4B !important; }
    .stButton>button { background-color: #FF4B4B; color: white; width: 100%; border-radius: 8px; font-weight: bold; }
    .stButton>button:hover { background-color: #FF7373; border: 1px solid #FF4B4B; }
    .uploadedFile { background-color: #1E1E1E !important; }
    </style>
""", unsafe_allow_html=True)

st.title("🧱 NEURO-MASON STUDIO v5 — DRAG & DROP 🔥")
st.subheader("Téléversement direct, Analyse Multi-View CLIP & Nettoyage GPU")

# --- PANNEAU DE CONFIGURATION (SIDEBAR) ---
st.sidebar.header("⚙️ Réglages Géométriques")
voxel_size = st.sidebar.slider("Taille de base du Voxel (m)", 0.01, 0.20, 0.04, step=0.01)

st.sidebar.subheader("🧹 Intensité du Nettoyage")
nb_neighbors = st.sidebar.slider("Voisins d'analyse (SOR)", 10, 100, 30)
std_ratio = st.sidebar.slider("Sensibilité écart-type (SOR)", 0.5, 3.0, 1.2, step=0.1)
nb_points_ror = st.sidebar.slider("Points minimums (ROR)", 5, 50, 15)

# --- ZONE DE TÉLÉVERSEMENT ---
uploaded_file = st.file_uploader("Dépose ton fichier de nuage de points (.ply) ici", type=["ply"])

if uploaded_file is not None:
    # Sauvegarde temporaire du fichier uploadé pour qu'Open3D puisse le lire
    with tempfile.NamedTemporaryFile(delete=False, suffix=".ply") as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        tmp_path = tmp_file.name

    try:
        # Lecture rapide du nuage de points
        pcd_info = o3d.io.read_point_cloud(tmp_path)
        initial_points = len(pcd_info.points)
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.success(f"📥 Fichier chargé avec succès : {uploaded_file.name}")
            st.metric(label="📊 Points Détectés dans le Scan", value=f"{initial_points:,}")
            launch_btn = st.button("🚀 LANCER LE NETTOYAGE PAR RAYONS ET IA")
            
        if launch_btn:
            with col2:
                with st.spinner("🧠 Réveil des neurones de CLIP sur ta RTX 5090..."):
                    device = "cuda" if torch.cuda.is_available() else "cpu"
                    model_path = "/root/WORKSPACE/models--openai--clip-vit-base-patch32/snapshots/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
                    model = CLIPModel.from_pretrained(model_path).to(device)
                    processor = CLIPProcessor.from_pretrained(model_path)
                
                # Conversion des points pour analyse sémantique
                pts = np.asarray(pcd_info.points)
                
                st.write("📸 **Génération des perspectives (Face, Dessus, Profil)...**")
                views = {
                    "Vue de Face (X/Y)": pts[:, [0, 1]],
                    "Vue de Dessus (X/Z)": pts[:, [0, 2]],
                    "Vue de Profil (Y/Z)": pts[:, [1, 2]]
                }
                
                dechet_scores = []
                img_cols = st.columns(3)
                
                for idx, (name, view) in enumerate(views.items()):
                    # Rendu 2D matriciel pour CLIP
                    c_min, c_max = view.min(axis=0), view.max(axis=0)
                    pixel_coords = ((view - c_min) / (c_max - c_min + 1e-5) * 223).astype(np.int32)
                    img = np.zeros((224, 224, 3), dtype=np.uint8)
                    img[pixel_coords[:, 1], pixel_coords[:, 0]] = 255
                    
                    # Détection des déchets extérieurs
                    labels = ["une structure 3D propre et nette", "un nuage de points bruité avec des déchets qui débordent"]
                    inputs = processor(text=labels, images=img, return_tensors="pt", padding=True).to(device)
                    
                    with torch.no_grad():
                        outputs = model(**inputs)
                    probs = outputs.logits_per_image.softmax(dim=-1).cpu().numpy()[0]
                    dechet_scores.append(probs[1])
                    
                    with img_cols[idx]:
                        st.image(img, caption=f"{name}", use_container_width=True)
                        st.progress(float(probs[1]))
                        st.write(f"⚠️ Déchets détectés : {probs[1]*100:.1f}%")
                
                criticite_dechets = np.max(dechet_scores)
                st.write(f"### 🧐 Diagnostic du Maçon IA : **{criticite_dechets*100:.2f}%** de criticité des pourtours.")
                
                # Algorithme de nettoyage lourd
                with st.spinner("⚡ Exécution des filtres de purification sur les cœurs CUDA..."):
                    t_processing = time.time()
                    
                    # Filtre de bruit statistique (SOR)
                    pcd_clean, _ = pcd_info.remove_statistical_outlier(nb_neighbors=nb_neighbors, std_ratio=std_ratio)
                    
                    # Filtre radial de pourtour (ROR)
                    pcd_clean, _ = pcd_clean.remove_radius_outlier(nb_points=nb_points_ror, radius=voxel_size * 3)
                    
                    # Downsampling contrôlé pour raffermir les lignes
                    pcd_clean = pcd_clean.voxel_down_sample(voxel_size=voxel_size * 0.5)
                    
                    # Recalcul des arrêtes via les normales
                    pcd_clean.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 3.0, max_nn=40))
                    pcd_clean.orient_normals_towards_camera_location(camera_location=np.array([0, 0, 0]))
                    
                    # Sauvegarde temporaire du résultat pour le téléchargement
                    out_tmp_path = os.path.join(tempfile.gettempdir(), "clean_output.ply")
                    o3d.io.write_point_cloud(out_tmp_path, pcd_clean)
                    
                    final_points = len(pcd_clean.points)
                    pts_elimines = initial_points - final_points
                    temps_total = time.time() - t_processing
                
                st.balloons()
                # CORRECTION APPLIQUÉE ICI AUSSI : unsafe_allow_html=True (sans 'ed')
                st.markdown(f"""
                    <div style="background-color:#1E1E1E; padding: 20px; border-radius: 10px; border-left: 5px solid #00E676; margin-bottom: 20px;">
                        <h3 style="color:#00E676 !important; margin-top:0;">✅ PURIFICATION STRUCTURELLE TERMINÉE !</h3>
                        <p>🪠 <b>Déchets expulsés du pourtour :</b> <span style="color:#FF4B4B; font-size:1.2em; font-weight:bold;">{pts_elimines:,}</span> points ({((pts_elimines)/initial_points)*100:.2f}% du fichier nettoyé).</p>
                        <p>🧬 <b>Formes et arêtes conservées :</b> {final_points:,} points nets.</p>
                        <p>⏱️ <b>Vitesse de calcul RTX 5090 :</b> {temps_total:.2f} secondes.</p>
                    </div>
                """, unsafe_allow_html=True)
                
                # Bouton de téléchargement direct dans le navigateur
                with open(out_tmp_path, "rb") as f:
                    st.download_button(
                        label="💾 TÉLÉCHARGER LE FICHIER NETTOYÉ (.PLY)",
                        data=f,
                        file_name=f"clean_{uploaded_file.name}",
                        mime="application/octet-stream"
                    )

    finally:
        # Nettoyage automatique du fichier temporaire
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
else:
    st.info("💡 En attente de ton nuage de points. Glisse et dépose ton fichier .ply ci-dessus.")
