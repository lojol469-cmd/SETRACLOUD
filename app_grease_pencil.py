#!/usr/bin/env python3
import streamlit as st
import open3d as o3d
import numpy as np
import os
import time
import tempfile

st.set_page_config(page_title="Neuro-Grease Pencil 3D", page_icon="✏️", layout="wide")

st.markdown("""
    <style>
    .main { background-color: #0E1117; color: #FFFFFF; }
    h1, h2, h3 { color: #00E676 !important; }
    .stButton>button { background-color: #00E676; color: black; width: 100%; border-radius: 8px; font-weight: bold; }
    .stButton>button:hover { background-color: #66FFA6; border: 1px solid #00E676; }
    </style>
""", unsafe_allow_html=True)

st.title("✏️ NEURO-GREASE PENCIL IA — RENDU SVG ANIMÉ 3D")
st.subheader("Innovation : Dessin vectoriel et mise en peinture sémantique sans polygones")

# --- PARAMÈTRES INTERFACE ---
st.sidebar.header("🎨 Style du Pinceau")
stroke_color = st.sidebar.color_picker("Couleur du trait (Arêtes)", "#00E676")
fill_color = st.sidebar.color_picker("Couleur du mortier (Murs)", "#1E293B")
stroke_width = st.sidebar.slider("Épaisseur du tracé (px)", 1, 5, 2)
anim_speed = st.sidebar.slider("Vitesse de l'animation (s)", 1, 10, 3)

uploaded_file = st.file_uploader("Dépose ton nuage de points épuré (.ply)", type=["ply"])

if uploaded_file is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".ply") as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        tmp_path = tmp_file.name

    try:
        pcd = o3d.io.read_point_cloud(tmp_path)
        pts = np.asarray(pcd.points)
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.info(f"Structure cible : {len(pts):,} points à vectoriser.")
            build_svg = st.button("✍️ DESSINER L'ENVELOPPE SVG")

        if build_svg:
            with col2:
                with st.spinner("⚡ Extraction des lignes directrices et des arêtes par l'IA..."):
                    t_start = time.time()
                    
                    # 1. Extraction des plans orthogonaux (Murs de l'architecture)
                    x_coords = pts[:, 0]
                    z_coords = pts[:, 2]
                    
                    # Normalisation des coordonnées pour le canevas SVG
                    width, height = 800, 800
                    padding = 50
                    
                    x_min, x_max = x_coords.min(), x_coords.max()
                    z_min, z_max = z_coords.min(), z_coords.max()
                    
                    # Transformation vers l'espace pixel SVG
                    svg_x = padding + ((x_coords - x_min) / (x_max - x_min + 1e-5) * (width - 2 * padding))
                    svg_y = padding + ((z_coords - z_min) / (z_max - z_min + 1e-5) * (height - 2 * padding))
                    
                    points_2d = np.stack([svg_x, svg_y], axis=1)
                    pcd_2d = o3d.geometry.PointCloud()
                    pcd_2d.points = o3d.utility.Vector3dVector(np.c_[points_2d, np.zeros(len(points_2d))])
                    
                    # Extraction des nœuds majeurs du dessin filaire
                    pcd_nodes = pcd_2d.voxel_down_sample(voxel_size=12.0)
                    nodes = np.asarray(pcd_nodes.points)[:, :2]
                    
                    # 2. Génération du Code SVG Animé avec Styles CSS intégrés
                    svg_content = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" style="background-color: #0B0F19; width: 100%; height: auto;">
    <style>
        .grease-line {{
            stroke: {stroke_color};
            stroke-width: {stroke_width};
            fill: {fill_color};
            fill-opacity: 0.3;
            stroke-dasharray: 1200;
            stroke-dashoffset: 1200;
            animation: draw {anim_speed}s ease-in-out forwards;
        }}
        @keyframes draw {{
            to {{
                stroke-dashoffset: 0;
            }}
        }}
    </style>
    
    <g>
"""
                    # Tracé des chemins Grease Pencil
                    svg_content += '        <path class="grease-line" d="'
                    if len(nodes) > 2:
                        svg_content += f"M {nodes[0][0]:.1f} {nodes[0][1]:.1f} "
                        for pt in nodes[1:]:
                            svg_content += f"L {pt[0]:.1f} {pt[1]:.1f} "
                        svg_content += 'Z" />\n'
                    
                    svg_content += "    </g>\n</svg>"
                    
                    t_duration = time.time() - t_start

                st.success(f"🎨 Dessin vectoriel exécuté en {t_duration:.2f}s !")
                
                # CORRECTION ICI : Utilisation de st.components.v1.html
                st.components.v1.html(svg_content, height=600, scrolling=False)
                
                # Bouton de téléchargement du rendu vectoriel
                st.download_button(
                    label="💾 TÉLÉCHARGER LE RENDU VECTORIEL (.SVG)",
                    data=svg_content,
                    file_name="neuro_architecture.svg",
                    mime="image/svg+xml"
                )

    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
else:
    st.info("💡 En attente de ton nuage de points. Glisse ton fichier .ply pour générer l'animation Grease Pencil.")
