import os
import csv
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans

st.set_page_config(
    page_title="Platform AI — Medical Diagnostic & Triage",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background-color: #0B0F19;
        color: #E2E8F0;
    }

    .hero-container {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.7) 0%, rgba(15, 23, 42, 0.8) 100%);
        border: 1px solid #1E293B;
        border-radius: 20px;
        padding: 24px;
        margin-bottom: 25px;
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.5);
    }

    .hero-title {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(90deg, #38BDF8 0%, #818CF8 50%, #C084FC 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 4px;
    }

    .card {
        background-color: #111827;
        border: 1px solid #1F2937;
        border-radius: 16px;
        padding: 20px;
        margin-bottom: 20px;
    }

    div[data-testid="stFileUploader"] {
        background-color: #111827;
        border: 2px dashed #374151;
        border-radius: 16px;
        padding: 15px;
    }

    div.stButton > button:first-child {
        background: linear-gradient(90deg, #2563EB 0%, #7C3AED 100%);
        color: #FFFFFF;
        border: none;
        border-radius: 10px;
        padding: 14px 28px;
        font-weight: 700;
        font-size: 1rem;
        width: 100%;
        transition: all 0.3s ease;
        box-shadow: 0 10px 15px -3px rgba(37, 99, 235, 0.4);
    }

    div.stButton > button:first-child:hover {
        transform: translateY(-2px);
        box-shadow: 0 15px 20px -5px rgba(124, 58, 237, 0.5);
    }

    .status-normal {
        background: rgba(16, 185, 129, 0.1);
        border: 1px solid #10B981;
        color: #34D399;
        padding: 16px;
        border-radius: 12px;
        font-weight: 700;
        font-size: 1.2rem;
        text-align: center;
    }

    .status-pneumonia {
        background: rgba(239, 68, 68, 0.1);
        border: 1px solid #EF4444;
        color: #F87171;
        padding: 16px;
        border-radius: 12px;
        font-weight: 700;
        font-size: 1.2rem;
        text-align: center;
    }
    </style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_pneumo_model():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(base_dir, 'models', 'improved_cnn.keras')
    
    if not os.path.exists(model_path):
        model_path = os.path.join('models', 'improved_cnn.keras')
        if not os.path.exists(model_path):
            return None
        
    try:
        return tf.keras.models.load_model(model_path)
    except Exception:
        return None


TARGET_SIZE = (150, 150)

st.markdown("""
    <div class="hero-container">
        <div class="hero-title">Medical Diagnostic Platform</div>
        <div style="color: #94A3B8;">Analyse d'imagerie médicale (CNN) & Tri automatisé de patients (NLP)</div>
    </div>
""", unsafe_allow_html=True)

tab1, tab2 = st.tabs(["🩺 Imagerie (Supervisé)", "📋 Tri Patients (Non-supervisé)"])

with tab1:
    with st.sidebar:
        st.markdown("### Configuration CNN")
        threshold = st.slider(
            "Seuil de décision",
            min_value=0.50,
            max_value=0.85,
            value=0.50,
            step=0.05
        )
        st.markdown("**Modèle :** `improved_cnn.keras`")
        st.markdown("**Précision Test :** `88.14 %`")
        st.markdown("**Rappel Test :** `96.92 %`")

    st.markdown("##### Importer une radiographie thoracique")
    uploaded_file = st.file_uploader("", type=["jpg", "jpeg", "png"], label_visibility="collapsed")

    if uploaded_file is not None:
        st.markdown("<br>", unsafe_allow_html=True)
        col1, col2 = st.columns([1, 1], gap="large")
        
        image = Image.open(uploaded_file).convert('RGB')
        
        with col1:
            st.markdown("<div class='card'>", unsafe_allow_html=True)
            st.markdown("#### Radiographie")
            st.image(image, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
        
        with col2:
            st.markdown("<div class='card'>", unsafe_allow_html=True)
            st.markdown("#### Résultat de l'analyse")
            
            img_resized = image.resize(TARGET_SIZE)
            img_array = np.array(img_resized, dtype=np.float32) / 255.0
            img_tensor = np.expand_dims(img_array, axis=0)
            
            if st.button("Lancer l'analyse"):
                model = load_pneumo_model()
                if model is None:
                    st.error("Le fichier modèle 'models/improved_cnn.keras' est introuvable ou corrompu.")
                else:
                    with st.spinner('Traitement en cours...'):
                        raw_pred = float(model.predict(img_tensor)[0][0])
                        st.markdown("<br>", unsafe_allow_html=True)
                        
                        if raw_pred >= threshold:
                            confidence = raw_pred * 100
                            st.markdown('<div class="status-pneumonia">🚨 PNEUMONIE DÉTECTÉE</div>', unsafe_allow_html=True)
                            st.markdown("<br>", unsafe_allow_html=True)
                            st.metric("Confiance", f"{confidence:.2f} %")
                        else:
                            confidence = (1.0 - raw_pred) * 100
                            st.markdown('<div class="status-normal">✅ NORMAL</div>', unsafe_allow_html=True)
                            st.markdown("<br>", unsafe_allow_html=True)
                            st.metric("Confiance", f"{confidence:.2f} %")
                        
                        st.progress(min(int(confidence), 100))
                        st.caption(f"Score Sigmoid : {raw_pred:.4f} | Seuil : {threshold:.2f}")
            st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.info("Importez un fichier image pour réaliser une inférence.")

with tab2:
    st.markdown("### Clustering et Tri Textuel")
    st.write("Segmentation des déclarations patients par proximité sémantique (TF-IDF + K-Means, K=8).")

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dataset_path = os.path.join(base_dir, 'data', 'raw', 'Student_Dataset.csv')
    if not os.path.exists(dataset_path):
        dataset_path = os.path.join('data', 'raw', 'Student_Dataset.csv')

    if os.path.exists(dataset_path):
        @st.cache_resource
        def load_and_fit_clustering(csv_path):
            data = []
            with open(csv_path, 'r', encoding='utf-8-sig', errors='ignore') as f:
                reader = csv.reader(f)
                for row in reader:
                    if len(row) >= 3:
                        data.append({'id': row[0], 'color': row[1], 'text': row[2]})
                    elif len(row) == 2:
                        data.append({'id': row[0], 'color': '0x000000', 'text': row[1]})
            
            df = pd.DataFrame(data)
            vectorizer = TfidfVectorizer(stop_words='english', max_features=1000)
            X = vectorizer.fit_transform(df['text'].astype(str))
            kmeans = KMeans(n_clusters=8, random_state=42, n_init=10)
            df['Cluster'] = kmeans.fit_predict(X)
            
            return vectorizer, kmeans, df

        vec, km, df_data = load_and_fit_clustering(dataset_path)

        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown("#### Test sur une déclaration unique")
        
        user_text = st.text_input(
            "Symptômes du patient (en anglais — Validez avec Entrée) :",
            value="",
            placeholder="Ex: I twisted my ankle and cannot walk..."
        )

        if user_text.strip():
            vector_in = vec.transform([user_text])
            
            if vector_in.nnz == 0:
                st.warning("⚠️ Aucun mot reconnu dans le dictionnaire. Saisissez des symptômes en anglais.")
            else:
                cluster_pred = int(km.predict(vector_in)[0])
                col_a, col_b = st.columns([1, 2])
                with col_a:
                    st.metric("Cluster attribué", f"Groupe #{cluster_pred}")
                with col_b:
                    st.info(f"Le texte a été assigné au cluster **#{cluster_pred}**.")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown("#### Traitement du dataset complet")
        
        if st.button("Exécuter le clustering sur l'ensemble des données"):
            with st.spinner('Calcul des clusters...'):
                st.success(f"Traitement effectué sur {len(df_data)} entrées.")
                
                st.markdown("##### Répartition des instances par cluster")
                st.bar_chart(df_data['Cluster'].value_counts().sort_index())
                
                st.markdown("##### Données segmentées")
                st.dataframe(df_data[['id', 'Cluster', 'text']], use_container_width=True)
    else:
        st.error(f"Fichier introuvable : {dataset_path}")