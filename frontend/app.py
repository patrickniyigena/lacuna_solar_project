import streamlit as st
import requests
import folium
from folium.plugins import MarkerCluster, HeatMap
from streamlit_folium import st_folium
from PIL import Image
import pandas as pd
from pathlib import Path
import base64
from io import BytesIO

st.set_page_config(page_title="Madagascar Solar Asset Mapper", layout="wide")
st.title("☀️ Madagascar Solar Asset Distribution Dashboard")

tab1, tab2 = st.tabs(["🌍 Macro View: National Distribution", "🔍 Micro View: Single Analysis"])

# ==========================================
# TAB 1: THE MASTER DATABASE MAP
# ==========================================
with tab1:
    st.markdown("### Geospatial Distribution & Energy Impact")
    db_path = Path("data/solar_database.csv")
    
    if db_path.exists():
        df = pd.read_csv(db_path)
        df_clean = df.dropna(subset=['Latitude', 'Longitude'])
        
        # --- DATA STORYTELLING MATH ---
        total_panels = int(df_clean['Solar_Panels'].sum())
        total_boilers = int(df_clean['Solar_Boilers'].sum())
        
        # Assumption: 1 standard panel = 350W (0.35 kW)
        total_kw = total_panels * 0.35
        total_mw = total_kw / 1000
        
        # --- UI METRICS ---
        col1, col2, col3, col4 = st.columns(4)
        col1.metric(label="Total Sites Scanned", value=len(df))
        col2.metric(label="Total Solar Panels", value=total_panels)
        col3.metric(label="Est. Capacity (MW)", value=f"{total_mw:.2f} MW")
        col4.metric(label="Solar Boilers", value=total_boilers)
        
        st.caption("*Energy estimates assume an average panel capacity of 350W.*")
        st.divider()
        
        view_mode = st.radio("Select Visualization Layer:", ["Cluster Map", "Density Heatmap"], horizontal=True)
        
        m = folium.Map(location=[-18.76, 46.86], zoom_start=6)
        
        if view_mode == "Cluster Map":
            marker_cluster = MarkerCluster().add_to(m)
            for idx, row in df_clean.iterrows():
                if row['Solar_Panels'] > 0 or row['Solar_Boilers'] > 0:
                    popup_info = f"<b>Image ID:</b> {row['Filename']}<br><b>Panels:</b> {row['Solar_Panels']}"
                    folium.Marker(
                        location=[row['Latitude'], row['Longitude']],
                        popup=popup_info,
                        icon=folium.Icon(color="green", icon="sun")
                    ).add_to(marker_cluster)
                    
        elif view_mode == "Density Heatmap":
            heat_data = [[row['Latitude'], row['Longitude'], row['Solar_Panels']] 
                         for idx, row in df_clean.iterrows() if row['Solar_Panels'] > 0]
            HeatMap(heat_data, radius=15, blur=20).add_to(m)
        
        st_folium(m, width=1200, height=600, returned_objects=[])
    else:
        st.error("Master database not found! Please run the batch processor.")

# ==========================================
# TAB 2: SINGLE IMAGE API TESTER
# ==========================================
with tab2:
    st.sidebar.header("Micro Analysis Input")
    uploaded_file = st.sidebar.file_uploader("Upload Drone/Satellite Image", type=["jpg", "png"])

    if uploaded_file is not None:
        # FIXED WARNING: Changed use_column_width to use_container_width
        st.sidebar.image(Image.open(uploaded_file), caption="Ready for Analysis", use_container_width=True)

        if st.sidebar.button("Analyze & Map single image"):
            with st.spinner("Analyzing via FastAPI..."):
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                response = requests.post("http://127.0.0.1:8000/detect/", files=files)

                if response.status_code == 200:
                    st.session_state['api_data'] = response.json()
                else:
                    st.error("Error communicating with the backend API.")

        if 'api_data' in st.session_state:
            data = st.session_state['api_data']
            
            st.subheader("API Detection Results")
            col1, col2 = st.columns(2)
            col1.metric(label="Solar Panels", value=data["detections"]["solar_panels"])
            col2.metric(label="Solar Boilers", value=data["detections"]["solar_boilers"])
            
            st.markdown("### AI Vision Output")
            img_bytes = base64.b64decode(data["image_base64"])
            annotated_image = Image.open(BytesIO(img_bytes))
            
            # FIXED WARNING: Changed use_column_width to use_container_width
            st.image(annotated_image, caption="YOLOv8 Bounding Boxes", use_container_width=True)
            
            lat = data["location"]["latitude"]
            lon = data["location"]["longitude"]
            
            st.divider()
            
            if lat is not None and lon is not None:
                st.markdown("### GPS Localization")
                m_single = folium.Map(location=[lat, lon], zoom_start=18)
                folium.Marker(
                    [lat, lon],
                    popup=f"Panels: {data['detections']['solar_panels']}",
                    icon=folium.Icon(color="blue", icon="info-sign")
                ).add_to(m_single)
                st_folium(m_single, width=1000, height=500, returned_objects=[]) 
            else:
                st.warning("No GPS coordinates were found in this image.")