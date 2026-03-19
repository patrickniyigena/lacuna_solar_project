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

tab1, tab2 = st.tabs(["🌍 Macro View: National Distribution", "🔍 Micro View: Batch Analysis"])

# ==========================================
# TAB 1: THE MASTER DATABASE MAP
# ==========================================
with tab1:
    st.markdown("### Geospatial Distribution & Energy Impact")
    db_path = Path("frontend/solar_database.csv")
    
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
        st.error("Master database not found! Please ensure 'solar_database.csv' is in the frontend folder.")

# ==========================================
# TAB 2: BATCH IMAGE API TESTER
# ==========================================
with tab2:
    st.sidebar.header("Micro Analysis Input")
    
    # 1. UPGRADE: Allow multiple files to be uploaded
    uploaded_files = st.sidebar.file_uploader("Upload Batch Drone/Satellite Images", type=["jpg", "png", "jpeg"], accept_multiple_files=True)

    if uploaded_files:
        st.sidebar.info(f"Loaded {len(uploaded_files)} image(s) for batch processing.")

        if st.sidebar.button("Analyze Batch"):
            with st.spinner(f"Analyzing {len(uploaded_files)} images via FastAPI Engine..."):
                
                # 2. UPGRADE: Format the payload for a list of files
                files_to_send = [("files", (file.name, file.getvalue(), file.type)) for file in uploaded_files]
                
                try:
                    response = requests.post("http://api:8000/detect/", files=files_to_send)
                    
                    if response.status_code == 200:
                        st.session_state['api_data'] = response.json()
                        st.sidebar.success("Batch processing complete!")
                    else:
                        st.error(f"Error communicating with the backend API: {response.text}")
                except Exception as e:
                    st.error(f"Connection failed: {e}")

        # 3. UPGRADE: Loop through the batch results and display them cleanly
        if 'api_data' in st.session_state and "results" in st.session_state['api_data']:
            st.subheader("Batch Detection Results")
            
            for result in st.session_state['api_data']["results"]:
                st.markdown(f"### 📍 Target: {result['filename']}")
                
                col1, col2 = st.columns([1, 1])
                
                # Decode the AI Annotated Image
                img_bytes = base64.b64decode(result["image_base64"])
                annotated_image = Image.open(BytesIO(img_bytes))
                
                with col1:
                    st.image(annotated_image, caption="Faster R-CNN Predictions", use_container_width=True)
                    
                with col2:
                    st.write("**Asset Counts:**")
                    st.metric(label="☀️ Solar Panels", value=result["detections"]["solar_panels"])
                    st.metric(label="🛢️ Solar Boilers", value=result["detections"]["solar_boilers"])
                    
                    lat = result["location"]["latitude"]
                    lon = result["location"]["longitude"]
                    
                    if lat is not None and lon is not None:
                        st.write(f"**GPS Coordinates:** {lat}, {lon}")
                        m_single = folium.Map(location=[lat, lon], zoom_start=18)
                        folium.Marker(
                            [lat, lon],
                            popup=f"Panels: {result['detections']['solar_panels']}",
                            icon=folium.Icon(color="blue", icon="info-sign")
                        ).add_to(m_single)
                        st_folium(m_single, width=500, height=300, returned_objects=[], key=f"map_{result['filename']}")
                    else:
                        st.warning("No GPS coordinates were found in this image metadata.")
                
                st.divider() # Adds a clean line between each image result