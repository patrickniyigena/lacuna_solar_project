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
import os

st.set_page_config(page_title="Madagascar Solar Asset Mapper", layout="wide")
st.title("☀️ Madagascar Solar Asset Distribution Dashboard")

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")

tab1, tab2 = st.tabs(["🌍 Macro View: National Distribution", "🔍 Micro View: Batch Analysis"])

# ==========================================
# TAB 1: THE MASTER DATABASE MAP
# ==========================================
with tab1:
    st.markdown("### Geospatial Distribution & Energy Impact")
    db_path = Path(__file__).resolve().parent.parent / "solar_database.csv"
    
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
        
        view_mode = st.radio("Select Visualization Layer:", ["Cluster Map", "Density Heatmap"], horizontal=True, key="macro_radio")
        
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
        st.error("Master database not found! Please ensure 'solar_database.csv' exists in the project root.")

# ==========================================
# TAB 2: BATCH IMAGE API TESTER
# ==========================================
with tab2:
    st.sidebar.header("Micro Analysis Input")
    
    # Allow multiple files to be uploaded
    uploaded_files = st.sidebar.file_uploader("Upload Batch Drone/Satellite Images", type=["jpg", "png", "jpeg"], accept_multiple_files=True)

    if uploaded_files:
        st.sidebar.info(f"Loaded {len(uploaded_files)} image(s) for batch processing.")

        if st.sidebar.button("Analyze Batch"):
            with st.spinner(f"Analyzing {len(uploaded_files)} images via FastAPI Engine..."):
                
                # Format the payload for a list of files
                files_to_send = [("files", (file.name, file.getvalue(), file.type)) for file in uploaded_files]
                
                try:
                    response = requests.post(
                        f"{API_BASE_URL}/detect/",
                        files=files_to_send,
                        timeout=300,
                    )
                    
                    if response.status_code == 200:
                        st.session_state['api_data'] = response.json()
                        st.sidebar.success("Batch processing complete!")
                    else:
                        st.error(f"Error communicating with the backend API: {response.text}")
                except Exception as e:
                    st.error(f"Connection failed to {API_BASE_URL}: {e}")

        # --- Render UI based on batch results ---
        if 'api_data' in st.session_state and "results" in st.session_state['api_data']:
            st.subheader("Batch Detection Results")
            results = st.session_state['api_data']["results"]
            
            # --- BATCH SUMMARY METRICS ---
            batch_panels = sum(res["detections"]["solar_panels"] for res in results)
            batch_boilers = sum(res["detections"]["solar_boilers"] for res in results)
            batch_kw = batch_panels * 0.35 # 350W per panel
            
            col1, col2, col3, col4 = st.columns(4)
            col1.metric(label="Images in Batch", value=len(results))
            col2.metric(label="Panels Found", value=batch_panels)
            col3.metric(label="Est. Capacity (kW)", value=f"{batch_kw:.2f} kW")
            col4.metric(label="Boilers Found", value=batch_boilers)
            st.divider()
            
            # 1. SHOW ONLY FIRST TWO IMAGES SIDE-BY-SIDE
            display_count = min(len(results), 2)
            if display_count > 0:
                cols = st.columns(display_count)
                
                for i in range(display_count):
                    res = results[i]
                    with cols[i]:
                        st.markdown(f"**📍 Target: {res['filename']}**")
                        
                        # Decode the AI Annotated Image
                        img_bytes = base64.b64decode(res["image_base64"])
                        annotated_image = Image.open(BytesIO(img_bytes))
                        
                        st.image(annotated_image, caption="Faster R-CNN Predictions", use_container_width=True)
                        
                        panels = res["detections"]["solar_panels"]
                        boilers = res["detections"]["solar_boilers"]
                        st.write(f"☀️ **Solar Panels:** {panels} | 🛢️ **Boilers:** {boilers}")
            
            # Inform the user if more images were processed but hidden
            if len(results) > 2:
                st.info(f"✅ Processed {len(results)} images total. Showing the first 2 above. See the map below for the full asset distribution.")
            
            st.divider()
            
            # 2. RENDER THE GLOBAL DISTRIBUTION MAP (NOISE-FREE)
            st.markdown("### Global Batch Asset Distribution")
            
            # --- UPDATED FILTER: Only keep images that have GPS AND at least one solar asset ---
            mapped_results = [
                r for r in results 
                if r["location"]["latitude"] is not None 
                and r["location"]["longitude"] is not None
                and (r["detections"]["solar_panels"] > 0 or r["detections"]["solar_boilers"] > 0)
            ]
            
            if mapped_results:
                batch_view_mode = st.radio("Select Batch Visualization Layer:", ["Marker Map", "Density Heatmap"], horizontal=True, key="micro_radio")
                
                # Center map on the first valid coordinate in the filtered batch
                start_lat = mapped_results[0]["location"]["latitude"]
                start_lon = mapped_results[0]["location"]["longitude"]
                
                m_batch = folium.Map(location=[start_lat, start_lon], zoom_start=15)
                
                if batch_view_mode == "Marker Map":
                    # Add markers for every POSITIVE image in the batch
                    for res in mapped_results:
                        lat = res["location"]["latitude"]
                        lon = res["location"]["longitude"]
                        panels = res["detections"]["solar_panels"]
                        boilers = res["detections"]["solar_boilers"]
                        
                        # Create a clean HTML popup
                        popup_html = f"<b>{res['filename']}</b><br>Panels: {panels}<br>Boilers: {boilers}"
                        
                        folium.Marker(
                            [lat, lon],
                            popup=folium.Popup(popup_html, max_width=200),
                            tooltip=res['filename'],
                            icon=folium.Icon(color="blue", icon="info-sign")
                        ).add_to(m_batch)
                
                elif batch_view_mode == "Density Heatmap":
                    # Generate heatmap data using the sum of panels + boilers as the visual "weight"
                    heat_data = [[res["location"]["latitude"], res["location"]["longitude"], res["detections"]["solar_panels"] + res["detections"]["solar_boilers"]] 
                                 for res in mapped_results]
                    
                    HeatMap(heat_data, radius=15, blur=20).add_to(m_batch)
                
                # Render the map exactly once
                st_folium(m_batch, width=1200, height=500, returned_objects=[], key="global_batch_map")
            else:
                st.warning("No solar assets with GPS coordinates were found in this batch to map. (Empty roofs filtered out).")
