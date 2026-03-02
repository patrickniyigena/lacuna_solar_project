import streamlit as st
import requests
import folium
from streamlit_folium import st_folium
from PIL import Image

# --- Page Configuration ---
st.set_page_config(page_title="Solar Asset Mapper", layout="wide")
st.title("☀️ Madagascar Solar Asset Distribution")
st.markdown("Upload aerial imagery to detect solar panels and plot their exact GPS locations.")

# --- Sidebar for Uploads ---
st.sidebar.header("Data Input")
uploaded_file = st.sidebar.file_uploader("Upload Drone/Satellite Image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # Display the uploaded image
    st.sidebar.image(Image.open(uploaded_file), caption="Ready for Analysis", use_column_width=True)

    # 1. THE BUTTON (Only used to trigger the API call)
    if st.sidebar.button("Analyze & Map"):
        with st.spinner("Analyzing AI Detections & Extracting Coordinates..."):
            files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
            response = requests.post("http://127.0.0.1:8000/detect/", files=files)

            if response.status_code == 200:
                # SAVE THE DATA TO MEMORY (Session State)
                st.session_state['api_data'] = response.json()
            else:
                st.error("Error communicating with the backend API.")

    # 2. THE DISPLAY (Outside the button! Renders as long as data exists in memory)
    if 'api_data' in st.session_state:
        data = st.session_state['api_data']
        
        st.subheader("Detection Results")
        col1, col2 = st.columns(2)
        col1.metric(label="Solar Panels", value=data["detections"]["solar_panels"])
        col2.metric(label="Solar Boilers", value=data["detections"]["solar_boilers"])
        
        lat = data["location"]["latitude"]
        lon = data["location"]["longitude"]
        
        st.divider()
        st.subheader("Geospatial Localization")
        
        if lat is not None and lon is not None:
            m = folium.Map(location=[lat, lon], zoom_start=18)
            
            folium.Marker(
                [lat, lon],
                popup=f"Panels: {data['detections']['solar_panels']} | Boilers: {data['detections']['solar_boilers']}",
                tooltip="Click for Asset Counts",
                icon=folium.Icon(color="green", icon="info-sign")
            ).add_to(m)
            
            # returned_objects=[] prevents the map from triggering a page refresh when you click it!
            st_folium(m, width=1000, height=500, returned_objects=[]) 
        else:
            st.warning("No GPS coordinates were found in this image. Cannot plot on the map.")