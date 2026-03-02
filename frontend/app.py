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
    # 1. Display the uploaded image
    st.sidebar.image(Image.open(uploaded_file), caption="Ready for Analysis", use_column_width=True)

    if st.sidebar.button("Analyze & Map"):
        with st.spinner("Analyzing AI Detections & Extracting Coordinates..."):
            
            # 2. Send the image to your running FastAPI backend
            # We use the requests library to act exactly like the Swagger UI did
            files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
            response = requests.post("http://127.0.0.1:8000/detect/", files=files)

            if response.status_code == 200:
                data = response.json()
                
                # 3. Display the Counts Beautifully
                st.subheader("Detection Results")
                col1, col2 = st.columns(2)
                col1.metric(label="Solar Panels", value=data["detections"]["solar_panels"])
                col2.metric(label="Solar Boilers", value=data["detections"]["solar_boilers"])
                
                # 4. Handle the Mapping (Distribution/Localization)
                lat = data["location"]["latitude"]
                lon = data["location"]["longitude"]
                
                st.divider()
                st.subheader("Geospatial Localization")
                
                if lat is not None and lon is not None:
                    # Create an interactive map centered on the coordinates
                    # Zoom level 18 gets us right above the rooftops
                    m = folium.Map(location=[lat, lon], zoom_start=18)
                    
                    # Drop a pin exactly where the image was taken
                    folium.Marker(
                        [lat, lon],
                        popup=f"Panels: {data['detections']['solar_panels']} | Boilers: {data['detections']['solar_boilers']}",
                        tooltip="Click for Asset Counts",
                        icon=folium.Icon(color="green", icon="info-sign")
                    ).add_to(m)
                    
                    # Render the map in the web app
                    st_folium(m, width=1000, height=500)
                else:
                    st.warning("No GPS coordinates were found in this image timestamp. Cannot plot on the map.")
            else:
                st.error("Error communicating with the backend API. Is FastAPI running?")