"""
FlockWatch AI - Streamlit Dashboard

Real-time monitoring dashboard for poultry yield and behavior analytics.
Features:
- Live video feed with detection overlays
- Real-time graphs for bird count and yield
- Anomaly alert system
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import time
import json
from pathlib import Path
import sys
import cv2

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))


# Page configuration
st.set_page_config(
    page_title="FlockWatch AI",
    page_icon="🐔",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #2E7D32;
        margin-bottom: 0;
    }
    .sub-header {
        font-size: 1rem;
        color: #666;
        margin-top: 0;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
    }
    .alert-normal {
        background-color: #d4edda;
        border-color: #c3e6cb;
        color: #155724;
        padding: 10px;
        border-radius: 5px;
    }
    .alert-warning {
        background-color: #fff3cd;
        border-color: #ffeeba;
        color: #856404;
        padding: 10px;
        border-radius: 5px;
    }
    .alert-danger {
        background-color: #f8d7da;
        border-color: #f5c6cb;
        color: #721c24;
        padding: 10px;
        border-radius: 5px;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        padding-left: 20px;
        padding-right: 20px;
    }
</style>
""", unsafe_allow_html=True)


def generate_demo_data(n_points: int = 100) -> pd.DataFrame:
    """Generate demo data for visualization."""
    np.random.seed(int(time.time()) % 1000)
    
    now = datetime.now()
    timestamps = [now - timedelta(seconds=i*2) for i in range(n_points)][::-1]
    
    # Simulate bird counts with some variation
    base_count = 50
    bird_counts = [
        int(base_count + np.sin(i/10) * 5 + np.random.normal(0, 2))
        for i in range(n_points)
    ]
    
    # Simulate yield (mask area based)
    avg_areas = [0.02 + np.sin(i/20) * 0.003 + np.random.normal(0, 0.001) for i in range(n_points)]
    yields = [count * area * 2500 / 1000 for count, area in zip(bird_counts, avg_areas)]
    
    # Movement index
    movement = [0.1 + np.random.normal(0, 0.02) for _ in range(n_points)]
    
    # Inject some anomalies
    anomalies = [False] * n_points
    if len(anomalies) > 30:
        anomalies[30] = True
        movement[30] = 0.4  # Panic
    if len(anomalies) > 60:
        anomalies[60] = True
        movement[60] = 0.005  # Lethargy
    
    return pd.DataFrame({
        'timestamp': timestamps,
        'bird_count': bird_counts,
        'avg_mask_area': avg_areas,
        'estimated_yield_kg': yields,
        'movement_index': movement,
        'is_anomaly': anomalies
    })


@st.cache_resource
def load_yolo_model():
    """Load and cache the YOLO model."""
    try:
        from ultralytics import YOLO
        model_path = Path(__file__).parent.parent.parent / "models" / "chicken_detect_yolo11" / "weights" / "best.pt"
        if model_path.exists():
            return YOLO(str(model_path))
        else:
            st.warning("Model not found. Please train the model first.")
            return None
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None


def draw_clean_boxes(image, boxes, color=(0, 255, 0), thickness=2):
    """Draw clean bounding boxes without labels."""
    import cv2
    annotated = image.copy()
    for box in boxes:
        x1, y1, x2, y2 = map(int, box[:4])
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)
    return annotated


def run_detection_on_image(image_source):
    """Run YOLO detection on an image and display results."""
    import cv2
    from PIL import Image
    import io
    
    model = load_yolo_model()
    if model is None:
        return
    
    # Load image
    if hasattr(image_source, 'read'):
        # File uploader
        image_bytes = image_source.read()
        image = Image.open(io.BytesIO(image_bytes))
        img_array = np.array(image)
        if len(img_array.shape) == 2:
            img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)
        elif img_array.shape[2] == 4:
            img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2RGB)
    else:
        # Path object
        img_array = cv2.imread(str(image_source))
        img_array = cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB)
    
    # Run detection
    with st.spinner("Running detection..."):
        start_time = time.time()
        results = model.predict(img_array, conf=0.4, verbose=False)
        inference_time = (time.time() - start_time) * 1000
        
        boxes = results[0].boxes.xyxy.cpu().numpy()
        confidences = results[0].boxes.conf.cpu().numpy()
        num_detections = len(boxes)
    
    # Draw clean boxes (no labels on each detection)
    annotated = draw_clean_boxes(img_array, boxes, color=(0, 255, 0), thickness=3)
    
    # Add info overlay
    h, w = annotated.shape[:2]
    overlay = annotated.copy()
    cv2.rectangle(overlay, (0, 0), (w, 60), (0, 0, 0), -1)
    annotated = cv2.addWeighted(overlay, 0.7, annotated, 0.3, 0)
    
    fps = 1000 / inference_time if inference_time > 0 else 0
    cv2.putText(annotated, f"Chickens: {num_detections} | {inference_time:.0f}ms | {fps:.0f} FPS", 
               (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
    
    # Display results
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("🐔 Detected", num_detections)
    with col2:
        st.metric("⏱️ Inference", f"{inference_time:.0f}ms")
    with col3:
        avg_conf = np.mean(confidences) * 100 if len(confidences) > 0 else 0
        st.metric("📊 Avg Confidence", f"{avg_conf:.1f}%")
    
    st.image(annotated, caption=f"Detection Result: {num_detections} chickens detected", use_container_width=True)
    
    # Show confidence distribution if detections exist
    if len(confidences) > 0:
        with st.expander("📊 Detection Details"):
            conf_df = pd.DataFrame({
                'Detection': [f"Chicken {i+1}" for i in range(len(confidences))],
                'Confidence': confidences
            })
            st.dataframe(conf_df, hide_index=True, use_container_width=True)


def create_bird_count_chart(df: pd.DataFrame) -> go.Figure:
    """Create bird count time series chart."""
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=df['timestamp'],
        y=df['bird_count'],
        mode='lines',
        name='Bird Count',
        line=dict(color='#2E7D32', width=2),
        fill='tozeroy',
        fillcolor='rgba(46, 125, 50, 0.1)'
    ))
    
    # Mark anomalies
    anomaly_df = df[df['is_anomaly']]
    if len(anomaly_df) > 0:
        fig.add_trace(go.Scatter(
            x=anomaly_df['timestamp'],
            y=anomaly_df['bird_count'],
            mode='markers',
            name='Anomaly',
            marker=dict(color='red', size=12, symbol='x')
        ))
    
    fig.update_layout(
        title='Live Bird Count',
        xaxis_title='Time',
        yaxis_title='Count',
        template='plotly_white',
        height=300,
        margin=dict(l=40, r=40, t=40, b=40)
    )
    
    return fig


def create_yield_chart(df: pd.DataFrame) -> go.Figure:
    """Create yield estimation chart."""
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=df['timestamp'],
        y=df['estimated_yield_kg'],
        mode='lines+markers',
        name='Estimated Yield (kg)',
        line=dict(color='#FF6F00', width=2),
        marker=dict(size=4)
    ))
    
    fig.update_layout(
        title='Estimated Flock Weight',
        xaxis_title='Time',
        yaxis_title='Weight (kg)',
        template='plotly_white',
        height=300,
        margin=dict(l=40, r=40, t=40, b=40)
    )
    
    return fig


def create_movement_gauge(movement_value: float) -> go.Figure:
    """Create movement index gauge."""
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=movement_value * 100,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "Movement Index (%)"},
        gauge={
            'axis': {'range': [0, 50]},
            'bar': {'color': "#667eea"},
            'steps': [
                {'range': [0, 5], 'color': "#ffcdd2"},  # Low - concerning
                {'range': [5, 25], 'color': "#c8e6c9"},  # Normal
                {'range': [25, 50], 'color': "#fff9c4"}  # High - concerning
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': movement_value * 100
            }
        }
    ))
    
    fig.update_layout(height=250, margin=dict(l=20, r=20, t=40, b=20))
    return fig


def main():
    # Header
    st.markdown('<p class="main-header">🐔 FlockWatch AI</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Real-time Poultry Analytics & Yield Estimation</p>', unsafe_allow_html=True)
    st.divider()
    
    # Sidebar
    with st.sidebar:
        st.title("Controls")
        
        # Simulation controls
        st.subheader("📊 Data Source")
        data_source = st.radio(
            "Select source:",
            ["Demo Mode", "Load CSV", "Live Stream"],
            index=0
        )
        
        if data_source == "Load CSV":
            uploaded_file = st.file_uploader("Upload inference log", type=['csv'])
        
        st.divider()
        
        # Alert settings
        st.subheader("🚨 Alert Thresholds")
        min_birds = st.slider("Minimum bird count", 0, 100, 20)
        max_movement = st.slider("Max movement index", 0.0, 1.0, 0.3)
        
        st.divider()
        st.caption("FlockWatch AI v1.0.0")
        
    
    # Main content tabs
    tab1, tab2, tab3 = st.tabs(["📺 Live Monitor", "📈 Insights", "🚨 Alerts"])
    
    with tab1:
        # Live monitoring view
        col1, col2, col3, col4 = st.columns(4)
        
        # Generate/load data
        df = generate_demo_data(100)
        current = df.iloc[-1]
        
        with col1:
            st.metric(
                label="🐔 Bird Count",
                value=int(current['bird_count']),
                delta=int(current['bird_count'] - df.iloc[-2]['bird_count'])
            )
        
        with col2:
            st.metric(
                label="⚖️ Est. Yield (kg)",
                value=f"{current['estimated_yield_kg']:.1f}",
                delta=f"{(current['estimated_yield_kg'] - df.iloc[-2]['estimated_yield_kg']):.2f}"
            )
        
        with col3:
            st.metric(
                label="📊 Movement",
                value=f"{current['movement_index']*100:.1f}%",
                delta=f"{(current['movement_index'] - df.iloc[-2]['movement_index'])*100:.1f}%"
            )
        
        with col4:
            status = "🟢 Normal" if not current['is_anomaly'] else "🔴 Anomaly"
            st.metric(label="Status", value=status)
        
        st.divider()
        
        # Charts
        chart_col1, chart_col2 = st.columns(2)
        
        with chart_col1:
            st.plotly_chart(create_bird_count_chart(df), use_container_width=True, key="bird_count_chart")
        
        with chart_col2:
            st.plotly_chart(create_yield_chart(df), use_container_width=True, key="yield_chart")
        
        # Video placeholder
        st.subheader("📹 Live Detection")
        
        detection_source = st.radio(
            "Detection Source:",
            ["Upload Image", "Sample from Dataset"],
            horizontal=True,
            key="detection_source"
        )
        
        if detection_source == "Upload Image":
            uploaded_image = st.file_uploader("Upload an image for detection", type=['jpg', 'jpeg', 'png'])
            
            if uploaded_image is not None:
                # Run detection on uploaded image
                run_detection_on_image(uploaded_image)
        
        else:
            # Use sample from test dataset
            test_images_dir = Path(__file__).parent.parent.parent / "Chicken" / "test" / "images"
            if test_images_dir.exists():
                images = list(test_images_dir.glob("*.jpg"))[:10]
                if images:
                    selected_img = st.selectbox(
                        "Select a test image:",
                        options=images,
                        format_func=lambda x: x.name[:40] + "..." if len(x.name) > 40 else x.name,
                        key="sample_image_select"
                    )
                    
                    if st.button("🔍 Run Detection", key="run_detection_btn"):
                        run_detection_on_image(selected_img)
                else:
                    st.info("No test images found in Chicken/test/images/")
            else:
                st.info("Test dataset not found. Upload an image to run detection.")
    
    with tab2:
        # Analytics/Insights view
        st.subheader("📊 Flock Analytics")
        
        # Create summary stats
        stats_col1, stats_col2, stats_col3 = st.columns(3)
        
        with stats_col1:
            st.markdown("### 📈 Count Statistics")
            st.write(f"**Average Count:** {df['bird_count'].mean():.0f}")
            st.write(f"**Max Count:** {df['bird_count'].max()}")
            st.write(f"**Min Count:** {df['bird_count'].min()}")
            st.write(f"**Std Dev:** {df['bird_count'].std():.1f}")
        
        with stats_col2:
            st.markdown("### ⚖️ Yield Statistics")
            st.write(f"**Current Yield:** {df['estimated_yield_kg'].iloc[-1]:.1f} kg")
            st.write(f"**Average Yield:** {df['estimated_yield_kg'].mean():.1f} kg")
            st.write(f"**Peak Yield:** {df['estimated_yield_kg'].max():.1f} kg")
        
        with stats_col3:
            st.markdown("### 🏃 Movement Statistics")
            st.write(f"**Current:** {df['movement_index'].iloc[-1]*100:.1f}%")
            st.write(f"**Average:** {df['movement_index'].mean()*100:.1f}%")
            st.write(f"**Max:** {df['movement_index'].max()*100:.1f}%")
        
        st.divider()
        
        # Movement gauge
        gauge_col1, gauge_col2 = st.columns(2)
        
        with gauge_col1:
            st.plotly_chart(
                create_movement_gauge(df['movement_index'].iloc[-1]),
                use_container_width=True,
                key="movement_gauge"
            )
        
        with gauge_col2:
            # Distribution chart
            fig = px.histogram(
                df, x='bird_count', nbins=20,
                title='Bird Count Distribution',
                color_discrete_sequence=['#2E7D32']
            )
            fig.update_layout(height=250)
            st.plotly_chart(fig, use_container_width=True, key="histogram")
        
        # Growth projection
        st.subheader("📅 Growth Projection")
        
        # Simulate growth data
        days = list(range(1, 43))
        target_weight = 2.5  # kg per bird
        growth_curve = [0.05 + (target_weight - 0.05) * (1 - np.exp(-d/15)) for d in days]
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=days, y=growth_curve,
            mode='lines',
            name='Projected Weight',
            line=dict(color='#2E7D32', width=2)
        ))
        fig.add_hline(y=target_weight, line_dash="dash", line_color="red", annotation_text="Target: 2.5kg")
        fig.update_layout(
            title='Projected Bird Weight Over Time',
            xaxis_title='Day',
            yaxis_title='Weight (kg)',
            template='plotly_white'
        )
        st.plotly_chart(fig, use_container_width=True, key="growth_projection")
    
    with tab3:
        # Alerts view
        st.subheader("🚨 Anomaly Alerts")
        
        # Alert summary
        anomaly_count = df['is_anomaly'].sum()
        
        if anomaly_count == 0:
            st.success("✅ No anomalies detected in current session")
        else:
            st.warning(f"⚠️ {anomaly_count} anomaly event(s) detected")
        
        # Alert types
        st.markdown("### Alert Types")
        
        alert_types = [
            ("HIGH_CLUSTERING_PILING", "🔴 High Clustering/Piling", "Birds grouping together excessively - may indicate temperature or stress issues"),
            ("LOW_MOVEMENT_LETHARGY", "🟡 Low Movement/Lethargy", "Reduced activity - may indicate health issues"),
            ("HIGH_MOVEMENT_PANIC", "🟠 High Movement/Panic", "Excessive movement - may indicate predator or stress"),
            ("NO_BIRDS_DETECTED", "⚫ No Birds Detected", "Camera obstruction or flock movement out of frame")
        ]
        
        for alert_id, alert_name, description in alert_types:
            with st.expander(alert_name):
                st.write(description)
                st.write("**Recommended Actions:**")
                if "PILING" in alert_id:
                    st.write("- Check temperature controls")
                    st.write("- Verify ventilation system")
                    st.write("- Inspect for stressors")
                elif "LETHARGY" in alert_id:
                    st.write("- Check water availability")
                    st.write("- Inspect feed quality")
                    st.write("- Monitor for illness signs")
                elif "PANIC" in alert_id:
                    st.write("- Check for external disturbances")
                    st.write("- Inspect for predators")
                    st.write("- Verify lighting conditions")
        
        # Alert log
        st.markdown("### 📋 Recent Alert Log")
        
        # Demo alert log
        alert_log = pd.DataFrame({
            'timestamp': [datetime.now() - timedelta(minutes=i*5) for i in range(5)],
            'type': ['NORMAL', 'LOW_MOVEMENT', 'NORMAL', 'HIGH_CLUSTERING', 'NORMAL'],
            'score': [0.1, 0.7, 0.15, 0.85, 0.12],
            'bird_count': [48, 45, 50, 52, 49]
        })
        
        st.dataframe(
            alert_log,
            column_config={
                "timestamp": st.column_config.DatetimeColumn("Time"),
                "type": "Alert Type",
                "score": st.column_config.ProgressColumn("Severity", min_value=0, max_value=1),
                "bird_count": "Bird Count"
            },
            hide_index=True,
            use_container_width=True
        )
    
    # Footer
    st.divider()
    st.caption("FlockWatch AI - Production-grade poultry monitoring system")


if __name__ == "__main__":
    main()
