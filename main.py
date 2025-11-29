# [file name]: main.py
# [file content begin]
import streamlit as st
from data_loader import load_data
from model_registry import load_production_model_from_registry, get_model_type_from_registry
from dashboard import run_dashboard
from forecast_ui import run_forecast_app
from training import setup_mlflow_training
from monitoring import run_monitoring_app  # Add this import

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================
st.set_page_config(
    layout="wide", 
    page_title="Data Analysis & Forecast App", 
    page_icon="📊"
)

# Constants
DATA_PATH = 'Data.zip'

# MLflow Configuration
mlflow_db_uri = "sqlite:///mlflow.db"

# MLflow Setup
import mlflow
mlflow.set_tracking_uri(mlflow_db_uri)

# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

if __name__ == '__main__':
    # Initialize Session State
    defaults = {
        'forecast_data': None,
        'model_type': None,
        'real_time_predictions': [],
        'forecast_end_date': None,
        'forecast_periods': None
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    # Load resources
    train, min_date, max_date, sort_state, prophet_df = load_data()
    
    # Load production model from MLflow Registry
    model = load_production_model_from_registry()
    model_type = get_model_type_from_registry() if model else "unknown"

    # Sidebar Nav - UPDATED WITH MONITORING OPTION
    st.sidebar.title("Navigation")
    app_mode = st.sidebar.selectbox("Go to", 
        ["Dashboard", "Forecast Engine", "Monitoring", "MLflow Tracking"]  # Added Monitoring
    )

    if app_mode == "Dashboard":
        run_dashboard(train, min_date, max_date, sort_state)
    elif app_mode == "Forecast Engine":
        run_forecast_app(model, prophet_df, model_type)
    elif app_mode == "Monitoring":  # Added this condition
        run_monitoring_app()
    else:  # MLflow Tracking
        setup_mlflow_training()
# [file content end]