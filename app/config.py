import os

class Settings:
    PROJECT_NAME: str = "Kicker IQ Anomaly Detection API"
    VERSION: str = "3.0.0"
    API_PREFIX: str = "/api"
    
    # Model configuration paths
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    MODELS_DIR = os.path.join(BASE_DIR, "model", "models")
    METADATA_PATH = os.path.join(MODELS_DIR, "metadata.json")
    
settings = Settings()
