from pydantic import BaseModel, Field, field_validator
from datetime import datetime
from typing import Dict, Any

class PredictRequest(BaseModel):
    athlete_id: int = Field(..., description="ID of the athlete being evaluated")
    start_date: datetime = Field(
        default_factory=datetime.utcnow, 
        alias="Start Date", 
        description="Timestamp of the session"
    )
    features: Dict[str, float] = Field(
        ..., 
        description="Dictionary containing the 9 raw performance features"
    )

    @field_validator("features")
    @classmethod
    def validate_perf_features(cls, v: Dict[str, float]) -> Dict[str, float]:
        required = [
            'Distance (m)', 
            'High Intensity Running (m)',
            'No. of High Intensity Events', 
            'Sprint Distance (m)',
            'No. of Sprints', 
            'Top Speed (kph)', 
            'Avg Speed (kph)',
            'Accelerations', 
            'Decelerations'
        ]
        missing = [f for f in required if f not in v]
        if missing:
            raise ValueError(f"Missing required performance features: {missing}")
        return v

    model_config = {
        "populate_by_name": True,
        "json_schema_extra": {
            "example": {
                "athlete_id": 2432114111,
                "Start Date": "2026-06-09T15:12:46",
                "features": {
                    "Distance (m)": 8500.0,
                    "High Intensity Running (m)": 450.0,
                    "No. of High Intensity Events": 25.0,
                    "Sprint Distance (m)": 150.0,
                    "No. of Sprints": 10.0,
                    "Top Speed (kph)": 28.5,
                    "Avg Speed (kph)": 6.8,
                    "Accelerations": 45.0,
                    "Decelerations": 40.0
                }
            }
        }
    }

class PredictResponse(BaseModel):
    athlete_id: int = Field(..., description="ID of the athlete")
    is_anomaly: bool = Field(..., description="Whether the session is atypical")
    anomaly_score: float = Field(..., description="Calculated raw anomaly score")
    atypical_direction: str = Field(..., description="Direction of anomaly (Acima do padrão, Abaixo do padrão, or Normal)")
    anomaly_label: str = Field(..., description="Textual label describing the status")
