from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from ml.clustering import CustomerClusterEngine

app = FastAPI(title="Customer Clustering API", version="1.0.0")

engine: CustomerClusterEngine = None


def set_engine(e: CustomerClusterEngine):
    global engine
    engine = e


class CustomerData(BaseModel):
    AnnualSpending: float = Field(..., ge=0, description="年消费额")
    Frequency: float = Field(..., ge=0, description="购买频次")
    Recency: float = Field(..., ge=0, description="最近购买天数")


class PredictionResponse(BaseModel):
    cluster: int
    cluster_label: str
    distance_to_center: float
    nearest_center_original_scale: dict


class HealthResponse(BaseModel):
    status: str
    n_clusters: int


@app.get("/api/health", response_model=HealthResponse)
def health_check():
    if engine is None or engine.kmeans is None:
        raise HTTPException(status_code=503, detail="Model not ready")
    return HealthResponse(
        status="ok",
        n_clusters=engine.n_clusters,
    )


@app.post("/api/predict", response_model=PredictionResponse)
def predict(customer: CustomerData):
    if engine is None or engine.kmeans is None:
        raise HTTPException(status_code=503, detail="Model not trained yet")
    try:
        result = engine.predict(customer.model_dump())
        return PredictionResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/clusters")
def get_clusters():
    if engine is None or engine.kmeans is None:
        raise HTTPException(status_code=503, detail="Model not trained yet")
    return {"clusters": engine.get_cluster_centers(original_scale=True)}