import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from predict import predict_data

app = FastAPI()


class IrisData(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float


class IrisResponse(BaseModel):
    prediction: int


@app.get("/")
async def health_check():
    return {"status": "healthy"}


@app.post("/predict", response_model=IrisResponse)
async def predict(data: IrisData):
    """
    Predict Iris species from flower measurements.
    Returns 0 (Setosa), 1 (Versicolor), or 2 (Virginica).
    """
    try:
        features = np.array([[
            data.sepal_length,
            data.sepal_width,
            data.petal_length,
            data.petal_width
        ]])
        prediction = predict_data(features)
        return IrisResponse(prediction=int(prediction[0]))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
