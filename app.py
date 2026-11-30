from fastapi import FastAPI, HTTPException
import pandas as pd, joblib, uvicorn

app = FastAPI(title="Student Risk Predictor")
model = joblib.load("model.pkl")

@app.get("/")
def home():
    return {"status": "ok"}

@app.post("/predict")
def predict(data: dict):
    try:
        df = pd.DataFrame([data])[model.feature_names_in_].astype(float)
        return {"prediction": model.predict(df)[0]}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000)