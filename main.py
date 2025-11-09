from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from pymongo import MongoClient
import pandas as pd, joblib, os
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from dotenv import load_dotenv

load_dotenv()
MONGO_URI=os.getenv("MONGO_URI")
DB_NAME=os.getenv("DB_NAME")
COLLECTION_NAME=os.getenv("COLLECTION_NAME")

app=FastAPI()
MODEL_FILE="canteen_item_model.pkl"
CAT_ENCODER_FILE="category_encoder.pkl"
ITEM_ENCODER_FILE="item_encoder.pkl"
SCALER_FILE="scaler.pkl"
DATASET_FILE="canteen_highcorr_dataset_with_date_time.csv"

client=MongoClient(MONGO_URI)
db=client[DB_NAME]
collection=db[COLLECTION_NAME]

model=cat_encoder=item_encoder=scaler=df_cache=None

class PredictIn(BaseModel):
    Category:str
    Group_Size:int
    Rating:float
    Avg_Spend:float
    Delivery_Time:float

def fetch_data():
    docs=list(collection.find({},{"_id":0}))
    if not docs:
        return pd.DataFrame()
    df=pd.DataFrame(docs)
    cols=["Category","Item_Name","Rating","Avg_Spend","Delivery_Time","Group_Size"]
    if not all(c in df.columns for c in cols):
        return pd.DataFrame()
    return df.dropna(subset=cols)

def train_model():
    global model,cat_encoder,item_encoder,scaler,df_cache
    df=fetch_data()
    if df.empty:
        return False
    cat_encoder=LabelEncoder()
    item_encoder=LabelEncoder()
    df["category_encoded"]=cat_encoder.fit_transform(df["Category"])
    df["item_encoded"]=item_encoder.fit_transform(df["Item_Name"])
    X=df[["category_encoded","Group_Size","Rating","Avg_Spend","Delivery_Time"]]
    y=df["item_encoded"]
    scaler=StandardScaler()
    X_scaled=scaler.fit_transform(X)
    model=RandomForestClassifier(n_estimators=300,random_state=42)
    model.fit(X_scaled,y)
    joblib.dump(model,MODEL_FILE)
    joblib.dump(cat_encoder,CAT_ENCODER_FILE)
    joblib.dump(item_encoder,ITEM_ENCODER_FILE)
    joblib.dump(scaler,SCALER_FILE)
    df_cache=df
    return True

@app.on_event("startup")
def startup_event():
    global model,cat_encoder,item_encoder,scaler,df_cache
    if all(os.path.exists(f) for f in [MODEL_FILE,CAT_ENCODER_FILE,ITEM_ENCODER_FILE,SCALER_FILE]):
        model=joblib.load(MODEL_FILE)
        cat_encoder=joblib.load(CAT_ENCODER_FILE)
        item_encoder=joblib.load(ITEM_ENCODER_FILE)
        scaler=joblib.load(SCALER_FILE)
        df_cache=pd.read_csv(DATASET_FILE) if os.path.exists(DATASET_FILE) else pd.DataFrame()
    else:
        train_model()

@app.post("/predict")
def predict(data:PredictIn):
    if model is None or cat_encoder is None or item_encoder is None or scaler is None:
        raise HTTPException(status_code=500,detail="Model not loaded")
    df=df_cache
    if df is None or df.empty:
        raise HTTPException(status_code=404,detail="Dataset empty or missing")
    if data.Category not in cat_encoder.classes_:
        raise HTTPException(status_code=400,detail=f"Unknown category {data.Category}")
    cat_encoded=cat_encoder.transform([data.Category])[0]
    X=pd.DataFrame([{"category_encoded":cat_encoded,"Group_Size":data.Group_Size,"Rating":data.Rating,"Avg_Spend":data.Avg_Spend,"Delivery_Time":data.Delivery_Time}])
    X_scaled=scaler.transform(X)
    probs=model.predict_proba(X_scaled)[0]
    items=item_encoder.inverse_transform(range(len(probs)))
    df_prob=pd.DataFrame({"Item_Name":items,"prob":probs})
    category_items=df[df["Category"]==data.Category]["Item_Name"].unique()
    df_prob=df_prob[df_prob["Item_Name"].isin(category_items)]
    if df_prob.empty:
        raise HTTPException(status_code=404,detail="No items for this category")
    top_items=df_prob.sort_values("prob",ascending=False).head(10)
    return {"Category":data.Category,"Top_Items":top_items.to_dict(orient="records")}

@app.get("/health")
def health():
    return {"status":"ok","model_loaded":model is not None}
