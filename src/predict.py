from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "outputs" / "models" / "medibuddy_model.joblib"

def predict_charge(age, sex, bmi, children, smoker, region):
    if not MODEL.exists():
        raise FileNotFoundError("Model not found. Run: python src/model_training.py")
    model = joblib.load(MODEL)
    row = pd.DataFrame([{
        "age": age, "sex": sex.lower(), "bmi": bmi,
        "children": children, "smoker": smoker.lower(), "region": region.lower()
    }])
    return float(model.predict(row)[0])

if __name__ == "__main__":
    print("MediBuddy Insurance Charge Predictor")
    age = int(input("Age: "))
    sex = input("Sex (female/male): ")
    bmi = float(input("BMI: "))
    children = int(input("Number of children/dependents: "))
    smoker = input("Smoker (yes/no): ")
    region = input("Region (northeast/northwest/southeast/southwest): ")
    estimate = predict_charge(age, sex, bmi, children, smoker, region)
    print(f"Estimated charge: {estimate:,.2f} (dataset target units)")
    print("This is an educational model estimate, not an insurance quote.")
