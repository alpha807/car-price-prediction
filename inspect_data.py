from pathlib import Path
import pandas as pd


# نحدد مكان المشروع تلقائيًا
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# مكان ملف البيانات
DATA_PATH = PROJECT_ROOT / "data" / "car data.csv"

# قراءة البيانات
df = pd.read_csv(DATA_PATH)

print("Shape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nData types:")
print(df.dtypes)

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicated rows:")
print(df.duplicated().sum())

print("\nFirst five rows:")
print(df.head())
