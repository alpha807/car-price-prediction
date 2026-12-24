from pathlib import Path
import json
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, LassoCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# مكان المشروع الرئيسي
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# مسارات الملفات
DATA_PATH = PROJECT_ROOT / "data" / "car data.csv"
MODEL_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

MODEL_PATH = MODEL_DIR / "car_price_model.joblib"
METRICS_PATH = REPORTS_DIR / "metrics.json"


# أسماء الأعمدة
TARGET_COLUMN = "Selling_Price"

NUMERIC_COLUMNS = [
    "Year",
    "Present_Price",
    "Kms_Driven",
    "Owner",
]

CATEGORICAL_COLUMNS = [
    "Fuel_Type",
    "Seller_Type",
    "Transmission",
]

FEATURE_COLUMNS = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS


def build_pipeline(model):
    """
    يبني Pipeline تجمع معالجة البيانات مع الموديل.
    """

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                StandardScaler(),
                NUMERIC_COLUMNS,
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_COLUMNS,
            ),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessing", preprocessor),
            ("model", model),
        ]
    )

    return pipeline


def evaluate_model(model, x_test, y_test):
    """
    يحسب مقاييس تقييم الموديل.
    """

    predictions = model.predict(x_test)

    return {
        "mae": float(mean_absolute_error(y_test, predictions)),
        "rmse": float(mean_squared_error(y_test, predictions) ** 0.5),
        "r2": float(r2_score(y_test, predictions)),
    }


def main():
    # التأكد من وجود البيانات
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    # قراءة البيانات
    df = pd.read_csv(DATA_PATH)

    # حذف التكرارات والقيم الناقصة
    df = df.drop_duplicates()
    df = df.dropna(subset=FEATURE_COLUMNS + [TARGET_COLUMN])

    # فصل المدخلات عن القيمة المطلوبة
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    # تقسيم البيانات إلى تدريب واختبار
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=42,
    )

    # الموديلات التي سنقارن بينها
    models = {
        "linear_regression": build_pipeline(LinearRegression()),
        "lasso": build_pipeline(
            LassoCV(
                alphas=[
                    0.001,
                    0.01,
                    0.1,
                    0.5,
                    1,
                    5,
                    10,
                    100,
                ],
                cv=5,
                max_iter=10000,
            )
        ),
    }

    results = {}
    trained_models = {}

    # تدريب وتقييم كل موديل
    for model_name, model in models.items():
        print(f"Training {model_name}...")

        model.fit(X_train, y_train)

        metrics = evaluate_model(
            model,
            X_test,
            y_test,
        )

        results[model_name] = metrics
        trained_models[model_name] = model

        print(metrics)

    # اختيار الموديل صاحب أعلى R2
    best_model_name = max(
        results,
        key=lambda name: results[name]["r2"],
    )

    best_model = trained_models[best_model_name]

    # إنشاء المجلدات إذا لم تكن موجودة
    MODEL_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)

    # حفظ الموديل
    joblib.dump(best_model, MODEL_PATH)

    # حفظ النتائج
    report = {
        "best_model": best_model_name,
        "rows_used": len(df),
        "metrics": results,
    }

    METRICS_PATH.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    print()
    print(f"Best model: {best_model_name}")
    print(f"Model saved to: {MODEL_PATH}")
    print(f"Metrics saved to: {METRICS_PATH}")


if __name__ == "__main__":
    main()
