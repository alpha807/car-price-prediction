Car Price Prediction — VS Code / Streamlit / Docker

This project migrates the Colab notebook into a reproducible application. The model predicts a used-car selling price in lakh using the Car Dekho dataset.

Project structure

•
data/car_data.csv: dataset used for training.

•
src/train.py: cleans data, builds a single preprocessing + model Pipeline, evaluates Linear Regression and LassoCV, and saves the best model.

•
models/car_price_model.joblib: serialized production model.

•
app/streamlit_app.py: Streamlit user interface.

•
reports/metrics.json: latest evaluation metrics.

•
Dockerfile: container image for deployment.

Run locally in VS Code

Open this folder in VS Code, then in PowerShell:

Plain Text


py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python src/train.py
streamlit run app/streamlit_app.py



Open http://localhost:8501.

Run with Docker

Plain Text


docker build -t car-price-app .
docker run --rm -p 8501:8501 car-price-app



Open http://localhost:8501.

Important migration fix

The notebook manually encoded and scaled train/test data in separate cells. Here, preprocessing is inside the same scikit-learn Pipeline as the model. This prevents the Streamlit app from using a different feature order or scaling logic than training.

Next AWS path

For a first deployment, push this repository to GitHub, build the image, publish it to Amazon ECR, then run it on AWS App Runner or ECS Fargate. Do not put AWS keys inside the repository; use IAM roles or environment variables/secrets in the AWS service.



