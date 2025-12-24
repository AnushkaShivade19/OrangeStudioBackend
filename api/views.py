import os
import kagglehub
import pandas as pd
import numpy as np
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status

# Machine Learning & Evaluation Imports
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score, r2_score, mean_absolute_error, 
    mean_absolute_percentage_error, precision_score, recall_score, f1_score
)

# --- REQUIREMENT 1 UTILITIES: Metadata & Statistics ---

def get_df_metadata(df):
    """
    Requirement 1: Generates df.info() and df.describe() equivalent data structures.
    """
    # Simulate df.info()
    info_metadata = []
    for col in df.columns:
        info_metadata.append({
            "column": col,
            "dtype": str(df[col].dtype),
            "non_null": int(df[col].count()),
            "null_count": int(df[col].isnull().sum())
        })
    
    # Simulate df.describe() - Numerical columns only
    numerical_df = df.select_dtypes(include=[np.number])
    describe_metadata = []
    if not numerical_df.empty:
        stats = numerical_df.describe().transpose().reset_index()
        describe_metadata = stats.to_dict(orient='records')
        
    return {"info": info_metadata, "describe": describe_metadata}

def format_response_data(df, file_name):
    """Packages data for the frontend with JSON-safe handling."""
    # Handle Infinity/NaN for JSON compatibility
    df_clean = df.replace([np.inf, -np.inf], np.nan).fillna('')
    meta = get_df_metadata(df)
    
    return {
        "fileName": file_name,
        "rows": len(df),
        "columns": len(df.columns),
        "columnNames": list(df.columns),
        "preview": df_clean.head(10).to_dict(orient='records'),
        "info": meta["info"],
        "describe": meta["describe"],
        "fullData": df_clean.to_dict(orient='records'),
        "numericalColumns": list(df.select_dtypes(include=[np.number]).columns)
    }

# --- 1. DATA INGESTION ENDPOINTS ---

class FileUploadView(APIView):
    """Method A: Local upload (CSV/Excel)"""
    def post(self, request):
        file = request.FILES.get('file')
        if not file:
            return Response({"error": "No file uploaded"}, status=400)
        try:
            if file.name.endswith('.csv'):
                df = pd.read_csv(file)
            elif file.name.endswith(('.xls', '.xlsx')):
                df = pd.read_excel(file)
            else:
                return Response({"error": "Unsupported format. Use CSV or Excel."}, status=400)
            
            return Response(format_response_data(df, file.name), status=200)
        except Exception as e:
            return Response({"error": f"Upload failed: {str(e)}"}, status=400)

class KaggleFetchView(APIView):
    """Method B: Direct Kaggle fetch via slug"""
    def post(self, request):
        slug = request.data.get('slug')
        if not slug:
            return Response({"error": "Please provide a Kaggle slug (user/dataset)"}, status=400)
        try:
            path = kagglehub.dataset_download(slug)
            csv_files = [f for f in os.listdir(path) if f.endswith('.csv')]
            if not csv_files:
                return Response({"error": "No CSV file found in dataset"}, status=404)
            
            df = pd.read_csv(os.path.join(path, csv_files[0]))
            return Response(format_response_data(df, csv_files[0]), status=200)
        except Exception as e:
            return Response({"error": f"Kaggle download failed: {str(e)}"}, status=400)

# --- 2. PREPROCESSING ENDPOINT ---

class PreprocessView(APIView):
    """Requirement 2: Preprocessing logic (Missing values, Encoding, Scaling)"""
    def post(self, request):
        data = request.data.get('data')
        method = request.data.get('method') # 'drop_na', 'impute_mean', 'label_encode', 'standardize', 'normalize'
        
        if not data: return Response({"error": "No data received"}, status=400)

        try:
            df = pd.DataFrame(data)
            
            # Category A: Missing Value Handling
            if method == 'drop_na':
                df = df.dropna()
            elif method == 'impute_mean':
                num_cols = df.select_dtypes(include=[np.number]).columns
                if len(num_cols) > 0:
                    df[num_cols] = SimpleImputer(strategy='mean').fit_transform(df[num_cols])
            
            # Category B: Encoding
            elif method == 'label_encode':
                cat_cols = df.select_dtypes(exclude=[np.number]).columns
                le = LabelEncoder()
                for col in cat_cols:
                    df[col] = le.fit_transform(df[col].astype(str))

            # Category C: Scaling
            elif method in ['standardize', 'normalize']:
                num_cols = df.select_dtypes(include=[np.number]).columns
                if not num_cols.empty:
                    scaler = StandardScaler() if method == 'standardize' else MinMaxScaler()
                    df[num_cols] = scaler.fit_transform(df[num_cols])
                else:
                    return Response({"error": "No numeric columns found for scaling"}, status=400)

            return Response(format_response_data(df, "processed_dataset.csv"), status=200)
        except Exception as e:
            return Response({"error": f"Preprocessing failed: {str(e)}"}, status=400)

# --- 3. DATA SPLITTING ENDPOINT ---

class TrainTestSplitView(APIView):
    """Requirement 3: Split Logic and Summary Counts"""
    def post(self, request):
        data = request.data.get('data')
        test_size = float(request.data.get('test_size', 0.2))
        
        try:
            df = pd.DataFrame(data)
            train, test = train_test_split(df, test_size=test_size, random_state=42)
            
            return Response({
                "train_rows": len(train),
                "test_rows": len(test),
                "total_rows": len(df),
                "train_data": train.to_dict(orient='records'),
                "test_data": test.to_dict(orient='records')
            }, status=200)
        except Exception as e:
            return Response({"error": f"Splitting failed: {str(e)}"}, status=400)

# --- 4 & 5. MODEL TRAINING & RESULTS DASHBOARD ---

class ModelTrainView(APIView):
    """Requirement 4 & 5: Training and Evaluation Dashboard"""
    def post(self, request):
        try:
            # Parse Payload
            train_df = pd.DataFrame(request.data.get('train_data'))
            test_df = pd.DataFrame(request.data.get('test_data'))
            target = request.data.get('target')
            task_type = request.data.get('task_type') # 'classification' or 'regression'
            model_type = request.data.get('model_type')

            # --- AUTO-ENCODER SAFETY LAYER ---
            # Prevents "could not convert string to float" errors automatically
            le = LabelEncoder()
            for d in [train_df, test_df]:
                for col in d.columns:
                    if d[col].dtype == 'object':
                        d[col] = le.fit_transform(d[col].astype(str))

            # Features (X) and Target (y)
            X_train, y_train = train_df.drop(columns=[target]), train_df[target]
            X_test, y_test = test_df.drop(columns=[target]), test_df[target]

            # Model Mapping (Requirement 4)
            models = {
                "logistic_regression": LogisticRegression(max_iter=1000),
                "linear_regression": LinearRegression(),
                "decision_tree": DecisionTreeClassifier() if task_type == 'classification' else DecisionTreeRegressor(),
                "random_forest": RandomForestClassifier() if task_type == 'classification' else RandomForestRegressor(),
            }

            model = models.get(model_type, LogisticRegression())
            model.fit(X_train, y_train)
            predictions = model.predict(X_test)

            # --- EVALUATION LOGIC (Requirement 5: Multi-Metric & Visualization) ---
            results_dashboard = {}
            main_score = 0

            if task_type == 'classification':
                main_score = accuracy_score(y_test, predictions)
                results_dashboard = {
                    "Accuracy": f"{main_score:.2%}",
                    "Precision": f"{precision_score(y_test, predictions, average='weighted', zero_division=0):.2f}",
                    "Recall": f"{recall_score(y_test, predictions, average='weighted', zero_division=0):.2f}",
                    "F1 Score": f"{f1_score(y_test, predictions, average='weighted', zero_division=0):.2f}"
                }
            else: # Regression
                main_score = r2_score(y_test, predictions)
                results_dashboard = {
                    "R2 Score": f"{main_score:.4f}",
                    "MAE": f"{mean_absolute_error(y_test, predictions):.2f}",
                    "MAPE": f"{mean_absolute_percentage_error(y_test, predictions):.2%}"
                }

            # Meaningful Visualization Data: Actual vs Predicted Scatter Points
            scatter_data = [{"x": float(a), "y": float(p)} for a, p in zip(y_test[:60], predictions[:60])]

            return Response({
                "execution_status": "Succeeded", # Req 5: Status
                "model_name": model_type.replace('_', ' ').title(),
                "performance": results_dashboard, # Req 5: Metrics
                "scatter_data": scatter_data,     # Req 5: Visualization
                "score": float(main_score)
            }, status=200)

        except Exception as e:
            return Response({"error": f"Execution Failed: {str(e)}"}, status=400)