import matplotlib
matplotlib.use('Agg')  # ⭐ IMPORTANT FIX
import matplotlib.pyplot as plt

import pandas as pd
import os
import joblib



from django.shortcuts import render, HttpResponse, redirect
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.decorators import login_required

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# ⭐ NEW IMPORTS (IMPORTANT FIX)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
# ---------------- LOGIN PAGE ----------------

def admin_login(request):

    if request.method == "POST":

        username = request.POST["username"]
        password = request.POST["password"]

        user = authenticate(request, username=username, password=password)

        if user is not None:
            login(request, user)
            return redirect('dashboard')

        return render(
            request,
            "predictor/login.html",
            {"error": "Invalid Username or Password"}
        )

    return render(request, "predictor/login.html")


# ---------------- LOGOUT ----------------

def admin_logout(request):
    logout(request)
    return redirect('login')


# ---------------- PROTECTED PAGES ----------------

@login_required(login_url='/login/')
def home(request):
    return render(request, "predictor/home.html")


@login_required(login_url='/login/')
def about(request):
    return HttpResponse("<h1>About Page</h1>")


@login_required(login_url='/login/')
def preprocessing(request):
    try:
        df = pd.read_csv("student-scores.csv")

        drop_cols = ["id", "email", "first_name", "last_name"]

        for col in drop_cols:
            if col in df.columns:
                df.drop(col, axis=1, inplace=True)

        for col in df.columns:
            if df[col].dtype == "object":
                df[col] = df[col].astype("category").cat.codes

        df.to_csv("clean_data.csv", index=False)

        return HttpResponse("<h1>Preprocessing Completed Successfully!</h1>")

    except Exception as e:
        return HttpResponse(f"<h1>Error: {e}</h1>")



def train_models(df):

    target = "part_time_job"

    df = df.dropna(subset=[target])

    drop_cols = ["id", "first_name", "last_name", "email"]

    for col in drop_cols:
        if col in df.columns:
            df.drop(col, axis=1, inplace=True)

    X = df.drop(target, axis=1)
    y = df[target]

    for col in X.columns:
        if X[col].dtype == "object":
            X[col] = X[col].fillna(X[col].mode()[0])
        else:
            X[col] = X[col].fillna(X[col].mean())

    num_cols = X.select_dtypes(include=["int64", "float64"]).columns
    cat_cols = X.select_dtypes(include=["object", "category"]).columns

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_transformer, num_cols),
        ("cat", categorical_transformer, cat_cols)
    ])

    models = {
        "Decision Tree": DecisionTreeClassifier(),
        "Random Forest": RandomForestClassifier(),
        "KNN": KNeighborsClassifier(),
        "Naive Bayes": GaussianNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000)
    }

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42
    )

    results = {}
    all_models = {}   # ⭐ NEW

    best_model = None
    best_name = None
    best_acc = 0

    for name, model in models.items():

        pipe = Pipeline([
            ("preprocess", preprocessor),
            ("model", model)
        ])

        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)

        acc = accuracy_score(y_test, preds) * 100
        results[name] = round(acc, 2)

        all_models[name] = pipe   # ⭐ STORE EACH MODEL

        if acc > best_acc:
            best_acc = acc
            best_model = pipe
            best_name = name

    joblib.dump(best_model, "best_model.pkl")
    joblib.dump(results, "model_scores.pkl")
    joblib.dump(all_models, "all_models.pkl")   # ⭐ IMPORTANT

    return best_model, best_name, results

@login_required(login_url='/login/')
def model_creation(request):
    return HttpResponse("<h1>Models Already Saved During Training!</h1>")


@login_required(login_url='/login/')
def prediction(request):

    gender_options = joblib.load("gender_options.pkl") if os.path.exists("gender_options.pkl") else []
    activity_options = joblib.load("activity_options.pkl") if os.path.exists("activity_options.pkl") else []
    career_options = joblib.load("career_options.pkl") if os.path.exists("career_options.pkl") else []

    if request.method == "POST":
        try:

            all_models = joblib.load("all_models.pkl")   # ⭐ LOAD ALL MODELS

            input_data = pd.DataFrame([{
                "gender": request.POST["gender"],
                "absence_days": int(request.POST["absence_days"]),
                "extracurricular_activities": request.POST["extracurricular_activities"],
                "weekly_self_study_hours": int(request.POST["weekly_self_study_hours"]),
                "career_aspiration": request.POST["career_aspiration"],
                "math_score": int(request.POST["math_score"]),
                "history_score": int(request.POST["history_score"]),
                "physics_score": int(request.POST["physics_score"]),
                "chemistry_score": int(request.POST["chemistry_score"]),
                "biology_score": int(request.POST["biology_score"]),
                "english_score": int(request.POST["english_score"]),
                "geography_score": int(request.POST["geography_score"])
            }])

            results = {}   # ⭐ STORE ALL MODEL OUTPUTS

            for name, model in all_models.items():
                pred = model.predict(input_data)[0]

                if pred == 1:
                    results[name] = "HAS Part-Time Job"
                else:
                    results[name] = "NO Part-Time Job"

            return render(request, "predictor/index.html", {
                "results": results,
                "gender_options": gender_options,
                "activity_options": activity_options,
                "career_options": career_options
            })

        except Exception as e:
            return render(request, "predictor/index.html", {
                "error": str(e),
                "gender_options": gender_options,
                "activity_options": activity_options,
                "career_options": career_options
            })

    return render(request, "predictor/index.html", {
        "gender_options": gender_options,
        "activity_options": activity_options,
        "career_options": career_options
    })

@login_required(login_url='/login/')
def upload_csv(request):

    if request.method == "POST":
        try:
            csv_file = request.FILES["csv_file"]
            df = pd.read_csv(csv_file)

            # -------------------------
            # Dropdown options
            # -------------------------
            if "gender" in df.columns:
                joblib.dump(df["gender"].dropna().unique().tolist(), "gender_options.pkl")

            if "extracurricular_activities" in df.columns:
                joblib.dump(df["extracurricular_activities"].dropna().unique().tolist(), "activity_options.pkl")

            if "career_aspiration" in df.columns:
                joblib.dump(df["career_aspiration"].dropna().unique().tolist(), "career_options.pkl")

            # -------------------------
            # Empty check
            # -------------------------
            if df.empty:
                return render(request, "predictor/upload_csv.html", {
                    "error": "Uploaded CSV file is empty."
                })

            # -------------------------
            # Required columns check
            # -------------------------
            required_columns = [
                "gender",
                "absence_days",
                "extracurricular_activities",
                "weekly_self_study_hours",
                "career_aspiration",
                "math_score",
                "history_score",
                "physics_score",
                "chemistry_score",
                "biology_score",
                "english_score",
                "geography_score",
                "part_time_job"
            ]

            missing_columns = [col for col in required_columns if col not in df.columns]

            if missing_columns:
                return render(request, "predictor/upload_csv.html", {
                    "error": f"Missing Columns: {missing_columns}"
                })

            # -------------------------
            # Save dataset
            # -------------------------
            df.to_csv("clean_data.csv", index=False)

            # -------------------------
            # TRAIN MODEL
            # -------------------------
            best_model, best_name, results = train_models(df)

            # -------------------------
            # VISUALIZATION
            # -------------------------

            # 1. Pie chart
            plt.figure()
            df["part_time_job"].value_counts().plot(
                kind="pie",
                autopct="%1.1f%%",
                startangle=90
            )
            plt.title("Part Time Job Percentage")
            plt.ylabel("")
            plt.savefig("static/job_pie.png")
            plt.close()

            # 2. Gender bar
            plt.figure()
            df["gender"].value_counts().plot(kind="bar")
            plt.title("Gender Distribution")
            plt.savefig("static/gender_bar.png")
            plt.close()

            # 3. Subject scores
            marks_cols = [
                "math_score", "history_score", "physics_score",
                "chemistry_score", "biology_score",
                "english_score", "geography_score"
            ]

            plt.figure()
            df[marks_cols].mean().plot(kind="bar")
            plt.title("Average Subject Scores")
            plt.xticks(rotation=45)
            plt.savefig("static/subject_scores.png")
            plt.close()

            # 4. Scatter plot
            df["total_marks"] = df[marks_cols].sum(axis=1)

            plt.figure()
            plt.scatter(df["weekly_self_study_hours"], df["total_marks"])
            plt.title("Study Hours vs Total Marks")
            plt.xlabel("Study Hours")
            plt.ylabel("Total Marks")
            plt.savefig("static/study_vs_marks.png")
            plt.close()

            # -------------------------
            # IMPORTANT FIX: SEND GRAPH NAMES
            # -------------------------
            graphs = [
                "job_pie.png",
                "gender_bar.png",
                "subject_scores.png",
                "study_vs_marks.png"
            ]

            return render(request, "predictor/upload_csv.html", {
                "success": "Training Completed Successfully!",
                "accuracies": results,
                "best_model": best_name,
                "graphs": graphs
            })

        except Exception as e:
            return render(request, "predictor/upload_csv.html", {
                "error": str(e)
            })

    return render(request, "predictor/upload_csv.html")

@login_required(login_url='/login/')
def dashboard(request):
    return render(request, "predictor/dashboard.html")


@login_required(login_url='/login/')
def profile(request):
    return render(request, "predictor/profile.html")