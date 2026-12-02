
import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error

# 1. 데이터 파일 불러오기
BASE_DIR = Path(__file__).resolve().parent.parent
df = pd.read_csv(BASE_DIR / "data" / "hour.csv")

# 2. 예측에 사용할 정보 선택
features = [
    "season", "yr", "mnth", "hr",
    "holiday", "weekday", "workingday",
    "weathersit", "temp", "atemp",
    "hum", "windspeed"
]

X = df[features]
y = df["cnt"]

# 3. 공부할 데이터와 시험할 데이터 나누기
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. 세 가지 예측 방법 준비
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=100, random_state=42
    ),
    "Gradient Boosting": GradientBoostingRegressor(
        random_state=42
    )
}

# 5. 세 가지 방법 비교하기
best_model = None
best_score = -float("inf")
best_name = ""

for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    score = r2_score(y_test, predictions)
    error = mean_absolute_error(y_test, predictions)

    print("\n모델:", name)
    print("R2 점수:", round(score, 4))
    print("평균 예측 오차:", round(error, 2), "대")

    if score > best_score:
        best_score = score
        best_model = model
        best_name = name

# 6. 가장 좋은 모델 저장하기
save_dir = BASE_DIR / "models"
save_dir.mkdir(exist_ok=True)

joblib.dump(
    {"model": best_model, "features": features},
    save_dir / "bike_model.joblib"
)

print("\n최종 선택 모델:", best_name)
print("최종 R2 점수:", round(best_score, 4))
print("모델 저장 완료!")
