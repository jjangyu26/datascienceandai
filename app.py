
import pandas as pd
import joblib
from pathlib import Path

# 1. 저장된 예측 모델 불러오기
BASE_DIR = Path(__file__).resolve().parent.parent

saved_data = joblib.load(
    BASE_DIR / "models" / "bike_model.joblib"
)

model = saved_data["model"]
features = saved_data["features"]


# 2. 사용자에게 숫자 입력받기
def get_int(message, minimum, maximum):
    while True:
        try:
            value = int(input(message))
            if minimum <= value <= maximum:
                return value
            print(f"{minimum}부터 {maximum} 사이의 숫자를 입력해 주세요.")
        except ValueError:
            print("숫자로 입력해 주세요.")


def get_float(message, minimum, maximum):
    while True:
        try:
            value = float(input(message))
            if minimum <= value <= maximum:
                return value
            print(f"{minimum}부터 {maximum} 사이의 숫자를 입력해 주세요.")
        except ValueError:
            print("숫자로 입력해 주세요.")


# 3. 예측에 필요한 정보 입력받기
def get_conditions(include_hour=True, include_weather=True):

    print("\n[예측 조건 입력]")

    season = get_int("계절 (1:봄 2:여름 3:가을 4:겨울): ", 1, 4)
    year = get_int("연도 (2011 또는 2012): ", 2011, 2012) - 2011
    month = get_int("월 (1~12): ", 1, 12)

    if include_hour:
        hour = get_int("시간 (0~23): ", 0, 23)
    else:
        hour = 17

    holiday = get_int("공휴일 여부 (0:아니오 1:예): ", 0, 1)
    weekday = get_int("요일 (0:일요일 ~ 6:토요일): ", 0, 6)
    workingday = get_int("근무일 여부 (0:아니오 1:예): ", 0, 1)

    if include_weather:
        weathersit = get_int(
            "날씨 (1:맑음 2:안개 3:약한 비/눈 4:심한 악천후): ",
            1, 4
        )
    else:
        weathersit = 1

    temp = get_float("기온 (섭씨): ", -10, 40) / 41
    atemp = get_float("체감온도 (섭씨): ", -10, 50) / 50
    hum = get_float("습도 (0~100%): ", 0, 100) / 100
    windspeed = get_float("풍속 (km/h): ", 0, 67) / 67

    return {
        "season": season,
        "yr": year,
        "mnth": month,
        "hr": hour,
        "holiday": holiday,
        "weekday": weekday,
        "workingday": workingday,
        "weathersit": weathersit,
        "temp": temp,
        "atemp": atemp,
        "hum": hum,
        "windspeed": windspeed
    }


# 4. 입력한 조건으로 대여량 예측
def predict_count(conditions):
    data = pd.DataFrame([conditions])[features]
    result = model.predict(data)[0]
    return max(0, round(result))


# 기능 A: 자전거 대여량 예측
def feature_a():
    print("\n===== 자전거 대여량 예측 =====")

    conditions = get_conditions()
    result = predict_count(conditions)

    print("\n예측 결과")
    print(f"예상 자전거 대여량: 약 {result}대")


# 기능 B: 시간대별 대여량 비교
def feature_b():
    print("\n===== 시간대별 대여량 비교 =====")

    conditions = get_conditions(include_hour=False)

    results = []

    for hour in range(24):
        conditions["hr"] = hour
        count = predict_count(conditions)
        results.append((hour, count))

    results.sort(key=lambda x: x[1], reverse=True)

    print("\n시간대별 예상 대여량")

    for hour, count in sorted(results):
        print(f"{hour:02d}시: {count}대")

    print("\n대여량이 가장 많은 시간 TOP 3")

    for hour, count in results[:3]:
        print(f"{hour:02d}시: {count}대")


# 기능 C: 날씨별 대여량 비교
def feature_c():
    print("\n===== 날씨별 대여량 비교 =====")

    conditions = get_conditions(include_weather=False)

    weather_names = {
        1: "맑음",
        2: "안개 및 흐림",
        3: "약한 비 또는 눈",
        4: "심한 악천후"
    }

    results = []

    for weather in range(1, 5):
        conditions["weathersit"] = weather
        count = predict_count(conditions)
        results.append((weather, count))

    results.sort(key=lambda x: x[1], reverse=True)

    print("\n날씨별 예상 대여량")

    for weather, count in results:
        print(f"{weather_names[weather]}: {count}대")

    print(f"\n대여량이 가장 많은 날씨: {weather_names[results[0][0]]}")


# 5. 프로그램 실행
def main():
    while True:
        print("\n" + "=" * 35)
        print("     자전거 대여량 예측 서비스")
        print("=" * 35)
        print("1. 자전거 대여량 예측")
        print("2. 시간대별 대여량 비교")
        print("3. 날씨별 대여량 비교")
        print("0. 프로그램 종료")

        choice = input("\n원하는 기능을 선택하세요: ")

        if choice == "1":
            feature_a()
        elif choice == "2":
            feature_b()
        elif choice == "3":
            feature_c()
        elif choice == "0":
            print("프로그램을 종료합니다.")
            break
        else:
            print("잘못된 입력입니다. 다시 선택해 주세요.")


if __name__ == "__main__":
    main()
