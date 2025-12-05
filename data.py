import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Настройка бэкенда для сохранения файлов без открытия окон
matplotlib.use('Agg')

# Константы
FILE_PATH = 'fortune_500_2017_fortune_500.csv'
IMG_DIR = '.'  # Текущая директория


def load_data(filepath: str) -> pd.DataFrame:
    """Загружает данные из CSV файла."""
    try:
        df = pd.read_csv(filepath)
        print(f"✅ Данные успешно загружены. Размер: {df.shape}")
        return df
    except FileNotFoundError:
        print(f"❌ Ошибка: Файл {filepath} не найден.")
        exit()


def perform_eda(df: pd.DataFrame):
    """Выводит базовую статистику по датафрейму."""
    print("\n--- Разведка данных (EDA) ---")
    print("Первые 5 строк:")
    print(df.head())
    print("\nОписательная статистика:")
    print(df[['revenues', 'profits', 'employees']].describe())


def save_plots(df: pd.DataFrame):
    """Генерирует и сохраняет графики для анализа."""
    print("\n--- Генерация графиков ---")

    # 1. Топ-10 компаний по выручке
    plt.figure(figsize=(12, 6))
    top_10_rev = df.sort_values(by='revenues', ascending=False).head(10)
    sns.barplot(x='revenues', y='title', data=top_10_rev, palette='viridis', hue='title', legend=False)
    plt.title('Top 10 Companies by Revenue')
    plt.xlabel('Revenue ($ Millions)')
    plt.tight_layout()
    plt.savefig(f'{IMG_DIR}/top_10_revenue.png')
    plt.close()
    print("📄 График 1 сохранен: top_10_revenue.png")

    # 2. Прибыль vs Выручка
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x='revenues', y='profits', hue='sector', data=df, alpha=0.7)
    plt.title('Profit vs Revenue')
    plt.xlabel('Revenue ($ Millions)')
    plt.ylabel('Profit ($ Millions)')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(f'{IMG_DIR}/profit_vs_revenue.png')
    plt.close()
    print("📄 График 2 сохранен: profit_vs_revenue.png")


def train_model(df: pd.DataFrame):
    """Обучает модель линейной регрессии и выводит метрики."""
    print("\n--- Запуск ML модели ---")

    # Подготовка данных
    features = ['revenues', 'assets', 'employees']
    target = 'profits'

    X = df[features]
    y = df[target]

    # Разделение выборки
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Обучение
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Предсказание и оценка
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)

    print(f"Коэффициент детерминации (R2 Score): {r2:.4f}")
    print("Веса модели:")
    for feature, coef in zip(features, model.coef_):
        print(f" - {feature.capitalize()}: {coef:.4f}")

    return model


def make_prediction(model, revenues: float, assets: float, employees: int):
    """Делает прогноз для конкретных параметров."""
    input_data = pd.DataFrame([[revenues, assets, employees]],
                              columns=['revenues', 'assets', 'employees'])
    prediction = model.predict(input_data)[0]
    print(f"\n🔮 Прогноз для компании (Rev=${revenues}, Assets=${assets}, Emp={employees}):")
    print(f"   Ожидаемая прибыль: ${prediction:.2f} млн")


def main():
    """Основная функция управления процессом."""
    # 1. Загрузка
    df = load_data(FILE_PATH)

    # 2. Анализ
    perform_eda(df)

    # 3. Визуализация
    save_plots(df)

    # 4. ML и Прогнозы
    model = train_model(df)

    # 5. Тестовый прогноз
    make_prediction(model, revenues=50000, assets=100000, employees=5000)


if __name__ == "__main__":
    main()