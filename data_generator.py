from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
RANDOM_SEED = 42
CUSTOMERS_COUNT = 1000
START_DATE = datetime(2024, 1, 1)
END_DATE = datetime(2025, 12, 31)

CATEGORIES = [
    "Электроника",
    "Одежда",
    "Продукты",
    "Красота",
    "Спорт",
    "Дом",
    "Книги",
]

SEGMENTS = {
    0: "VIP-клиенты",
    1: "Обычные клиенты",
    2: "Редкие покупатели",
    3: "Любители скидок",
    4: "Неактивные клиенты",
}


# Названия столбцов сделаны на русском, чтобы проверить обработку русских колонок.
TRANSACTION_COLUMNS_RU = {
    "order_id": "Номер заказа",
    "customer_id": "ID клиента",
    "order_date": "Дата покупки",
    "category": "Категория товара",
    "quantity": "Количество",
    "discount": "Скидка",
    "amount": "Сумма покупки",
}

CUSTOMER_COLUMNS_RU = {
    "customer_id": "ID клиента",
    "signup_date": "Дата регистрации",
    "segment_true": "Истинный сегмент",
}


def choose_segment_parameters(segment: int) -> Dict[str, object]:
    """
    Назначение:
        Возвращает параметры покупательского поведения для выбранного типа клиента.
    Принимает:
        segment: номер искусственно заданного типа клиента.
    Возвращает:
        Словарь с параметрами генерации покупок.
    """
    if segment == 0:
        return {
            "orders_range": (20, 45),
            "amount_mean": 180,
            "amount_std": 50,
            "discount_prob": 0.10,
            "recency_max_days": 30,
            "preferred_categories": ["Электроника", "Дом", "Спорт"],
        }

    if segment == 1:
        return {
            "orders_range": (8, 20),
            "amount_mean": 85,
            "amount_std": 25,
            "discount_prob": 0.25,
            "recency_max_days": 90,
            "preferred_categories": ["Одежда", "Продукты", "Дом"],
        }

    if segment == 2:
        return {
            "orders_range": (2, 8),
            "amount_mean": 45,
            "amount_std": 15,
            "discount_prob": 0.20,
            "recency_max_days": 180,
            "preferred_categories": ["Продукты", "Книги", "Красота"],
        }

    if segment == 3:
        return {
            "orders_range": (10, 25),
            "amount_mean": 70,
            "amount_std": 20,
            "discount_prob": 0.80,
            "recency_max_days": 60,
            "preferred_categories": ["Одежда", "Красота", "Продукты"],
        }

    return {
        "orders_range": (3, 10),
        "amount_mean": 60,
        "amount_std": 20,
        "discount_prob": 0.30,
        "recency_max_days": 365,
        "preferred_categories": ["Книги", "Продукты", "Дом"],
    }


def random_date_between(start: datetime, end: datetime) -> datetime:
    """
    Назначение:
        Генерирует случайную дату в заданном диапазоне.
    Принимает:
        start: начало диапазона.
        end: конец диапазона.
    Возвращает:
        Случайную дату типа datetime.
    """
    days_count = max(1, (end - start).days + 1)
    return start + timedelta(days=int(np.random.randint(0, days_count)))


def choose_category(preferred_categories: List[str]) -> str:
    """
    Назначение:
        Выбирает категорию товара с повышенной вероятностью для предпочтений клиента.
    Принимает:
        preferred_categories: список предпочитаемых категорий.
    Возвращает:
        Название категории товара.
    """
    pool = preferred_categories + CATEGORIES
    probabilities = [0.2, 0.2, 0.2] + [0.4 / len(CATEGORIES)] * len(CATEGORIES)
    return str(np.random.choice(pool, p=probabilities))


def generate_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Назначение:
        Генерирует синтетические таблицы клиентов и покупок.
    Принимает:
        Ничего.
    Возвращает:
        Кортеж из двух таблиц: customers_df и transactions_df.
    """
    np.random.seed(RANDOM_SEED)

    segment_numbers = np.random.choice(
        list(SEGMENTS.keys()),
        size=CUSTOMERS_COUNT,
        p=[0.15, 0.35, 0.20, 0.15, 0.15],
    )

    customers = []
    transactions = []
    order_id = 1

    for customer_index, segment in enumerate(segment_numbers, start=1):
        params = choose_segment_parameters(int(segment))
        orders_min, orders_max = params["orders_range"]
        orders_count = int(np.random.randint(orders_min, orders_max))

        signup_date = random_date_between(START_DATE, START_DATE + timedelta(days=300))
        last_possible_date = END_DATE - timedelta(days=int(np.random.randint(0, params["recency_max_days"] + 1)))
        if last_possible_date < signup_date:
            last_possible_date = signup_date

        customers.append({
            "customer_id": customer_index,
            "signup_date": signup_date.date(),
            "segment_true": SEGMENTS[int(segment)],
        })

        order_dates = sorted(random_date_between(signup_date, last_possible_date) for _ in range(orders_count))

        for order_date in order_dates:
            quantity = int(np.random.randint(1, 6))
            category = choose_category(params["preferred_categories"])
            base_amount = max(5, float(np.random.normal(params["amount_mean"], params["amount_std"])))
            has_discount = np.random.random() < params["discount_prob"]
            discount = int(np.random.choice([5, 10, 15, 20, 25])) if has_discount else 0
            amount = round(base_amount * quantity * (1 - discount / 100), 2)

            transactions.append({
                "order_id": order_id,
                "customer_id": customer_index,
                "order_date": order_date.date(),
                "category": category,
                "quantity": quantity,
                "discount": discount,
                "amount": amount,
            })
            order_id += 1

    customers_df = pd.DataFrame(customers).rename(columns=CUSTOMER_COLUMNS_RU)
    transactions_df = pd.DataFrame(transactions).rename(columns=TRANSACTION_COLUMNS_RU)
    return customers_df, transactions_df


def save_data(customers_df: pd.DataFrame, transactions_df: pd.DataFrame) -> None:
    """
    Назначение:
        Сохраняет одну исходную таблицу для проекта рядом с data_generator.py.
    Принимает:
        customers_df: таблица клиентов, используется только внутри генератора.
        transactions_df: таблица покупок, которая будет использоваться программой.
    Возвращает:
        Ничего.
    """
    transactions_df.to_csv(BASE_DIR / "transactions.csv", index=False)


def main() -> None:
    """
    Назначение:
        Запускает генерацию данных из командной строки.
    Принимает:
        Ничего.
    Возвращает:
        Ничего.
    """
    customers_df, transactions_df = generate_data()
    save_data(customers_df, transactions_df)

    print("Файл создан:")
    print(BASE_DIR / "transactions.csv")
    print(f"Клиентов: {len(customers_df)}")
    print(f"Строк покупок: {len(transactions_df)}")


if __name__ == "__main__":
    main()
