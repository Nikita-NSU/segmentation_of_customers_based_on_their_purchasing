import os
from pathlib import Path

# Ограничиваем число потоков численных библиотек.
# Это делает работу стабильнее на слабых компьютерах и в учебных средах.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_TRANSACTIONS_PATH = BASE_DIR / "transactions.csv"
DEFAULT_CUSTOMERS_PATH = BASE_DIR / "customers.csv"
DEFAULT_RESULTS_DIR = BASE_DIR / "results"


COLUMN_ALIASES = {
    "customer_id": {
        "customer_id", "client_id", "user_id", "buyer_id",
        "id_customer", "id_client", "id_user", "id_buyer",
        "id клиента", "id покупателя", "id пользователя", "ид клиента",
        "идентификатор клиента", "код клиента", "номер клиента",
        "клиент", "покупатель", "пользователь",
    },
    "order_id": {
        "order_id", "transaction_id", "purchase_id", "check_id", "receipt_id",
        "id_order", "id_transaction", "id_purchase",
        "id заказа", "id покупки", "id транзакции", "ид заказа",
        "номер заказа", "номер покупки", "номер транзакции", "чек",
        "заказ", "покупка", "транзакция",
    },
    "order_date": {
        "order_date", "purchase_date", "transaction_date", "date", "created_at",
        "дата заказа", "дата покупки", "дата транзакции", "дата",
        "дата оформления", "дата продажи", "дата чека",
    },
    "category": {
        "category", "product_category", "item_category", "goods_category",
        "категория", "категория товара", "товарная категория", "тип товара",
        "группа товара", "раздел", "товарная группа",
    },
    "quantity": {
        "quantity", "qty", "count", "items_count", "units",
        "количество", "количество товаров", "число товаров", "штук",
        "кол во", "кол-во", "шт", "единиц",
    },
    "discount": {
        "discount", "discount_percent", "discount_pct", "sale", "promo",
        "скидка", "скидка процент", "процент скидки", "скидка %",
        "размер скидки", "промо", "акция",
    },
    "amount": {
        "amount", "sum", "total", "price", "revenue", "order_total", "purchase_amount",
        "сумма", "сумма покупки", "сумма заказа", "стоимость", "цена",
        "выручка", "итого", "общая сумма", "оплата",
    },
    "signup_date": {
        "signup_date", "registration_date", "registered_at", "created_at",
        "дата регистрации", "дата регистрации клиента", "дата создания клиента",
        "дата создания", "зарегистрирован", "регистрация",
    },
    "segment_true": {
        "segment_true", "true_segment", "segment", "client_type", "customer_type",
        "истинный сегмент", "исходный сегмент", "сегмент", "тип клиента",
        "тип покупателя", "реальный сегмент",
    },
}


REQUIRED_TRANSACTION_COLUMNS = [
    "customer_id",
    "order_id",
    "order_date",
    "category",
    "quantity",
    "discount",
    "amount",
]


def normalize_column_name(name: str) -> str:
    """
    Назначение:
        Приводит название столбца к единому виду для сравнения.
    Принимает:
        name: исходное название столбца.
    Возвращает:
        Строку в нижнем регистре без лишних пробелов и подчеркиваний.
    """
    text = str(name).strip().lower()
    text = text.replace("ё", "е")
    text = text.replace("_", " ").replace("-", " ")
    text = " ".join(text.split())
    return text


def build_alias_map() -> Dict[str, str]:
    """
    Назначение:
        Создает словарь для перевода русских и английских названий столбцов
        к внутренним названиям программы.
    Принимает:
        Ничего.
    Возвращает:
        Словарь вида {вариант_названия: стандартное_название}.
    """
    alias_map = {}
    for canonical_name, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            alias_map[normalize_column_name(alias)] = canonical_name
    return alias_map


def rename_known_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Назначение:
        Переименовывает известные русские и английские столбцы в стандартные имена.
    Принимает:
        df: исходную таблицу pandas.
    Возвращает:
        Новую таблицу со стандартными названиями распознанных столбцов.
    """
    alias_map = build_alias_map()
    rename_map = {}
    used_names = set(df.columns)

    for column in df.columns:
        key = normalize_column_name(column)
        canonical_name = alias_map.get(key)
        if canonical_name is not None and canonical_name not in used_names:
            rename_map[column] = canonical_name
            used_names.add(canonical_name)
        elif canonical_name is not None and column != canonical_name:
            rename_map[column] = canonical_name

    return df.rename(columns=rename_map)


def read_csv_auto(path: Path) -> pd.DataFrame:
    """
    Назначение:
        Загружает CSV-файл с автоматической попыткой определить разделитель.
    Принимает:
        path: путь к CSV-файлу.
    Возвращает:
        Таблицу pandas DataFrame.
    """
    return pd.read_csv(path, sep=None, engine="python")


def load_transactions(path: Path) -> pd.DataFrame:
    """
    Назначение:
        Загружает и проверяет таблицу покупок.
    Принимает:
        path: путь к файлу transactions.csv или его аналогу.
    Возвращает:
        Таблицу покупок со стандартными названиями столбцов.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Файл не найден: {path}")

    df = rename_known_columns(read_csv_auto(path))

    missing = [col for col in REQUIRED_TRANSACTION_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(
            "В таблице покупок не найдены обязательные столбцы: "
            + ", ".join(missing)
            + ". Можно использовать английские или русские названия колонок."
        )

    df = df[REQUIRED_TRANSACTION_COLUMNS].copy()
    df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")

    if df["order_date"].isna().any():
        raise ValueError("В столбце даты покупки есть некорректные значения.")

    for column in ["quantity", "discount", "amount"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
        if df[column].isna().any():
            raise ValueError(f"В столбце {column} есть некорректные числовые значения.")

    if df.empty:
        raise ValueError("Таблица покупок пустая.")

    return df


def load_customers(path: Optional[Path]) -> Optional[pd.DataFrame]:
    """
    Назначение:
        Загружает дополнительную таблицу клиентов, если она передана.
    Принимает:
        path: путь к customers.csv или None.
    Возвращает:
        Таблицу клиентов со стандартными названиями столбцов или None.
    """
    if path is None:
        return None

    path = Path(path)
    if not path.exists():
        return None

    df = rename_known_columns(read_csv_auto(path))

    if "customer_id" not in df.columns:
        raise ValueError("В таблице клиентов должен быть столбец customer_id или его русский аналог.")

    keep_columns = ["customer_id"]
    for column in ["signup_date", "segment_true"]:
        if column in df.columns:
            keep_columns.append(column)

    df = df[keep_columns].copy()

    if "signup_date" in df.columns:
        df["signup_date"] = pd.to_datetime(df["signup_date"], errors="coerce")

    return df


def build_customer_features(
    transactions: pd.DataFrame,
    customers: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Назначение:
        Преобразует таблицу покупок в таблицу признаков клиентов.
    Принимает:
        transactions: таблица покупок, где строка равна одной покупке.
        customers: необязательная таблица клиентов.
    Возвращает:
        Таблицу, где одна строка равна одному клиенту.
    """
    df = transactions.copy()
    df["has_discount"] = (df["discount"] > 0).astype(int)
    snapshot_date = df["order_date"].max() + pd.Timedelta(days=1)

    features = (
        df.groupby("customer_id")
        .agg(
            recency_days=("order_date", lambda dates: int((snapshot_date - dates.max()).days)),
            frequency_orders=("order_id", "nunique"),
            monetary_total=("amount", "sum"),
            avg_check=("amount", "mean"),
            categories_n=("category", "nunique"),
            discount_share=("has_discount", "mean"),
            avg_quantity=("quantity", "mean"),
            total_items=("quantity", "sum"),
        )
        .reset_index()
    )

    if customers is not None:
        features = features.merge(customers, on="customer_id", how="left")
        if "signup_date" in features.columns:
            features["customer_age_days"] = (snapshot_date - features["signup_date"]).dt.days
            features["customer_age_days"] = features["customer_age_days"].clip(lower=0)

    numeric_columns = features.select_dtypes(include=[np.number]).columns
    features[numeric_columns] = features[numeric_columns].round(4)

    return features


def make_model_matrix(features: pd.DataFrame) -> Tuple[np.ndarray, List[str]]:
    """
    Назначение:
        Готовит числовую матрицу признаков для алгоритма K-Means.
    Принимает:
        features: таблица признаков клиентов.
    Возвращает:
        Кортеж из масштабированной матрицы признаков и списка использованных колонок.
    """
    excluded_columns = {"customer_id", "segment_true", "cluster"}
    numeric_columns = features.select_dtypes(include=[np.number]).columns.tolist()
    feature_columns = [col for col in numeric_columns if col not in excluded_columns]

    if not feature_columns:
        raise ValueError("Не найдено числовых признаков для кластеризации.")

    model_data = features[feature_columns].copy()

    for column in ["recency_days", "frequency_orders", "monetary_total", "avg_check", "total_items", "customer_age_days"]:
        if column in model_data.columns:
            model_data[column] = np.log1p(model_data[column])

    scaler = StandardScaler()
    matrix = scaler.fit_transform(model_data)
    return matrix, feature_columns


def choose_best_k(matrix: np.ndarray, min_k: int = 2, max_k: int = 8) -> int:
    """
    Назначение:
        Автоматически выбирает количество кластеров по метрике silhouette score.
    Принимает:
        matrix: подготовленная матрица признаков.
        min_k: минимальное число кластеров.
        max_k: максимальное число кластеров.
    Возвращает:
        Лучшее найденное количество кластеров.
    """
    samples_count = len(matrix)
    if samples_count < 3:
        raise ValueError("Для кластеризации нужно минимум 3 клиента.")

    real_max_k = min(max_k, samples_count - 1)
    best_k = min_k
    best_score = -1.0

    for k in range(min_k, real_max_k + 1):
        model = KMeans(n_clusters=k, random_state=42, n_init=10, max_iter=200)
        labels = model.fit_predict(matrix)
        score = silhouette_score(matrix, labels)

        if score > best_score:
            best_score = score
            best_k = k

    return best_k


def make_cluster_name_map(clusters_count: int, cluster_names: Optional[List[str]]) -> Dict[int, str]:
    """
    Назначение:
        Создает соответствие между номером кластера и его названием.
    Принимает:
        clusters_count: количество кластеров.
        cluster_names: список названий кластеров или None.
    Возвращает:
        Словарь вида {номер_кластера: название_кластера}.
    """
    if not cluster_names:
        return {i: f"Кластер {i}" for i in range(clusters_count)}

    cleaned_names = [name.strip() for name in cluster_names if name.strip()]
    if len(cleaned_names) != clusters_count:
        raise ValueError(
            f"Количество названий ({len(cleaned_names)}) не совпадает "
            f"с количеством кластеров ({clusters_count})."
        )

    return {i: cleaned_names[i] for i in range(clusters_count)}


def make_cluster_profile(clustered: pd.DataFrame, name_map: Dict[int, str]) -> pd.DataFrame:
    """
    Назначение:
        Создает компактную таблицу со средними характеристиками каждого кластера.
    Принимает:
        clustered: таблица клиентов с присвоенными кластерами.
        name_map: словарь названий кластеров.
    Возвращает:
        Таблицу профиля кластеров.
    """
    profile_columns = [
        "recency_days",
        "frequency_orders",
        "monetary_total",
        "avg_check",
        "discount_share",
    ]

    profile = clustered.groupby("cluster")[profile_columns].mean().round(2)
    sizes = clustered["cluster"].value_counts().sort_index()

    profile["customers_n"] = sizes
    profile["customers_share"] = (sizes / len(clustered) * 100).round(2)
    profile = profile.reset_index()
    profile["cluster_name"] = profile["cluster"].map(name_map)

    ordered_columns = [
        "cluster",
        "cluster_name",
        "customers_n",
        "customers_share",
        "recency_days",
        "frequency_orders",
        "monetary_total",
        "avg_check",
        "discount_share",
    ]
    return profile[ordered_columns]






def run_segmentation(
    transactions_path: Path,
    customers_path: Optional[Path] = None,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    manual_k: Optional[int] = None,
    cluster_names: Optional[List[str]] = None,
    log_func: Optional[Callable[[str], None]] = None,
) -> Dict[str, object]:
    """
    Назначение:
        Выполняет полный цикл сегментации клиентов и сохраняет один итоговый файл.
    Принимает:
        transactions_path: путь к исходной CSV-таблице с покупками клиентов.
        customers_path: необязательный путь к дополнительной таблице клиентов.
        results_dir: папка для сохранения результата.
        manual_k: число кластеров, заданное вручную, или None для автоматического выбора.
        cluster_names: список названий кластеров или None.
        log_func: функция для вывода логов или None.
    Возвращает:
        Словарь с числом кластеров, качеством модели, таблицей кластеров и путем к файлу результата.
    """
    def log(message: str) -> None:
        if log_func is not None:
            log_func(message)

    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    # Удаляем старые результаты, чтобы в папке не копились лишние таблицы и картинки.
    for old_file in results_dir.iterdir():
        if old_file.is_file() and old_file.suffix.lower() in {".csv", ".png"}:
            old_file.unlink()

    log("Загрузка исходной таблицы...")
    transactions = load_transactions(transactions_path)
    log(f"Загружено строк покупок: {len(transactions)}")

    customers = load_customers(customers_path)
    if customers is not None:
        log(f"Дополнительная таблица клиентов загружена: {len(customers)} строк")

    log("Формирование признаков клиентов...")
    features = build_customer_features(transactions, customers)
    log(f"Клиентов для анализа: {len(features)}")

    log("Подготовка данных для модели...")
    matrix, feature_columns = make_model_matrix(features)
    log("Используемые признаки: " + ", ".join(feature_columns))

    if manual_k is None:
        log("Автоматический выбор количества кластеров...")
        clusters_count = choose_best_k(matrix)
    else:
        if manual_k < 2:
            raise ValueError("Количество кластеров должно быть не меньше 2.")
        if manual_k >= len(features):
            raise ValueError("Количество кластеров должно быть меньше количества клиентов.")
        clusters_count = manual_k

    log(f"Количество кластеров: {clusters_count}")
    name_map = make_cluster_name_map(clusters_count, cluster_names)

    log("Обучение модели K-Means...")
    model = KMeans(n_clusters=clusters_count, random_state=42, n_init=10, max_iter=200)
    labels = model.fit_predict(matrix)
    score = silhouette_score(matrix, labels)

    clustered = features.copy()
    clustered["cluster"] = labels
    clustered["cluster_name"] = clustered["cluster"].map(name_map)

    profile = make_cluster_profile(clustered, name_map)
    profile_path = results_dir / "cluster_profile.csv"
    profile.to_csv(profile_path, index=False)

    log(f"Silhouette score: {score:.4f}")
    log("Сохранена одна итоговая таблица:")
    log(f"- {profile_path.name}")

    return {
        "clusters_count": clusters_count,
        "silhouette_score": float(score),
        "clustered": clustered,
        "profile": profile,
        "paths": {
            "cluster_profile": str(profile_path),
        },
    }

def print_console_summary(result: Dict[str, object]) -> None:
    """
    Назначение:
        Печатает краткий результат анализа в консоль.
    Принимает:
        result: словарь, возвращенный функцией run_segmentation.
    Возвращает:
        Ничего.
    """
    print("\nСЕГМЕНТАЦИЯ ЗАВЕРШЕНА")
    print(f"Количество кластеров: {result['clusters_count']}")
    print(f"Silhouette score: {result['silhouette_score']:.4f}\n")
    print(result["profile"].to_string(index=False))


def main() -> None:
    """
    Назначение:
        Запускает сегментацию из командной строки с файлами по умолчанию.
    Принимает:
        Ничего.
    Возвращает:
        Ничего.
    """
    customers_path = DEFAULT_CUSTOMERS_PATH if DEFAULT_CUSTOMERS_PATH.exists() else None
    result = run_segmentation(
        transactions_path=DEFAULT_TRANSACTIONS_PATH,
        customers_path=customers_path,
        results_dir=DEFAULT_RESULTS_DIR,
        manual_k=None,
        cluster_names=None,
        log_func=print,
    )
    print_console_summary(result)


if __name__ == "__main__":
    main()
