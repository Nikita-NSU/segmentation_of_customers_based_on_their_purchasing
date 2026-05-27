import inspect
import queue
import threading
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from main import run_segmentation


BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"

DEFAULT_DATA_FILE = BASE_DIR / "customers.csv"
if not DEFAULT_DATA_FILE.exists():
    DEFAULT_DATA_FILE = BASE_DIR / "transactions.csv"


TEXTS = {
    "ru": {
        "window_title": "Сегментация клиентов",
        "title": "Сегментация клиентов по покупательскому поведению",
        "settings": "Параметры",
        "data_file": "CSV-файл:",
        "choose": "Выбрать...",
        "clusters_count": "Количество кластеров:",
        "auto_hint": "Пусто = выбрать автоматически",
        "cluster_names": "Названия кластеров:",
        "names_hint": "Через запятую",
        "run": "Запустить анализ",
        "language": "English",
        "table_title": "Таблица кластеров",
        "chart_title_frame": "График",
        "status_ready": "Готово к запуску",
        "status_running": "Выполняется анализ...",
        "status_done": "Анализ завершён",
        "status_error": "Ошибка",
        "file_error": "CSV-файл не найден.",
        "k_error": "Количество кластеров должно быть целым числом.",
        "chart_title": "Количество клиентов по кластерам",
        "chart_x": "Кластер",
        "chart_y": "Количество клиентов",
        "chart_empty": "Запустите анализ, чтобы построить график",
        "cluster": "Кластер",
        "cluster_name": "Название",
        "customers_n": "Клиентов",
        "customers_share": "Доля, %",
        "recency_days": "Дней с последней покупки",
        "frequency_orders": "Заказов",
        "monetary_total": "Сумма покупок",
        "avg_check": "Средний чек",
        "discount_share": "Доля скидок",
    },
    "en": {
        "window_title": "Customer segmentation",
        "title": "Customer segmentation by purchasing behavior",
        "settings": "Settings",
        "data_file": "CSV file:",
        "choose": "Choose...",
        "clusters_count": "Number of clusters:",
        "auto_hint": "Empty = automatic choice",
        "cluster_names": "Cluster names:",
        "names_hint": "Separated by commas",
        "run": "Run analysis",
        "language": "Русский",
        "table_title": "Cluster table",
        "chart_title_frame": "Chart",
        "status_ready": "Ready",
        "status_running": "Running analysis...",
        "status_done": "Analysis completed",
        "status_error": "Error",
        "file_error": "CSV file was not found.",
        "k_error": "Number of clusters must be an integer.",
        "chart_title": "Number of customers by cluster",
        "chart_x": "Cluster",
        "chart_y": "Number of customers",
        "chart_empty": "Run analysis to build the chart",
        "cluster": "Cluster",
        "cluster_name": "Name",
        "customers_n": "Customers",
        "customers_share": "Share, %",
        "recency_days": "Recency, days",
        "frequency_orders": "Orders",
        "monetary_total": "Total spent",
        "avg_check": "Average check",
        "discount_share": "Discount share",
    },
}


class SegmentationApp(tk.Tk):
    """
    Главное окно приложения.

    Зачем нужна:
        создает интерфейс для запуска сегментации клиентов.

    Что принимает:
        ничего, все параметры пользователь выбирает в окне.

    Что возвращает:
        ничего, окно работает до закрытия программы.
    """

    def __init__(self):
        super().__init__()

        self.lang = "ru"
        self.messages = queue.Queue()
        self.worker_running = False
        self.profile_df = pd.DataFrame()

        self.data_file_var = tk.StringVar(
            value=str(DEFAULT_DATA_FILE if DEFAULT_DATA_FILE.exists() else "")
        )
        self.k_var = tk.StringVar(value="")
        self.cluster_names_var = tk.StringVar(value="")
        self.status_var = tk.StringVar(value=self.t("status_ready"))

        self._build_ui()
        self._draw_empty_chart()
        self.after(100, self._process_messages)

    def t(self, key: str) -> str:
        """
        Возвращает текст интерфейса на текущем языке.

        Что принимает:
            key - ключ строки в словаре переводов.

        Что возвращает:
            строку на русском или английском языке.
        """
        return TEXTS[self.lang][key]

    def _build_ui(self) -> None:
        """
        Создает все элементы интерфейса.

        Что принимает:
            ничего.

        Что возвращает:
            ничего.
        """
        self.title(self.t("window_title"))
        self.geometry("1250x760")
        self.minsize(1050, 650)

        self.columnconfigure(0, weight=1)
        self.rowconfigure(2, weight=1)

        self.title_label = ttk.Label(self, font=("Arial", 15, "bold"))
        self.title_label.grid(row=0, column=0, sticky="w", padx=12, pady=(12, 6))

        self.settings_frame = ttk.LabelFrame(self, padding=12)
        self.settings_frame.grid(row=1, column=0, sticky="ew", padx=12, pady=(0, 8))
        self.settings_frame.columnconfigure(1, weight=1)

        self.data_file_label = ttk.Label(self.settings_frame)
        self.data_file_label.grid(row=0, column=0, sticky="w", pady=4)

        self.data_file_entry = ttk.Entry(self.settings_frame, textvariable=self.data_file_var)
        self.data_file_entry.grid(row=0, column=1, sticky="ew", padx=8, pady=4)

        self.choose_button = ttk.Button(self.settings_frame, command=self._choose_data_file)
        self.choose_button.grid(row=0, column=2, sticky="ew", pady=4)

        self.k_label = ttk.Label(self.settings_frame)
        self.k_label.grid(row=1, column=0, sticky="w", pady=4)

        self.k_entry = ttk.Entry(self.settings_frame, textvariable=self.k_var, width=18)
        self.k_entry.grid(row=1, column=1, sticky="w", padx=8, pady=4)

        self.auto_hint_label = ttk.Label(self.settings_frame)
        self.auto_hint_label.grid(row=1, column=2, sticky="w", pady=4)

        self.names_label = ttk.Label(self.settings_frame)
        self.names_label.grid(row=2, column=0, sticky="w", pady=4)

        self.names_entry = ttk.Entry(self.settings_frame, textvariable=self.cluster_names_var)
        self.names_entry.grid(row=2, column=1, sticky="ew", padx=8, pady=4)

        self.names_hint_label = ttk.Label(self.settings_frame)
        self.names_hint_label.grid(row=2, column=2, sticky="w", pady=4)

        self.run_button = ttk.Button(self.settings_frame, command=self._start_analysis)
        self.run_button.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(10, 0))

        self.lang_button = ttk.Button(self.settings_frame, command=self._switch_language)
        self.lang_button.grid(row=3, column=2, sticky="ew", pady=(10, 0))

        content = ttk.Frame(self, padding=(12, 0, 12, 8))
        content.grid(row=2, column=0, sticky="nsew")
        content.columnconfigure(0, weight=1, minsize=430)
        content.columnconfigure(1, weight=2, minsize=560)
        content.rowconfigure(0, weight=1)

        self.table_frame = ttk.LabelFrame(content, padding=8)
        self.table_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        self.table_frame.columnconfigure(0, weight=1)
        self.table_frame.rowconfigure(0, weight=1)

        self.table = ttk.Treeview(self.table_frame, show="headings")
        self.table.grid(row=0, column=0, sticky="nsew")

        table_y_scroll = ttk.Scrollbar(self.table_frame, orient="vertical", command=self.table.yview)
        table_y_scroll.grid(row=0, column=1, sticky="ns")
        self.table.configure(yscrollcommand=table_y_scroll.set)

        table_x_scroll = ttk.Scrollbar(self.table_frame, orient="horizontal", command=self.table.xview)
        table_x_scroll.grid(row=1, column=0, sticky="ew")
        self.table.configure(xscrollcommand=table_x_scroll.set)

        self.chart_frame = ttk.LabelFrame(content, padding=8)
        self.chart_frame.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        self.chart_frame.columnconfigure(0, weight=1)
        self.chart_frame.rowconfigure(0, weight=1)

        self.figure = Figure(figsize=(7.2, 5.6), dpi=100)
        self.axis = self.figure.add_subplot(111)
        self.figure.subplots_adjust(left=0.13, right=0.96, top=0.90, bottom=0.18)

        self.canvas = FigureCanvasTkAgg(self.figure, master=self.chart_frame)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.grid(row=0, column=0, sticky="nsew")

        self.status_label = ttk.Label(self, textvariable=self.status_var)
        self.status_label.grid(row=3, column=0, sticky="w", padx=12, pady=(0, 10))

        self._apply_language()

    def _apply_language(self) -> None:
        """
        Обновляет все надписи интерфейса при смене языка.

        Что принимает:
            ничего.

        Что возвращает:
            ничего.
        """
        self.title(self.t("window_title"))
        self.title_label.configure(text=self.t("title"))
        self.settings_frame.configure(text=self.t("settings"))
        self.data_file_label.configure(text=self.t("data_file"))
        self.choose_button.configure(text=self.t("choose"))
        self.k_label.configure(text=self.t("clusters_count"))
        self.auto_hint_label.configure(text=self.t("auto_hint"))
        self.names_label.configure(text=self.t("cluster_names"))
        self.names_hint_label.configure(text=self.t("names_hint"))
        self.run_button.configure(text=self.t("run"))
        self.lang_button.configure(text=self.t("language"))
        self.table_frame.configure(text=self.t("table_title"))
        self.chart_frame.configure(text=self.t("chart_title_frame"))

        if self.worker_running:
            self.status_var.set(self.t("status_running"))
        elif self.profile_df.empty:
            self.status_var.set(self.t("status_ready"))
        else:
            self.status_var.set(self.t("status_done"))

        self._load_table(self.profile_df)
        self._draw_chart(self.profile_df)

    def _switch_language(self) -> None:
        """
        Переключает язык интерфейса.

        Что принимает:
            ничего.

        Что возвращает:
            ничего.
        """
        self.lang = "en" if self.lang == "ru" else "ru"
        self._apply_language()

    def _choose_data_file(self) -> None:
        """
        Открывает окно выбора CSV-файла.

        Что принимает:
            ничего.

        Что возвращает:
            ничего.
        """
        path = filedialog.askopenfilename(
            title=self.t("choose"),
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
            initialdir=str(BASE_DIR),
        )
        if path:
            self.data_file_var.set(path)

    def _start_analysis(self) -> None:
        """
        Проверяет параметры и запускает анализ в отдельном потоке.

        Что принимает:
            ничего.

        Что возвращает:
            ничего.
        """
        if self.worker_running:
            return

        data_path = Path(self.data_file_var.get().strip())
        if not data_path.exists():
            messagebox.showerror(self.t("status_error"), self.t("file_error"))
            return

        manual_k = None
        k_text = self.k_var.get().strip()
        if k_text:
            try:
                manual_k = int(k_text)
            except ValueError:
                messagebox.showerror(self.t("status_error"), self.t("k_error"))
                return

        names_text = self.cluster_names_var.get().strip()
        cluster_names = None
        if names_text:
            cluster_names = [name.strip() for name in names_text.split(",") if name.strip()]

        self.worker_running = True
        self.run_button.configure(state="disabled")
        self.status_var.set(self.t("status_running"))

        thread = threading.Thread(
            target=self._run_analysis,
            args=(data_path, manual_k, cluster_names),
            daemon=True,
        )
        thread.start()

    def _run_analysis(self, data_path: Path, manual_k: int | None, cluster_names: list[str] | None) -> None:
        """
        Запускает функцию сегментации из main.py.

        Что принимает:
            data_path - путь к входному CSV-файлу;
            manual_k - количество кластеров или None для автоматического выбора;
            cluster_names - список названий кластеров или None.

        Что возвращает:
            ничего, результат передается в очередь сообщений.
        """
        try:
            result = self._call_run_segmentation(data_path, manual_k, cluster_names)
            profile = self._get_profile_from_result(result)
            self.messages.put(("done", profile))
        except Exception as error:
            self.messages.put(("error", str(error)))

    def _call_run_segmentation(
        self,
        data_path: Path,
        manual_k: int | None,
        cluster_names: list[str] | None,
    ) -> dict:
        """
        Вызывает run_segmentation с учетом разных возможных версий main.py.

        Что принимает:
            data_path - путь к входному CSV-файлу;
            manual_k - количество кластеров или None;
            cluster_names - список названий кластеров или None.

        Что возвращает:
            словарь с результатами сегментации.
        """
        params = inspect.signature(run_segmentation).parameters
        kwargs = {}

        if "data_path" in params:
            kwargs["data_path"] = data_path
        elif "input_path" in params:
            kwargs["input_path"] = data_path
        elif "csv_path" in params:
            kwargs["csv_path"] = data_path
        elif "transactions_path" in params:
            kwargs["transactions_path"] = data_path
            if "customers_path" in params:
                kwargs["customers_path"] = None
        else:
            return run_segmentation(data_path)

        if "results_dir" in params:
            kwargs["results_dir"] = RESULTS_DIR
        if "manual_k" in params:
            kwargs["manual_k"] = manual_k
        if "cluster_names" in params:
            kwargs["cluster_names"] = cluster_names
        if "save_plots" in params:
            kwargs["save_plots"] = False
        if "log_func" in params:
            kwargs["log_func"] = None

        return run_segmentation(**kwargs)

    def _get_profile_from_result(self, result: dict) -> pd.DataFrame:
        """
        Извлекает таблицу профиля кластеров из результата анализа.

        Что принимает:
            result - словарь, который вернула функция run_segmentation.

        Что возвращает:
            DataFrame с профилем кластеров.
        """
        if isinstance(result, dict):
            profile = result.get("profile")
            if isinstance(profile, pd.DataFrame):
                return profile.copy()

            paths = result.get("paths")
            if isinstance(paths, dict):
                profile_path = paths.get("cluster_profile")
                if profile_path and Path(profile_path).exists():
                    return pd.read_csv(profile_path)

        default_profile_path = RESULTS_DIR / "cluster_profile.csv"
        if default_profile_path.exists():
            return pd.read_csv(default_profile_path)

        raise ValueError("Не удалось получить таблицу кластеров.")

    def _process_messages(self) -> None:
        """
        Обрабатывает сообщения от рабочего потока.

        Что принимает:
            ничего.

        Что возвращает:
            ничего.
        """
        try:
            while True:
                kind, payload = self.messages.get_nowait()

                if kind == "done":
                    self.worker_running = False
                    self.run_button.configure(state="normal")
                    self.status_var.set(self.t("status_done"))
                    self.profile_df = payload
                    self._load_table(self.profile_df)
                    self._draw_chart(self.profile_df)

                elif kind == "error":
                    self.worker_running = False
                    self.run_button.configure(state="normal")
                    self.status_var.set(self.t("status_error"))
                    messagebox.showerror(self.t("status_error"), payload)

        except queue.Empty:
            pass

        self.after(100, self._process_messages)

    def _column_title(self, column: str) -> str:
        """
        Возвращает человекочитаемое название столбца.

        Что принимает:
            column - техническое название столбца.

        Что возвращает:
            строку с названием столбца для интерфейса.
        """
        return TEXTS[self.lang].get(column, column)

    def _load_table(self, df: pd.DataFrame) -> None:
        """
        Загружает профиль кластеров в таблицу интерфейса.

        Что принимает:
            df - DataFrame с профилем кластеров.

        Что возвращает:
            ничего.
        """
        self.table.delete(*self.table.get_children())

        if df is None or df.empty:
            self.table["columns"] = []
            return

        self.table["columns"] = list(df.columns)

        for column in df.columns:
            self.table.heading(column, text=self._column_title(column))
            self.table.column(column, width=135, minwidth=90, anchor="center", stretch=True)

        for _, row in df.iterrows():
            values = [row[column] for column in df.columns]
            self.table.insert("", tk.END, values=values)

    def _draw_empty_chart(self) -> None:
        """
        Рисует пустой график до запуска анализа.

        Что принимает:
            ничего.

        Что возвращает:
            ничего.
        """
        self.axis.clear()
        self.axis.text(
            0.5,
            0.5,
            self.t("chart_empty"),
            ha="center",
            va="center",
            fontsize=13,
            transform=self.axis.transAxes,
        )
        self.axis.set_xticks([])
        self.axis.set_yticks([])
        self.canvas.draw_idle()

    def _draw_chart(self, df: pd.DataFrame) -> None:
        """
        Рисует один график количества клиентов по кластерам.

        Что принимает:
            df - DataFrame с профилем кластеров.

        Что возвращает:
            ничего.
        """
        self.axis.clear()

        if df is None or df.empty or "customers_n" not in df.columns:
            self._draw_empty_chart()
            return

        if "cluster_name" in df.columns:
            labels = df["cluster_name"].astype(str).tolist()
        elif "cluster" in df.columns:
            labels = [f"{self.t('cluster')} {value}" for value in df["cluster"]]
        else:
            labels = [str(i) for i in range(len(df))]

        values = df["customers_n"].astype(float).tolist()

        self.axis.bar(labels, values)
        self.axis.set_title(self.t("chart_title"), fontsize=14, pad=12)
        self.axis.set_xlabel(self.t("chart_x"))
        self.axis.set_ylabel(self.t("chart_y"))
        self.axis.tick_params(axis="x", rotation=20)
        self.axis.grid(axis="y", alpha=0.25)

        max_value = max(values) if values else 0
        if max_value > 0:
            self.axis.set_ylim(0, max_value * 1.15)

        self.figure.subplots_adjust(left=0.13, right=0.96, top=0.90, bottom=0.22)
        self.canvas.draw_idle()


if __name__ == "__main__":
    app = SegmentationApp()
    app.mainloop()
