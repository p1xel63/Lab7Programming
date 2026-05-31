import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

# ==========================================
# ЭТАП 1: ИНИЦИАЛИЗАЦИЯ И ЗАГРУЗКА ДАННЫХ
# ==========================================
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans']
plt.rcParams['axes.unicode_minus'] = False

df_raw = None
df_work = None
fig = plt.Figure(figsize=(10, 6), dpi=100)
canvas = None
current_chart = "line"

try:
    #Загружаем файл
    df_raw = pd.read_csv(f'data_variant_2.csv')
    
    # ЭТАП 0 ДОБАВЛЕНИЕ 4-х КАТЕГОРИЙНЫХ ПРИЗНАКОВ
    np.random.seed(42)
    n_rows = len(df_raw)
    
    #1 Дата (переводим твой ts из секунд в нормальную дату)
    df_raw['Дата'] = pd.to_datetime(df_raw['ts'], unit='s')
    
    #2 Текстовая категория
    cat_names = ['Электроника', 'Одежда', 'Продукты', 'Дом', 'Спорт', 'Игрушки']
    df_raw['Категория'] = [cat_names[c % len(cat_names)] for c in df_raw['cat_code']]
    
    #3 Регионы продажи
    df_raw['Регион'] = np.random.choice(['Москва', 'Киров', 'Казань', 'Урал', 'Саратов'], n_rows)
    
    #4 Платформа
    df_raw['Платформа'] = np.random.choice(['PC', 'iOS', 'Android'], n_rows, p=[0.4, 0.3, 0.3])

except FileNotFoundError:
    print(f"Файл data_variant_2.csv не найден!")
    exit()

# ==========================================
# ЭТАП 2: ПРЕДОБРАБОТКА (БИЗНЕС-ЛОГИКА ИЗ JSON)
# ==========================================
def preprocess_data(selected_region="Все"):
    """Очистка и вычисления строго по правилам"""
    df = df_raw.copy()
    
    # --- Правила фильтрации (Combobox) ---
    if selected_region != "Все":
        df = df.query("Регион == @selected_region")
        
    # --- CLEANUP_RULE из JSON ---
    # 1. Чеки с нулем товаров - аномальные
    df = df[df['qty'] > 0]
    
    # 2. Отрицательные скидки исправить на 0
    df.loc[df['discount'] < 0, 'discount'] = 0
    
    # 3. Скидки вне 0-90% - удалить
    df = df[df['discount'] <= 0.9]
    
    # 4. Clip price по [Q5, Q95]
    q5 = df['price'].quantile(0.05)
    q95 = df['price'].quantile(0.95)
    df['price'] = df['price'].clip(lower=q5, upper=q95)
    
    # --- ACCENT_RULE из JSON ---
    # Признак revenue создаётся построчно ДО группировки
    df['revenue'] = df['price'] * df['qty']
    
    return df

# ==========================================
# ЭТАП 4: ФУНКЦИИ ОТРИСОВКИ (Seaborn)
# ==========================================
def clear_figure():
    fig.clear()

def plot_line():
    global current_chart
    current_chart = "line"
    clear_figure()
    ax = fig.add_subplot(111)
    
    # Скользящее окно (Moving sum)
    # Сгруппируем по дням и посчитаем скользящую сумму выручки
    df_daily = df_work.set_index('Дата').resample('D')['revenue'].sum().reset_index()
    df_daily['Moving_Sum_7D'] = df_daily['revenue'].rolling(window=7, min_periods=1).sum()
    
    sns.lineplot(data=df_daily, x='Дата', y='Moving_Sum_7D', ax=ax, color='blue', linewidth=2)
    ax.set_title("Скользящая сумма выручки (Тренд 7 дней)")
    ax.set_ylabel("Выручка (₽)")
    ax.tick_params(axis='x', rotation=45)
    
    fig.tight_layout()
    canvas.draw_idle()

def plot_bar():
    global current_chart
    current_chart = "bar"
    clear_figure()
    ax = fig.add_subplot(111)
    
    #  Средний чек по категориям
    sns.barplot(data=df_work, 
                x='Категория', 
                y='revenue', 
                estimator='mean', 
                errorbar=None, 
                ax=ax, 
                hue='Категория',   
                palette='viridis', 
                legend=False)
    
    ax.set_title("Средний чек по категориям товаров")
    ax.set_ylabel("Средний чек (₽)")
    
    fig.tight_layout()
    canvas.draw_idle()

def plot_scatter():
    global current_chart
    current_chart = "scatter"
    clear_figure()
    ax = fig.add_subplot(111)
    
    # Берем сэмпл, чтобы график не тормозил
    df_sample = df_work.sample(min(500, len(df_work)))
    
    sns.scatterplot(data=df_sample, x='price', y='qty', hue='Категория', size='discount', sizes=(20, 150), ax=ax)
    ax.set_title("Зависимость цены и количества в чеке (Размер = Скидка)")
    ax.set_xlabel("Цена (₽)")
    ax.set_ylabel("Количество (шт)")
    
    fig.tight_layout()
    canvas.draw_idle()

def plot_heat_map():
    global current_chart
    current_chart = "heatmap"
    clear_figure()
    ax = fig.add_subplot(111)
    
    # Агрегация Pandas: средний чек по регионам и платформам
    pivot = pd.pivot_table(df_work, values='revenue', index='Регион', columns='Платформа', aggfunc='mean')
    
    sns.heatmap(pivot, annot=True, cmap='coolwarm', ax=ax, fmt=".0f")
    ax.set_title("Тепловая карта: Средний чек по регионам и платформам (₽)")
    
    fig.tight_layout()
    canvas.draw_idle()

# ==========================================
# ЭТАП 5: ИНТЕРАКТИВНОСТЬ (Callbacks)
# ==========================================
def refresh_data(*args):
    global df_work
    selected = filter_var.get()
    df_work = preprocess_data(selected)
    
    if current_chart == "line": plot_line()
    elif current_chart == "bar": plot_bar()
    elif current_chart == "scatter": plot_scatter()
    elif current_chart == "heatmap": plot_heat_map()

def export_plot():
    filepath = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png"), ("PDF", "*.pdf")])
    if filepath:
        fig.savefig(filepath, dpi=300, bbox_inches='tight')

# ==========================================
# ЭТАП 3: GUI TKINTER
# ==========================================
root = tk.Tk()
root.title(f"Дашборд E-Commerce")
root.geometry("1100x700")

ctrl_frame = tk.Frame(root, pady=10, padx=10, bg="#e0e0e0")
ctrl_frame.pack(side=tk.TOP, fill=tk.X)

tk.Button(ctrl_frame, text="Тренд выручки (Line)", command=plot_line, width=18).pack(side=tk.LEFT, padx=4)
tk.Button(ctrl_frame, text="Доход по кат. (Bar)", command=plot_bar, width=18).pack(side=tk.LEFT, padx=4)
tk.Button(ctrl_frame, text="Чеки (Scatter)", command=plot_scatter, width=15).pack(side=tk.LEFT, padx=4)
tk.Button(ctrl_frame, text="Сводка (Heatmap)", command=plot_heat_map, width=16).pack(side=tk.LEFT, padx=4)

tk.Label(ctrl_frame, text="  Фильтр по Региону:", bg="#e0e0e0", font=('Arial', 10, 'bold')).pack(side=tk.LEFT, padx=(15, 0))
filter_var = tk.StringVar(value="Все")
filter_list = ["Все"] + list(df_raw['Регион'].unique())
filter_combo = ttk.Combobox(ctrl_frame, textvariable=filter_var, values=filter_list, state="readonly", width=12)
filter_combo.pack(side=tk.LEFT, padx=4)
filter_combo.bind("<<ComboboxSelected>>", refresh_data)

tk.Button(ctrl_frame, text="Экспорт", command=export_plot, width=10, bg="#4CAF50", fg="white").pack(side=tk.RIGHT, padx=4)

plot_frame = tk.Frame(root, bg="white", relief=tk.SUNKEN, bd=1)
plot_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

canvas = FigureCanvasTkAgg(fig, master=plot_frame)
canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

toolbar = NavigationToolbar2Tk(canvas, plot_frame)
toolbar.update()
toolbar.pack(side=tk.TOP, fill=tk.X)

df_work = preprocess_data()
plot_line()

root.mainloop()