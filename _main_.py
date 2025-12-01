import sys
import sqlite3
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QTabWidget, QWidget,
    QVBoxLayout, QHBoxLayout, QComboBox, QLabel, 
    QPushButton, QTableWidget, QTableWidgetItem, 
    QHeaderView, QFileDialog, QMessageBox, QProgressBar,
    QTextEdit, QListWidget, QSplitter, QFrame, QDialog,
    QDialogButtonBox, QFormLayout, QCheckBox, QSpinBox,
    QTextEdit
)
from PyQt5.QtCore import Qt, QDateTime, QThread, pyqtSignal
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import numpy as np
import os
from datetime import datetime
import gc
import hashlib
from functools import lru_cache


class DataLoaderThread(QThread):
    progress = pyqtSignal(int)
    finished = pyqtSignal(str, pd.DataFrame)  # file_name, dataframe
    error = pyqtSignal(str)
    info = pyqtSignal(str)
    
    def __init__(self, file_path, file_type, **kwargs):
        super().__init__()
        self.file_path = file_path
        self.file_type = file_type
        self.kwargs = kwargs
        self.file_name = os.path.basename(file_path)
        
    def run(self):
        try:
            self.info.emit(f"Начинаю загрузку файла: {self.file_name}")
            
            if self.file_type == 'csv':
                df = self.load_csv()
            elif self.file_type == 'parquet':
                df = pd.read_parquet(self.file_path)
            elif self.file_type == 'feather':
                df = pd.read_feather(self.file_path)
            elif self.file_type == 'h5':
                df = pd.read_hdf(self.file_path)
            elif self.file_type == 'pkl':
                df = pd.read_pickle(self.file_path)
            else:
                # Пробуем загрузить как CSV с автоопределением
                df = self.load_csv()
            
            self.info.emit(f"Файл загружен, оптимизация памяти...")
            
            # Оптимизация типов данных
            df = self.optimize_dataframe(df)
            
            self.info.emit(f"Оптимизация завершена, отправка данных...")
            self.finished.emit(self.file_name, df)
            
        except Exception as e:
            self.error.emit(str(e))
    
    def load_csv(self):
        """Потоковая загрузка CSV по чанкам"""
        chunks = []
        total_size = os.path.getsize(self.file_path)
        
        # Определяем оптимальный размер чанка
        if total_size > 100 * 1024 * 1024:  # > 100MB
            chunk_size = 50000
        elif total_size > 10 * 1024 * 1024:  # > 10MB
            chunk_size = 100000
        else:
            chunk_size = 1000000
            
        rows_loaded = 0
        
        for i, chunk in enumerate(pd.read_csv(
            self.file_path,
            chunksize=chunk_size,
            **self.kwargs
        )):
            chunks.append(chunk)
            rows_loaded += len(chunk)
            
            # Рассчитываем прогресс
            if total_size > 0:
                # Примерная оценка прогресса по количеству считанных байт
                progress = min(90, int((i * chunk_size * 100 * 100) / (total_size / 1024)))
                self.progress.emit(progress)
                
            self.info.emit(f"Загружено {rows_loaded:,} строк...")
            
            # Ограничение на количество строк если нужно
            if 'row_limit' in self.kwargs and self.kwargs['row_limit']:
                if rows_loaded >= self.kwargs['row_limit']:
                    self.info.emit(f"Достигнут лимит в {self.kwargs['row_limit']:,} строк")
                    break
        
        self.progress.emit(95)
        self.info.emit("Объединение чанков...")
        
        if chunks:
            df = pd.concat(chunks, ignore_index=True)
        else:
            df = pd.DataFrame()
            
        return df
    
    def optimize_dataframe(self, df):
        """Оптимизация типов данных для экономии памяти"""
        if df.empty:
            return df
            
        # Оптимизация целых чисел
        for col in df.select_dtypes(include=['int']).columns:
            try:
                c_min = df[col].min()
                c_max = df[col].max()
                
                if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)
                else:
                    df[col] = df[col].astype(np.int64)
            except:
                pass  # Пропускаем колонки с ошибками
                
        # Оптимизация вещественных чисел
        for col in df.select_dtypes(include=['float']).columns:
            try:
                df[col] = df[col].astype(np.float32)
            except:
                pass
                
        # Оптимизация строковых колонок
        for col in df.select_dtypes(include=['object']).columns:
            try:
                if df[col].nunique() / len(df[col]) < 0.5:
                    df[col] = df[col].astype('category')
            except:
                pass
                
        return df

# ============================================
# Кэширование данных
# ============================================

class DataCache:
    def __init__(self, cache_dir='./cache'):
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        
    def get_cache_key(self, df_name, operation, params):
        """Создание ключа кэша"""
        key_str = f"{df_name}_{operation}_{str(params)}"
        return hashlib.md5(key_str.encode()).hexdigest()
        
    def cache_result(self, key, result):
        """Кэширование результата"""
        try:
            cache_path = os.path.join(self.cache_dir, f"{key}.pkl")
            joblib.dump(result, cache_path, compress=3)
            return result
        except:
            return result
        
    def get_cached(self, key):
        """Получение из кэша"""
        cache_path = os.path.join(self.cache_dir, f"{key}.pkl")
        if os.path.exists(cache_path):
            try:
                return joblib.load(cache_path)
            except:
                return None
        return None

# ============================================
# Визуализация больших данных
# ============================================

class LargeDataVisualizer:
    def __init__(self, cache=None):
        self.sample_size = 10000
        self.cache = cache or DataCache()
        
    def create_correlation_plot_large(self, df, method='pearson', data_name=""):
        """Корреляция на выборке для больших данных"""
        if df.empty:
            return None
            
        # Проверяем кэш
        cache_key = self.cache.get_cache_key(
            data_name, 
            f"correlation_{method}", 
            {"sample_size": self.sample_size}
        )
        
        cached = self.cache.get_cached(cache_key)
        if cached is not None:
            return cached
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        if len(numeric_cols) < 2:
            return None
            
        # Используем выборку для больших данных
        if len(df) > self.sample_size:
            df_sample = df.sample(n=min(self.sample_size, len(df)), random_state=42)
        else:
            df_sample = df
            
        # Вычисляем корреляцию
        corr_matrix = df_sample[numeric_cols].corr(method=method)
        
        # Кэшируем результат
        self.cache.cache_result(cache_key, corr_matrix)
        
        return corr_matrix
    
    def create_heatmap_large(self, df, max_columns=50, data_name=""):
        """Тепловая карта для большого количества столбцов"""
        if df.empty:
            return df
            
        # Проверяем кэш
        cache_key = self.cache.get_cache_key(
            data_name,
            "heatmap_sample",
            {"max_columns": max_columns, "rows": len(df)}
        )
        
        cached = self.cache.get_cached(cache_key)
        if cached is not None:
            return cached
        
        # Выбираем числовые колонки
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        if len(numeric_cols) == 0:
            return pd.DataFrame()
            
        # Ограничиваем количество столбцов
        if len(numeric_cols) > max_columns:
            # Выбираем столбцы с наибольшей дисперсией
            try:
                variances = df[numeric_cols].var().sort_values(ascending=False)
                selected_cols = variances.head(max_columns).index
                df = df[selected_cols]
            except:
                # Если не можем вычислить дисперсию, берем первые столбцы
                df = df[numeric_cols[:max_columns]]
        else:
            df = df[numeric_cols]
        
        # Ограничиваем количество строк для отображения
        if len(df) > 10000:
            df = df.sample(n=10000, random_state=42)
            
        # Кэшируем результат
        self.cache.cache_result(cache_key, df)
        
        return df
    
    def create_line_plot_large(self, df, column, max_points=1000):
        """Линейный график с даунсэмплингом"""
        if df.empty or column not in df.columns:
            return None
            
        if len(df) > max_points:
            # Даунсэмплинг данных для плавного отображения
            indices = np.linspace(0, len(df)-1, max_points, dtype=int)
            df_downsampled = df.iloc[indices]
            return df_downsampled[column]
        return df[column]

# ============================================
# Диалог опций для больших файлов
# ============================================

class LargeFileOptionsDialog(QDialog):
    def __init__(self, parent=None, file_path=None, file_size=None):
        super().__init__(parent)
        self.setWindowTitle("Опции загрузки больших файлов")
        self.setMinimumWidth(500)
        
        layout = QFormLayout(self)
        
        # Информация о файле
        if file_size:
            size_mb = file_size / (1024 * 1024)
            size_gb = file_size / (1024 * 1024 * 1024)
            
            if size_gb > 1:
                size_text = f"{size_gb:.2f} GB"
            else:
                size_text = f"{size_mb:.2f} MB"
                
            info_label = QLabel(f"<b>Размер файла:</b> {size_text}")
            info_label.setStyleSheet("color: blue; font-weight: bold;")
            layout.addRow(info_label)
        
        # Режим загрузки
        self.mode_combo = QComboBox()
        self.mode_combo.addItems([
            'Полная загрузка', 
            'Загрузка с лимитом строк',
            'Только первые 100k строк',
            'Случайная выборка'
        ])
        layout.addRow("Режим загрузки:", self.mode_combo)
        
        # Лимит строк
        self.row_limit_spinbox = QSpinBox()
        self.row_limit_spinbox.setRange(1000, 10000000)
        self.row_limit_spinbox.setValue(100000)
        self.row_limit_spinbox.setEnabled(False)
        layout.addRow("Лимит строк:", self.row_limit_spinbox)
        
        # Размер выборки
        self.sample_size_spinbox = QSpinBox()
        self.sample_size_spinbox.setRange(1000, 1000000)
        self.sample_size_spinbox.setValue(50000)
        self.sample_size_spinbox.setEnabled(False)
        layout.addRow("Размер выборки:", self.sample_size_spinbox)
        
        # Выбор столбцов
        self.columns_text = QTextEdit()
        self.columns_text.setMaximumHeight(80)
        self.columns_text.setPlaceholderText(
            "Оставьте пустым для всех столбцов\n"
            "Разделите запятой: col1, col2, col3"
        )
        layout.addRow("Выбрать столбцы:", self.columns_text)
        
        # Оптимизация памяти
        self.optimize_check = QCheckBox("Оптимизировать использование памяти")
        self.optimize_check.setChecked(True)
        layout.addRow(self.optimize_check)
        
        # Использовать кэш
        self.cache_check = QCheckBox("Использовать кэш для визуализаций")
        self.cache_check.setChecked(True)
        layout.addRow(self.cache_check)
        
        # Связываем сигналы
        self.mode_combo.currentTextChanged.connect(self.on_mode_changed)
        
        # Кнопки
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)
        
    def on_mode_changed(self, mode):
        """Обработка изменения режима"""
        if mode == 'Загрузка с лимитом строк':
            self.row_limit_spinbox.setEnabled(True)
            self.sample_size_spinbox.setEnabled(False)
        elif mode == 'Случайная выборка':
            self.row_limit_spinbox.setEnabled(False)
            self.sample_size_spinbox.setEnabled(True)
        else:
            self.row_limit_spinbox.setEnabled(False)
            self.sample_size_spinbox.setEnabled(False)
    
    def get_options(self):
        """Получение выбранных опций"""
        columns_text = self.columns_text.toPlainText().strip()
        columns = [c.strip() for c in columns_text.split(',')] if columns_text else None
        
        mode = self.mode_combo.currentText()
        options = {
            'mode': mode,
            'columns': columns,
            'optimize': self.optimize_check.isChecked(),
            'use_cache': self.cache_check.isChecked()
        }
        
        if mode == 'Загрузка с лимитом строк':
            options['row_limit'] = self.row_limit_spinbox.value()
        elif mode == 'Только первые 100k строк':
            options['row_limit'] = 100000
        elif mode == 'Случайная выборка':
            options['sample_size'] = self.sample_size_spinbox.value()
            
        return options

# ============================================
# Основной класс приложения
# ============================================

class DataVisualizationApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.db_connection = None
        self.current_data = None
        self.loaded_files = {}
        self.user_actions = []
        self.data_cache = DataCache()
        self.visualizer = LargeDataVisualizer(self.data_cache)
        self.current_sample = None
        self.loader_thread = None
        self.initUI()
        self.log_action("Приложение запущено")
        
    def initUI(self):
        self.setWindowTitle('Визуализация данных')
        self.setGeometry(100, 100, 1600, 1000)
        
        # Создаем вкладки
        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)
        
        # 1. Вкладка статистики
        self.stats_tab = QWidget()
        self.setup_stats_tab()
        self.tabs.addTab(self.stats_tab, "Статистика")
        
        # 2. Вкладка графиков корреляции
        self.corr_tab = QWidget()
        self.setup_corr_tab()
        self.tabs.addTab(self.corr_tab, "Корреляция")
        
        # 3. Вкладка тепловой карты
        self.heatmap_tab = QWidget()
        self.setup_heatmap_tab()
        self.tabs.addTab(self.heatmap_tab, "Тепловая карта")
        
        # 4. Вкладка линейных графиков
        self.line_tab = QWidget()
        self.setup_line_tab()
        self.tabs.addTab(self.line_tab, "Линейные графики")
        
        # 5. Вкладка лога действий
        self.log_tab = QWidget()
        self.setup_log_tab()
        self.tabs.addTab(self.log_tab, "Ход работы")
        
        # 6. Вкладка управления памятью
        self.memory_tab = QWidget()
        self.setup_memory_tab()
        self.tabs.addTab(self.memory_tab, "Память")
        
    def setup_stats_tab(self):
        layout = QVBoxLayout()
        
        # Панель управления
        control_layout = QHBoxLayout()
        
        self.load_db_btn = QPushButton('Загрузить БД')
        self.load_db_btn.clicked.connect(self.load_database)
        control_layout.addWidget(self.load_db_btn)
        
        self.load_file_btn = QPushButton('Загрузить файл')
        self.load_file_btn.clicked.connect(self.load_any_file)
        control_layout.addWidget(self.load_file_btn)
        
        control_layout.addWidget(QLabel('Источник:'))
        self.source_combo = QComboBox()
        self.source_combo.addItem("Выберите источник")
        self.source_combo.currentTextChanged.connect(self.on_source_changed)
        control_layout.addWidget(self.source_combo)
        
        control_layout.addWidget(QLabel('Данные:'))
        self.table_combo = QComboBox()
        self.table_combo.currentTextChanged.connect(self.load_data)
        control_layout.addWidget(self.table_combo)
        
        # Настройки выборки
        control_layout.addWidget(QLabel('Выборка:'))
        self.sample_spinbox = QSpinBox()
        self.sample_spinbox.setRange(1000, 1000000)
        self.sample_spinbox.setValue(10000)
        self.sample_spinbox.valueChanged.connect(self.on_sample_size_changed)
        control_layout.addWidget(self.sample_spinbox)
        
        self.data_info_label = QLabel('Данные не загружены')
        control_layout.addWidget(self.data_info_label)
        
        self.memory_label = QLabel('Память: --')
        control_layout.addWidget(self.memory_label)
        
        control_layout.addStretch()
        layout.addLayout(control_layout)
        
        # Прогресс-бар
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)
        
        # Текстовое поле для информации о загрузке
        self.load_info_text = QTextEdit()
        self.load_info_text.setMaximumHeight(80)
        self.load_info_text.setReadOnly(True)
        self.load_info_text.setVisible(False)
        layout.addWidget(self.load_info_text)
        
        # Статистическая информация
        self.stats_info_label = QLabel('Выберите данные для просмотра статистики')
        self.stats_info_label.setStyleSheet('font-size: 14px; padding: 10px;')
        layout.addWidget(self.stats_info_label)
        
        # Таблица для отображения данных
        self.data_table = QTableWidget()
        self.data_table.setAlternatingRowColors(True)
        layout.addWidget(self.data_table)
        
        self.stats_tab.setLayout(layout)
    
    def setup_corr_tab(self):
        layout = QVBoxLayout()
        
        # Управление
        control_layout = QHBoxLayout()
        control_layout.addWidget(QLabel('Выберите данные:'))
        
        self.corr_data_combo = QComboBox()
        self.corr_data_combo.currentTextChanged.connect(self.update_corr_plot)
        control_layout.addWidget(self.corr_data_combo)
        
        self.corr_method_combo = QComboBox()
        self.corr_method_combo.addItems(['pearson', 'kendall', 'spearman'])
        self.corr_method_combo.currentTextChanged.connect(self.update_corr_plot)
        control_layout.addWidget(QLabel('Метод:'))
        control_layout.addWidget(self.corr_method_combo)
        
        self.corr_use_sample_check = QCheckBox('Использовать выборку')
        self.corr_use_sample_check.setChecked(True)
        self.corr_use_sample_check.stateChanged.connect(self.update_corr_plot)
        control_layout.addWidget(self.corr_use_sample_check)
        
        control_layout.addStretch()
        layout.addLayout(control_layout)
        
        # Область для графика
        self.corr_frame = QFrame()
        self.corr_layout = QVBoxLayout()
        self.corr_canvas = None
        self.corr_frame.setLayout(self.corr_layout)
        layout.addWidget(self.corr_frame)
        
        self.corr_tab.setLayout(layout)
    
    def setup_heatmap_tab(self):
        layout = QVBoxLayout()
        
        # Управление
        control_layout = QHBoxLayout()
        control_layout.addWidget(QLabel('Выберите данные:'))
        
        self.heatmap_data_combo = QComboBox()
        self.heatmap_data_combo.currentTextChanged.connect(self.update_heatmap)
        control_layout.addWidget(self.heatmap_data_combo)
        
        self.heatmap_annot_check = QPushButton('Показать значения')
        self.heatmap_annot_check.setCheckable(True)
        self.heatmap_annot_check.setChecked(True)
        self.heatmap_annot_check.clicked.connect(self.update_heatmap)
        control_layout.addWidget(self.heatmap_annot_check)
        
        self.heatmap_max_cols_spin = QSpinBox()
        self.heatmap_max_cols_spin.setRange(10, 200)
        self.heatmap_max_cols_spin.setValue(50)
        self.heatmap_max_cols_spin.valueChanged.connect(self.update_heatmap)
        control_layout.addWidget(QLabel('Макс. колонок:'))
        control_layout.addWidget(self.heatmap_max_cols_spin)
        
        control_layout.addStretch()
        layout.addLayout(control_layout)
        
        # Область для тепловой карты
        self.heatmap_frame = QFrame()
        self.heatmap_layout = QVBoxLayout()
        self.heatmap_canvas = None
        self.heatmap_frame.setLayout(self.heatmap_layout)
        layout.addWidget(self.heatmap_frame)
        
        self.heatmap_tab.setLayout(layout)
    
    def setup_line_tab(self):
        layout = QVBoxLayout()
        
        # Управление
        control_layout = QHBoxLayout()
        control_layout.addWidget(QLabel('Данные:'))
        
        self.line_data_combo = QComboBox()
        self.line_data_combo.currentTextChanged.connect(self.update_line_columns)
        control_layout.addWidget(self.line_data_combo)
        
        control_layout.addWidget(QLabel('Столбец:'))
        self.line_column_combo = QComboBox()
        self.line_column_combo.currentTextChanged.connect(self.update_line_plot)
        control_layout.addWidget(self.line_column_combo)
        
        self.line_smooth_check = QPushButton('Сглаживание')
        self.line_smooth_check.setCheckable(True)
        self.line_smooth_check.clicked.connect(self.update_line_plot)
        control_layout.addWidget(self.line_smooth_check)
        
        self.line_max_points_spin = QSpinBox()
        self.line_max_points_spin.setRange(100, 100000)
        self.line_max_points_spin.setValue(10000)
        self.line_max_points_spin.valueChanged.connect(self.update_line_plot)
        control_layout.addWidget(QLabel('Макс. точек:'))
        control_layout.addWidget(self.line_max_points_spin)
        
        control_layout.addStretch()
        layout.addLayout(control_layout)
        
        # Область для графика
        self.line_frame = QFrame()
        self.line_layout = QVBoxLayout()
        self.line_canvas = None
        self.line_frame.setLayout(self.line_layout)
        layout.addWidget(self.line_frame)
        
        self.line_tab.setLayout(layout)
    
    def setup_log_tab(self):
        layout = QVBoxLayout()
        
        # Заголовок
        title_label = QLabel("Ход работы - Лог действий пользователя")
        title_label.setStyleSheet("font-size: 16px; font-weight: bold; padding: 10px;")
        layout.addWidget(title_label)
        
        # Текстовое поле для лога
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setStyleSheet("font-family: Consolas, Monaco, monospace; font-size: 12px;")
        layout.addWidget(self.log_text)
        
        # Кнопки управления логом
        button_layout = QHBoxLayout()
        
        self.clear_log_btn = QPushButton('Очистить лог')
        self.clear_log_btn.clicked.connect(self.clear_log)
        button_layout.addWidget(self.clear_log_btn)
        
        self.save_log_btn = QPushButton('Сохранить лог')
        self.save_log_btn.clicked.connect(self.save_log)
        button_layout.addWidget(self.save_log_btn)
        
        self.clear_cache_btn = QPushButton('Очистить кэш')
        self.clear_cache_btn.clicked.connect(self.clear_cache)
        button_layout.addWidget(self.clear_cache_btn)
        
        button_layout.addStretch()
        layout.addLayout(button_layout)
        
        self.log_tab.setLayout(layout)
    
    def setup_memory_tab(self):
        layout = QVBoxLayout()
        
        title_label = QLabel("Управление памятью")
        title_label.setStyleSheet("font-size: 16px; font-weight: bold; padding: 10px;")
        layout.addWidget(title_label)
        
        # Информация о памяти
        self.memory_info_text = QTextEdit()
        self.memory_info_text.setReadOnly(True)
        layout.addWidget(self.memory_info_text)
        
        # Кнопки управления памятью
        button_layout = QHBoxLayout()
        
        self.refresh_memory_btn = QPushButton('Обновить информацию')
        self.refresh_memory_btn.clicked.connect(self.update_memory_info)
        button_layout.addWidget(self.refresh_memory_btn)
        
        self.free_memory_btn = QPushButton('Освободить память')
        self.free_memory_btn.clicked.connect(self.free_memory)
        button_layout.addWidget(self.free_memory_btn)
        
        self.clear_all_data_btn = QPushButton('Очистить все данные')
        self.clear_all_data_btn.clicked.connect(self.clear_all_data)
        button_layout.addWidget(self.clear_all_data_btn)
        
        button_layout.addStretch()
        layout.addLayout(button_layout)
        
        self.memory_tab.setLayout(layout)
        
    def log_action(self, action):
        """Добавление действия в лог"""
        timestamp = QDateTime.currentDateTime().toString("yyyy-MM-dd hh:mm:ss")
        log_entry = f"[{timestamp}] {action}"
        self.user_actions.append(log_entry)
        
        # Обновляем отображение лога
        if hasattr(self, 'log_text'):
            self.log_text.append(log_entry)
            cursor = self.log_text.textCursor()
            cursor.movePosition(cursor.End)
            self.log_text.setTextCursor(cursor)
    
    def clear_log(self):
        """Очистка лога"""
        self.user_actions.clear()
        self.log_text.clear()
        self.log_action("Лог очищен")
    
    def save_log(self):
        """Сохранение лога в файл"""
        file_path, _ = QFileDialog.getSaveFileName(
            self, 'Сохранить лог', 
            f'data_analysis_log_{datetime.now().strftime("%Y%m%d_%H%M%S")}.txt',
            'Text Files (*.txt)'
        )
        
        if file_path:
            try:
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write("Лог действий - Визуализация данных\n")
                    f.write("=" * 50 + "\n\n")
                    for action in self.user_actions:
                        f.write(action + "\n")
                self.log_action(f"Лог сохранен в файл: {file_path}")
                QMessageBox.information(self, 'Успех', 'Лог успешно сохранен!')
            except Exception as e:
                QMessageBox.critical(self, 'Ошибка', f'Не удалось сохранить лог: {str(e)}')
    
    def load_database(self):
        """Загрузка базы данных SQLite"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, 'Выберите файл базы данных', '', 
            'Database Files (*.db *.sqlite *.sqlite3);;All Files (*)'
        )
        
        if file_path:
            try:
                self.progress_bar.setVisible(True)
                self.progress_bar.setValue(0)
                
                self.db_connection = sqlite3.connect(file_path)
                self.load_table_list()
                
                if 'База данных' not in [self.source_combo.itemText(i) for i in range(self.source_combo.count())]:
                    self.source_combo.addItem('База данных')
                
                self.data_info_label.setText(f'БД: {os.path.basename(file_path)}')
                self.progress_bar.setValue(100)
                
                self.log_action(f"Загружена база данных: {os.path.basename(file_path)}")
                QMessageBox.information(self, 'Успех', 'База данных успешно загружена!')
                
            except Exception as e:
                self.log_action(f"Ошибка загрузки БД: {str(e)}")
                QMessageBox.critical(self, 'Ошибка', f'Не удалось загрузить базу данных: {str(e)}')
            finally:
                self.progress_bar.setVisible(False)
    
    def load_any_file(self):
        """Загрузка любого файла с поддержкой больших размеров"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, 'Выберите файл', '',
            'Все поддерживаемые файлы (*.csv *.parquet *.feather *.h5 *.pkl *.db *.sqlite *.sqlite3);;'
            'CSV Files (*.csv);;Parquet Files (*.parquet);;'
            'Feather Files (*.feather);;HDF5 Files (*.h5);;Pickle Files (*.pkl);;'
            'Database Files (*.db *.sqlite *.sqlite3);;All Files (*)'
        )
        
        if file_path:
            file_ext = os.path.splitext(file_path)[1].lower()
            file_size = os.path.getsize(file_path)
            
            # Для больших файлов показываем диалог опций
            if file_size > 100 * 1024 * 1024:  # > 100MB
                options_dialog = LargeFileOptionsDialog(self, file_path, file_size)
                if options_dialog.exec_() == QDialog.Accepted:
                    options = options_dialog.get_options()
                    self.start_file_loading(file_path, file_ext, options)
            else:
                # Для маленьких файлов используем стандартную загрузку
                if file_ext in ['.db', '.sqlite', '.sqlite3']:
                    self.load_database_specific(file_path)
                elif file_ext == '.csv':
                    self.load_csv_file(file_path)
                elif file_ext == '.parquet':
                    self.load_parquet_file(file_path)
                elif file_ext == '.feather':
                    self.load_feather_file(file_path)
                else:
                    # Пробуем загрузить как CSV
                    self.load_csv_file(file_path)
    
    def start_file_loading(self, file_path, file_ext, options):
        """Запуск загрузки файла в отдельном потоке"""
        # Отменяем предыдущую загрузку если есть
        if self.loader_thread and self.loader_thread.isRunning():
            self.loader_thread.terminate()
            self.loader_thread.wait()
        
        # Показываем прогресс
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.load_info_text.setVisible(True)
        self.load_info_text.clear()
        
        # Определяем тип файла
        if file_ext in ['.csv', '.txt']:
            file_type = 'csv'
        elif file_ext == '.parquet':
            file_type = 'parquet'
        elif file_ext == '.feather':
            file_type = 'feather'
        elif file_ext == '.h5':
            file_type = 'h5'
        elif file_ext == '.pkl':
            file_type = 'pkl'
        else:
            file_type = 'csv'  # По умолчанию
        
        # Подготавливаем параметры
        load_kwargs = {}
        
        if options['mode'] == 'Загрузка с лимитом строк':
            load_kwargs['row_limit'] = options.get('row_limit', 100000)
        elif options['mode'] == 'Случайная выборка':
            load_kwargs['sample_size'] = options.get('sample_size', 50000)
        
        if options['columns']:
            load_kwargs['usecols'] = options['columns']
        
        # Создаем и запускаем поток загрузки
        self.loader_thread = DataLoaderThread(file_path, file_type, **load_kwargs)
        self.loader_thread.progress.connect(self.progress_bar.setValue)
        self.loader_thread.finished.connect(self.on_file_loaded)
        self.loader_thread.error.connect(self.on_file_load_error)
        self.loader_thread.info.connect(self.on_load_info)
        self.loader_thread.start()
        
        self.log_action(f"Начата загрузка файла: {os.path.basename(file_path)}")
    
    def on_file_loaded(self, file_name, df):
        """Обработка загруженного файла"""
        self.progress_bar.setVisible(False)
        self.load_info_text.setVisible(False)
        
        # Сохраняем данные
        self.loaded_files[file_name] = df
        
        # Создаем выборку для отображения
        self.current_sample = self.create_sample(df)
        
        # Обновляем информацию о памяти
        memory_usage = df.memory_usage(deep=True).sum() / (1024 * 1024)
        self.memory_label.setText(f"Память: {memory_usage:.1f} MB")
        
        # Обновляем интерфейс
        self.update_source_combo()
        self.update_data_table_large()
        self.show_statistics_large(df)
        
        self.log_action(f"Файл {file_name} загружен: {len(df):,} строк, {len(df.columns)} столбцов")
        
        # Показываем уведомление
        QMessageBox.information(
            self, 
            'Успех', 
            f'Файл "{file_name}" успешно загружен!\n\n'
            f'Размер: {len(df):,} строк × {len(df.columns)} столбцов\n'
            f'Память: {memory_usage:.1f} MB'
        )
        
        # Обновляем информацию о памяти
        self.update_memory_info()
    
    def on_file_load_error(self, error_msg):
        """Обработка ошибки загрузки"""
        self.progress_bar.setVisible(False)
        self.load_info_text.setVisible(False)
        
        self.log_action(f"Ошибка загрузки файла: {error_msg}")
        QMessageBox.critical(self, 'Ошибка', f'Не удалось загрузить файл:\n{error_msg}')
    
    def on_load_info(self, info_msg):
        """Обработка информационных сообщений"""
        self.load_info_text.append(info_msg)
        
    def create_sample(self, df, sample_size=None):
        """Создание выборки из данных"""
        if sample_size is None:
            sample_size = self.sample_spinbox.value()
            
        if len(df) > sample_size:
            return df.sample(n=min(sample_size, len(df)), random_state=42)
        return df
    
    def load_csv_file(self, file_path):
        """Загрузка CSV файла с диалогом настроек"""
        file_size = os.path.getsize(file_path)
        
        if file_size > 100 * 1024 * 1024:  # > 100MB
            self.start_file_loading(file_path, '.csv', {})
        else:
            # Используем старую логику для маленьких файлов
            try:
                self.progress_bar.setVisible(True)
                self.progress_bar.setValue(0)
                
                # Автоматическое определение разделителя
                auto_delimiter = self.auto_detect_delimiter(file_path)
                
                # Показываем диалог настроек CSV
                encoding, delimiter, has_header = self.show_csv_options(file_path, auto_delimiter)
                if encoding is None:
                    self.progress_bar.setVisible(False)
                    return
                
                self.progress_bar.setValue(30)
                
                # Загружаем CSV
                df = pd.read_csv(
                    file_path, 
                    encoding=encoding,
                    delimiter=delimiter,
                    header=0 if has_header else None
                )
                
                self.progress_bar.setValue(70)
                
                # Оптимизируем память
                df = self.optimize_dataframe_simple(df)
                
                file_name = os.path.basename(file_path)
                self.loaded_files[file_name] = df
                self.current_sample = df.head(10000)
                
                self.update_source_combo()
                
                memory_usage = df.memory_usage(deep=True).sum() / (1024 * 1024)
                self.data_info_label.setText(f'CSV: {file_name} ({memory_usage:.1f} MB)')
                self.memory_label.setText(f"Память: {memory_usage:.1f} MB")
                self.progress_bar.setValue(100)
                
                self.log_action(f"Загружен CSV файл: {file_name} ({len(df)} строк, {len(df.columns)} столбцов)")
                
                QMessageBox.information(self, 'Успех', f'CSV файл "{file_name}" успешно загружен!')
                
            except Exception as e:
                self.log_action(f"Ошибка загрузки CSV: {str(e)}")
                QMessageBox.critical(self, 'Ошибка', f'Не удалось загрузить CSV файл: {str(e)}')
            finally:
                self.progress_bar.setVisible(False)
    
    def auto_detect_delimiter(self, file_path):
        """Автоматическое определение разделителя"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                first_line = f.readline()
            
            delimiters = [';', ',', '\t', '|']
            for delimiter in delimiters:
                if delimiter in first_line:
                    parts = first_line.split(delimiter)
                    if len(parts) > 1:
                        return delimiter
            
            return ';'
        except:
            return ';'
    
    def show_csv_options(self, file_path, auto_delimiter=';'):
        """Диалог выбора параметров CSV"""
        class CsvOptionsDialog(QDialog):
            def __init__(self, parent=None, file_path=None, auto_delimiter=';'):
                super().__init__(parent)
                self.setWindowTitle("Настройки импорта CSV")
                self.setModal(True)
                self.setMinimumWidth(500)
                
                layout = QFormLayout(self)
                
                self.encoding_combo = QComboBox()
                self.encoding_combo.addItems(['utf-8', 'cp1251', 'windows-1251', 'iso-8859-1', 'latin1'])
                layout.addRow("Кодировка:", self.encoding_combo)
                
                self.delimiter_combo = QComboBox()
                self.delimiter_combo.addItems([';', ',', '\t', '|', ':'])
                self.delimiter_combo.setEditable(True)
                index = self.delimiter_combo.findText(auto_delimiter)
                if index >= 0:
                    self.delimiter_combo.setCurrentIndex(index)
                else:
                    self.delimiter_combo.setCurrentText(auto_delimiter)
                layout.addRow("Разделитель:", self.delimiter_combo)
                
                self.header_check = QCheckBox()
                self.header_check.setChecked(True)
                layout.addRow("Первая строка - заголовок:", self.header_check)
                
                # Предпросмотр данных
                if file_path:
                    try:
                        preview_label = QLabel("Предпросмотр данных:")
                        preview_label.setStyleSheet("font-weight: bold;")
                        layout.addRow(preview_label)
                        
                        preview_display = QTextEdit()
                        preview_display.setMaximumHeight(120)
                        preview_display.setReadOnly(True)
                        preview_display.setStyleSheet("font-family: monospace; font-size: 10px;")
                        layout.addRow(preview_display)
                        
                        def update_preview():
                            try:
                                encoding = self.encoding_combo.currentText()
                                delimiter = self.delimiter_combo.currentText()
                                with open(file_path, 'r', encoding=encoding) as f:
                                    new_preview_lines = [f.readline().strip() for _ in range(6)]
                                new_preview_text = "\n".join(new_preview_lines)
                                preview_display.setPlainText(new_preview_text)
                            except:
                                preview_display.setPlainText("Ошибка чтения файла")
                        
                        self.encoding_combo.currentTextChanged.connect(update_preview)
                        self.delimiter_combo.currentTextChanged.connect(update_preview)
                        
                        # Первоначальное заполнение
                        update_preview()
                        
                    except Exception as e:
                        error_label = QLabel(f"Ошибка предпросмотра: {str(e)}")
                        layout.addRow(error_label)
                
                buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
                buttons.accepted.connect(self.accept)
                buttons.rejected.connect(self.reject)
                layout.addRow(buttons)
        
        dialog = CsvOptionsDialog(self, file_path, auto_delimiter)
        if dialog.exec_() == QDialog.Accepted:
            return (
                dialog.encoding_combo.currentText(),
                dialog.delimiter_combo.currentText(),
                dialog.header_check.isChecked()
            )
        return None, None, None
    
    def optimize_dataframe_simple(self, df):
        """Простая оптимизация данных"""
        if df.empty:
            return df
            
        # Оптимизация целых чисел
        for col in df.select_dtypes(include=['int']).columns:
            try:
                c_min = df[col].min()
                c_max = df[col].max()
                
                if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)
                else:
                    df[col] = df[col].astype(np.int64)
            except:
                pass
                
        return df
    
    def load_table_list(self):
        """Загрузка списка таблиц из базы данных"""
        if self.db_connection:
            try:
                cursor = self.db_connection.cursor()
                cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
                tables = cursor.fetchall()
                
                for table in tables:
                    self.loaded_files[table[0]] = None
                    
            except Exception as e:
                self.log_action(f"Ошибка загрузки списка таблиц: {str(e)}")
    
    def update_source_combo(self):
        """Обновление списка источников"""
        current_text = self.source_combo.currentText()
        self.source_combo.clear()
        self.source_combo.addItem("Выберите источник")
        
        # Проверяем, есть ли базы данных
        has_db = any(v is None for v in self.loaded_files.values())
        if has_db:
            self.source_combo.addItem('База данных')
            
        # Проверяем, есть ли загруженные файлы
        has_files = any(isinstance(v, pd.DataFrame) for v in self.loaded_files.values())
        if has_files:
            self.source_combo.addItem('Файлы')
            
        # Восстанавливаем предыдущий выбор если возможно
        if current_text and self.source_combo.findText(current_text) >= 0:
            self.source_combo.setCurrentText(current_text)
    
    def on_source_changed(self, source):
        """Обработчик изменения источника данных"""
        self.table_combo.clear()
        self.corr_data_combo.clear()
        self.heatmap_data_combo.clear()
        self.line_data_combo.clear()
        
        if source == 'База данных':
            for table_name, data in self.loaded_files.items():
                if data is None:  # Это таблица БД
                    self.table_combo.addItem(table_name)
                    self.corr_data_combo.addItem(table_name)
                    self.heatmap_data_combo.addItem(table_name)
                    self.line_data_combo.addItem(table_name)
                    
        elif source == 'Файлы':
            for file_name, df in self.loaded_files.items():
                if df is not None:  # Это загруженный файл
                    self.table_combo.addItem(file_name)
                    self.corr_data_combo.addItem(file_name)
                    self.heatmap_data_combo.addItem(file_name)
                    self.line_data_combo.addItem(file_name)
    
    def load_data(self, data_name):
        """Загрузка данных из выбранного источника"""
        if not data_name or data_name == "Выберите источник":
            return
            
        try:
            source_type = self.source_combo.currentText()
            
            if source_type == 'База данных':
                query = f"SELECT * FROM {data_name}"
                self.current_data = pd.read_sql_query(query, self.db_connection)
                
            elif source_type == 'Файлы':
                self.current_data = self.loaded_files.get(data_name)
            
            if self.current_data is not None:
                # Создаем выборку для отображения
                self.current_sample = self.create_sample(self.current_data)
                
                self.update_data_table_large()
                self.show_statistics_large(self.current_data)
                self.update_corr_plot()
                self.update_heatmap()
                self.update_line_columns()
                
                self.log_action(f"Загружены данные: {data_name} ({len(self.current_data):,} строк)")
                
        except Exception as e:
            self.log_action(f"Ошибка загрузки данных {data_name}: {str(e)}")
            QMessageBox.critical(self, 'Ошибка', f'Не удалось загрузить данные: {str(e)}')
    
    def update_data_table_large(self):
        """Обновление таблицы для больших данных"""
        if self.current_sample is None:
            return
            
        # Ограничиваем количество отображаемых строк
        display_rows = min(1000, len(self.current_sample))
        display_df = self.current_sample.head(display_rows)
        
        self.data_table.setRowCount(display_rows)
        self.data_table.setColumnCount(len(display_df.columns))
        self.data_table.setHorizontalHeaderLabels(display_df.columns)
        
        # Заполняем таблицу с пагинацией
        for row in range(display_rows):
            for col in range(len(display_df.columns)):
                item = QTableWidgetItem(str(display_df.iloc[row, col]))
                item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                self.data_table.setItem(row, col, item)
                
        self.data_table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        
        # Показываем информацию о выборке
        if len(self.current_data) > display_rows:
            self.data_info_label.setText(
                f"Показано {display_rows} из {len(self.current_data):,} строк "
                f"(выборка: {self.sample_spinbox.value():,})"
            )
    
    def show_statistics_large(self, df):
        """Статистика для больших данных"""
        if df is None or df.empty:
            self.stats_info_label.setText('Нет данных для отображения')
            return
            
        memory_usage = df.memory_usage(deep=True).sum() / (1024 * 1024)
        
        stats_text = f"""
        <h3>Статистика данных</h3>
        <b>Размер:</b> {len(df):,} строк × {len(df.columns)} столбцов<br>
        <b>Память:</b> {memory_usage:.1f} MB<br>
        <b>Выборка:</b> {len(self.current_sample):,} строк (для визуализации)<br>
        """
        
        # Быстрая статистика по типам данных
        dtypes = df.dtypes.value_counts()
        stats_text += "<b>Типы данных:</b><br>"
        for dtype, count in dtypes.items():
            stats_text += f"&nbsp;&nbsp;• {dtype}: {count} колонок<br>"
            
        # Основные метрики для числовых колонок
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            stats_text += f"<br><b>Числовые колонки ({len(numeric_cols)}):</b><br>"
            
            # Показываем только первые 5 для скорости
            for col in numeric_cols[:5]:
                try:
                    stats_text += f"&nbsp;&nbsp;• {col}: "
                    stats_text += f"min={df[col].min():.2f}, "
                    stats_text += f"max={df[col].max():.2f}, "
                    stats_text += f"mean={df[col].mean():.2f}<br>"
                except:
                    stats_text += f"&nbsp;&nbsp;• {col}: ошибка вычисления<br>"
                    
            if len(numeric_cols) > 5:
                stats_text += f"&nbsp;&nbsp;... и еще {len(numeric_cols) - 5} колонок<br>"
        
        # Информация о пропущенных значениях
        null_counts = df.isnull().sum()
        total_nulls = null_counts.sum()
        if total_nulls > 0:
            stats_text += f"<br><b>Пропущенные значения:</b> {total_nulls:,} всего<br>"
            for col in null_counts.nlargest(3).index:
                if null_counts[col] > 0:
                    stats_text += f"&nbsp;&nbsp;• {col}: {null_counts[col]:,} пропущенных<br>"
        
        self.stats_info_label.setText(stats_text)
        
    def update_corr_plot(self):
        """Обновление графика корреляции"""
        if self.current_data is None or self.corr_data_combo.currentText() == "":
            return
        
        try:
            # Очищаем предыдущий график
            if self.corr_canvas:
                self.corr_layout.removeWidget(self.corr_canvas)
                self.corr_canvas.deleteLater()
            
            # Используем выборку для больших данных
            if self.corr_use_sample_check.isChecked():
                data_for_corr = self.current_sample
            else:
                data_for_corr = self.current_data
                
            df = data_for_corr
            method = self.corr_method_combo.currentText()
            data_name = self.corr_data_combo.currentText()
            
            # Получаем матрицу корреляции через визуализатор
            corr_matrix = self.visualizer.create_correlation_plot_large(
                df, method, data_name
            )
            
            if corr_matrix is None:
                self.log_action("Недостаточно числовых столбцов для корреляции")
                return
            
            # Создаем график
            fig = Figure(figsize=(10, 8))
            canvas = FigureCanvas(fig)
            ax = fig.add_subplot(111)
            
            # Строим heatmap
            sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, ax=ax,
                       square=True, cbar_kws={"shrink": .8}, fmt='.2f')
            ax.set_title(f'Матрица корреляции ({method})')
            
            self.corr_layout.addWidget(canvas)
            self.corr_canvas = canvas
            canvas.draw()
            
            self.log_action(f"Построена матрица корреляции ({method}) на {len(df):,} строках")
            
        except Exception as e:
            self.log_action(f"Ошибка построения корреляции: {str(e)}")
    
    def update_heatmap(self):
        """Обновление тепловой карты"""
        if self.current_data is None or self.heatmap_data_combo.currentText() == "":
            return
        
        try:
            if self.heatmap_canvas:
                self.heatmap_layout.removeWidget(self.heatmap_canvas)
                self.heatmap_canvas.deleteLater()
            
            # Используем визуализатор для подготовки данных
            data_name = self.heatmap_data_combo.currentText()
            max_columns = self.heatmap_max_cols_spin.value()
            
            df_for_heatmap = self.visualizer.create_heatmap_large(
                self.current_sample,
                max_columns,
                data_name
            )
            
            if df_for_heatmap.empty:
                self.log_action("Нет числовых столбцов для тепловой карты")
                return
            
            fig = Figure(figsize=(12, 8))
            canvas = FigureCanvas(fig)
            ax = fig.add_subplot(111)
            
            # Строим тепловую карту
            sns.heatmap(df_for_heatmap, cmap='viridis', ax=ax, 
                       cbar_kws={'label': 'Значения'},
                       annot=self.heatmap_annot_check.isChecked())
            ax.set_title('Тепловая карта числовых данных')
            plt.xticks(rotation=45)
            plt.tight_layout()
            
            self.heatmap_layout.addWidget(canvas)
            self.heatmap_canvas = canvas
            canvas.draw()
            
            self.log_action(f"Построена тепловая карта ({len(df_for_heatmap)} строк, {len(df_for_heatmap.columns)} колонок)")
            
        except Exception as e:
            self.log_action(f"Ошибка построения тепловой карты: {str(e)}")
    
    def update_line_columns(self):
        """Обновление списка столбцов для линейного графика"""
        if self.current_data is None:
            return
        
        self.line_column_combo.clear()
        numeric_cols = self.current_data.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            self.line_column_combo.addItem(col)
            
        if len(numeric_cols) > 0:
            self.line_column_combo.setCurrentIndex(0)
    
    def update_line_plot(self):
        """Обновление линейного графика"""
        if (self.current_data is None or 
            self.line_data_combo.currentText() == "" or 
            self.line_column_combo.currentText() == ""):
            return
        
        try:
            if self.line_canvas:
                self.line_layout.removeWidget(self.line_canvas)
                self.line_canvas.deleteLater()
            
            column = self.line_column_combo.currentText()
            max_points = self.line_max_points_spin.value()
            
            # Получаем данные для графика
            y_data = self.visualizer.create_line_plot_large(
                self.current_data, 
                column, 
                max_points
            )
            
            if y_data is None:
                return
            
            fig = Figure(figsize=(12, 6))
            canvas = FigureCanvas(fig)
            ax = fig.add_subplot(111)
            
            # Данные для графика
            x_data = range(len(y_data))
            
            if self.line_smooth_check.isChecked():
                # Скользящее среднее для сглаживания
                window = min(50, len(y_data) // 20)
                if window > 1:
                    smoothed = pd.Series(y_data).rolling(window=window, center=True, min_periods=1).mean()
                    ax.plot(x_data, smoothed, 'r-', linewidth=2, label='Сглаженный')
                    ax.plot(x_data, y_data, 'b-', alpha=0.3, label='Исходный', linewidth=0.5)
                    ax.legend()
                else:
                    ax.plot(x_data, y_data, 'b-', linewidth=1)
            else:
                ax.plot(x_data, y_data, 'b-', linewidth=1)
            
            ax.set_title(f'Линейный график: {column}')
            ax.set_xlabel('Индекс')
            ax.set_ylabel(column)
            ax.grid(True, alpha=0.3)
            
            self.line_layout.addWidget(canvas)
            self.line_canvas = canvas
            canvas.draw()
            
            self.log_action(f"Построен линейный график для '{column}' ({len(y_data)} точек)")
            
        except Exception as e:
            self.log_action(f"Ошибка построения линейного графика: {str(e)}")
    
    def on_sample_size_changed(self, value):
        """Обработка изменения размера выборки"""
        if self.current_data is not None:
            self.current_sample = self.create_sample(self.current_data, value)
            self.update_data_table_large()
            self.update_corr_plot()
            self.update_heatmap()
            self.update_line_plot()
            
            self.log_action(f"Изменен размер выборки: {value:,} строк")
    
    def update_memory_info(self):
        """Обновление информации о памяти"""
        try:
            import psutil
            process = psutil.Process()
            memory_info = process.memory_info()
            
            total_memory = psutil.virtual_memory().total / (1024 * 1024 * 1024)
            used_memory = memory_info.rss / (1024 * 1024 * 1024)
            memory_percent = (used_memory / total_memory) * 100
            
            info_text = f"""
            <h3>Использование памяти</h3>
            <b>Общая память системы:</b> {total_memory:.2f} GB<br>
            <b>Используется приложением:</b> {used_memory:.2f} GB ({memory_percent:.1f}%)<br>
            <b>Загружено файлов:</b> {len([f for f in self.loaded_files.values() if f is not None])}<br>
            <b>Загружено таблиц БД:</b> {len([f for f in self.loaded_files.values() if f is None])}<br>
            """
            
            # Информация о загруженных данных
            if self.loaded_files:
                info_text += "<br><b>Детализация по данным:</b><br>"
                for name, data in self.loaded_files.items():
                    if isinstance(data, pd.DataFrame):
                        mem_usage = data.memory_usage(deep=True).sum() / (1024 * 1024)
                        info_text += f"&nbsp;&nbsp;• {name}: {len(data):,} строк, {mem_usage:.1f} MB<br>"
                    else:
                        info_text += f"&nbsp;&nbsp;• {name}: таблица БД<br>"
            
            self.memory_info_text.setHtml(info_text)
            
        except ImportError:
            self.memory_info_text.setText("Установите библиотеку psutil для отображения информации о памяти")
        except Exception as e:
            self.memory_info_text.setText(f"Ошибка получения информации о памяти: {str(e)}")
    
    def free_memory(self):
        """Освобождение памяти"""
        try:
            # Очищаем кэш
            self.clear_cache()
            
            # Сборка мусора
            gc.collect()
            
            # Очищаем текущие данные
            self.current_data = None
            self.current_sample = None
            
            self.log_action("Память освобождена")
            QMessageBox.information(self, 'Успех', 'Память успешно освобождена!')
            
            # Обновляем информацию
            self.update_memory_info()
            
        except Exception as e:
            QMessageBox.critical(self, 'Ошибка', f'Не удалось освободить память: {str(e)}')
    
    def clear_all_data(self):
        """Очистка всех данных"""
        reply = QMessageBox.question(
            self, 'Подтверждение',
            'Вы уверены, что хотите очистить все данные?\nЭто действие нельзя отменить.',
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            # Закрываем соединение с БД
            if self.db_connection:
                self.db_connection.close()
                self.db_connection = None
            
            # Очищаем все данные
            self.loaded_files.clear()
            self.current_data = None
            self.current_sample = None
            
            # Очищаем интерфейс
            self.source_combo.clear()
            self.source_combo.addItem("Выберите источник")
            
            self.table_combo.clear()
            self.corr_data_combo.clear()
            self.heatmap_data_combo.clear()
            self.line_data_combo.clear()
            
            self.data_table.setRowCount(0)
            self.data_table.setColumnCount(0)
            
            self.stats_info_label.setText('Данные не загружены')
            self.data_info_label.setText('Данные не загружены')
            self.memory_label.setText('Память: --')
            
            # Очищаем графики
            for canvas_attr in ['corr_canvas', 'heatmap_canvas', 'line_canvas']:
                if hasattr(self, canvas_attr) and getattr(self, canvas_attr):
                    getattr(self, canvas_attr).deleteLater()
                    setattr(self, canvas_attr, None)
            
            # Освобождаем память
            gc.collect()
            
            self.log_action("Все данные очищены")
            QMessageBox.information(self, 'Успех', 'Все данные успешно очищены!')
            
            self.update_memory_info()
    
    def clear_cache(self):
        """Очистка кэша"""
        try:
            import shutil
            if os.path.exists(self.data_cache.cache_dir):
                shutil.rmtree(self.data_cache.cache_dir)
                os.makedirs(self.data_cache.cache_dir, exist_ok=True)
                
            self.log_action("Кэш очищен")
            QMessageBox.information(self, 'Успех', 'Кэш успешно очищен!')
            
        except Exception as e:
            QMessageBox.critical(self, 'Ошибка', f'Не удалось очистить кэш: {str(e)}')
    
    def closeEvent(self, event):
        """Обработка закрытия приложения"""
        # Останавливаем поток загрузки если он работает
        if self.loader_thread and self.loader_thread.isRunning():
            self.loader_thread.terminate()
            self.loader_thread.wait()
        
        # Очищаем память
        self.free_memory()
        
        # Закрываем соединение с БД
        if self.db_connection:
            self.db_connection.close()
        
        self.log_action("Приложение закрыто")
        event.accept()

# ============================================
# Запуск приложения
# ============================================

def main():
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    
    # Настройка стиля
    app.setStyleSheet("""
        QMainWindow {
            background-color: #f0f0f0;
        }
        QPushButton {
            background-color: #4CAF50;
            color: white;
            border: none;
            padding: 8px 16px;
            border-radius: 4px;
            font-weight: bold;
        }
        QPushButton:hover {
            background-color: #45a049;
        }
        QPushButton:pressed {
            background-color: #3d8b40;
        }
        QTabWidget::pane {
            border: 1px solid #cccccc;
            background-color: white;
        }
        QTabBar::tab {
            background-color: #e0e0e0;
            padding: 8px 16px;
            margin-right: 2px;
        }
        QTabBar::tab:selected {
            background-color: white;
            font-weight: bold;
        }
        QTableWidget {
            gridline-color: #dddddd;
            alternate-background-color: #f9f9f9;
        }
        QTableWidget::item {
            padding: 4px;
        }
    """)
    
    window = DataVisualizationApp()
    window.show()
    sys.exit(app.exec_())

if __name__ == '__main__':
    main()