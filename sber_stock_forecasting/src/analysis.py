import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import logging
import os

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def plot_correlation_matrix(df, feature_cols, save_path='reports/correlation_matrix.png', top_n=20):
    """
    Строит и сохраняет корреляционную матрицу для топ-N признаков.
    
    Args:
        df (pd.DataFrame): DataFrame с признаками.
        feature_cols (list): Список колонок-признаков.
        save_path (str): Путь для сохранения графика.
        top_n (int): Количество признаков для отображения (топ по дисперсии).
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # Выбираем топ-N признаков по дисперсии (самые информативные)
    variances = df[feature_cols].var().sort_values(ascending=False)
    top_features = variances.head(top_n).index.tolist()
    
    # Вычисляем корреляционную матрицу
    corr_matrix = df[top_features].corr()
    
    # Визуализация
    plt.figure(figsize=(14, 12))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    
    sns.heatmap(
        corr_matrix, 
        mask=mask, 
        cmap='RdBu_r', 
        center=0, 
        annot=True, 
        fmt='.2f', 
        square=True, 
        linewidths=0.5,
        cbar_kws={"shrink": 0.8}
    )
    
    plt.title(f'Correlation Matrix (Top {top_n} Features by Variance)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    
    logging.info(f"Корреляционная матрица сохранена в {save_path}")
    
    # Выводим самые сильные корреляции
    logging.info("\n--- TOP 10 STRONGEST CORRELATIONS ---")
    
    corr_pairs = []
    for i in range(len(corr_matrix.columns)):
        for j in range(i+1, len(corr_matrix.columns)):
            corr_pairs.append({
                'feature1': corr_matrix.columns[i],
                'feature2': corr_matrix.columns[j],
                'correlation': abs(corr_matrix.iloc[i, j]),
                'value': corr_matrix.iloc[i, j]
            })
    
    corr_df = pd.DataFrame(corr_pairs).sort_values('correlation', ascending=False)
    
    for idx, row in corr_df.head(10).iterrows():
        logging.info(f"{row['feature1']:25} & {row['feature2']:25} = {row['value']:+.3f}")
    
    logging.info("-------------------------------------\n")
    
    return corr_matrix


def perform_shap_analysis(model, X_test, feature_names, horizon, save_path='reports', sample_size=500):
    """
    Выполняет SHAP-анализ для модели CatBoost.
    
    Args:
        model: Обученная модель CatBoost.
        X_test (pd.DataFrame): Тестовые данные.
        feature_names (list): Список имен признаков.
        horizon (int): Горизонт предсказания (1 или 5 дней).
        save_path (str): Путь для сохранения графиков.
        sample_size (int): Размер выборки для SHAP (для ускорения).
    """
    os.makedirs(save_path, exist_ok=True)
    
    logging.info(f"Начало SHAP-анализа для горизонта {horizon} день...")
    
    # Берем подвыборку для ускорения
    if len(X_test) > sample_size:
        X_sample = X_test.sample(n=sample_size, random_state=42)
        logging.info(f"Используем выборку из {sample_size} строк для SHAP")
    else:
        X_sample = X_test
    
    # Создаем SHAP explainer для CatBoost
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)
    
    # 1. Summary plot (важность признаков + направление влияния)
    plt.figure(figsize=(12, 10))
    shap.summary_plot(
        shap_values, 
        X_sample, 
        plot_type="dot", 
        show=False,
        max_display=15
    )
    plt.title(f'SHAP Summary Plot (Horizon: {horizon} Day)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    summary_path = os.path.join(save_path, f'shap_summary_{horizon}d.png')
    plt.savefig(summary_path, dpi=300)
    plt.close()
    logging.info(f"SHAP summary plot сохранен в {summary_path}")
    
    # 2. Bar plot (среднее влияние признаков)
    plt.figure(figsize=(10, 8))
    shap.summary_plot(
        shap_values, 
        X_sample, 
        plot_type="bar", 
        show=False,
        max_display=15
    )
    plt.title(f'SHAP Feature Importance (Horizon: {horizon} Day)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    bar_path = os.path.join(save_path, f'shap_importance_{horizon}d.png')
    plt.savefig(bar_path, dpi=300)
    plt.close()
    logging.info(f"SHAP bar plot сохранен в {bar_path}")
    
    # 3. Dependence plots для топ-5 признаков
    top_indices = np.argsort(np.abs(shap_values).mean(0))[-5:][::-1]
    top_features = [X_sample.columns[i] for i in top_indices]
    
    for feature in top_features:
        plt.figure(figsize=(10, 6))
        shap.dependence_plot(
            feature, 
            shap_values, 
            X_sample, 
            show=False
        )
        plt.title(f'SHAP Dependence: {feature} (Horizon: {horizon} Day)', fontsize=12, fontweight='bold')
        plt.tight_layout()
        dep_path = os.path.join(save_path, f'shap_dependence_{horizon}d_{feature}.png')
        plt.savefig(dep_path, dpi=300)
        plt.close()
        logging.info(f"SHAP dependence plot для {feature} сохранен в {dep_path}")
    
    # 4. Выводим интерпретацию топ-5 признаков
    logging.info(f"\n--- SHAP INTERPRETATION (Horizon: {horizon} Day) ---")
    
    mean_shap = np.abs(shap_values).mean(0)
    top_5_idx = np.argsort(mean_shap)[-5:][::-1]
    
    for idx in top_5_idx:
        feature_name = X_sample.columns[idx]
        avg_shap = mean_shap[idx]
        
        # Определяем направление влияния
        feature_values = X_sample[feature_name].values
        shap_for_feature = shap_values[:, idx]
        
        correlation = np.corrcoef(feature_values, shap_for_feature)[0, 1]
        
        if correlation > 0.3:
            direction = "ПОЛОЖИТЕЛЬНОЕ (рост признака -> рост вероятности)"
        elif correlation < -0.3:
            direction = "ОТРИЦАТЕЛЬНОЕ (рост признака -> падение вероятности)"
        else:
            direction = "НЕЛИНЕЙНОЕ (зависит от значения)"
        
        logging.info(f"\n{feature_name}:")
        logging.info(f"  Средняя важность SHAP: {avg_shap:.4f}")
        logging.info(f"  Направление влияния: {direction}")
        logging.info(f"  Корреляция с SHAP: {correlation:+.3f}")
        logging.info(f"  Диапазон значений: [{feature_values.min():.2f}, {feature_values.max():.2f}]")
    
    logging.info("\n----------------------------------------------\n")
    
    return shap_values


def generate_analysis_report(df, models, feature_cols, horizons=[1, 5], save_dir='reports'):
    """
    Генерирует полный аналитический отчет: корреляции + SHAP для всех моделей.
    
    Args:
        df (pd.DataFrame): DataFrame с признаками.
        models (dict): Словарь моделей {horizon: model}.
        feature_cols (list): Список колонок-признаков.
        horizons (list): Список горизонтов.
        save_dir (str): Директория для сохранения отчетов.
    """
    logging.info("="*60)
    logging.info("НАЧАЛО ГЕНЕРАЦИИ АНАЛИТИЧЕСКОГО ОТЧЕТА")
    logging.info("="*60)
    
    # 1. Корреляционная матрица
    plot_correlation_matrix(df, feature_cols, save_path=os.path.join(save_dir, 'correlation_matrix.png'))
    
    # 2. SHAP-анализ для каждого горизонта
    for h in horizons:
        if h in models:
            perform_shap_analysis(
                model=models[h],
                X_test=df[feature_cols],
                feature_names=feature_cols,
                horizon=h,
                save_path=save_dir
            )
    
    logging.info("="*60)
    logging.info("АНАЛИТИЧЕСКИЙ ОТЧЕТ СГЕНЕРИРОВАН")
    logging.info("="*60)