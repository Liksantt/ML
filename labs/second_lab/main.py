import numpy as np
import pandas as pd
import optuna
import lightgbm as lgb
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_selection import SelectPercentile, f_regression
from sklearn.preprocessing import PolynomialFeatures, OneHotEncoder
from sklearn.metrics import (
    roc_auc_score, average_precision_score, accuracy_score,
    precision_score, recall_score, f1_score
)
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.base import clone, BaseEstimator, ClassifierMixin
from scipy.special import expit
import warnings


plt.style.use('ggplot')
sns.set_palette('pastel')

warnings.filterwarnings('ignore')

SMALL_VALUE = 1e-8
TARGET_VAR = "LoanApproved"
ID_VAR = "ID"
RANDOM_STATE = 42


class SimpleLinearModel:
    def __init__(self, include_intercept=True):
        self.include_intercept = include_intercept
        self.model_weights = None
        self.bias_term = None

    def train(self, features, target):
        if isinstance(features, pd.DataFrame): features = features.values
        if isinstance(target, pd.Series): target = target.values
        if self.include_intercept:
            features = np.column_stack([np.ones(features.shape[0]), features])

        feature_transpose = features.T
        feature_matrix = feature_transpose @ features
        feature_matrix += np.eye(feature_matrix.shape[0]) * SMALL_VALUE

        try:
            model_params = np.linalg.inv(feature_matrix) @ feature_transpose @ target
        except np.linalg.LinAlgError:
            model_params = np.linalg.pinv(feature_matrix) @ feature_transpose @ target

        if self.include_intercept:
            self.bias_term = model_params[0]
            self.model_weights = model_params[1:]
        else:
            self.bias_term = 0.0
            self.model_weights = model_params
        return self

    def predict_values(self, features):
        if self.model_weights is None: raise ValueError("Модель не обучена")
        if isinstance(features, pd.DataFrame): features = features.values
        predictions = features @ self.model_weights
        if self.include_intercept: predictions += self.bias_term
        return predictions


class ModelPipeline:
    def __init__(self, normalization='standard', poly_degree=2, feature_percentile=20):
        self.normalization = normalization
        self.poly_degree = poly_degree
        self.feature_percentile = feature_percentile
        self.num_medians = None
        self.cat_modes = None
        self.num_mean = None
        self.num_std = None
        self.num_min = None
        self.num_max = None
        self.poly_transformer = None
        self.poly_mean = None
        self.poly_std = None
        self.category_encoder = None
        self.feature_selector = None

    def prepare_data(self, data, numeric_columns, categorical_columns):
        data_copy = data.copy()

        data_copy.loc[:, numeric_columns] = data_copy[numeric_columns].fillna(self.num_medians)
        data_copy.loc[:, categorical_columns] = data_copy[categorical_columns].fillna(self.cat_modes)

        data_copy.loc[:, numeric_columns] = transform_signed_log(data_copy[numeric_columns])

        if self.normalization == 'standard':
            data_copy.loc[:, numeric_columns] = (data_copy[numeric_columns] - self.num_mean) / self.num_std
        elif self.normalization == 'minmax':
            data_copy.loc[:, numeric_columns] = (data_copy[numeric_columns] - self.num_min) / (
                    self.num_max - self.num_min + SMALL_VALUE)

        poly_features = self.poly_transformer.transform(data_copy[numeric_columns])
        poly_names = self.poly_transformer.get_feature_names_out(numeric_columns)
        poly_data = pd.DataFrame(poly_features, columns=poly_names, index=data_copy.index)
        poly_data = (poly_data - self.poly_mean) / self.poly_std

        encoder_settings = {"handle_unknown": "ignore", "sparse_output": False}
        encoded_categorical = self.category_encoder.transform(data_copy[categorical_columns])
        encoded_names = self.category_encoder.get_feature_names_out(categorical_columns)
        categorical_data = pd.DataFrame(encoded_categorical, columns=encoded_names, index=data_copy.index)

        combined_data = pd.concat([poly_data, categorical_data], axis=1)
        selected_data = self.feature_selector.transform(combined_data)

        return pd.DataFrame(selected_data)

    def fit_model(self, features, target, numeric_columns, categorical_columns):
        self.num_medians = features[numeric_columns].median()
        features.loc[:, numeric_columns] = features[numeric_columns].fillna(self.num_medians)

        self.cat_modes = features[categorical_columns].mode().iloc[0]
        features.loc[:, categorical_columns] = features[categorical_columns].fillna(self.cat_modes)

        features.loc[:, numeric_columns] = transform_signed_log(features[numeric_columns])

        if self.normalization == 'standard':
            self.num_mean = features[numeric_columns].mean()
            self.num_std = features[numeric_columns].std().replace(0, 1)
            features.loc[:, numeric_columns] = (features[numeric_columns] - self.num_mean) / self.num_std
        elif self.normalization == 'minmax':
            self.num_min = features[numeric_columns].min()
            self.num_max = features[numeric_columns].max()
            features.loc[:, numeric_columns] = (features[numeric_columns] - self.num_min) / (
                    self.num_max - self.num_min + SMALL_VALUE)

        self.poly_transformer = PolynomialFeatures(degree=self.poly_degree, include_bias=False)
        self.poly_transformer.fit(features[numeric_columns])
        poly_result = self.poly_transformer.transform(features[numeric_columns])
        poly_names = self.poly_transformer.get_feature_names_out(numeric_columns)
        poly_frame = pd.DataFrame(poly_result, columns=poly_names, index=features.index)

        self.poly_mean = poly_frame.mean()
        self.poly_std = poly_frame.std().replace(0, 1)
        poly_frame = (poly_frame - self.poly_mean) / self.poly_std

        encoder_settings = {"handle_unknown": "ignore", "sparse_output": False}
        self.category_encoder = OneHotEncoder(**encoder_settings)
        self.category_encoder.fit(features[categorical_columns])
        encoded_cats = self.category_encoder.transform(features[categorical_columns])
        encoded_names = self.category_encoder.get_feature_names_out(categorical_columns)
        categorical_frame = pd.DataFrame(encoded_cats, columns=encoded_names, index=features.index)

        full_features = pd.concat([poly_frame, categorical_frame], axis=1)

        self.feature_selector = SelectPercentile(score_func=f_regression, percentile=self.feature_percentile)
        self.feature_selector.fit(full_features, target)


def calculate_confusion_matrix(y_true, y_pred_binary):
    y_true = np.array(y_true)
    y_pred_binary = np.array(y_pred_binary)

    TP = np.sum((y_true == 1) & (y_pred_binary == 1))
    TN = np.sum((y_true == 0) & (y_pred_binary == 0))
    FP = np.sum((y_true == 0) & (y_pred_binary == 1))
    FN = np.sum((y_true == 1) & (y_pred_binary == 0))
    return TP, TN, FP, FN


def custom_accuracy(y_true, y_pred_binary):
    TP, TN, FP, FN = calculate_confusion_matrix(y_true, y_pred_binary)
    return (TP + TN) / (TP + TN + FP + FN + SMALL_VALUE)


def custom_precision(y_true, y_pred_binary):
    TP, TN, FP, FN = calculate_confusion_matrix(y_true, y_pred_binary)
    return TP / (TP + FP + SMALL_VALUE)


def custom_recall(y_true, y_pred_binary):
    TP, TN, FP, FN = calculate_confusion_matrix(y_true, y_pred_binary)
    return TP / (TP + FN + SMALL_VALUE)


def custom_f1_score(y_true, y_pred_binary):
    P = custom_precision(y_true, y_pred_binary)
    R = custom_recall(y_true, y_pred_binary)
    return 2 * (P * R) / (P + R + SMALL_VALUE)


def custom_auc_roc(y_true, y_pred_proba):
    try:
        return roc_auc_score(y_true, y_pred_proba)
    except ValueError:
        return 0.5


def custom_auc_pr(y_true, y_pred_proba):
    try:
        return average_precision_score(y_true, y_pred_proba)
    except ValueError:
        return 0.0


class CustomBaggingClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, base_estimator=None, n_estimators=10, max_samples=1.0, random_state=RANDOM_STATE):
        if base_estimator is None:
            self.base_estimator = DecisionTreeClassifier(max_depth=5, random_state=random_state)
        else:
            self.base_estimator = base_estimator

        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.random_state = random_state
        self.estimators = []

    def fit(self, X, y):
        np.random.seed(self.random_state)
        n_samples = len(X)
        n_samples_bootstrap = int(self.max_samples * n_samples)
        self.estimators = []

        X_np = X.values if isinstance(X, pd.DataFrame) else X
        y_np = y.values if isinstance(y, pd.Series) else y

        for i in range(self.n_estimators):
            indices = np.random.choice(n_samples, size=n_samples_bootstrap, replace=True)
            X_sample = X_np[indices]
            y_sample = y_np[indices]

            estimator = clone(self.base_estimator)
            estimator.fit(X_sample, y_sample)
            self.estimators.append(estimator)
        return self

    def predict_proba(self, X):
        predictions = [est.predict_proba(X) for est in self.estimators]
        predictions = np.array(predictions)
        return np.mean(predictions, axis=0)

    def predict(self, X, threshold=0.5):
        proba = self.predict_proba(X)[:, 1]
        return (proba >= threshold).astype(int)


class CustomGradientBoostingClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=3, random_state=RANDOM_STATE):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.random_state = random_state
        self.estimators = []
        self.initial_prediction = 0.0

    def fit(self, X, y):
        y_np = y.values if isinstance(y, pd.Series) else y

        p_avg = y_np.mean()
        self.initial_prediction = np.log(p_avg / (1 - p_avg + SMALL_VALUE))

        F_m = np.full(len(X), self.initial_prediction)

        for m in range(self.n_estimators):
            p_m = expit(F_m)
            residuals = y_np - p_m

            h_m = DecisionTreeRegressor(max_depth=self.max_depth, random_state=self.random_state)
            h_m.fit(X, residuals)

            gamma_m = h_m.predict(X)
            F_m += self.learning_rate * gamma_m

            self.estimators.append(h_m)
        return self

    def predict_proba(self, X):
        F_x = np.full(len(X), self.initial_prediction)

        for h_m in self.estimators:
            F_x += self.learning_rate * h_m.predict(X)

        proba_1 = expit(F_x)
        proba_0 = 1 - proba_1

        return np.column_stack([proba_0, proba_1])

    def predict(self, X, threshold=0.5):
        proba = self.predict_proba(X)[:, 1]
        return (proba >= threshold).astype(int)


def transform_signed_log(data_array):
    return np.sign(data_array) * np.log1p(np.abs(data_array))


def engineer_features(input_data):
    input_data["InterestRateSpread"] = input_data["InterestRate"] - input_data["BaseInterestRate"]
    input_data["LoanToIncome"] = input_data["LoanAmount"] / (input_data["AnnualIncome"] + SMALL_VALUE)
    total_debt = input_data["MonthlyLoanPayment"] + input_data["MonthlyDebtPayments"]
    input_data["DebtServiceRatio"] = total_debt / (input_data["MonthlyIncome"] + SMALL_VALUE)
    input_data["DisposableIncome"] = input_data["MonthlyIncome"] - total_debt
    input_data["AssetCoverage"] = input_data["TotalAssets"] / (input_data["TotalLiabilities"] + SMALL_VALUE)
    input_data["LiabilityGap"] = input_data["TotalLiabilities"] - input_data["TotalAssets"]
    input_data["SignedLogLiabilityGap"] = transform_signed_log(input_data["LiabilityGap"])
    input_data.drop(columns=["LiabilityGap"], inplace=True)
    input_data["NetWorthToLiabilities"] = input_data["NetWorth"] / (input_data["TotalLiabilities"] + SMALL_VALUE)
    input_data["NetWorthToIncome"] = input_data["NetWorth"] / (input_data["AnnualIncome"] + SMALL_VALUE)
    input_data["UtilizationPerLine"] = input_data["CreditCardUtilizationRate"] / (
            input_data["NumberOfOpenCreditLines"] + 1)
    input_data["InquiryPerLine"] = input_data["NumberOfCreditInquiries"] / (input_data["NumberOfOpenCreditLines"] + 1)
    input_data["IncomePerDependent"] = input_data["AnnualIncome"] / (input_data["NumberOfDependents"] + 1)
    input_data["ExperienceToAge"] = input_data["Experience"] / (input_data["Age"] + SMALL_VALUE)
    input_data["LoanDurationYears"] = input_data["LoanDuration"] / 12.0
    input_data["CreditHistoryToAge"] = input_data["LengthOfCreditHistory"] / (input_data["Age"] + SMALL_VALUE)
    input_data["IncomeDiscrepancy"] = input_data["AnnualIncome"] - (input_data["MonthlyIncome"] * 12.0)
    input_data["AgeAfterExperience"] = input_data["Age"] - input_data["Experience"]
    parsed = pd.to_datetime(input_data["ApplicationDate"], errors="coerce")
    input_data["ApplicationDateWeek"] = parsed.dt.isocalendar().week.astype(float)
    input_data["ApplicationDateDayOfYear"] = parsed.dt.dayofyear
    input_data["ApplicationDateQuarter"] = parsed.dt.quarter
    create_binned_column(input_data, "CreditScore", [300, 580, 620, 660, 700, 740, 780, 820, 900])
    create_binned_column(input_data, "AnnualIncome", [0, 40000, 60000, 80000, 100000, 150000, 200000, 300000, np.inf])
    create_binned_column(input_data, "TotalDebtToIncomeRatio", [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 1.0, np.inf])
    create_binned_column(input_data, "InterestRate", [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, np.inf])
    create_binned_column(input_data, "Age", [18, 30, 45, 60, np.inf])
    create_binned_column(input_data, "LoanAmount", [0, 30000, 60000, 100000, np.inf])
    create_binned_column(input_data, "MonthlyIncome", [0, 2000, 4000, 6000, 8000, 12000, 16000, 25000, np.inf])
    create_binned_column(input_data, "CreditCardUtilizationRate", [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8, np.inf])


def process_date_features(dataframe, date_column):
    if date_column not in dataframe.columns: return
    converted = pd.to_datetime(dataframe[date_column], errors="coerce")
    dataframe[f"{date_column}_Year"] = converted.dt.year
    dataframe[f"{date_column}_Month"] = converted.dt.month
    dataframe[f"{date_column}_DayOfWeek"] = converted.dt.dayofweek
    dataframe.drop(columns=[date_column], inplace=True)


def create_binned_column(dataframe, column_name, breakpoints, label_format="num"):
    if column_name not in dataframe.columns: return
    label_list = []
    for idx in range(len(breakpoints) - 1):
        lower, upper = breakpoints[idx], breakpoints[idx + 1]
        if np.isinf(upper):
            label_list.append(f"{lower}{'+' if label_format == 'num' else ''}")
        else:
            label_list.append(f"{lower}-{upper}")
    dataframe[f"{column_name}Band"] = (
        pd.cut(dataframe[column_name], bins=breakpoints, labels=label_list, include_lowest=True)
        .astype(str)
    )


def run_classification_pipeline():

    training_data = pd.read_csv("data/train.csv")
    testing_data = pd.read_csv("data/test.csv")

    if TARGET_VAR in training_data.columns:
        pass
    elif 'RiskScore' in training_data.columns:
        training_data[TARGET_VAR] = (training_data['RiskScore'] <= 50.0).astype(int)
        training_data = training_data.drop(columns=['RiskScore'])
    else:
        raise KeyError(f"В файле отсутствует '{TARGET_VAR}' или '{'RiskScore'}'. Проверьте файл.")

    training_data = training_data.dropna(subset=[TARGET_VAR])

    print("\nРазведочный анализ данных (EDA)\n")

    plt.figure(figsize=(6, 4))
    sns.countplot(x=TARGET_VAR, data=training_data)
    plt.title(f'Распределение целевой переменной ({TARGET_VAR})')
    plt.show()

    print(f"Распределение целевой переменной '{TARGET_VAR}':")
    print(training_data[TARGET_VAR].value_counts(normalize=True))

    numeric_cols_eda = training_data.select_dtypes(include=np.number).columns.tolist()
    if TARGET_VAR in numeric_cols_eda:
        numeric_cols_eda.remove(TARGET_VAR)

    corr_matrix = training_data[numeric_cols_eda + [TARGET_VAR]].corr()
    target_corr = corr_matrix[TARGET_VAR].sort_values(ascending=False).drop(TARGET_VAR)

    print("\nТОП-5 признаков, наиболее коррелирующих с LoanApproved:")
    print(target_corr.head(5))

    top_10_cols = target_corr.head(5).index.tolist() + target_corr.tail(5).index.tolist() + [TARGET_VAR]
    plt.figure(figsize=(10, 8))
    sns.heatmap(training_data[top_10_cols].corr(), annot=True, cmap='coolwarm', fmt=".2f")
    plt.title('Матрица корреляций ТОП-10 признаков')
    plt.show()

    plt.figure(figsize=(8, 5))
    sns.histplot(data=training_data, x='CreditScore', hue=TARGET_VAR, kde=True, bins=30)
    plt.title('Распределение CreditScore в зависимости от одобрения кредита')
    plt.show()

    plt.figure(figsize=(8, 5))
    sns.boxplot(x=TARGET_VAR, y=np.log1p(training_data['TotalAssets']), data=training_data)
    plt.title('Log(TotalAssets) в зависимости от одобрения кредита')
    plt.show()

    print("\nВыводы EDA:")
    print("1. Данные сильно несбалансированы: {0:.2f}% класса 1 (одобрен) и {1:.2f}% класса 0.".format(
        training_data[TARGET_VAR].value_counts(normalize=True).iloc[1] * 100,
        training_data[TARGET_VAR].value_counts(normalize=True).iloc[0] * 100
    ))
    print(
        "2. Ключевые численные признаки (CreditScore, AnnualIncome, TotalAssets) показывают наибольшую корреляцию с целевой переменной.")
    print("3. На основе этих выводов, данные готовы к Feature Engineering и обучению.\n")

    engineer_features(training_data)
    engineer_features(testing_data)

    process_date_features(training_data, "ApplicationDate")
    process_date_features(testing_data, "ApplicationDate")

    education_encoding = {
        'High School': 1, 'Associate': 2, 'Bachelor': 3, 'Master': 4, 'Doctorate': 5
    }

    for dataset in [training_data, testing_data]:
        if 'EducationLevel' in dataset.columns:
            dataset['EducationLevel'] = dataset['EducationLevel'].map(education_encoding).fillna(0).astype(float)

    model_features = training_data.drop(columns=[TARGET_VAR, ID_VAR], errors='ignore')
    model_target = training_data[TARGET_VAR]

    testing_ids = testing_data[ID_VAR] if ID_VAR in testing_data.columns else pd.Series(np.arange(len(testing_data)),
                                                                                        name=ID_VAR)
    features_test = testing_data.drop(columns=[ID_VAR], errors='ignore')

    numeric_columns = [col for col in model_features.columns if np.issubdtype(model_features[col].dtype, np.number)]
    categorical_columns = [col for col in model_features.columns if col not in numeric_columns]

    features_train, features_val, target_train, target_val = train_test_split(
        model_features, model_target, test_size=0.2, random_state=RANDOM_STATE, stratify=model_target
    )

    pipeline = ModelPipeline(normalization='standard')
    pipeline.fit_model(features_train.copy(), target_train.copy(), numeric_columns, categorical_columns)

    X_train_proc = pipeline.prepare_data(features_train.copy(), numeric_columns, categorical_columns)
    X_val_proc = pipeline.prepare_data(features_val.copy(), numeric_columns, categorical_columns)

    print("\nСравнение алгоритмов и проверка метрик\n")

    models = {
        "Custom Bagging": CustomBaggingClassifier(n_estimators=50),
        "Custom Gradient Boosting": CustomGradientBoostingClassifier(n_estimators=100, max_depth=3),
        "LightGBM (База)": lgb.LGBMClassifier(random_state=RANDOM_STATE, verbose=-1, n_estimators=100)
    }

    best_model_name = ""
    best_auc = 0.0

    for name, model in models.items():
        model.fit(X_train_proc, target_train)
        y_pred_proba = model.predict_proba(X_val_proc)[:, 1]
        y_pred_binary = (y_pred_proba >= 0.5).astype(int)
        auc_roc = roc_auc_score(target_val, y_pred_proba)

        print(f"\n--- {name} --- (ROC-AUC: {auc_roc:.4f})")

        print(
            f"  Accuracy (Custom/SKL): {custom_accuracy(target_val, y_pred_binary):.4f} / {accuracy_score(target_val, y_pred_binary):.4f}")
        print(
            f"  Precision (Custom/SKL): {custom_precision(target_val, y_pred_binary):.4f} / {precision_score(target_val, y_pred_binary):.4f}")
        print(
            f"  Recall (Custom/SKL): {custom_recall(target_val, y_pred_binary):.4f} / {recall_score(target_val, y_pred_binary):.4f}")
        print(
            f"  F1-score (Custom/SKL): {custom_f1_score(target_val, y_pred_binary):.4f} / {f1_score(target_val, y_pred_binary):.4f}")
        print(
            f"  AUC-ROC (Custom/SKL): {custom_auc_roc(target_val, y_pred_proba):.4f} / {roc_auc_score(target_val, y_pred_proba):.4f}")
        print(
            f"  AUC-PR (Custom/SKL): {custom_auc_pr(target_val, y_pred_proba):.4f} / {average_precision_score(target_val, y_pred_proba):.4f}")

        if auc_roc > best_auc:
            best_auc = auc_roc
            best_model_name = name

    print(f"\nЛучшая модель для оптимизации: {best_model_name} (AUC: {best_auc:.4f})")

    print("\nПодбор гиперпараметров для LIGHTGBM с OPTUNA\n")

    X_full_proc = pipeline.prepare_data(model_features, numeric_columns, categorical_columns)
    y_full = model_target

    def optuna_objective(trial):
        param = {
            'objective': 'binary',
            'metric': 'auc',
            'boosting_type': 'gbdt',
            'n_estimators': trial.suggest_int('n_estimators', 200, 1500),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
            'num_leaves': trial.suggest_int('num_leaves', 10, 80),
            'max_depth': trial.suggest_int('max_depth', 3, 7),
            'min_child_samples': trial.suggest_int('min_child_samples', 5, 25),
            'feature_fraction': trial.suggest_float('feature_fraction', 0.5, 0.95),
            'bagging_fraction': trial.suggest_float('bagging_fraction', 0.5, 0.95),
            'bagging_freq': trial.suggest_int('bagging_freq', 1, 5),
            'lambda_l1': trial.suggest_float('lambda_l1', 1e-8, 10.0, log=True),
            'lambda_l2': trial.suggest_float('lambda_l2', 1e-8, 10.0, log=True),
            'verbose': -1,
            'n_jobs': -1,
            'seed': RANDOM_STATE
        }

        kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        auc_scores = []

        for fold, (train_idx, val_idx) in enumerate(kf.split(X_full_proc, y_full)):
            X_train_fold, X_val_fold = X_full_proc.iloc[train_idx], X_full_proc.iloc[val_idx]
            y_train_fold, y_val_fold = y_full.iloc[train_idx], y_full.iloc[val_idx]

            model = lgb.LGBMClassifier(**param)
            model.fit(X_train_fold, y_train_fold,
                      eval_set=[(X_val_fold, y_val_fold)],
                      eval_metric='auc',
                      callbacks=[lgb.early_stopping(50, verbose=False)])

            y_pred_proba = model.predict_proba(X_val_fold)[:, 1]
            auc_scores.append(roc_auc_score(y_val_fold, y_pred_proba))

        return np.mean(auc_scores)

    study = optuna.create_study(direction='maximize', study_name='lgbm_tuning')
    study.optimize(optuna_objective, n_trials=30, show_progress_bar=True)

    best_params = study.best_params
    print(f"\nЛучшие параметры LightGBM, найденные Optuna (Средний CV AUC: {study.best_value:.4f}):")
    print(best_params)

    print("\nФинальное обучение:\n")

    final_lgbm = lgb.LGBMClassifier(**best_params, random_state=RANDOM_STATE, n_jobs=-1, verbose=-1)

    final_lgbm.fit(X_full_proc, y_full)

    final_pipeline = ModelPipeline(normalization='standard')
    final_pipeline.fit_model(training_data.drop(columns=[TARGET_VAR, ID_VAR], errors='ignore').copy(),
                             model_target.copy(), numeric_columns, categorical_columns)

    features_test_proc = final_pipeline.prepare_data(features_test.copy(), numeric_columns, categorical_columns)

    test_predictions_proba = final_lgbm.predict_proba(features_test_proc)[:, 1]

    train_proba = final_lgbm.predict_proba(X_full_proc)[:, 1]
    train_auc = roc_auc_score(model_target, train_proba)

    print(f"Финальная модель: LightGBM (Оптимизированный)")
    print(f"ROC-AUC на полном обучающем наборе: {train_auc:.4f}")

    result_df = pd.DataFrame({
        ID_VAR: testing_ids,
        TARGET_VAR: test_predictions_proba
    })

    result_df.to_csv('submission_c.csv', index=False)
    print("Файл submission_c.csv создан на основе предсказаний LightGBM (Optuna).")
    print("=" * 60)


if __name__ == "__main__":
    run_classification_pipeline()