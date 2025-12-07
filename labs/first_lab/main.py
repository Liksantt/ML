import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectPercentile, f_regression
from sklearn.preprocessing import PolynomialFeatures, OneHotEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
import warnings

warnings.filterwarnings('ignore')

SMALL_VALUE = 1e-3


class SimpleLinearModel:
    def __init__(self, include_intercept=True):
        self.include_intercept = include_intercept
        self.model_weights = None
        self.bias_term = None

    def train(self, features, target):
        if isinstance(features, pd.DataFrame):
            features = features.values
        if isinstance(target, pd.Series):
            target = target.values

        if self.include_intercept:
            features = np.column_stack([np.ones(features.shape[0]), features])

        feature_transpose = features.T
        feature_matrix = feature_transpose @ features

        feature_matrix += np.eye(feature_matrix.shape[0]) * 1e-8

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
        if self.model_weights is None:
            raise ValueError("Модель не обучена")

        if isinstance(features, pd.DataFrame):
            features = features.values

        predictions = features @ self.model_weights

        if self.include_intercept:
            predictions += self.bias_term

        return predictions


class ModelPipeline:
    def __init__(self, normalization='standard'):
        self.normalization = normalization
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
        self.regression_model = None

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

        encoded_categorical = self.category_encoder.transform(data_copy[categorical_columns])
        encoded_names = self.category_encoder.get_feature_names_out(categorical_columns)
        categorical_data = pd.DataFrame(encoded_categorical, columns=encoded_names, index=data_copy.index)

        combined_data = pd.concat([poly_data, categorical_data], axis=1)
        selected_data = self.feature_selector.transform(combined_data)

        return selected_data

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

        self.poly_transformer = PolynomialFeatures(degree=2, include_bias=False)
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

        self.feature_selector = SelectPercentile(score_func=f_regression, percentile=20)
        self.feature_selector.fit(full_features, target)
        selected_features = self.feature_selector.transform(full_features)

        self.regression_model = SimpleLinearModel(include_intercept=True)
        self.regression_model.train(selected_features, target)

    def generate_predictions(self, features, numeric_columns, categorical_columns):
        processed_data = self.prepare_data(features, numeric_columns, categorical_columns)
        return self.regression_model.predict_values(processed_data)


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

def transform_signed_log(data_array):
    return np.sign(data_array) * np.log1p(np.abs(data_array))


def process_date_features(dataframe, date_column):
    if date_column not in dataframe.columns:
        return
    converted = pd.to_datetime(dataframe[date_column], errors="coerce")
    dataframe[f"{date_column}_Year"] = converted.dt.year
    dataframe[f"{date_column}_Month"] = converted.dt.month
    dataframe[f"{date_column}_DayOfWeek"] = converted.dt.dayofweek
    dataframe.drop(columns=[date_column], inplace=True)


def create_binned_column(dataframe, column_name, breakpoints, label_format="num"):
    if column_name not in dataframe.columns:
        return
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


def execute_modeling():
    target_var = "RiskScore"
    id_var = "ID"

    training_data = pd.read_csv("data/train.csv")
    testing_data = pd.read_csv("data/test.csv")

    training_data = training_data.dropna(subset=[target_var])
    training_data = training_data[training_data[target_var].abs() <= 200].reset_index(drop=True)
    training_data[target_var] = training_data[target_var].clip(0.0, 100.0)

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

    model_features = training_data.drop(columns=[target_var])
    if id_var in model_features.columns:
        model_features = model_features.drop(columns=[id_var])

    model_target = training_data[target_var]

    testing_ids = (
        testing_data[id_var]
        if id_var in testing_data.columns
        else pd.Series(np.arange(len(testing_data)), name=id_var)
    )

    features_test = (
        testing_data.drop(columns=[id_var])
        if id_var in testing_data.columns
        else testing_data.copy()
    )

    numeric_columns = [col for col in model_features.columns if np.issubdtype(model_features[col].dtype, np.number)]
    categorical_columns = [col for col in model_features.columns if col not in numeric_columns]

    full_features = model_features.copy()
    full_target = model_target.copy()

    features_train, features_val, target_train, target_val = train_test_split(
        full_features, full_target, test_size=0.2, random_state=42
    )

    pipeline = ModelPipeline(normalization='standard')
    pipeline.fit_model(features_train.copy(), target_train.copy(), numeric_columns, categorical_columns)

    validation_predictions = pipeline.generate_predictions(features_val.copy(), numeric_columns, categorical_columns)

    mse_val = mean_squared_error(target_val, validation_predictions)
    mae_val = mean_absolute_error(target_val, validation_predictions)
    r2_val = r2_score(target_val, validation_predictions)

    print(f"MSE: {mse_val:.4f}")
    print(f"MAE: {mae_val:.4f}")
    print(f"R2: {r2_val:.4f}")
    print("-" * 60)

    final_pipeline = ModelPipeline(normalization='standard')
    final_pipeline.fit_model(full_features.copy(), full_target.copy(), numeric_columns, categorical_columns)

    test_predictions = final_pipeline.generate_predictions(features_test.copy(), numeric_columns, categorical_columns)
    test_predictions = np.clip(test_predictions, 0.0, 100.0)

    result_df = pd.DataFrame({
        id_var: testing_ids,
        target_var: test_predictions
    })

    result_df.to_csv('submission.csv', index=False)
    print("Файл submission.csv создан")


if __name__ == "__main__":
    execute_modeling()