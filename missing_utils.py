import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer

from sklearn.ensemble import ExtraTreesRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error, accuracy_score


class RandomMissingness:
    """
    Generates Missing Completely At Random (MCAR) missingness.
    """
    def __init__(self, df, target_columns,tar2):
        self.df_original = df.copy()
        self.target_columns = target_columns
        self.tar2=tar2

    def apply_missingness(self, missing_rate=0.1, seed=42):
        np.random.seed(seed)
        df = self.df_original.copy()
        mask_dict = {}

        for col in df.columns:
            if col in self.tar2:
                continue
            n = len(df)
            missing_indices = np.random.choice(df.index, size=int(missing_rate * n), replace=False)
            df.loc[missing_indices, col] = np.nan
            mask_dict[col] = missing_indices

        return df, mask_dict


class Imputer:
    def __init__(self, df, target_columns,tar2, mask_dict=None):
        self.df_original = df.copy()
        self.df = df.copy()
        self.target_columns = target_columns
        self.target_columns2=tar2
        self.mask_dict = mask_dict if mask_dict is not None else {}

    def _get_numeric_categorical(self, df):
        df_num = df.select_dtypes(include=[np.number])
        df_cat = df.select_dtypes(exclude=[np.number])
        return df_num, df_cat

    def impute(self, num_method='mean', cat_method='most_frequent'):
        df_num, df_cat = self._get_numeric_categorical(self.df)

        # Numeric imputation
        if num_method == 'mean':
            num_imp = SimpleImputer(strategy='mean').fit_transform(df_num)
        elif num_method == 'knn':
            num_imp = KNNImputer(n_neighbors=5).fit_transform(df_num)
        elif num_method == 'mice':
            num_imp = IterativeImputer(
                estimator=ExtraTreesRegressor(n_estimators=10, max_depth=5, random_state=0),
                max_iter=5, random_state=0, skip_complete=True
            ).fit_transform(df_num)
        else:
            raise ValueError("Unsupported numeric imputation method")

        # Categorical imputation
        if cat_method == 'most_frequent':
            cat_imp = SimpleImputer(strategy='most_frequent').fit_transform(df_cat)
        elif cat_method == 'missing_token':
            cat_imp = SimpleImputer(strategy='constant', fill_value='missing').fit_transform(df_cat)
        else:
            raise ValueError("Unsupported categorical imputation method")

        # Convert back to DataFrame
        df_num_imp = pd.DataFrame(num_imp, columns=df_num.columns, index=df_num.index)
        df_cat_imp = pd.DataFrame(cat_imp, columns=df_cat.columns, index=df_cat.index)

        target_df = self.df_original[self.tar2]

        # Keep original column order
        df_final = pd.concat([df_num_imp, df_cat_imp, target_df], axis=1)
        return df_final

    def preprocess_for_model(self, df, corr_threshold=0.7):
        df = df.copy()
        df_num, df_cat = self._get_numeric_categorical(df)

        # Normalize numeric columns
        scaler = StandardScaler()
        df_num_scaled = pd.DataFrame(scaler.fit_transform(df_num), columns=df_num.columns, index=df.index)

        # One-hot encode categorical columns
        encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
        cat_encoded = encoder.fit_transform(df_cat)
        cat_cols = encoder.get_feature_names_out(df_cat.columns)
        df_cat_encoded = pd.DataFrame(cat_encoded, columns=cat_cols, index=df.index)

        # Combine
        df_combined = pd.concat([df_num_scaled, df_cat_encoded], axis=1)

        # Drop highly correlated columns
        corr_matrix = df_combined.corr().abs()
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        to_drop = [col for col in upper.columns if any(upper[col] > corr_threshold)]
        df_final = df_combined.drop(columns=to_drop)

        return df_final, to_drop, corr_matrix

    def evaluate(self, imputed_df):
        rmse_list, mae_list = [], []
        norm_rmse_list, norm_mae_list = [], []
        cat_acc_list = []

        df_num, df_cat = self._get_numeric_categorical(imputed_df)

        # Evaluate numeric
        for col in df_num.columns:
            idx = self.mask_dict.get(col, [])
            if len(idx) == 0:
                continue
            y_true = self.df_original.loc[idx, col]
            y_pred = imputed_df.loc[idx, col]
            rmse = np.sqrt(mean_squared_error(y_true, y_pred))
            mae = mean_absolute_error(y_true, y_pred)
            col_range = self.df_original[col].max() - self.df_original[col].min()
            norm_rmse = rmse / col_range if col_range != 0 else rmse
            norm_mae = mae / col_range if col_range != 0 else mae

            rmse_list.append(rmse)
            mae_list.append(mae)
            norm_rmse_list.append(norm_rmse)
            norm_mae_list.append(norm_mae)

        # Evaluate categorical
        for col in df_cat.columns:
            idx = self.mask_dict.get(col, [])
            if len(idx) == 0:
                continue
            y_true = self.df_original.loc[idx, col]
            y_pred = imputed_df.loc[idx, col]
            acc = accuracy_score(y_true, y_pred)
            cat_acc_list.append(acc)

        return {
            'Norm_RMSE': np.mean(norm_rmse_list) if norm_rmse_list else np.nan,
            'Norm_MAE': np.mean(norm_mae_list) if norm_mae_list else np.nan,
            'Cat_Accuracy': np.mean(cat_acc_list) if cat_acc_list else np.nan,
            'RMSE': np.mean(rmse_list) if rmse_list else np.nan,
            'MAE': np.mean(mae_list) if mae_list else np.nan
        }


    
    
    
