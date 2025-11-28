import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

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
    def __init__(self, df, target_columns, exclude_columns=None):
        """
        Args:
            df: Original dataframe
            target_columns: Columns to potentially add missingness to
            exclude_columns: Columns to exclude from missingness (e.g., outcome variables)
        """
        self.df_original = df.copy()
        self.target_columns = target_columns
        self.exclude_columns = exclude_columns if exclude_columns is not None else []

    def apply_missingness(self, missing_rate=0.1, seed=42):
        """
        Apply MCAR missingness to specified columns.
        
        Args:
            missing_rate: Proportion of values to make missing (0-1)
            seed: Random seed for reproducibility
            
        Returns:
            df_missing: DataFrame with missing values
            mask_dict: Dictionary mapping column names to indices of missing values
        """
        np.random.seed(seed)
        df = self.df_original.copy()
        mask_dict = {}

        # Determine which columns to apply missingness to
        cols_to_miss = [col for col in self.target_columns 
                        if col not in self.exclude_columns and col in df.columns]

        for col in cols_to_miss:
            n = len(df)
            n_missing = int(missing_rate * n)
            if n_missing > 0:
                missing_indices = np.random.choice(df.index, size=n_missing, replace=False)
                df.loc[missing_indices, col] = np.nan
                mask_dict[col] = missing_indices

        print(f"✅ Applied {missing_rate*100:.1f}% missingness to {len(cols_to_miss)} columns")
        return df, mask_dict


class Imputer:
    """
    Comprehensive imputation framework with multiple methods and evaluation.
    """
    def __init__(self, df_missing, df_original=None, target_columns=None, 
                 exclude_columns=None, mask_dict=None):
        """
        Args:
            df_missing: DataFrame with missing values to impute
            df_original: Original complete DataFrame (for evaluation)
            target_columns: Columns to impute
            exclude_columns: Columns to exclude from imputation (e.g., outcome variables)
            mask_dict: Dictionary of artificially created missing value locations
        """
        self.df_missing = df_missing.copy()
        self.df_original = df_original.copy() if df_original is not None else df_missing.copy()
        self.target_columns = target_columns if target_columns is not None else list(df_missing.columns)
        self.exclude_columns = exclude_columns if exclude_columns is not None else []
        self.mask_dict = mask_dict if mask_dict is not None else {}

    def _get_numeric_categorical(self, df):
        """Separate numeric and categorical columns."""
        # Exclude protected columns
        cols_to_process = [col for col in df.columns if col not in self.exclude_columns]
        df_subset = df[cols_to_process]
        
        df_num = df_subset.select_dtypes(include=[np.number])
        df_cat = df_subset.select_dtypes(exclude=[np.number])
        return df_num, df_cat

    def impute(self, num_method='mean', cat_method='most_frequent', verbose=True):
        """
        Impute missing values using specified methods.
        
        Args:
            num_method: 'mean', 'median', 'knn', or 'mice'
            cat_method: 'most_frequent' or 'missing_token'
            verbose: Print progress
            
        Returns:
            df_imputed: DataFrame with imputed values
        """
        df = self.df_missing.copy()
        df_num, df_cat = self._get_numeric_categorical(df)

        # Numeric imputation
        if len(df_num.columns) > 0:
            if num_method == 'mean':
                num_imp = SimpleImputer(strategy='mean').fit_transform(df_num)
            elif num_method == 'median':
                num_imp = SimpleImputer(strategy='median').fit_transform(df_num)
            elif num_method == 'knn':
                num_imp = KNNImputer(n_neighbors=5).fit_transform(df_num)
            elif num_method == 'mice':
                num_imp = IterativeImputer(
                    estimator=ExtraTreesRegressor(n_estimators=10, max_depth=5, random_state=0),
                    max_iter=10, random_state=0, skip_complete=True
                ).fit_transform(df_num)
            else:
                raise ValueError(f"Unsupported numeric imputation method: {num_method}")

            df_num_imp = pd.DataFrame(num_imp, columns=df_num.columns, index=df_num.index)
        else:
            df_num_imp = pd.DataFrame(index=df.index)

        # Categorical imputation
        if len(df_cat.columns) > 0:
            if cat_method == 'most_frequent':
                cat_imp = SimpleImputer(strategy='most_frequent').fit_transform(df_cat)
            elif cat_method == 'missing_token':
                cat_imp = SimpleImputer(strategy='constant', fill_value='missing').fit_transform(df_cat)
            else:
                raise ValueError(f"Unsupported categorical imputation method: {cat_method}")

            df_cat_imp = pd.DataFrame(cat_imp, columns=df_cat.columns, index=df_cat.index)
        else:
            df_cat_imp = pd.DataFrame(index=df.index)

        # Preserve excluded columns
        if self.exclude_columns:
            df_excluded = df[self.exclude_columns]
            df_final = pd.concat([df_num_imp, df_cat_imp, df_excluded], axis=1)
        else:
            df_final = pd.concat([df_num_imp, df_cat_imp], axis=1)

        # Restore original column order
        df_final = df_final[df.columns]

        if verbose:
            print(f"✅ Imputation complete: {num_method} (numeric), {cat_method} (categorical)")
        
        return df_final
    def preprocess_for_model(self, df, exc, corr_threshold=0.7):

      df = df.copy()
  
      # Drop excluded columns
      dff = df.drop(columns=exc)
  
      # Separate numeric and categorical
      df_num, df_cat = self._get_numeric_categorical(dff)
  
      # ---- Scale numeric ----
      if len(df_num.columns) > 0:
          scaler = StandardScaler()
          df_num_scaled = pd.DataFrame(
              scaler.fit_transform(df_num),
              columns=df_num.columns,
              index=df.index
          )
      else:
          df_num_scaled = pd.DataFrame(index=df.index)
  
      # ---- One-hot encode categorical ----
      if len(df_cat.columns) > 0:
          encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
          cat_encoded = encoder.fit_transform(df_cat)
          cat_cols = encoder.get_feature_names_out(df_cat.columns)
          df_cat_encoded = pd.DataFrame(cat_encoded, columns=cat_cols, index=df.index)
      else:
          df_cat_encoded = pd.DataFrame(index=df.index)
  
      # Combine numeric + categorical
      df_combined = pd.concat([df_num_scaled, df_cat_encoded], axis=1)
  
      # ---- Drop highly correlated columns ----
      corr_matrix = df_combined.corr().abs()
      upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
      to_drop = [col for col in upper.columns if any(upper[col] > corr_threshold)]
  
      df_final = df_combined.drop(columns=to_drop)
  
      # ---- Add survival columns back ----
      survival_cols = ['Patient ID', 'OS.time', 'OS']
      df_final = pd.concat([df_final, df[survival_cols]], axis=1)
  
      print(f"✅ Preprocessing complete. Dropped {len(to_drop)} highly correlated features.")
      return df_final, to_drop, corr_matrix


    def evaluate(self, df_imputed):
        """
        Evaluate imputation quality using the mask dictionary.
        
        Args:
            df_imputed: DataFrame with imputed values
            
        Returns:
            Dictionary of evaluation metrics
        """
        if not self.mask_dict:
            raise ValueError("No mask_dict provided. Cannot evaluate without known missing locations.")

        rmse_list, mae_list = [], []
        norm_rmse_list, norm_mae_list = [], []
        cat_acc_list = []

        df_num, df_cat = self._get_numeric_categorical(df_imputed)

        # Evaluate numeric columns
        for col in df_num.columns:
            if col not in self.mask_dict or len(self.mask_dict[col]) == 0:
                continue
            
            idx = self.mask_dict[col]
            y_true = self.df_original.loc[idx, col].values
            y_pred = df_imputed.loc[idx, col].values
            
            # Remove any NaN values that might still exist
            valid_mask = ~(np.isnan(y_true) | np.isnan(y_pred))
            if valid_mask.sum() == 0:
                continue
                
            y_true = y_true[valid_mask]
            y_pred = y_pred[valid_mask]
            
            rmse = np.sqrt(mean_squared_error(y_true, y_pred))
            mae = mean_absolute_error(y_true, y_pred)
            
            col_range = self.df_original[col].max() - self.df_original[col].min()
            norm_rmse = rmse / col_range if col_range > 0 else 0
            norm_mae = mae / col_range if col_range > 0 else 0

            rmse_list.append(rmse)
            mae_list.append(mae)
            norm_rmse_list.append(norm_rmse)
            norm_mae_list.append(norm_mae)

        # Evaluate categorical columns
        for col in df_cat.columns:
            if col not in self.mask_dict or len(self.mask_dict[col]) == 0:
                continue
            
            idx = self.mask_dict[col]
            y_true = self.df_original.loc[idx, col].values
            y_pred = df_imputed.loc[idx, col].values
            
            # Remove any missing values
            valid_mask = pd.notna(y_true) & pd.notna(y_pred)
            if valid_mask.sum() == 0:
                continue
                
            y_true = y_true[valid_mask]
            y_pred = y_pred[valid_mask]
            
            acc = accuracy_score(y_true, y_pred)
            cat_acc_list.append(acc)

        return {
            'RMSE': np.mean(rmse_list) if rmse_list else np.nan,
            'MAE': np.mean(mae_list) if mae_list else np.nan,
            'Norm_RMSE': np.mean(norm_rmse_list) if norm_rmse_list else np.nan,
            'Norm_MAE': np.mean(norm_mae_list) if norm_mae_list else np.nan,
            'Cat_Accuracy': np.mean(cat_acc_list) if cat_acc_list else np.nan,
        }

def compare_imputation_methods(df, target_cols, exclude_cols, 
                                missing_rates=[0.1, 0.15, 0.2], 
                                num_methods=['mean','knn', 'mice'],
                                cat_methods=['most_frequent', 'missing_token'],
                                seed=42):
    """
    Compare different imputation methods across various missingness rates.
    
    Args:
        df: Original complete DataFrame
        target_cols: Columns to apply missingness to
        exclude_cols: Columns to exclude (e.g., outcome variables)
        missing_rates: List of missingness proportions to test
        num_methods: List of numeric imputation methods
        cat_methods: List of categorical imputation methods
        seed: Random seed
        
    Returns:
        results_df: DataFrame with comparison results
    """
    results = []

    for mr in missing_rates:
        print(f"\n{'='*60}")
        print(f"Testing missingness rate: {mr*100:.1f}%")
        print(f"{'='*60}")
        
        # Generate missingness
        rm = RandomMissingness(df, target_cols, exclude_cols)
        df_missing, mask_dict = rm.apply_missingness(missing_rate=mr, seed=seed)

        for num_m in num_methods:
            for cat_m in cat_methods:
                print(f"  - {num_m} + {cat_m}... ", end='')
                
                try:
                    # Create imputer with original data for evaluation
                    imp = Imputer(df_missing, df_original=df, 
                                 target_columns=target_cols,
                                 exclude_columns=exclude_cols,
                                 mask_dict=mask_dict)
                    
                    # Impute
                    df_imputed = imp.impute(num_method=num_m, cat_method=cat_m, verbose=False)
                    
                    # Evaluate
                    metrics = imp.evaluate(df_imputed)

                    results.append({
                        'missing_rate': mr,
                        'numeric_method': num_m,
                        'categorical_method': cat_m,
                        'RMSE': metrics['RMSE'],
                        'MAE': metrics['MAE'],
                        'Norm_RMSE': metrics['Norm_RMSE'],
                        'Norm_MAE': metrics['Norm_MAE'],
                        'Cat_Accuracy': metrics['Cat_Accuracy']
                    })
                    print("✓")
                    
                except Exception as e:
                    print(f"✗ Error: {str(e)}")
                    results.append({
                        'missing_rate': mr,
                        'numeric_method': num_m,
                        'categorical_method': cat_m,
                        'RMSE': np.nan,
                        'MAE': np.nan,
                        'Norm_RMSE': np.nan,
                        'Norm_MAE': np.nan,
                        'Cat_Accuracy': np.nan
                    })

    results_df = pd.DataFrame(results)
    print(f"\n✅ Comparison complete! {len(results)} experiments run.")
    return results_df


def plot_comparison_results(results_df, metric='Norm_RMSE', figsize=(14, 10)):
    """
    Visualize imputation comparison results.
    
    Args:
        results_df: Results from compare_imputation_methods
        metric: Metric to plot ('Norm_RMSE', 'Norm_MAE', 'Cat_Accuracy', etc.)
        figsize: Figure size
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # Plot 1: Line plot by missing rate
    for num_m in results_df['numeric_method'].unique():
        for cat_m in results_df['categorical_method'].unique():
            subset = results_df[
                (results_df['numeric_method'] == num_m) & 
                (results_df['categorical_method'] == cat_m)
            ]
            label = f"{num_m}+{cat_m}"
            axes[0].plot(subset['missing_rate'], subset[metric], marker='o', label=label)
    
    axes[0].set_xlabel('Missing Rate')
    axes[0].set_ylabel(metric)
    axes[0].set_title(f'{metric} vs Missing Rate')
    axes[0].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    axes[0].grid(True, alpha=0.3)
    
    # Plot 2: Bar plot comparison at highest missing rate
    max_rate = results_df['missing_rate'].max()
    subset = results_df[results_df['missing_rate'] == max_rate].copy()
    subset['method'] = subset['numeric_method'] + '+' + subset['categorical_method']
    
    axes[1].bar(range(len(subset)), subset[metric])
    axes[1].set_xticks(range(len(subset)))
    axes[1].set_xticklabels(subset['method'], rotation=45, ha='right')
    axes[1].set_ylabel(metric)
    axes[1].set_title(f'{metric} at {max_rate*100:.0f}% Missing Rate')
    axes[1].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.show()