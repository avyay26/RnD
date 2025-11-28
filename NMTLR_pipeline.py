import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

import torch
import torchtuples as tt

from pycox.models import MTLR
from pycox.evaluation import EvalSurv


class NMTLR_my:
    """
    Neural Multi-Task Logistic Regression (MTLR) pipeline using pycox.
    Includes preprocessing, model training, prediction, and evaluation.
    """

    def __init__(self, df, target_cols, clinical_cols):
        self.df = df
        self.target_cols = target_cols
        self.clinical_cols = clinical_cols

        # Placeholders
        self.labtrans = None
        self.net = None
        self.model = None
        self.log = None

        self.x_train = self.x_val = self.x_test = None
        self.y_train = self.y_val = None
        self.durations_test = self.events_test = None

    # ------------------------------------------------------------------
    def preprocess(self, exc=None, test_size=0.2, num_durations=10):

        df = self.df.copy()

        # 1. Drop excluded columns
        if exc is not None:
            df = df.drop(columns=exc, errors="ignore")

        # 2. Drop Patient ID if exists
        if "Patient ID" in df.columns:
            df = df.drop(columns=["Patient ID"])

        # 3. Separate targets
        y_time = df["OS.time"]
        y_event = df["OS"].astype(int)

        # 4. Features only
        df_features = df.drop(columns=["OS.time", "OS"])

        # 5. One-hot encode categorical
        df_features = pd.get_dummies(df_features, drop_first=True)

        # 6. Scale numerics only
        num_cols = df_features.select_dtypes(include=["float64", "int64"]).columns

        scaler = StandardScaler()
        df_features[num_cols] = scaler.fit_transform(df_features[num_cols])

        # ALL FEATURES MUST BE float32 (critical for torchtuples)
        df_features = df_features.astype("float32")

        # 7. Reassemble processed dataframe
        df_processed = pd.concat([df_features, y_time, y_event], axis=1)

        # 8. Split
        df_train, df_temp = train_test_split(df_processed, test_size=test_size, random_state=42)
        df_val, df_test = train_test_split(df_temp, test_size=0.5, random_state=42)

        # 9. Extract numpy matrices
        X_train = df_train.drop(columns=["OS.time", "OS"]).astype("float32").values
        X_val   = df_val.drop(columns=["OS.time", "OS"]).astype("float32").values
        X_test  = df_test.drop(columns=["OS.time", "OS"]).astype("float32").values

        # 10. Label transform for MTLR
        get_target = lambda d: (d["OS.time"].values, d["OS"].astype(int).values)

        self.labtrans = MTLR.label_transform(num_durations)
        y_train = self.labtrans.fit_transform(*get_target(df_train))
        y_val   = self.labtrans.transform(*get_target(df_val))

        durations_test, events_test = get_target(df_test)

        # 11. Network architecture
        in_features = X_train.shape[1]
        out_features = self.labtrans.out_features
        num_nodes = [32, 32]

        self.net = tt.practical.MLPVanilla(
            in_features,
            num_nodes,
            out_features,
            batch_norm=True,
            dropout=0.1
        )

        # Save processed items
        self.x_train, self.x_val, self.x_test = X_train, X_val, X_test
        self.y_train, self.y_val = y_train, y_val
        self.durations_test, self.events_test = durations_test, events_test
        self.df_processed = df_processed
        self.scaler = scaler

        print("✅ Preprocessing complete.")
        print(f"X_train shape: {X_train.shape}")
        print(f"X_val shape:   {X_val.shape}")
        print(f"X_test shape:  {X_test.shape}")

        return df_processed

    # ------------------------------------------------------------------
    def training(self, batch_size=64, epochs=20):

        if self.net is None or self.labtrans is None:
            raise RuntimeError("Call preprocess() before training.")

        self.model = MTLR(self.net, tt.optim.Adam, duration_index=self.labtrans.cuts)

        # LR Finder
        lr_finder = self.model.lr_finder(self.x_train, self.y_train, batch_size, tolerance=6)
        lr_finder.plot()

        best_lr = lr_finder.get_best_lr()
        print(f"Best learning rate found: {best_lr:.5f}")

        self.model.optimizer.set_lr(best_lr)

        callbacks = [tt.callbacks.EarlyStopping()]

        self.log = self.model.fit(
            self.x_train, self.y_train,
            batch_size,
            epochs,
            callbacks,
            val_data=(self.x_val, self.y_val),
            verbose=True
        )

        self.log.plot()
        plt.show()

        print("✅ Training complete.")

    # ------------------------------------------------------------------
    def predict(self, test_data=None, num_points=10):
        if self.model is None:
            raise RuntimeError("Model not trained yet.")

        if test_data is None:
            test_data = self.x_test

        surv = self.model.predict_surv_df(test_data)

        surv.iloc[:, :10].plot(drawstyle='steps-post')
        plt.title("Predicted Survival Function (Original)")
        plt.show()

        model_interp = self.model.interpolate(num_points)
        surv_interp = model_interp.predict_surv_df(test_data)

        surv_interp.iloc[:, :10].plot(drawstyle='steps-post')
        plt.title(f"Interpolated Survival Curves ({num_points} points)")
        plt.show()

        return surv_interp

    # ------------------------------------------------------------------
    def metrics(self, surv_df):

        if self.durations_test is None:
            raise RuntimeError("Run preprocess() first.")

        ev = EvalSurv(
            surv_df,
            durations=self.durations_test,
            events=self.events_test,
            censor_surv='km'
        )

        time_grid = np.linspace(self.durations_test.min(), self.durations_test.max(), 100)

        metrics = {
            "concordance_index": ev.concordance_td(method="antolini"),
            "brier_score": ev.brier_score(time_grid).mean(),
            "nbll": ev.nbll(time_grid),
        }

        print("✅ Metrics computed.")
        print(metrics)

        return metrics



# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# import seaborn as sns

# from sklearn.preprocessing import StandardScaler
# from sklearn.compose import ColumnTransformer
# from sklearn.model_selection import train_test_split

# import torch
# import torchtuples as tt

# from pycox.models import MTLR
# from pycox.evaluation import EvalSurv


# class NMTLR_my:
#     """
#     Neural Multi-Task Logistic Regression (MTLR) pipeline using pycox.
#     Includes preprocessing, model training, prediction, and evaluation.
#     """

#     def __init__(self, df,target_cols, clinical_cols):
#         """
#         Initialize the NMTLR model with dataframe and column information.
#         Args:
#             df (pd.DataFrame): Input dataset.
#             target_cols (list): Columns representing target (e.g., ['OS.time', 'OS']).
#             clinical_cols (list): Feature columns for modeling.
#         """
#         self.df = df
#         self.target_cols = target_cols
#         self.clinical_cols = clinical_cols

#         # Extract features and targets
#         # self.x = df[clinical_cols].values.astype('float32')
#         # self.y = df[target_cols].values.astype('float32')

#         # Placeholders for objects
#         self.labtrans = None
#         self.net = None
#         self.model = None
#         self.log = None
#         self.x_train = self.x_val = self.x_test = None
#         self.y_train = self.y_val = None
#         self.durations_test = self.events_test = None

#     # ---------------------------------------------------------------------
#     def preprocess(self, exc=None, test_size=0.2, num_durations=10):
#         """
#         Full preprocessing pipeline for MTLR:
#         - Drop excluded columns
#         - Drop Patient ID
#         - One-hot encode categorical variables
#         - Standard scale numeric columns only (except OS.time, OS)
#         - Split into train/val/test
#         - Prepare labels for MTLR
#         """
    
#         df = self.df.copy()
    
#         # ----------------------------------------------------
#         # 1. Drop excluded columns
#         # ----------------------------------------------------
#         if exc is not None:
#             df = df.drop(columns=exc, errors="ignore")
    
#         # ----------------------------------------------------
#         # 2. Drop patient ID
#         # ----------------------------------------------------
#         if "Patient ID" in df.columns:
#             df = df.drop(columns=["Patient ID"])
    
#         # ----------------------------------------------------
#         # 3. Separate survival targets
#         # ----------------------------------------------------
#         y_time = df["OS.time"]
#         y_event = df["OS"].astype(int)
    
#         # Only predictors
#         df_features = df.drop(columns=["OS.time", "OS"])
    
#         # ----------------------------------------------------
#         # 4. One-hot encode categorical columns
#         # ----------------------------------------------------
#         df_features = pd.get_dummies(df_features, drop_first=True)
    
#         # ----------------------------------------------------
#         # 5. Scale numeric columns ONLY
#         # ----------------------------------------------------
#         num_cols = df_features.select_dtypes(include=["int64", "float64"]).columns
    
#         scaler = StandardScaler()
#         df_features[num_cols] = scaler.fit_transform(df_features[num_cols])
    
#         # All features must be float32 (critical for torchtuples)
#         df_features = df_features.astype("float32")
    
#         # ----------------------------------------------------
#         # 6. Reassemble full processed df
#         # ----------------------------------------------------
#         df_processed = pd.concat([df_features, y_time, y_event], axis=1)
    
#         # ----------------------------------------------------
#         # 7. Train/val/test split
#         # ----------------------------------------------------
#         df_train, df_temp = train_test_split(df_processed, test_size=test_size, random_state=42)
#         df_val, df_test = train_test_split(df_temp, test_size=0.5, random_state=42)
    
#         # ----------------------------------------------------
#         # 8. Extract numpy features (X)
#         # ----------------------------------------------------
#         X_train = df_train.drop(columns=["OS.time", "OS"]).astype("float32").values
#         X_val   = df_val.drop(columns=["OS.time", "OS"]).astype("float32").values
#         X_test  = df_test.drop(columns=["OS.time", "OS"]).astype("float32").values
    
#         # ----------------------------------------------------
#         # 9. Prepare target labels for MTLR
#         # ----------------------------------------------------
#         get_target = lambda d: (
#             d["OS.time"].values,
#             d["OS"].astype(int).values
#         )
    
#         self.labtrans = MTLR.label_transform(num_durations)
    
#         y_train = self.labtrans.fit_transform(*get_target(df_train))
#         y_val   = self.labtrans.transform(*get_target(df_val))
    
#         durations_test, events_test = get_target(df_test)
    
#         # ----------------------------------------------------
#         # 10. Build MTLR model
#         # ----------------------------------------------------
#         in_features = X_train.shape[1]
#         num_nodes = [32, 32]
#         out_features = self.labtrans.out_features
    
#         self.net = tt.practical.MLPVanilla(
#             in_features, num_nodes, out_features,
#             batch_norm=True,
#             dropout=0.1
#         )
    
#         # ----------------------------------------------------
#         # 11. Save all outputs
#         # ----------------------------------------------------
#         self.x_train = X_train
#         self.x_val = X_val
#         self.x_test = X_test
    
#         self.y_train = y_train
#         self.y_val = y_val
    
#         self.durations_test = durations_test
#         self.events_test = events_test
    
#         self.df_processed = df_processed
#         self.scaler = scaler
    
#         print("✅ Preprocessing complete.")
#         print(f"X_train shape: {X_train.shape}")
#         print(f"X_val shape:   {X_val.shape}")
#         print(f"X_test shape:  {X_test.shape}")
    
#         return df_processed
    
     

#     # ---------------------------------------------------------------------
#     def training(self, batch_size=64, epochs=20):
#         """Train the MTLR model."""
#         if self.net is None or self.labtrans is None:
#             raise RuntimeError("Call preprocess() before training.")

#         # Initialize model
#         self.model = MTLR(self.net, tt.optim.Adam, duration_index=self.labtrans.cuts)

#         # Learning rate finder
#         lr_finder = self.model.lr_finder(self.x_train, self.y_train, batch_size, tolerance=6)
#         lr_finder.plot()
#         best_lr = lr_finder.get_best_lr()
#         print(f"Best learning rate found: {best_lr:.5f}")

#         # Set the learning rate
#         self.model.optimizer.set_lr(best_lr)

#         # Train model
#         callbacks = [tt.callbacks.EarlyStopping()]
#         self.log = self.model.fit(self.x_train, self.y_train, batch_size, epochs, callbacks,
#                                   val_data=(self.x_val, self.y_val), verbose=True)
#         self.log.plot()
#         plt.show()
#         print("✅ Training complete.")

#     # ---------------------------------------------------------------------
#     def predict(self, test_data=None, num_points=10):
#         """Predict survival curves for the test dataset."""
#         if self.model is None:
#             raise RuntimeError("Model not trained yet.")

#         if test_data is None:
#             test_data = self.x_test

#         # Get baseline predictions
#         surv = self.model.predict_surv_df(test_data)
        
#         # Plot first 10 curves
#         surv.iloc[:, :10].plot(drawstyle='steps-post')
#         plt.ylabel('S(t | x)')
#         plt.xlabel('Time')
#         plt.title('Predicted Survival Function (Original)')
#         plt.legend(loc='best', fontsize='small')
#         plt.show()

#         # Interpolation - this returns a new model with interpolation
#         # You need to call predict_surv_df on the interpolated result
#         model_interp = self.model.interpolate(num_points)
#         surv_interp = model_interp.predict_surv_df(test_data)
        
#         # Plot interpolated curves
#         surv_interp.iloc[:, :10].plot(drawstyle='steps-post')
#         plt.ylabel('S(t | x)')
#         plt.xlabel('Time')
#         plt.title(f'Predicted Survival Function (Interpolated - {num_points} points)')
#         plt.legend(loc='best', fontsize='small')
#         plt.show()
        
#         return surv_interp

#     # ---------------------------------------------------------------------
#     def metrics(self, surv_df):
#         """Compute evaluation metrics: C-index, Brier score, and NBLL."""
#         if self.durations_test is None or self.events_test is None:
#             raise RuntimeError("Test data not found. Run preprocess() first.")

#         ev = EvalSurv(surv_df, durations=self.durations_test,
#                       events=self.events_test, censor_surv='km')

#         time_grid = np.linspace(self.durations_test.min(), self.durations_test.max(), 100)

#         metrics = {
#             'concordance_index': ev.concordance_td(method='antolini'),
#             'brier_score': ev.brier_score(time_grid).mean(),
#             'nbll': ev.nbll(time_grid)
#         }

#         print("✅ Metrics computed successfully.")
#         print(f"Concordance Index: {metrics['concordance_index']:.4f}")
#         print(f"Brier Score: {metrics['brier_score']:.4f}")
#         print(f"NBLL: {metrics['nbll']:.4f}")
        
#         return metrics