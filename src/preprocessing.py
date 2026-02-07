import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import StratifiedKFold
from pathlib import Path
import pickle

class LoanPreprocessor:
    """
    Preprocessing pipeline for loan default prediction.
    
    Handles:
    - Missing value imputation
    - Categorical encoding (one-hot, target encoding)
    - Numeric transformation (log scaling)
    - Train/validation/test splitting
    """

    def __init__(self, random_state=42):
        self.random_state = random_state
        self.numeric_features = None
        self.categorical_features = None
        self.numeric_transformer = None
        self.categorical_transformer = None
        self.scaler = None
        self.encoders = {}
        self.feature_names = None
        self.drop_features = None
        self.target_encode_features = []
        self.target_encoding_maps = {}
        self.target_global_mean = None
        self.target_min_samples = 50
        self.target_smoothing = 10
        self.log_features = []
        self.yeojohnson_features = []
        self.clip_bounds = {}  # {col: (low, high)}
        self.corr_threshold = 0.8
        self.redundant_features = []

    def fit(self, X, y=None):
        """
        Fit preprocessing transformers on training data.
        
        Parameters
        ----------
        X : pd.DataFrame
            Raw feature matrix (training data)
        y : pd.Series, optional
            Target variable (used for stratified split)
        """
        print("Fitting preprocessing pipeline...")
        
        # 1. Identify feature types
        self.numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_features = X.select_dtypes(include=['object']).columns.tolist()
        
        # 2. Drop high-missing features (>60%)
        missing_pct = (X.isnull().sum() / len(X)) * 100
        self.drop_features = missing_pct[missing_pct > 60].index.tolist()
        print(f"   Dropping {len(self.drop_features)} features >60% missing: {self.drop_features[:5]}...")
        
        # 2b. Remove dropped features from feature lists
        self.numeric_features = [f for f in self.numeric_features if f not in self.drop_features]
        self.categorical_features = [f for f in self.categorical_features if f not in self.drop_features]

        # 3. Fit numeric transformations
        self._fit_numeric(X[self.numeric_features])
        
        # 4. Fit categorical transformations
        self._fit_categorical(X[self.categorical_features], y)

        # 5. Multicollinearity analysis on fully transformed TRAIN data
        if y is not None:
            X_transformed = self.transform(X, drop_redundant=False)
            self.redundant_features = self._get_redundant_features(
                X_transformed, threshold=self.corr_threshold
            )
            print(f"   Dropping {len(self.redundant_features)} redundant features (corr >= {self.corr_threshold})")

        print("   Preprocessing pipeline fitted.")
        return self
    
    def _get_redundant_features(self, X_df, threshold=0.8):
        """Identify redundant features based on correlation threshold."""
        corr = X_df.corr()
        corr_abs = corr.abs()
        upper = corr_abs.where(np.triu(np.ones(corr_abs.shape), k=1).astype(bool))
        redundant = [col for col in upper.columns if any(upper[col] >= threshold)]
        return redundant

    def _fit_numeric(self, X_numeric):
        """Fit numeric feature transformations."""
        # Identify binary/flag-like features (exclude from transforms)
        binary_like = [c for c in X_numeric.columns if X_numeric[c].nunique(dropna=True) <= 2]
        flag_like = [c for c in X_numeric.columns if c.startswith("FLAG_") 
                     or c.startswith("REG_") or c.startswith("LIVE_")]
        exclude_from_transform = set(binary_like + flag_like)

        # Compute skewness & kurtosis
        skew = X_numeric.skew(numeric_only=True)
        kurt = X_numeric.kurtosis(numeric_only=True)

        # High kurtosis -> prepare winsorizing bounds (1st/99th percentiles)
        high_kurt = kurt[kurt > 3].index.tolist()
        for col in high_kurt:
            if col in exclude_from_transform:
                continue
            low = X_numeric[col].quantile(0.01)
            high = X_numeric[col].quantile(0.99)
            self.clip_bounds[col] = (low, high)

        # Right-skewed, non-negative -> log1p
        right_skewed = skew[skew > 0.5].index.tolist()
        for col in right_skewed:
            if col in exclude_from_transform:
                continue
            if (X_numeric[col].dropna() >= 0).all():
                self.log_features.append(col)

        # Left-skewed or negative-valued -> Yeo-Johnson
        left_skewed = skew[skew < -0.5].index.tolist()
        for col in left_skewed:
            if col in exclude_from_transform:
                continue
            self.yeojohnson_features.append(col)

        # Store median for imputation
        self.numeric_fill_values = X_numeric.median()

        # StandardScaler (fit on numeric features)
        self.scaler = StandardScaler()
        self.scaler.fit(X_numeric.fillna(self.numeric_fill_values))

        print(
            f"   Numeric: {len(X_numeric.columns)} features; "
            f"log1p {len(self.log_features)}; "
            f"yeo-johnson {len(self.yeojohnson_features)}; "
            f"clip {len(self.clip_bounds)}"
        )

    def _fit_categorical(self, X_cat, y=None):
        # One-hot encode low-cardinality; mode-fill missing
        self.categorical_fill_values = X_cat.mode().iloc[0] if len(X_cat) > 0 else {}

        self.onehot_features = []
        self.drop_rare_categories = {}
        self.target_encode_features = []
        self.target_encoding_maps = {}
        self.target_global_mean = float(y.mean()) if y is not None else None

        for col in X_cat.columns:
            n_unique = X_cat[col].nunique()
            if n_unique < 20:
                self.onehot_features.append(col)
                value_counts = X_cat[col].value_counts(normalize=True)
                rare = value_counts[value_counts < 0.01].index.tolist()
                if rare:
                    self.drop_rare_categories[col] = rare
            else:
                self.target_encode_features.append(col)

        if y is not None and self.target_encode_features:
            y_series = pd.Series(y).reset_index(drop=True)
            for col in self.target_encode_features:
                col_series = X_cat[col].reset_index(drop=True).fillna(self.categorical_fill_values.get(col))
                stats = (
                    pd.DataFrame({'cat': col_series, 'y': y_series})
                    .groupby('cat')['y']
                    .agg(['mean', 'count'])
                )
                smoothing = 1 / (1 + np.exp(-(stats['count'] - self.target_min_samples) / self.target_smoothing))
                enc = self.target_global_mean * (1 - smoothing) + stats['mean'] * smoothing
                self.target_encoding_maps[col] = enc.to_dict()

        print(f"   Categorical: {len(X_cat.columns)} features; one-hot {len(self.onehot_features)}; target-encode {len(self.target_encode_features)}")

    def transform(self, X, drop_redundant=True):
        """
        Apply preprocessing transformations.
        
        Parameters
        ----------
        X : pd.DataFrame
            Raw feature matrix
        drop_redundant : bool
            Whether to drop redundant features identified during fit
            
        Returns
        -------
        X_transformed : pd.DataFrame
            Preprocessed feature matrix
        """
        X = X.copy()
        
        # 1. Drop high-missing features
        X = X.drop(columns=self.drop_features, errors='ignore')
        
        # 2. Handle special case: DAYS_EMPLOYED = 365243 means unemployed
        if 'DAYS_EMPLOYED' in X.columns:
            X['FLAG_UNEMPLOYED'] = (X['DAYS_EMPLOYED'] == 365243).astype(int)
            X.loc[X['DAYS_EMPLOYED'] == 365243, 'DAYS_EMPLOYED'] = np.nan
        
        # 3. Process numeric features
        X_numeric = X[self.numeric_features].copy()

        # Impute missing with median
        for col in X_numeric.columns:
            X_numeric[col] = X_numeric[col].fillna(self.numeric_fill_values[col])

        # Winsorize high-kurtosis features
        for col, (low, high) in self.clip_bounds.items():
            if col in X_numeric.columns:
                X_numeric[col] = X_numeric[col].clip(lower=low, upper=high)

        # Log-transform right-skewed non-negative features
        for col in self.log_features:
            if col in X_numeric.columns:
                X_numeric[col] = np.log1p(X_numeric[col])

        # Yeo-Johnson transform for left-skewed/negative features
        for col in self.yeojohnson_features:
            if col in X_numeric.columns:
                # Yeo-Johnson: sign(x) * log1p(|x|) for negatives is a practical approximation
                # (use sklearn PowerTransformer if you want exact Yeo-Johnson)
                X_numeric[col] = np.sign(X_numeric[col]) * np.log1p(np.abs(X_numeric[col]))

        # Scale numeric features
        X_numeric_scaled = pd.DataFrame(
            self.scaler.transform(X_numeric),
            columns=X_numeric.columns,
            index=X.index
        )
        
        # 4. Process categorical features
        X_cat = X[self.categorical_features].copy()
        
        # Impute missing with mode
        for col in X_cat.columns:
            X_cat[col] = X_cat[col].fillna(self.categorical_fill_values.get(col, X_cat[col].mode()[0]))
        
        # Merge rare categories
        for col, rare_cats in self.drop_rare_categories.items():
            X_cat[col] = X_cat[col].replace(rare_cats, 'Other')
        
        # One-hot encode low-cardinality
        X_cat_encoded = pd.get_dummies(X_cat[self.onehot_features], drop_first=False, prefix=self.onehot_features)

        # Target encode high-cardinality
        X_cat_target = pd.DataFrame(index=X.index)
        if self.target_encode_features:
            for col in self.target_encode_features:
                mapping = self.target_encoding_maps.get(col, {})
                X_cat_target[f"{col}_TE"] = X_cat[col].map(mapping).fillna(self.target_global_mean)

        # 5. Combine numeric + categorical
        X_transformed = pd.concat([X_numeric_scaled, X_cat_encoded, X_cat_target], axis=1)

        # Add FLAG_UNEMPLOYED
        if 'FLAG_UNEMPLOYED' in X.columns:
            X_transformed['FLAG_UNEMPLOYED'] = X['FLAG_UNEMPLOYED'].values

        # Drop redundant features (identified during fit)
        if drop_redundant and self.redundant_features:
            X_transformed = X_transformed.drop(columns=self.redundant_features, errors='ignore')

        self.feature_names = X_transformed.columns.tolist()
        return X_transformed

    def fit_transform(self, X, y=None):
        """Fit and transform in one step."""
        return self.fit(X, y).transform(X)

    def save(self, filepath):
        """Save preprocessing pipeline to disk."""
        with open(filepath, 'wb') as f:
            pickle.dump(self, f)
        print(f"   Preprocessing pipeline saved to {filepath}")

    @staticmethod
    def load(filepath):
        """Load preprocessing pipeline from disk."""
        with open(filepath, 'rb') as f:
            return pickle.load(f)


def create_train_val_test_split(X, y, val_size=0.2, random_state=42):
    """
    Stratified train/validation split.
    
    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix
    y : pd.Series
        Target variable
    val_size : float
        Validation set proportion (default 0.2 = 80/20 split)
    random_state : int
        Random seed
        
    Returns
    -------
    X_train, X_val, y_train, y_val : pd.DataFrame, pd.Series
        Stratified split datasets
    """
    from sklearn.model_selection import train_test_split
    
    X_train, X_val, y_train, y_val = train_test_split(
        X, y,
        test_size=val_size,
        stratify=y,
        random_state=random_state
    )
    
    print(f"  Train: {X_train.shape[0]:,} | Validation: {X_val.shape[0]:,}")
    print(f"  Train default rate: {y_train.mean():.2%} | Val default rate: {y_val.mean():.2%}")
    
    return X_train, X_val, y_train, y_val