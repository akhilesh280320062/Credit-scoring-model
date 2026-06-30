"""
Credit Scoring Model: Machine Learning Pipeline for Creditworthiness Prediction
===============================================================================
This script builds and evaluates a comprehensive credit scoring system using three
classification models: Logistic Regression, Decision Tree, and Random Forest.
The model predicts whether an individual has good or bad credit (binary classification).

Author: ML Engineering Pipeline
Version: 1.0
"""

# ============================================================================
# SECTION 1: IMPORTS AND CONFIGURATION
# ============================================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, roc_auc_score, roc_curve, auc)
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility across numpy and sklearn
np.random.seed(42)

# Configure matplotlib for better visualizations
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ============================================================================
# SECTION 2: SYNTHETIC DATA GENERATION
# ============================================================================
def generate_synthetic_credit_dataset(n_samples=1000, random_state=42):
    """
    Generate a realistic synthetic credit dataset with financial features.
    
    This function creates a dataset that mimics real credit characteristics where
    creditworthiness is influenced by multiple financial factors with realistic
    correlations and distributions.
    
    Parameters:
    -----------
    n_samples : int
        Number of synthetic records to generate (default: 1000)
    random_state : int
        Random seed for reproducibility (default: 42)
    
    Returns:
    --------
    pd.DataFrame
        DataFrame containing synthetic financial data with features and target
    """
    
    np.random.seed(random_state)
    
    # Initialize dictionary to store generated features
    data = {}
    
    # FEATURE 1: Age
    # Normally distributed around 45 years, range typically 25-75 years
    # Older individuals tend to have more established credit histories
    data['age'] = np.random.normal(loc=45, scale=12, size=n_samples).astype(int)
    data['age'] = np.clip(data['age'], 25, 75)
    
    # FEATURE 2: Annual Income
    # Log-normally distributed to reflect real-world income patterns
    # Range: $20,000 to $200,000 annual salary
    data['annual_income'] = np.random.lognormal(mean=10.5, sigma=0.8, size=n_samples)
    data['annual_income'] = np.clip(data['annual_income'], 20000, 200000).astype(int)
    
    # FEATURE 3: Credit Utilization Ratio
    # Percentage of available credit currently in use (0-100%)
    # High utilization (>80%) typically indicates credit risk
    # Slightly right-skewed distribution to simulate realistic behavior
    data['credit_utilization'] = np.random.beta(a=2, b=5, size=n_samples) * 100
    
    # FEATURE 4: Payment History Score
    # Scale 0-100, where higher is better
    # Represents percentage of on-time payments made historically
    # Positively correlated with creditworthiness
    data['payment_history'] = np.random.beta(a=5, b=2, size=n_samples) * 100
    
    # FEATURE 5: Current Debts
    # Total outstanding debt in dollars (excluding mortgage)
    # Influenced by income: higher income typically correlates with higher debt capacity
    debt_ratio = np.random.uniform(0.2, 0.6, size=n_samples)
    data['current_debt'] = (data['annual_income'] * debt_ratio).astype(int)
    
    # FEATURE 6: Employment Years
    # Years at current employment (0-40 years)
    # Longer employment typically reduces risk (employment stability indicator)
    data['employment_years'] = np.random.exponential(scale=8, size=n_samples).astype(int)
    data['employment_years'] = np.clip(data['employment_years'], 0, 40)
    
    # FEATURE 7: Number of Credit Accounts
    # Count of open credit accounts (credit cards, loans, etc.)
    # Moderate number is healthy; too many or too few can indicate risk
    data['num_accounts'] = np.random.poisson(lam=4, size=n_samples)
    data['num_accounts'] = np.clip(data['num_accounts'], 1, 12)
    
    # ========================================================================
    # TARGET VARIABLE: Creditworthiness (Binary Classification)
    # ========================================================================
    # Generate target variable based on realistic weighted combinations of features
    # Good credit is predicted by: high income, low debt, high payment history,
    # low credit utilization, longer employment, and moderate account count
    
    creditworthiness_score = (
        # Positive factors (increase probability of good credit)
        0.003 * data['annual_income'] +           # Higher income = better credit
        0.02 * data['payment_history'] +          # Better payment history = better credit
        0.015 * data['employment_years'] +        # Longer employment = better credit
        
        # Negative factors (decrease probability of good credit)
        -0.08 * data['credit_utilization'] +      # High utilization = risk
        -0.00001 * data['current_debt'] +         # Higher debt = risk
        
        # Non-linear account factor (moderate is good, extremes are risky)
        -0.5 * np.abs(data['num_accounts'] - 5) +
        
        # Age factor (optimal credit around age 35-55)
        -0.003 * np.abs(data['age'] - 45)
    )
    
    # Add realistic noise to simulate unmeasured factors
    creditworthiness_score += np.random.normal(0, 5, size=n_samples)
    
    # Convert continuous score to binary classification using threshold
    # Threshold calibrated to produce roughly 60% good credit (realistic distribution)
    threshold = np.percentile(creditworthiness_score, 40)
    data['credit_score'] = (creditworthiness_score > threshold).astype(int)
    
    # Create DataFrame
    df = pd.DataFrame(data)
    
    # Display dataset summary
    print("="*70)
    print("SYNTHETIC CREDIT DATASET GENERATED")
    print("="*70)
    print(f"Dataset Shape: {df.shape[0]} samples × {df.shape[1]} features")
    print(f"\nClass Distribution:")
    print(f"  Good Credit (1): {(df['credit_score'] == 1).sum()} ({(df['credit_score'] == 1).sum()/len(df)*100:.1f}%)")
    print(f"  Bad Credit  (0): {(df['credit_score'] == 0).sum()} ({(df['credit_score'] == 0).sum()/len(df)*100:.1f}%)")
    print(f"\nFirst few records:")
    print(df.head(10))
    print(f"\nBasic Statistics:")
    print(df.describe())
    print("="*70 + "\n")
    
    return df


# ============================================================================
# SECTION 3: DATA PREPROCESSING AND FEATURE ENGINEERING
# ============================================================================
def preprocess_and_engineer_features(df):
    """
    Perform data preprocessing, feature engineering, and prepare data for modeling.
    
    This function:
    1. Separates features and target variable
    2. Creates new derived features (feature engineering)
    3. Scales numerical features to standard normal distribution
    4. Splits data into training and testing sets
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe with raw financial data
    
    Returns:
    --------
    tuple
        (X_train, X_test, y_train, y_test, feature_names, scaler)
    """
    
    print("="*70)
    print("DATA PREPROCESSING AND FEATURE ENGINEERING")
    print("="*70)
    
    # Separate features (X) and target (y)
    # Target variable 'credit_score': 1 = Good Credit, 0 = Bad Credit
    X = df.drop('credit_score', axis=1)
    y = df['credit_score']
    
    # ========================================================================
    # FEATURE ENGINEERING: Create New Derived Features
    # ========================================================================
    # These engineered features capture complex relationships between raw features
    
    # 1. Debt-to-Income Ratio (DTI)
    # Financial metric: Total monthly debt / Monthly income
    # Lenders typically prefer DTI < 0.36 (36% of income going to debt)
    # This captures the individual's ability to service additional credit
    X['debt_to_income_ratio'] = X['current_debt'] / X['annual_income']
    
    # 2. Credit Utilization Risk Score
    # Non-linear transformation of credit utilization
    # Penalizes high utilization more heavily (>80% is particularly risky)
    X['credit_risk_score'] = np.where(
        X['credit_utilization'] > 80,
        X['credit_utilization'] ** 1.5,  # Exponential penalty for high utilization
        X['credit_utilization']
    )
    
    # 3. Income to Age Ratio
    # Proxy for earning trajectory and wealth accumulation
    # Higher ratio indicates stronger earnings relative to age
    X['income_age_ratio'] = X['annual_income'] / (X['age'] + 1)
    
    # 4. Account Efficiency Score
    # Measures quality of account management
    # Combines number of accounts with payment history
    X['account_efficiency'] = X['num_accounts'] * (X['payment_history'] / 100)
    
    # 5. Financial Health Index
    # Composite metric combining multiple positive indicators
    # Normalized to 0-1 scale where 1 = excellent financial health
    X['financial_health_index'] = (
        (X['payment_history'] / 100) * 0.4 +  # 40% weight: payment history
        (1 - X['credit_utilization'] / 100) * 0.3 +  # 30% weight: low utilization
        (X['employment_years'] / 40) * 0.3   # 30% weight: employment stability
    )
    
    print(f"Original Features: {df.shape[1] - 1}")  # Excluding target
    print(f"New Features Created: 5")
    print(f"Total Features After Engineering: {X.shape[1]}")
    print(f"\nEngineered Features:")
    print(f"  - debt_to_income_ratio: Debt / Income")
    print(f"  - credit_risk_score: Non-linear credit utilization penalty")
    print(f"  - income_age_ratio: Income / Age proxy")
    print(f"  - account_efficiency: Account count × Payment history")
    print(f"  - financial_health_index: Composite health metric (0-1)")
    print(f"\nFeature Statistics After Engineering:")
    print(X.describe())
    
    # Store feature names for later reference
    feature_names = X.columns.tolist()
    
    # ========================================================================
    # FEATURE SCALING
    # ========================================================================
    # Standardization: Transform features to zero mean and unit variance
    # This is crucial for:
    # - Logistic Regression (gradient descent optimization)
    # - Distance-based algorithms (though tree-based models are scale-invariant)
    # Formula: Z = (X - mean) / std_dev
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled_df = pd.DataFrame(X_scaled, columns=feature_names)
    
    print(f"\nFeature Scaling Applied (StandardScaler)")
    print(f"  Each feature transformed to: mean=0, std=1")
    
    # ========================================================================
    # TRAIN-TEST SPLIT
    # ========================================================================
    # Split data: 80% training, 20% testing
    # Stratification ensures class distribution is preserved in both sets
    # (Important for imbalanced datasets to ensure representative samples)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled_df,
        y,
        test_size=0.2,  # 20% of data reserved for testing
        random_state=42,
        stratify=y  # Maintain class distribution in train/test split
    )
    
    print(f"\nTrain-Test Split:")
    print(f"  Training Set: {X_train.shape[0]} samples ({X_train.shape[0]/len(X)*100:.1f}%)")
    print(f"  Testing Set:  {X_test.shape[0]} samples ({X_test.shape[0]/len(X)*100:.1f}%)")
    print(f"  Training Set - Good Credit: {(y_train == 1).sum()} ({(y_train == 1).sum()/len(y_train)*100:.1f}%)")
    print(f"  Testing Set  - Good Credit: {(y_test == 1).sum()} ({(y_test == 1).sum()/len(y_test)*100:.1f}%)")
    print("="*70 + "\n")
    
    return X_train, X_test, y_train, y_test, feature_names, scaler


# ============================================================================
# SECTION 4: MODEL TRAINING
# ============================================================================
def train_models(X_train, y_train):
    """
    Train three distinct classification models on the credit data.
    
    Models trained:
    1. Logistic Regression: Linear probabilistic model
    2. Decision Tree: Non-parametric tree-based model
    3. Random Forest: Ensemble of decision trees
    
    Parameters:
    -----------
    X_train : pd.DataFrame or np.ndarray
        Training feature set
    y_train : pd.Series or np.ndarray
        Training target labels
    
    Returns:
    --------
    dict
        Dictionary containing trained model objects
    """
    
    print("="*70)
    print("MODEL TRAINING")
    print("="*70)
    
    models = {}
    
    # ========================================================================
    # MODEL 1: LOGISTIC REGRESSION
    # ========================================================================
    # Logistic Regression uses the sigmoid function to model probability
    # Formula: P(y=1|X) = 1 / (1 + e^(-z)) where z = β₀ + β₁X₁ + ... + βₙXₙ
    # 
    # Advantages:
    # - Fast training and inference
    # - Provides calibrated probability estimates
    # - Interpretable coefficients
    # - Performs well on linearly separable data
    
    print("\n1. LOGISTIC REGRESSION")
    print("-" * 70)
    print("Model: Binary logistic regression with L2 regularization")
    print("Algorithm: LBFGS (Limited-memory BFGS) - quasi-Newton optimization")
    
    lr_model = LogisticRegression(
        random_state=42,
        max_iter=1000,  # Maximum iterations for optimization convergence
        solver='lbfgs',  # Optimization algorithm (handles small to medium datasets well)
        C=1.0  # Inverse of regularization strength; smaller = stronger penalty
    )
    
    lr_model.fit(X_train, y_train)
    models['Logistic Regression'] = lr_model
    print("✓ Training completed")
    print(f"  Model Coefficients: {len(lr_model.coef_[0])} features")
    print(f"  Intercept: {lr_model.intercept_[0]:.6f}")
    
    # ========================================================================
    # MODEL 2: DECISION TREE
    # ========================================================================
    # Decision Tree recursively partitions the feature space
    # Each split maximizes information gain (or minimizes impurity)
    # Impurity Metrics:
    # - Gini Index: Gini = 1 - Σ(p_i)² (used here)
    # - Entropy: H = -Σ(p_i * log(p_i))
    #
    # Advantages:
    # - Non-linear relationships captured naturally
    # - No feature scaling required
    # - Interpretable decision rules
    # 
    # Disadvantages:
    # - Prone to overfitting without regularization
    
    print("\n2. DECISION TREE")
    print("-" * 70)
    print("Model: Classification Decision Tree with Gini impurity criterion")
    print("Split Strategy: Greedy approach maximizing information gain")
    
    dt_model = DecisionTreeClassifier(
        random_state=42,
        max_depth=10,  # Limit tree depth to prevent overfitting
        min_samples_split=10,  # Minimum samples required to split node
        min_samples_leaf=5,  # Minimum samples required at leaf node
        criterion='gini'  # Impurity criterion (alternative: 'entropy')
    )
    
    dt_model.fit(X_train, y_train)
    models['Decision Tree'] = dt_model
    print("✓ Training completed")
    print(f"  Tree Depth: {dt_model.get_depth()}")
    print(f"  Number of Leaves: {dt_model.get_n_leaves()}")
    print(f"  Training Accuracy: {dt_model.score(X_train, y_train):.4f}")
    
    # ========================================================================
    # MODEL 3: RANDOM FOREST
    # ========================================================================
    # Random Forest is an ensemble method combining multiple decision trees
    # Each tree trained on random bootstrap samples (bagging)
    # Random feature subsets used at each split (feature randomness)
    #
    # Advantages:
    # - Reduces overfitting through averaging
    # - Captures non-linear relationships
    # - Robust to outliers and missing values
    # - Provides feature importance ranking
    # - Parallelizable training
    #
    # Ensemble Formula: ŷ = (1/M) Σ(Tree_m prediction) for regression
    #                   ŷ = majority vote of Trees for classification
    
    print("\n3. RANDOM FOREST")
    print("-" * 70)
    print("Model: Ensemble of Decision Trees with Bootstrap Aggregation (Bagging)")
    print("Configuration: Parallel ensemble with feature and sample randomness")
    
    rf_model = RandomForestClassifier(
        n_estimators=100,  # Number of trees in forest
        random_state=42,
        max_depth=15,  # Maximum depth of each tree
        min_samples_split=10,
        min_samples_leaf=5,
        max_features='sqrt',  # Number of features to consider at each split
        n_jobs=-1  # Use all available processors for parallel training
    )
    
    rf_model.fit(X_train, y_train)
    models['Random Forest'] = rf_model
    print("✓ Training completed")
    print(f"  Number of Trees: {rf_model.n_estimators}")
    print(f"  Average Tree Depth: {np.mean([tree.get_depth() for tree in rf_model.estimators_]):.2f}")
    print(f"  Training Accuracy: {rf_model.score(X_train, y_train):.4f}")
    
    print("\n" + "="*70)
    print("All models trained successfully")
    print("="*70 + "\n")
    
    return models


# ============================================================================
# SECTION 5: MODEL EVALUATION AND METRICS
# ============================================================================
def evaluate_models(models, X_test, y_test, feature_names):
    """
    Comprehensive evaluation of all trained models using multiple metrics.
    
    Metrics Calculated:
    1. Accuracy: (TP + TN) / (TP + TN + FP + FN)
       - Overall correctness; best used with balanced datasets
    
    2. Precision: TP / (TP + FP)
       - Of positive predictions, how many were correct?
       - Important when false positives are costly
    
    3. Recall (Sensitivity): TP / (TP + FN)
       - Of actual positives, how many were found?
       - Important when false negatives are costly
    
    4. F1-Score: 2 * (Precision * Recall) / (Precision + Recall)
       - Harmonic mean of precision and recall
       - Good balance metric for imbalanced classes
    
    5. ROC-AUC: Area under Receiver Operating Characteristic curve
       - Measures discrimination ability across all thresholds
       - Range [0, 1]: 1.0 = perfect, 0.5 = random, 0 = worst
    
    Parameters:
    -----------
    models : dict
        Dictionary of trained model objects
    X_test : pd.DataFrame or np.ndarray
        Test feature set
    y_test : pd.Series or np.ndarray
        Test target labels
    feature_names : list
        List of feature names
    
    Returns:
    --------
    dict
        Dictionary containing evaluation results for all models
    """
    
    print("="*70)
    print("MODEL EVALUATION AND PERFORMANCE METRICS")
    print("="*70)
    
    evaluation_results = {}
    
    for model_name, model in models.items():
        print(f"\n{'='*70}")
        print(f"MODEL: {model_name.upper()}")
        print(f"{'='*70}")
        
        # Generate predictions and probabilities
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]  # Probability of class 1
        
        # ====================================================================
        # METRIC 1: ACCURACY
        # ====================================================================
        accuracy = accuracy_score(y_test, y_pred)
        print(f"\nAccuracy: {accuracy:.4f}")
        print(f"  → {accuracy*100:.2f}% of predictions are correct")
        print(f"  → Formula: (TP + TN) / Total")
        
        # ====================================================================
        # METRIC 2: PRECISION
        # ====================================================================
        precision = precision_score(y_test, y_pred)
        print(f"\nPrecision: {precision:.4f}")
        print(f"  → {precision*100:.2f}% of positive predictions are actually positive")
        print(f"  → Formula: TP / (TP + FP)")
        print(f"  → Interpretation: When model predicts GOOD credit, it's correct {precision*100:.1f}% of time")
        
        # ====================================================================
        # METRIC 3: RECALL (SENSITIVITY)
        # ====================================================================
        recall = recall_score(y_test, y_pred)
        print(f"\nRecall (Sensitivity): {recall:.4f}")
        print(f"  → {recall*100:.2f}% of actual positives are correctly identified")
        print(f"  → Formula: TP / (TP + FN)")
        print(f"  → Interpretation: Model catches {recall*100:.1f}% of actual GOOD credit cases")
        
        # ====================================================================
        # METRIC 4: F1-SCORE
        # ====================================================================
        f1 = f1_score(y_test, y_pred)
        print(f"\nF1-Score: {f1:.4f}")
        print(f"  → Harmonic mean of Precision and Recall")
        print(f"  → Formula: 2 * (Precision × Recall) / (Precision + Recall)")
        print(f"  → Best metric for imbalanced datasets (range 0-1)")
        
        # ====================================================================
        # METRIC 5: ROC-AUC SCORE
        # ====================================================================
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        print(f"\nROC-AUC Score: {roc_auc:.4f}")
        print(f"  → Probability model correctly ranks random positive/negative pair")
        print(f"  → Range: [0, 1] where 0.5 = random, 1.0 = perfect")
        print(f"  → Threshold-independent metric useful for comparing models")
        
        # Store results for visualization
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        
        evaluation_results[model_name] = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'roc_auc': roc_auc,
            'fpr': fpr,
            'tpr': tpr,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba
        }
        
        # Feature importance (for tree-based models)
        if hasattr(model, 'feature_importances_'):
            print(f"\nTop 5 Most Important Features:")
            feature_importance = pd.DataFrame({
                'Feature': feature_names,
                'Importance': model.feature_importances_
            }).sort_values('Importance', ascending=False)
            
            for idx, (_, row) in enumerate(feature_importance.head(5).iterrows(), 1):
                print(f"  {idx}. {row['Feature']}: {row['Importance']:.4f}")
    
    print("\n" + "="*70)
    print("EVALUATION COMPLETE - SUMMARY TABLE")
    print("="*70)
    
    # Create summary comparison table
    summary_data = []
    for model_name, metrics in evaluation_results.items():
        summary_data.append({
            'Model': model_name,
            'Accuracy': f"{metrics['accuracy']:.4f}",
            'Precision': f"{metrics['precision']:.4f}",
            'Recall': f"{metrics['recall']:.4f}",
            'F1-Score': f"{metrics['f1']:.4f}",
            'ROC-AUC': f"{metrics['roc_auc']:.4f}"
        })
    
    summary_df = pd.DataFrame(summary_data)
    print("\n" + summary_df.to_string(index=False))
    print("\n" + "="*70 + "\n")
    
    return evaluation_results


# ============================================================================
# SECTION 6: VISUALIZATION - ROC CURVES
# ============================================================================
def plot_roc_curves(evaluation_results):
    """
    Plot ROC (Receiver Operating Characteristic) curves for all models.
    
    The ROC curve visualizes the trade-off between True Positive Rate (TPR)
    and False Positive Rate (FPR) across all classification thresholds.
    
    - X-axis: False Positive Rate = FP / (FP + TN)
    - Y-axis: True Positive Rate = TP / (TP + FN)
    - Diagonal line: Random classifier (AUC = 0.5)
    - Area under curve: AUC metric (higher = better, range 0-1)
    
    Parameters:
    -----------
    evaluation_results : dict
        Dictionary containing FPR, TPR, and AUC for each model
    """
    
    print("="*70)
    print("ROC CURVE VISUALIZATION")
    print("="*70)
    
    # Create figure and axis
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Define color palette for models
    colors = {'Logistic Regression': '#1f77b4', 
              'Decision Tree': '#ff7f0e', 
              'Random Forest': '#2ca02c'}
    
    # Plot ROC curve for each model
    for model_name, metrics in evaluation_results.items():
        fpr = metrics['fpr']
        tpr = metrics['tpr']
        roc_auc = metrics['roc_auc']
        
        # Plot the ROC curve
        # The curve connects points representing TPR at different thresholds
        ax.plot(fpr, tpr, 
                color=colors[model_name],
                lw=2.5,  # Line width
                label=f'{model_name} (AUC = {roc_auc:.4f})')
    
    # Plot random classifier baseline (diagonal line)
    # AUC = 0.5 for random predictions
    ax.plot([0, 1], [0, 1], 
            'k--', lw=2, 
            label='Random Classifier (AUC = 0.5000)',
            alpha=0.7)
    
    # Configure plot aesthetics
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.set_xlabel('False Positive Rate (1 - Specificity)', fontsize=12, fontweight='bold')
    ax.set_ylabel('True Positive Rate (Sensitivity)', fontsize=12, fontweight='bold')
    ax.set_title('ROC Curves: Credit Scoring Model Comparison\n' + 
                 'Receiver Operating Characteristic Analysis',
                 fontsize=14, fontweight='bold', pad=20)
    
    # Add legend
    ax.legend(loc='lower right', fontsize=11, framealpha=0.95)
    
    # Add grid for better readability
    ax.grid(True, alpha=0.3, linestyle='--')
    
    # Tight layout to prevent label cutoff
    plt.tight_layout()
    
    # Save figure
    plt.savefig('roc_curves_comparison.png', dpi=300, bbox_inches='tight')
    print("\n✓ ROC curves saved to: roc_curves_comparison.png")
    
    # Display the plot
    plt.show()
    
    print("\n" + "="*70)
    print("ROC CURVE INTERPRETATION:")
    print("="*70)
    print("""
1. POSITION RELATIVE TO DIAGONAL:
   - Curves above diagonal = Model better than random
   - Curves close to diagonal = Poor discrimination ability
   - Curves at top-left = Excellent model (AUC near 1.0)

2. AUC SCORE INTERPRETATION:
   - 0.90-1.00: Excellent discrimination
   - 0.80-0.90: Good discrimination
   - 0.70-0.80: Fair discrimination
   - 0.60-0.70: Poor discrimination
   - 0.50-0.60: Very poor discrimination
   - 0.50:      Random classifier (no discrimination)

3. MODEL COMPARISON:
   - Higher AUC indicates better overall performance
   - The area under each curve represents average performance
     across all classification thresholds
   - Multiple curves allow visual comparison of model quality
""")
    print("="*70 + "\n")


# ============================================================================
# SECTION 7: MAIN EXECUTION PIPELINE
# ============================================================================
def main():
    """
    Main execution function that orchestrates the entire ML pipeline.
    
    Pipeline Flow:
    1. Generate synthetic dataset
    2. Preprocess data and engineer features
    3. Train three classification models
    4. Evaluate models on test set
    5. Visualize results with ROC curves
    """
    
    print("\n")
    print("╔" + "="*68 + "╗")
    print("║" + " "*68 + "║")
    print("║" + "  CREDIT SCORING MODEL - MACHINE LEARNING PIPELINE".center(68) + "║")
    print("║" + "  Predicting Creditworthiness using Financial Data".center(68) + "║")
    print("║" + " "*68 + "║")
    print("╚" + "="*68 + "╝")
    print("\n")
    
    # Step 1: Generate synthetic dataset
    df = generate_synthetic_credit_dataset(n_samples=1000, random_state=42)
    
    # Step 2: Preprocess and feature engineering
    X_train, X_test, y_train, y_test, feature_names, scaler = preprocess_and_engineer_features(df)
    
    # Step 3: Train models
    models = train_models(X_train, y_train)
    
    # Step 4: Evaluate models
    evaluation_results = evaluate_models(models, X_test, y_test, feature_names)
    
    # Step 5: Visualize ROC curves
    plot_roc_curves(evaluation_results)
    
    print("\n")
    print("╔" + "="*68 + "╗")
    print("║" + " "*68 + "║")
    print("║" + "  PIPELINE EXECUTION COMPLETED SUCCESSFULLY".center(68) + "║")
    print("║" + " "*68 + "║")
    print("╚" + "="*68 + "╝")
    print("\n")
    
    # Return all components for further analysis if needed
    return {
        'data': df,
        'models': models,
        'evaluation': evaluation_results,
        'scaler': scaler,
        'feature_names': feature_names,
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test
    }


# ============================================================================
# EXECUTION ENTRY POINT
# ============================================================================
if __name__ == "__main__":
    # Execute the complete pipeline
    results = main()
    
    # The results dictionary contains all components for further analysis:
    # - results['models']: Trained model objects
    # - results['evaluation']: Performance metrics and predictions
    # - results['data']: Original dataset
    # - results['scaler']: StandardScaler for new data normalization
    # - results['feature_names']: Names of all features