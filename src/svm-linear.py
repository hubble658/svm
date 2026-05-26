import sys
import pandas as pd
import numpy as np

class SVM:
    def __init__(self, learning_rate=0.001, lambda_param=0.01, n_iters=3000):
        self.lr = learning_rate
        self.lambda_param = lambda_param
        self.n_iters = n_iters
        self.w = None
        self.b = None
    
    def fit(self, X, y):
        n_samples, n_features = X.shape
        
        # Target Class -> -1, Others -> 1
        y_ = np.where(y == 1, -1, 1)
        
        # Init weights randomly
        self.w = np.random.normal(0, 0.01, n_features)
        self.b = np.random.normal(0, 0.01)

        # Optimization loop
        for _ in range(self.n_iters):
            for idx, x_i in enumerate(X):
                condition = y_[idx] * (np.dot(x_i, self.w) + self.b) >= 1
                if condition:
                    self.w -= self.lr * (2 * self.lambda_param * self.w)
                else:
                    self.w -= self.lr * (2 * self.lambda_param * self.w - y_[idx] * x_i)
                    self.b += self.lr * y_[idx]
        
    def predict(self, X):
        approx = np.dot(X, self.w) + self.b
        return np.sign(approx)


# Module 1: Load data and split based on the SELECTED target class
def load_and_split_data(target_class):
    try:
        df = pd.read_csv(sys.stdin, sep=r'\s+', header=None, engine='python')
    except Exception as e:
        print(f"Error reading data: {e}")
        sys.exit(1)
        
    df.columns = ['Feature_1', 'Feature_2', 'Feature_3', 'Feature_4', 'Feature_5', 'Feature_6', 'Feature_7', 'Class']
    
    # Dynamically map target: selected class -> 1 (Belongs), all other classes -> 0 (Others)
    df['Binary_Class'] = np.where(df['Class'] == target_class, 1, 0)
    
    belongs_group = df[df['Binary_Class'] == 1]
    not_belongs_group = df[df['Binary_Class'] == 0]
    
    # Train set: First 25 belonging + First 25 others
    train_set = pd.concat([belongs_group.iloc[0:25], not_belongs_group.iloc[0:25]])
    
    # Test set: Next 25 belonging + Next 25 others
    test_set = pd.concat([belongs_group.iloc[25:50], not_belongs_group.iloc[25:50]])
    
    X_train = train_set.iloc[:, 0:7].values
    y_train = train_set['Binary_Class'].values
    X_test = test_set.iloc[:, 0:7].values
    y_test = test_set['Class'].values # Original class labels for verification
    
    return X_train, y_train, X_test, y_test


# Module 2: Feature Normalization
def normalize_data(X_train, X_test):
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    X_train_norm = (X_train - mean) / std
    X_test_norm = (X_test - mean) / std
    return X_train_norm, X_test_norm


# Module 3: Performance Assessment
def evaluate_model(y_test, y_pred, target_class):
    # Dynamic accuracy calculation
    y_test_mapped = np.where(y_test == target_class, target_class, 0)
    accuracy = np.mean(y_pred == y_test_mapped)
    print(f"Accuracy for Class {target_class} vs All: {accuracy:.4f} (%{accuracy*100:.1f})")
    
    # Dynamic confusion matrix components
    tp = np.sum((y_test == target_class) & (y_pred == target_class)) # True Selected Class
    fn = np.sum((y_test == target_class) & (y_pred == 0))            # False Others
    fp = np.sum((y_test != target_class) & (y_pred == target_class)) # False Selected Class
    tn = np.sum((y_test != target_class) & (y_pred == 0))            # True Others
    
    print("\nConfusion Matrix:")
    print(f"[{tp} {fn}] -> Belongs (Class {target_class})")
    print(f"[{fp} {tn}] -> Does Not Belong (Others)")


# Execution Pipeline
def main():
    # CHOOSE YOUR TARGET CLASS HERE (Can be 1, 2, or 3)
    selected_class = 3 
    
    # 1. Load dynamically filtered data
    X_train, y_train, X_test, y_test = load_and_split_data(selected_class)
    print(f"Target Selected: Class {selected_class}")
    print(f"Train Set: {X_train.shape[0]} | Test Set: {X_test.shape[0]}")
    
    # 2. Scale features
    X_train, X_test = normalize_data(X_train, X_test)
    
    # 3. Train model
    model = SVM(learning_rate=0.001, lambda_param=0.01, n_iters=3000)
    model.fit(X_train, y_train)
    print("Training is done.")
    
    # 4. Predict and map labels back (raw <= 0 -> Selected Class, raw > 0 -> Others)
    raw_preds = model.predict(X_test)
    y_pred = np.where(raw_preds <= 0, selected_class, 0)
    
    # 5. Evaluate results
    evaluate_model(y_test, y_pred, selected_class)

if __name__ == '__main__':
    main()