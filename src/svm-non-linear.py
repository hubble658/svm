import sys
import pandas as pd
import numpy as np

class NonlinearSVM:
    def __init__(self, kernel_type='rbf', learning_rate=0.001, lambda_param=0.01, gamma=0.5, degree=3, coef0=1.0, n_iters=3000):
        self.kernel_type = kernel_type
        self.lr = learning_rate
        self.lambda_param = lambda_param
        self.gamma = gamma       # Used for RBF
        self.degree = degree     # Used for Polynomial
        self.coef0 = coef0       # Used for Polynomial constant (r)
        self.n_iters = n_iters
        
        self.alpha = None
        self.b = None
        self.X_train = None
        self.y_train = None
        
    def _compute_kernel(self, X1, X2):
        if self.kernel_type == 'rbf':
            X1_sq = np.sum(X1**2, axis=1).reshape(-1, 1)
            X2_sq = np.sum(X2**2, axis=1).reshape(1, -1)
            distance = X1_sq + X2_sq - 2 * np.dot(X1, X2.T)
            return np.exp(-self.gamma * distance)
            
        elif self.kernel_type == 'poly':
            # Formula: (X1 . X2^T + r)^d
            return (np.dot(X1, X2.T) + self.coef0) ** self.degree
            
    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.X_train = X
        
        # Target Class -> -1, Others -> 1
        self.y_train = np.where(y == 1, -1, 1)
        
        self.alpha = np.zeros(n_samples)
        self.b = 0.0
        
        # Precompute the selected Kernel Matrix
        K = self._compute_kernel(X, X)
        
        # Dual optimization loop
        for _ in range(self.n_iters):
            for i in range(n_samples):
                score = np.sum(self.alpha * self.y_train * K[:, i]) + self.b
                condition = self.y_train[i] * score >= 1
                
                if condition:
                    self.alpha[i] -= self.lr * (2 * self.lambda_param * self.alpha[i])
                else:
                    self.alpha[i] += self.lr * (1 - 2 * self.lambda_param * self.alpha[i])
                    self.b += self.lr * self.y_train[i]
                    
                self.alpha[i] = max(self.alpha[i], 0.0)
        
    def predict(self, X):
        K_test = self._compute_kernel(self.X_train, X)
        approx = np.dot(self.alpha * self.y_train, K_test) + self.b
        return np.sign(approx)


# Module 1: Load data and split based on the SELECTED target class
def load_and_split_data(target_class):
    try:
        df = pd.read_csv(sys.stdin, sep=r'\s+', header=None, engine='python')
    except Exception as e:
        print(f"Error reading data: {e}")
        sys.exit(1)
        
    df.columns = ['Feature_1', 'Feature_2', 'Feature_3', 'Feature_4', 'Feature_5', 'Feature_6', 'Feature_7', 'Class']
    
    df['Binary_Class'] = np.where(df['Class'] == target_class, 1, 0)
    belongs_group = df[df['Binary_Class'] == 1]
    not_belongs_group = df[df['Binary_Class'] == 0]
    
    train_set = pd.concat([belongs_group.iloc[0:25], not_belongs_group.iloc[0:25]])
    test_set = pd.concat([belongs_group.iloc[25:50], not_belongs_group.iloc[25:50]])
    
    X_train = train_set.iloc[:, 0:7].values
    y_train = train_set['Binary_Class'].values
    X_test = test_set.iloc[:, 0:7].values
    y_test = test_set['Class'].values
    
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
    y_test_mapped = np.where(y_test == target_class, target_class, 0)
    accuracy = np.mean(y_pred == y_test_mapped)
    print(f"Accuracy for Nonlinear Class {target_class} vs All: {accuracy:.4f} (%{accuracy*100:.1f})")
    
    tp = np.sum((y_test == target_class) & (y_pred == target_class))
    fn = np.sum((y_test == target_class) & (y_pred == 0))
    fp = np.sum((y_test != target_class) & (y_pred == target_class))
    tn = np.sum((y_test != target_class) & (y_pred == 0))
    
    print("\nConfusion Matrix:")
    print(f"[{tp} {fn}] -> Belongs (Class {target_class})")
    print(f"[{fp} {tn}] -> Does Not Belong (Others)")


# Execution Pipeline
def main():
    selected_class = 3 
    
    X_train, y_train, X_test, y_test = load_and_split_data(selected_class)
    print(f"Target Selected: Class {selected_class} (Nonlinear Mode)")
    X_train, X_test = normalize_data(X_train, X_test)
    
    # ------------------------------------------------------------------------
    # Can Change kernel type
    # RBF : kernel_type='rbf', gamma=0.5
    # Poly : kernel_type='poly', degree=3, coef0=1.0 
    # ------------------------------------------------------------------------
    model = NonlinearSVM(kernel_type='rbf', learning_rate=0.0005, lambda_param=0.01, gamma=0.5, n_iters=3000)
    # model = NonlinearSVM(kernel_type='poly', learning_rate=0.0005, lambda_param=0.01, degree=3, n_iters=3000)
    
    model.fit(X_train, y_train)
    print("Training is done.")
    
    raw_preds = model.predict(X_test)
    y_pred = np.where(raw_preds <= 0, selected_class, 0)
    
    evaluate_model(y_test, y_pred, selected_class)

if __name__ == '__main__':
    main()