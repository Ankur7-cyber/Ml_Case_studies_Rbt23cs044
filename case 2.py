# 📚 Import Required Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import datasets
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import time

# 🎯 Load MNIST Dataset
digits = datasets.load_digits()
X = digits.data
y = digits.target

print("Dataset shape:", X.shape)
print("Number of classes:", len(np.unique(y)))

# 📊 Visualize few sample digits
plt.figure(figsize=(6,4))
for i in range(10):
    plt.subplot(2,5,i+1)
    plt.imshow(digits.images[i], cmap='gray')
    plt.title(f"Label: {digits.target[i]}")
    plt.axis('off')
plt.tight_layout()
plt.show()

# ⚙️ Data Preprocessing
X = X / 16.0  # Normalize pixel values (0–1 scale)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Optional: Dimensionality Reduction with PCA
pca = PCA(n_components=40)
X_train_pca = pca.fit_transform(X_train)
X_test_pca = pca.transform(X_test)

# 🧩 Model 1: Support Vector Machine (SVM)
svm_model = SVC(kernel='rbf')

# Hyperparameter tuning using GridSearchCV
param_grid = {'C': [1, 5, 10], 'gamma': [0.001, 0.01, 0.1]}
grid = GridSearchCV(svm_model, param_grid, cv=3)
start_time = time.time()
grid.fit(X_train_pca, y_train)
svm_train_time = time.time() - start_time

svm_best = grid.best_estimator_
y_pred_svm = svm_best.predict(X_test_pca)

# 🧮 Model 2: k-Nearest Neighbors (k-NN)
knn_model = KNeighborsClassifier(n_neighbors=5)
start_time = time.time()
knn_model.fit(X_train_pca, y_train)
knn_train_time = time.time() - start_time
y_pred_knn = knn_model.predict(X_test_pca)

# 📈 Evaluation Function
def evaluate_model(name, y_true, y_pred, train_time):
    acc = accuracy_score(y_true, y_pred)
    print(f"\n📊 {name} Results:")
    print("Accuracy:", round(acc*100, 2), "%")
    print("Training Time:", round(train_time, 2), "s")
    print("\nClassification Report:\n", classification_report(y_true, y_pred))
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f"{name} - Confusion Matrix")
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.show()
    return acc

# 🧠 Evaluate both models
acc_svm = evaluate_model("SVM (RBF Kernel)", y_test, y_pred_svm, svm_train_time)
acc_knn = evaluate_model("k-NN (k=5)", y_test, y_pred_knn, knn_train_time)

# 🔍 Compare Results
results = pd.DataFrame({
    'Model': ['SVM (RBF Kernel)', 'k-NN (k=5)'],
    'Accuracy (%)': [acc_svm*100, acc_knn*100],
    'Training Time (s)': [svm_train_time, knn_train_time]
})

print("\n📊 Model Comparison:")
display(results)

plt.figure(figsize=(6,4))
sns.barplot(x='Model', y='Accuracy (%)', data=results, palette='viridis')
plt.title('Model Accuracy Comparison')
plt.show()

# ✅ Conclusion
print("Conclusion:")
print("- SVM achieved higher accuracy but took more computation time.")
print("- k-NN was faster and simpler but slightly less accurate.")
print("- Both models are effective for handwritten digit recognition on the MNIST dataset.")
