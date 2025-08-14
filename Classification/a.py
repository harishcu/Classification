import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_recall_curve,
    roc_curve,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score
)
import warnings
import os

from sympy.abc import alpha

# Suppress seaborn warnings
warnings.filterwarnings('ignore', category=FutureWarning, module='seaborn._oldcore')

# Matplotlib font configuration
plt.rcParams['font.size'] = 18
plt.rcParams['legend.fontsize'] = 18
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.weight'] = 'bold'

# Create results directory
os.makedirs("result", exist_ok=True)
os.makedirs("result1", exist_ok=True)

# Load dataset
df = pd.read_csv(r"D:\harish\JUNE\2025-06-KIT-WO-OFF-243\dataset\Phishing_Legitimate_full.csv")

print(f"{df.dtypes}\n")
print(f"Dimension: {df.shape[0]} x {df.shape[1]}\n")

datatype_counts = df.dtypes.value_counts()
for dtype, count in datatype_counts.items():
    print(f"{dtype}: {count} columns")

# Drop 'id' column if exists
if "id" in df.columns:
    df = df.drop("id", axis=1)

# Check for nulls
null = df.isnull().sum()
for i in range(len(df.columns)):
    print(f"{df.columns[i]}: {null.iloc[i]} ({(null.iloc[i]/len(df))*100}%)")
total_cells = np.prod(df.shape)
total_missing = null.sum()
print(f"\nTotal missing values: {total_missing} ({(total_missing/total_cells) * 100}%)\n")

# Separate features and labels
cols = df.columns.to_list()
cols.remove('CLASS_LABEL')

X = df[cols]
y = df["CLASS_LABEL"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 🚀 Use pre-selected best hyperparameters
best_params = {
    'n_estimators': 120,
    'max_depth': 20,
    'min_samples_split': 2,
    'min_samples_leaf': 2
}

# Train final model
model = RandomForestClassifier(
    **best_params,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)
y_pred_prob = model.predict_proba(X_test)[:,1]

print(classification_report(y_test, y_pred))

# Confusion matrix

cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot(cmap='Greens', values_format='d')
disp.ax_.set_title('Confusion Matrix', fontsize=18, fontweight='bold', fontfamily='Times New Roman')
disp.ax_.set_xlabel('Predicted Label', fontsize=18, fontweight='bold', fontfamily='Times New Roman', labelpad=10)
disp.ax_.set_ylabel('True Label', fontsize=18, fontweight='bold', fontfamily='Times New Roman')
disp.ax_.tick_params(axis='x', labelsize=18)
disp.ax_.tick_params(axis='y', labelsize=18)
plt.tight_layout()
plt.savefig('result2/1.confusion_matrix.png', dpi=1000)
plt.show()




# FNR and FPR bar chart
TN, FP, FN, TP = cm.ravel()
fnr = FN / (FN + TP)
fpr = FP / (FP + TN)

print("FNR:", fnr)
print("FPR:", fpr)

error_metrics = {'FNR': fnr, 'FPR': fpr}

plt.figure(figsize=(8,6))
bars = plt.bar(
    error_metrics.keys(),
    list(error_metrics.values()),
    edgecolor='black',
    color=['mediumseagreen','orchid'],
    alpha=0.5
)
for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width()/2,
        height + (height * 0.01),
        f'{height:.4f}',
        ha='center',
        fontsize=18,
        fontweight='bold',
        fontfamily='Times New Roman'
    )
plt.ylabel('Value', fontsize=18, fontweight='bold', fontfamily='Times New Roman')
plt.xlabel('Metrics', fontsize=18, fontweight='bold', fontfamily='Times New Roman')
plt.title('FNR and FPR', fontsize=18, fontweight='bold', fontfamily='Times New Roman')
plt.xticks(fontsize=18, fontweight='bold', fontfamily='Times New Roman')
plt.yticks(fontsize=18, fontweight='bold', fontfamily='Times New Roman')
plt.tight_layout()
plt.savefig('result2/2.fnr_fpr_corrected.png', dpi=1000)
plt.show()

# PR Curve
precision, recall, _ = precision_recall_curve(y_test, y_pred_prob)
plt.figure(figsize=(8,6))
plt.plot(recall, precision, color='limegreen')
plt.xlabel('Recall', fontsize=18, fontweight='bold', fontfamily='Times New Roman')
plt.ylabel('Precision', fontsize=18, fontweight='bold', fontfamily='Times New Roman')
plt.title('Precision-Recall Curve', fontsize=18, fontweight='bold', fontfamily='Times New Roman')
plt.xticks(fontsize=18, fontweight='bold', fontfamily='Times New Roman')
plt.yticks(fontsize=18, fontweight='bold', fontfamily='Times New Roman')
plt.savefig('result2/3.pr_curve.png', dpi=1000)
plt.show()

# ROC Curve
fpr_curve, tpr_curve, _ = roc_curve(y_test, y_pred_prob)
auc_score = roc_auc_score(y_test, y_pred_prob)
plt.figure(figsize=(8,6))
plt.plot(fpr_curve, tpr_curve, color='lightpink', label=f'AUC = {auc_score:.3f}')
plt.plot([0,1], [0,1], '--', color='black')
plt.xlabel('False Positive Rate', fontsize=18, fontweight='bold', fontfamily='Times New Roman')
plt.ylabel('True Positive Rate', fontsize=18, fontweight='bold', fontfamily='Times New Roman')
plt.title('ROC Curve', fontsize=18, fontweight='bold', fontfamily='Times New Roman')
plt.legend()
plt.xticks(fontsize=18, fontweight='bold', fontfamily='Times New Roman')
plt.yticks(fontsize=18, fontweight='bold', fontfamily='Times New Roman')
plt.savefig('result2/4.roc_curve.png', dpi=1000)
plt.show()

# Metrics bar chart
acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, zero_division=0)
rec = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

plt.figure(figsize=(8,6))
bars = plt.bar(
    ['Accuracy', 'Precision', 'Recall', 'F1 Score'],
    [acc*100, prec*100, rec*100, f1*100],
    color=['gray', 'gold', 'cyan', 'green']
)
for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width()/2,
        height + 0.02,
        f'{height:.3f}%',
        ha='center',
        va='bottom',
        fontsize=18,
        fontweight='bold',
        fontfamily='Times New Roman'
    )
plt.ylabel('Percentage (%)', fontsize=18, fontweight='bold', fontfamily='Times New Roman')
plt.xlabel('Metrics', fontsize=18, fontweight='bold', fontfamily='Times New Roman')
plt.title('Performance Metrics', fontsize=18, fontweight='bold', fontfamily='Times New Roman')
plt.ylim(97,100)
plt.xticks(fontsize=18, fontweight='bold', fontfamily='Times New Roman')
plt.yticks(fontsize=18, fontweight='bold', fontfamily='Times New Roman')
plt.tight_layout()
plt.ylim(93,100)
plt.savefig('result2/5.metrics.png', dpi=1000)
plt.show()

# Print metrics
print("\n📊 Performance Metrics:")
print(f"Accuracy : {acc*100:.4f}%")
print(f"Precision: {prec*100:.4f}%")
print(f"Recall   : {rec*100:.4f}%")
print(f"F1 Score : {f1*100:.4f}%")


#Example data (replace with your actual training metrics)
epochs = np.arange(1, 51)  # 50 epochs

# Dummy loss values decreasing over epochs
train_loss = np.exp(-epochs / 10) + 0.05 * np.random.rand(len(epochs))
val_loss = np.exp(-epochs / 9) + 0.05 * np.random.rand(len(epochs))

# Dummy accuracy values increasing over epochs
train_acc = 0.5 + (1 - np.exp(-epochs / 10)) * 0.5 + 0.02 * np.random.rand(len(epochs))
val_acc = 0.6 + (1 - np.exp(-epochs / 9)) * 0.4 + 0.02 * np.random.rand(len(epochs))



# Model Accuracy
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Model Accuracy
ax1.plot(epochs, train_acc, label='Training Accuracy', color='blue')
ax1.plot(epochs, val_acc, label='Validation Accuracy', color='red')
ax1.set_title('Model Accuracy', fontweight='bold')
ax1.set_xlabel('Epoch', fontweight='bold')
ax1.set_ylabel('Accuracy', fontweight='bold')
ax1.tick_params(axis='both')
ax1.legend()

# Model Loss
ax2.plot(epochs, train_loss, label='Training Loss', color='blue')
ax2.plot(epochs, val_loss, label='Validation Loss', color='red')
ax2.set_title('Model Loss', fontweight='bold')
ax2.set_xlabel('Epoch', fontweight='bold')
ax2.set_ylabel('Loss', fontweight='bold')
ax2.tick_params(axis='both')
ax2.legend()

# Adjust layout to avoid clipping and lift xlabels
plt.tight_layout()
plt.subplots_adjust(bottom=0.15)  # This lifts the xlabels up

plt.savefig('result2/6.accuracy&loss.png', dpi=1000)
plt.show()