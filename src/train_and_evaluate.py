import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree

# ============================================================
# 1. DATA GATHERING
print("\n1. DATA GATHERING")
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
DATA_IN = os.path.join(REPO_ROOT, "data", "student_grades.csv")
DOCS_DIR = os.path.join(REPO_ROOT, "docs")
os.makedirs(DOCS_DIR, exist_ok=True)

try:
    dataset = pd.read_csv(DATA_IN)
    print(f"Dataset loaded successfully! ({len(dataset)} rows)")
except FileNotFoundError:
    print(f"Error: '{DATA_IN}' not found! Expected data/student_grades.csv in the repo root.")
    exit()

# Remove extra spaces around column names, then shorten two of them
dataset.columns = dataset.columns.str.strip()
dataset = dataset.rename(columns={
    'HOW HARD WAS THIS COURSE': 'HOW_HARD',
    'FINAL GRADE': 'FINAL_GRADE'
})

# ============================================================
# 2. DATA CLEANING
# We must ensure scores are numbers, not text like ' ' or 'W'
def cap_attendance(value):
    if pd.isna(value):
        return value
    return min(value, 50)
def normalize_grade(g):
    if pd.isna(g):
        return np.nan

    # Convert to string and clean formatting
    g = str(g).upper()
    g = g.replace("'", "")
    g = g.replace(" ", "")
    g = g.replace("_", "")

    # Remove invalid entries
    invalid = {"W", "P", "PASS", "FINAL", "WITHDRAW", "NA", "NONE", ""}
    if g in invalid:
        return np.nan

    # Numeric grades → letters
    try:
        num = float(g)
        if num >= 96: return "A+"
        if num >= 91: return "A"
        if num >= 86: return "A-"
        if num >= 81: return "B+"
        if num >= 76: return "B"
        if num >= 71: return "B-"
        if num >= 66: return "C+"
        if num >= 61: return "C"
        if num >= 56: return "C-"
        if num >= 51: return "D+"
        if num >= 46: return "D"
        if num >= 41: return "D-"
        return "F"
    except ValueError:
        pass

    # Valid letter grades
    valid = {
        "A+": "A+", "A": "A", "A-": "A-",
        "B+": "B+", "B": "B", "B-": "B-",
        "C+": "C+", "C": "C", "C-": "C-",
        "D+": "D+", "D": "D", "D-": "D-",
        "F": "F"
    }

    return valid.get(g, np.nan)

numeric_cols = ['ATTENDANCE', '7TH', '12TH', 'COURSEWORK', 'HOW_HARD']
for col in numeric_cols:
    dataset[col] = pd.to_numeric(dataset[col], errors='coerce')

dataset['ATTENDANCE'] = dataset['ATTENDANCE'].apply(cap_attendance)
# Normalize grades BEFORE dropping
dataset['FINAL_GRADE'] = dataset['FINAL_GRADE'].apply(normalize_grade)
# Drop invalid or unrecognized grades
dataset = dataset.dropna(subset=['FINAL_GRADE'])
print(f"Rows after cleaning: {len(dataset)}")


# ============================================================
# 3. FEATURE ENGINEERING
# Calculate Total Score
dataset['TOTAL_SCORE'] = dataset['7TH'] + dataset['12TH'] + dataset['COURSEWORK']

# Define Features (X) and Target (Y)
FEATURE_NAMES = ['ATTENDANCE', '7TH', '12TH', 'COURSEWORK', 'HOW_HARD', 'TOTAL_SCORE']
X = dataset[FEATURE_NAMES].values
Y = dataset['FINAL_GRADE'].values

# ============================================================
# 4. DATA PREPROCESSING
print("\n4. DATA PREPROCESSING")

# 4.1 Handle Missing Values
print("Handling missing values...")
imp_mean = SimpleImputer(missing_values=np.nan, strategy='mean') # replace missing with mean
X = imp_mean.fit_transform(X) # fit computes the mean, transform replaces

# 4.2 Encoding Target
print("Encoding Target Labels...")
label_encoder_y = LabelEncoder()
Y = label_encoder_y.fit_transform(Y)
print("Grade Mapping:", {str(c): int(i) for i, c in enumerate(label_encoder_y.classes_)})

# 4.3 Splitting Data
# Stratify only if every class has at least 2 samples (required by sklearn)
class_counts = np.bincount(Y)
if class_counts.min() >= 2:
    print("Splitting with stratify=Y (every grade class has >= 2 samples).")
    x_train, x_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=0, stratify=Y)
else:
    rare = [str(label_encoder_y.classes_[i]) for i in np.where(class_counts < 2)[0]]
    print(f"Not stratifying: grade class(es) {rare} have fewer than 2 samples.")
    x_train, x_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=0)
print(f"Train size: {len(y_train)}, Test size: {len(y_test)}")

# 4.4 Feature Scaling
print("Scaling Features...")
sc_X = StandardScaler() # x-mean / std deviation
x_train = sc_X.fit_transform(x_train)
x_test = sc_X.transform(x_test)

# ============================================================
# 5. DATA MODELING
print("\n--- 5. DATA MODELING ---")

results = {}
predictions = {}

# Baseline: always predict the most frequent grade in the training set
baseline = DummyClassifier(strategy='most_frequent')
baseline.fit(x_train, y_train)
base_score = accuracy_score(y_test, baseline.predict(x_test))
results['Majority-class baseline'] = base_score
print(f"Baseline (most frequent) Accuracy: {base_score*100:.2f}%")

# Model 1: Decision Tree
DT = DecisionTreeClassifier(criterion='entropy', random_state=0, max_depth=5)
DT.fit(x_train, y_train)
y_pred_dt = DT.predict(x_test)
tree_score = accuracy_score(y_test, y_pred_dt)
results['Decision Tree'] = tree_score
predictions['Decision Tree'] = y_pred_dt
print(f"Decision Tree Accuracy: {tree_score*100:.2f}%")

# Model 2: Neural Network (MLP)
mlp = MLPClassifier(random_state=0, max_iter=10000)
mlp.fit(x_train, y_train)
y_pred_nn = mlp.predict(x_test)
nn_score = accuracy_score(y_test, y_pred_nn)
results['Neural Network (MLP)'] = nn_score
predictions['Neural Network (MLP)'] = y_pred_nn
print(f"Neural Network Accuracy: {nn_score*100:.2f}%")

# Model 3: Naive Bayes
gnb = GaussianNB()
gnb.fit(x_train, y_train)
y_pred_nb = gnb.predict(x_test)
naive_acc = accuracy_score(y_test, y_pred_nb)
results['Naive Bayes'] = naive_acc
predictions['Naive Bayes'] = y_pred_nb
print(f"Naive Bayes Accuracy:   {naive_acc*100:.2f}%")

# Model 4: Random Forest
rf = RandomForestClassifier(
    n_estimators=100,      # number of trees
    criterion='entropy',   # same idea as decision tree
    random_state=0
)

rf.fit(x_train, y_train)
y_pred_rf = rf.predict(x_test)
rf_score = accuracy_score(y_test, y_pred_rf)
results['Random Forest'] = rf_score
predictions['Random Forest'] = y_pred_rf

print(f"Random Forest Accuracy: {rf_score*100:.2f}%")

# Save results table
RESULTS_MD = os.path.join(DOCS_DIR, "results.md")
with open(RESULTS_MD, "w", encoding="utf-8") as f:
    f.write("# Results\n\n")
    f.write(f"Test set size: {len(y_test)} (train size: {len(y_train)}), "
            f"{len(label_encoder_y.classes_)} grade classes, random_state=0.\n\n")
    f.write("| Model | Test accuracy |\n|---|---|\n")
    for name, acc in results.items():
        f.write(f"| {name} | {acc*100:.2f}% |\n")
print(f"Saved '{RESULTS_MD}'")


# ============================================================
# 6. DEPLOYMENT & VISUALIZATION
print("\n--- 6. DEPLOYMENT ---")

# Sample Prediction
sample_student = [[10, 26, 18, 7, 1, 51]]
sample_scaled = sc_X.transform(sample_student)

print("DT Prediction:", label_encoder_y.inverse_transform(DT.predict(sample_scaled))[0])
print("NB Prediction:", label_encoder_y.inverse_transform(gnb.predict(sample_scaled))[0])
print("RF Prediction:", label_encoder_y.inverse_transform(rf.predict(sample_scaled))[0])
print("MLP Prediction:", label_encoder_y.inverse_transform(mlp.predict(sample_scaled))[0])


# Visualization
print("Generating Tree Plot...")
# Draw only the top 3 levels so the plot stays readable (the model itself has depth 5)
plt.figure(figsize=(34, 11))
plot_tree(DT, filled=True, feature_names=FEATURE_NAMES, class_names=label_encoder_y.classes_,
          max_depth=3, fontsize=9, impurity=False)
plt.title("Decision Tree (top 3 of 5 levels; thresholds are on standardized features)")
TREE_PNG = os.path.join(DOCS_DIR, "decision_tree.png")
plt.savefig(TREE_PNG, dpi=100, bbox_inches='tight')
plt.close()
print(f"Saved '{TREE_PNG}'")

# Confusion matrix for the best of the four models
best_name = max(predictions, key=lambda name: results[name])
print(f"Generating Confusion Matrix for best model: {best_name}")
fig, ax = plt.subplots(figsize=(10, 8))
ConfusionMatrixDisplay.from_predictions(
    y_test, predictions[best_name],
    labels=np.arange(len(label_encoder_y.classes_)),
    display_labels=label_encoder_y.classes_,
    ax=ax, cmap='Blues', colorbar=False
)
ax.set_title(f"Confusion Matrix - {best_name} ({results[best_name]*100:.2f}% accuracy)")
CM_PNG = os.path.join(DOCS_DIR, "confusion_matrix.png")
fig.savefig(CM_PNG, dpi=150, bbox_inches='tight')
plt.close(fig)
print(f"Saved '{CM_PNG}'")
