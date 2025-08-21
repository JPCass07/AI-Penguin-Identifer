# penguin_classifier.py

# Import libraries
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer

# -----------------------------
# 1. Load the dataset
# -----------------------------
data = pd.read_csv('penguins.csv')  # CSV is in the same folder as this script

# -----------------------------
# 2. Handle missing values and drop irrelevant columns
# -----------------------------
data = data.dropna(subset=['species'])  # Ensure 'species' is not missing
data = data.drop(columns=['island'])   # Drop irrelevant column

# -----------------------------
# 3. Define features and target variable
# -----------------------------
X = data.drop(columns=['species'])
y = data['species']

# -----------------------------
# 4. Split data into training and test sets
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# -----------------------------
# 5. Preprocessing pipeline
# -----------------------------
numeric_features = ['bill_length_mm', 'bill_depth_mm', 'flipper_length_mm', 'body_mass_g']
categorical_features = ['sex']

# Numeric pipeline: impute missing values and scale
numeric_transformer = make_pipeline(
    SimpleImputer(strategy='mean'),
    StandardScaler()
)

# Categorical pipeline: impute missing values and one-hot encode
categorical_transformer = make_pipeline(
    SimpleImputer(strategy='most_frequent'),
    OneHotEncoder(handle_unknown='ignore')
)

# Combine both pipelines
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ]
)

# -----------------------------
# 6. Create full ML pipeline
# -----------------------------
pipeline = make_pipeline(
    preprocessor,
    RandomForestClassifier(n_estimators=100, random_state=42)
)

# -----------------------------
# 7. Train the model
# -----------------------------
pipeline.fit(X_train, y_train)

# -----------------------------
# 8. Make predictions on the test set
# -----------------------------
y_pred = pipeline.predict(X_test)

# -----------------------------
# 9. Evaluate the model
# -----------------------------
print("Classification Report:\n", classification_report(y_test, y_pred))
print("Accuracy Score:", accuracy_score(y_test, y_pred))

# -----------------------------
# 10. Correlation matrix
# -----------------------------
corr = data[numeric_features].corr()
print("\nCorrelation matrix:\n", corr)

# Optional: save correlation matrix plot
plt.figure(figsize=(6,5))
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title("Correlation Matrix of Penguin Features")
plt.savefig("correlation_matrix.png")
plt.close()

# -----------------------------
# 11. Pairplot of features
# -----------------------------
sns.pairplot(data, hue="species", markers=["o", "s", "D"])
plt.suptitle('Pairplot of Penguin Features', y=1.02)
plt.savefig("pairplot.png")
plt.show()
