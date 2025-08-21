# penguin_classifier.py

# Import libraries
import seaborn as sns
import pandas as pd  # Library for file reading
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer

# 1. Load the dataset
data = pd.read_csv('Downloads/penguins.csv')

# 2. Handle missing values and drop irrelevant columns (if necessary)
data = data.dropna(subset=['species'])  # Make sure the 'species' column is not missing
data = data.drop(columns=['island'])   # Drop any irrelevant columns

# 3. Define features and target variable
X = data.drop(columns=['species'])  # Features (bill length, bill depth, etc.)
y = data['species']                 # Target variable (species)

# 4. Split data into training and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# 5. Preprocessing pipeline for numeric and categorical features
numeric_features = ['bill_length_mm', 'bill_depth_mm', 'flipper_length_mm', 'body_mass_g']
categorical_features = ['sex']

# Numeric pipeline: Impute missing values and scale the data
numeric_transformer = make_pipeline(
    SimpleImputer(strategy='mean'),  # Fill missing values with the mean
    StandardScaler()                 # Scale the data to zero mean and unit variance
)

# Categorical pipeline: Impute missing values and one-hot encode categorical features
categorical_transformer = make_pipeline(
    SimpleImputer(strategy='most_frequent'),  # Fill missing values with the most frequent value
    OneHotEncoder(handle_unknown='ignore')    # One-hot encode categorical features
)

# Combine both transformations into a column transformer
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ]
)

# 6. Create the full machine learning pipeline (Preprocessing + Model)
pipeline = make_pipeline(
    preprocessor,  # Apply the preprocessing steps
    RandomForestClassifier(n_estimators=100, random_state=42)  # Model
)

# 7. Train the model
pipeline.fit(X_train, y_train)

# 8. Make predictions on the test set
y_pred = pipeline.predict(X_test)

# 9. Evaluate the model
print("Classification Report:\n", classification_report(y_test, y_pred))
print("Accuracy Score:", accuracy_score(y_test, y_pred))

# 10. Calculate the correlation matrix
corr = data[['bill_length_mm', 'bill_depth_mm', 'flipper_length_mm', 'body_mass_g']].corr()

# 11. Pairplot of features
sns.pairplot(data, hue="species", markers=["o", "s", "D"])
import matplotlib.pyplot as plt
plt.suptitle('Pairplot of Penguin Features', y=1.02)
plt.show()
