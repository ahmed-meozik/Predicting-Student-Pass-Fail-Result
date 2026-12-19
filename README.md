# Step 4: Prepare Features (X) and Target (y)
X = df.drop(["Student_ID", "Final_Result"], axis=1).copy()
X["Has_Tutor"] = X["Has_Tutor"].map({"Yes": 1, "No": 0})
y = df["Final_Result"]

print("X shape:", X.shape)
print("y shape:", y.shape)

# Step 5: Split Data into Training (70%) and Testing (30%)
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

print("Training set:", X_train.shape, y_train.shape)
print("Testing set:", X_test.shape, y_test.shape)

# Step 6: Build and Train the Model (Logistic Regression)
model = LogisticRegression(solver="liblinear", max_iter=200)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# Step 7: Evaluate the Model
accuracy = accuracy_score(y_test, y_pred)
print("Model accuracy:", accuracy)

train_accuracy = model.score(X_train, y_train)
print("Training accuracy:", train_accuracy)
print("Testing accuracy:", accuracy)
