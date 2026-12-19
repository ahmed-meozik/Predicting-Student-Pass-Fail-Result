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
