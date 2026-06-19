import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

df = pd.read_csv("meetinglistdetails_2026_05_30_2026_05_30.csv")

print(df.head())
print(df.shape)

print(df.isnull().sum())
df.fillna(0, inplace=True)

duplicates = df.duplicated().sum()
print("Duplicates =", duplicates)
df.drop_duplicates(inplace=True)

session_columns = []

for i in range(1, 41):
    session_columns.append("Session_" + str(i))

for col in session_columns:
    df[col] = df[col].map({
        "Present": 1,
        "Absent": 0,
        1: 1,
        0: 0
    })

df["Total_Attendance"] = df[session_columns].sum(axis=1)

df["Attendance_Percentage"] = (
    df["Total_Attendance"] / 40
) * 100

df["Certified"] = np.where(
    df["Attendance_Percentage"] >= 80,
    1,
    0
)

print(df.info())
print(df.describe())
print(df["Certified"].value_counts())

plt.figure(figsize=(8,6))

plt.scatter(
    df.index,
    df["Attendance_Percentage"],
    c=df["Certified"],
    alpha=0.7
)

plt.xlabel("Student Index")
plt.ylabel("Attendance Percentage")
plt.title("Certified vs Not Certified")
plt.grid(True)
plt.show()

X = df[session_columns]
y = df["Certified"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(
    X_train,
    y_train
)

prediction = model.predict(
    X_test
)

accuracy = accuracy_score(
    y_test,
    prediction
)

print("Accuracy")
print(accuracy)

print(classification_report(
    y_test,
    prediction
))

print(confusion_matrix(
    y_test,
    prediction
))

joblib.dump(
    model,
    "attendance_model.pkl"
)

random_student = X.sample(1)

pred = model.predict(random_student)

attendance = random_student.sum(axis=1).values[0]

percentage = (attendance / 40) * 100

print("Random Student Attendance")
print(attendance)
print("Percentage =", percentage)

if pred[0] == 1:
    print("Result : CERTIFIED")
else:
    print("Result : NOT CERTIFIED")

total_students = len(df)
certified = df["Certified"].sum()
not_certified = total_students - certified

print("FINAL REPORT")
print("Total Students :", total_students)
print("Certified :", certified)
print("Not Certified :", not_certified)
print("Certification Rule : Attendance >= 80%")
print("Total Sessions : 40")
print("Required Sessions : 32")
