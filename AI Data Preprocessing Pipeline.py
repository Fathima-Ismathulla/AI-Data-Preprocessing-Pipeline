# ============================================================
# NUMPY MINI PROJECT
# STUDENT PERFORMANCE DATA PREPROCESSING PIPELINE
# ============================================================

# ============================================================
# STEP 1: IMPORT LIBRARIES
# ============================================================

import numpy as np
import pandas as pd


# ============================================================
# STEP 2: DATA COLLECTION
# CREATE DATASET WITH 100 STUDENT RECORDS
# ============================================================

np.random.seed(42)

n = 100

student_id = np.arange(1, n + 1)

age = np.random.randint(17, 25, n)

gender = np.random.choice(
    ["Male", "Female"], n
)

study_hours = np.random.uniform(
    1, 10, n
).round(2)

attendance = np.random.randint(
    40, 101, n
)

assignment_score = np.random.randint(
    20, 101, n
)

exam_score = np.random.randint(
    20, 101, n
)

# ============================================================
# STEP 3: CREATE DATAFRAME
# ============================================================

df = pd.DataFrame({
    "Student_ID": student_id,
    "Age": age,
    "Gender": gender,
    "Study_Hours": study_hours,
    "Attendance": attendance,
    "Assignment_Score": assignment_score,
    "Exam_Score": exam_score
})

print("\nDataset Created Successfully!")
print("\nTotal Records:", len(df))

print("\nData Types:")
print("----------")
print(df.dtypes)

print("\nFirst 10 Records:")
print("-----------------")
print(df.head(10))

# ============================================================
# STEP 4: DATA EXPLORATION
# ============================================================

print("\nDATASET INFORMATION")
print("-------------------")

print("Shape:", df.shape)

print("Number of Rows:", df.shape[0])

print("Number of Columns:", df.shape[1])


# Display Data Types

print("\nData Types:")
print("-----------")

print(df.dtypes)


# Display First 5 Records

print("\nFirst 5 Records:")
print("------------=---")

print(df.head())


# Display Last 5 Records

print("\nLast 5 Records:")
print("---------------")

print(df.tail())


# Display Dataset Description

print("\nDataset Description:")
print("--------------------")

print(df.describe(include="all"))


# ============================================================
# STEP 5: DATA CLEANING
# CONVERT DATA INTO NUMERIC TYPES
# ============================================================

numeric_columns = [
    "Student_ID",
    "Age",
    "Study_Hours",
    "Attendance",
    "Assignment_Score",
    "Exam_Score"
]

df[numeric_columns] = df[numeric_columns].apply(
    pd.to_numeric
)


# Introduce Invalid Values for Demonstration

df.loc[5, "Age"] = 150

df.loc[10, "Attendance"] = 120

df.loc[15, "Exam_Score"] = -10


# Display Before Cleaning

print("\nBefore Cleaning:")
print("----------------")

print(df.iloc[[5, 10, 15]])


# Replace Invalid Values with NaN  Verification

df.loc[
    ~df["Age"].between(17, 24), "Age"
] = np.nan

df.loc[
    ~df["Attendance"].between(0, 100), "Attendance"
] = np.nan

df.loc[
    ~df["Exam_Score"].between(0, 100), "Exam_Score"
] = np.nan

df.loc[
    ~df["Study_Hours"].between(0, 24),
    "Study_Hours"
] = np.nan

df.loc[
    ~df["Assignment_Score"].between(0, 100),
    "Assignment_Score"
] = np.nan

# Display After Cleaning

print("\nAfter Cleaning:")
print("---------------")

print(df.iloc[[5, 10, 15]])

print("\nInvalid Values Verification")
print("----------------------------")

print("Invalid Age:",
      (df["Age"].notna() & ~df["Age"].between(17, 24)).sum())

print("Invalid Attendance:",
      (df["Attendance"].notna() & ~df["Attendance"].between(0, 100)).sum())

print("Invalid Exam Score:",
      (df["Exam_Score"].notna() & ~df["Exam_Score"].between(0, 100)).sum())

print("Invalid Study Hours:",
      (df["Study_Hours"].notna() &
       ~df["Study_Hours"].between(0, 24)).sum())

print("Invalid Assignment Score:",
      (df["Assignment_Score"].notna() &
       ~df["Assignment_Score"].between(0, 100)).sum())

# ============================================================
# STEP 6: HANDLE MISSING VALUES
# USING NUMPY MEAN
# ============================================================

# Introduce Missing Values

df.loc[2, "Study_Hours"] = np.nan

df.loc[8, "Attendance"] = np.nan

df.loc[12, "Assignment_Score"] = np.nan


# Check Missing Values Before Handling

print("\nMissing Values Before Handling:")
print("-------------------------------")

print(df.isnull().sum())


# Fill Missing Values Using NumPy Mean

for col in numeric_columns:

    if col != "Student_ID":

        mean_value = np.nanmean(
            df[col].to_numpy(dtype=float)
        )

        df[col] = df[col].fillna(mean_value)


# Check Missing Values After Handling

print("\nMissing Values After Handling:")
print("------------------------------")

print(df.isnull().sum())


# ============================================================
# STEP 7: DATA TRANSFORMATION
# CREATE NEW FEATURES
# ============================================================

# Calculate Total Score

df["Total_Score"] = (
    df["Assignment_Score"] +
    df["Exam_Score"]
)


# Calculate Average Score

df["Average_Score"] = (
    df["Total_Score"] / 2
)


# Create Performance Category

df["Performance"] = np.where(
    df["Average_Score"] >= 75,
    "Excellent",
    np.where(
        df["Average_Score"] >= 50,
        "Average",
        "Poor"
    )
)


# Display Transformed Dataset

print("\nTransformed Dataset:")
print("--------------------")

print(df.head())

# Pass / Fail Classification

df["Result"] = np.where(
    df["Exam_Score"] >= 50,
    "Pass",
    "Fail"
)

print("\nPass / Fail Summary")
print("-------------------")

print(df["Result"].value_counts())

# ============================================================
# STEP 8: FILTER RECORDS USING CONDITIONS
# ============================================================

# High Performing Students

high_performers = df[
    df["Average_Score"] >= 75
]

print("\nHigh Performing Students:")
print("-------------------------")

print(high_performers)

print(
    "Total High Performers:",
    len(high_performers)
)


# Students with Attendance Above 75%

good_attendance = df[
    df["Attendance"] >= 75
]

print("\nStudents with Good Attendance:")
print("------------------------------")

print(good_attendance)


# Students Who Study More Than 5 Hours

hardworking_students = df.loc[
    df["Study_Hours"] > 5,
    ["Student_ID", "Age", "Gender", "Study_Hours",
     "Attendance", "Assignment_Score", "Exam_Score"]
]

print("\nStudents Studying More Than 5 Hours:")
print("------------------------------------")

print("Filtered Records:", hardworking_students.shape[0])
print(hardworking_students.head(10).to_string(index=False))

print("\nTotal Hardworking Students:",
      len(hardworking_students))


# ============================================================
# STEP 9: STATISTICAL ANALYSIS USING NUMPY
# ============================================================

scores = df["Exam_Score"].to_numpy()


print("\nSTATISTICAL ANALYSIS")
print("--------------------")

print("Total Exam Score:", np.sum(scores))

# Calculate Mean

print("Mean:", np.mean(scores))


# Calculate Median

print("Median:", np.median(scores))


# Calculate Standard Deviation

print("Standard Deviation:", np.std(scores))


# Calculate Variance

print("Variance:", np.var(scores))


# Find Minimum Value

print("Minimum:", np.min(scores))


# Find Maximum Value

print("Maximum:", np.max(scores))


# Calculate Percentiles

print("25th Percentile:", np.percentile(scores, 25))

print("50th Percentile:", np.percentile(scores, 50))

print("75th Percentile:", np.percentile(scores, 75))

# Correlation Analysis

correlation = np.corrcoef(
    df["Study_Hours"],
    df["Exam_Score"]
)[0, 1]

print("\nCorrelation Analysis")
print("--------------------")

print("Study Hours vs Exam Score:",
      correlation)


if correlation >= 0.7:
    print("Strong Positive Correlation")

elif correlation >= 0.3:
    print("Moderate Positive Correlation")

elif correlation > 0:
    print("Weak Positive Correlation")

elif correlation <= -0.7:
    print("Strong Negative Correlation")

elif correlation <= -0.3:
    print("Moderate Negative Correlation")

elif correlation < 0:
    print("Weak Negative Correlation")

else:
    print("No Linear Correlation")

    
# ============================================================
# STEP 10: ARRAY RESHAPING USING NUMPY
# ============================================================

score_array = df[
    ["Assignment_Score", "Exam_Score"]
].to_numpy()


# Display Original Shape

print("\nOriginal Shape:")

print(score_array.shape)


# Reshape Array into 10 Rows and 20 Columns

reshaped_array = score_array.reshape(10, 20)


# Display Reshaped Array

print("\nReshaped Array:")
print("---------------\n")

print(reshaped_array)


# Display New Shape

print("\nNew Shape:")

print(reshaped_array.shape)



# ============================================================
# STEP 11: BROADCASTING USING NUMPY
# ADD BONUS MARKS
# ============================================================

# Get Original Scores

scores = df[
    ["Assignment_Score", "Exam_Score"]
].to_numpy()


# Create Bonus Marks Array

bonus_marks = np.array([5, 5])


# Add Bonus Marks Using Broadcasting

updated_scores = np.clip(
    scores + bonus_marks,
    0,
    100
)


# Display Original Scores

print("\nOriginal Scores:\n")
print(scores[:10])


# Display Updated Scores

print("\nUpdated Scores:\n")
print(updated_scores[:10])


# Add Bonus Scores to DataFrame

df["Assignment_Bonus_Score"] = updated_scores[:, 0]

df["Exam_Bonus_Score"] = updated_scores[:, 1]


# Calculate Bonus Total Score

df["Bonus_Total_Score"] = (
    df["Assignment_Bonus_Score"] +
    df["Exam_Bonus_Score"]
)


# Display Success Message

print("\nBonus Scores Added Successfully!")

print("\nBonus Total Score:")
print(df[[
    "Assignment_Bonus_Score",
    "Exam_Bonus_Score",
    "Bonus_Total_Score"
]].head(10))


print("\nBonus Scores Added to Dataset!")

# ============================================================
# STEP 12: GENERATE SUMMARY STATISTICS
# ============================================================

print("\nSTUDENT PERFORMANCE SUMMARY")

print("---------------------------\n")


# Total Number of Students

print("Total Students:", len(df))


# Average Age

print("Average Age:", np.mean(df["Age"]))


# Average Study Hours

print(
    "Average Study Hours:",
    np.mean(df["Study_Hours"])
)


# Average Attendance

print(
    "Average Attendance:",
    np.mean(df["Attendance"])
)


# Average Assignment Score

print(
    "Average Assignment Score:",
    np.mean(df["Assignment_Score"])
)


# Average Exam Score

print(
    "Average Exam Score:",
    np.mean(df["Exam_Score"])
)


# Highest Exam Score

print(
    "Highest Exam Score:",
    np.max(df["Exam_Score"])
)


# Lowest Exam Score

print(
    "Lowest Exam Score:",
    np.min(df["Exam_Score"])
)


# Performance Categories

print("\nPerformance Categories:")
print("------------------------")

print(df["Performance"].value_counts())

print("\nPass / Fail Summary:")
print("---------------------")

print(df["Result"].value_counts())

print("\nGender Distribution:")
print("---------------------")

print(df["Gender"].value_counts())

print("\nAverage Score by Gender:")
print("------------------------")

print(
    df.groupby("Gender")["Average_Score"].mean()
)

# ============================================================
# STEP 13: FINAL DATASET PREPARATION
# ENCODING CATEGORICAL VARIABLES
# ============================================================

# Gender Encoding

df["Gender_Encoded"] = df["Gender"].map({
    "Male": 0,
    "Female": 1
})


# Performance Encoding

df["Performance_Encoded"] = df["Performance"].map({
    "Poor": 0,
    "Average": 1,
    "Excellent": 2
})


# Display Final Processed Dataset

print("\nFinal Processed Dataset:")
print("------------------------")

print(df.head(10))


# Display Final Shape

print("\nFinal Shape:")

print(df.shape)


# Check Missing Values

print("\nMissing Values:")
print("---------------")

print(df.isnull().sum())


# ============================================================
# STEP 14: SAVE PROCESSED DATASET
# ============================================================

df.to_csv(
    "Student_Performance_Processed.csv",
    index=False
)


print("\nDataset Saved Successfully!")

print("File Name: Student_Performance_Processed.csv")

df.to_excel(
    "Student_Performance_Processed.xlsx",
    index=False
)

print("Excel Dataset Saved Successfully!")


# ============================================================
# STEP 15: FINAL DATASET VERIFICATION
# ============================================================

# Load Saved Dataset

final_data = pd.read_csv(
    "Student_Performance_Processed.csv"
)


print("\nFINAL DATASET VERIFICATION")
print("--------------------------")

# Total Records

print("Total Records:", final_data.shape[0])


# Total Columns

print("Total Columns:", final_data.shape[1])


# Check Total Missing Values

print(
    "Missing Values:",
    final_data.isnull().sum().sum()
)


# Display First 10 Records

print("\nFirst 10 Records:")
print("-----------------")

print(final_data.head(10))

# Final Dataset Check

print("\nFINAL DATASET CHECK")

print("-------------------")

print("Duplicate Student IDs:",
      final_data["Student_ID"].duplicated().sum())

print("Total Records:",
      len(final_data))

print("Total Columns:",
      len(final_data.columns))

print("Missing Values:",
      final_data.isnull().sum().sum())

print("\nFINAL QUALITY CHECK")
print("-------------------")

print("Duplicate Rows:",
      final_data.duplicated().sum())

print("Duplicate Student IDs:",
      final_data["Student_ID"].duplicated().sum())

print("Missing Values:",
      final_data.isnull().sum().sum())

print("Total Records:",
      len(final_data))


# PROJECT VALIDATION

if (
    len(final_data) == 100
    and final_data.isnull().sum().sum() == 0
    and final_data["Student_ID"].is_unique
    and final_data.duplicated().sum() == 0
):
    print("\nPROJECT VALIDATION SUCCESSFUL!")

else:
    print("\nPROJECT VALIDATION FAILED!")


# Final Success Message

print("\nDataset Successfully Prepared for ML!")


# ============================================================
# ADDITIONAL STEP A: FINAL COLUMN VALIDATION
# ============================================================

print("\nFINAL COLUMN VALIDATION")
print("------------------------")

print("Column Names:\n")
print(final_data.columns.tolist())

print("\nData Types:\n")
print(final_data.dtypes)

print("\nDataset Information:\n")
final_data.info()


# ============================================================
# ADDITIONAL STEP B: SCORE RANGE VALIDATION
# ============================================================

print("\nSCORE RANGE VALIDATION")
print("----------------------")

print("Invalid Assignment Scores:",
      (~final_data["Assignment_Score"].between(0, 100)).sum())

print("Invalid Exam Scores:",
      (~final_data["Exam_Score"].between(0, 100)).sum())

print("Invalid Attendance:",
      (~final_data["Attendance"].between(0, 100)).sum())

# ============================================================
# END OF NUMPY MINI PROJECT
# ============================================================
