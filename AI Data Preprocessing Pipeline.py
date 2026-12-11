
import numpy as np
import pandas as pd


def main():

    # ============================================================
    #  DATA COLLECTION
    # ============================================================
    
    # 1. Create a dataset with 100 records.
    
    np.random.seed(42)
    n = 100

    student_id = np.arange(1, n + 1)
    age = np.random.randint(18, 26, n).astype(float)
    gender = np.random.choice(["Male", "Female"], n)
    study_hours = np.random.uniform(1, 10, n)
    attendance = np.random.uniform(50, 100, n)
    assignment_marks = np.random.uniform(20, 100, n)
    exam_marks = np.random.uniform(20, 100, n)

    numeric_data = np.column_stack((
        age, study_hours, attendance, assignment_marks, exam_marks
    )).astype(float)

    numeric_columns = [
        "Age", "Study_Hours", "Attendance",
        "Assignment_Marks", "Exam_Marks"
    ]

    print("=" * 86)
    print("   AI DATA PREPROCESSING PIPELINE USING NUMPY")
    print("=" * 86)
    print("\n* DATA COLLECTION")
    print("\nDataset domain:", "Student Performance")
    print("Total records:", n)
    print("Numerical data shape:", numeric_data.shape)
    print("\nFirst 5 numerical records:\n", numeric_data[:5])

    # ============================================================
    #  DATA EXPLORATION
    # ============================================================
    
    # 2. Explore dataset properties.

    print("-" * 86)
    print("\n* DATA EXPLORATION")
    print("\nNumber of dimensions:", numeric_data.ndim)
    print("Number of rows:", numeric_data.shape[0])
    print("Number of numerical columns:", numeric_data.shape[1])
    print("Total numerical elements:", numeric_data.size)
    print("Data type:", numeric_data.dtype)
    print("\nMinimum values:", np.nanmin(numeric_data, axis=0))
    print("Maximum values:", np.nanmax(numeric_data, axis=0))

    # 
    raw_data = numeric_data.copy()
    raw_data[2, 1] = -4
    raw_data[7, 2] = 150
    raw_data[12, 3] = 130
    raw_data[18, 4] = -10

    raw_data[4, 1] = np.nan
    raw_data[9, 2] = np.nan
    raw_data[15, 3] = np.nan
    raw_data[21, 4] = np.nan
    raw_data[30, 0] = np.nan

    print("-" * 86)
    print("\n* DATA QUALITY CHECK")
    print("\nMissing values before cleaning:", np.isnan(raw_data).sum())
    print("Invalid study hours:",
          np.sum((raw_data[:, 1] < 0) | (raw_data[:, 1] > 24)))
    print("Invalid attendance:",
          np.sum((raw_data[:, 2] < 0) | (raw_data[:, 2] > 100)))
    print("Invalid assignment marks:",
          np.sum((raw_data[:, 3] < 0) | (raw_data[:, 3] > 100)))
    print("Invalid exam marks:",
          np.sum((raw_data[:, 4] < 0) | (raw_data[:, 4] > 100)))

    # ============================================================
    #  DATA CLEANING
    # ============================================================

    # ================ CLEAN DATA ================================

    # 3. Clean invalid values.

    cleaned_data = raw_data.copy()

    invalid_age = (
        (cleaned_data[:, 0] < 16) |
        (cleaned_data[:, 0] > 100)
    )
    cleaned_data[invalid_age, 0] = np.nan

    invalid_hours = (
        (cleaned_data[:, 1] < 0) |
        (cleaned_data[:, 1] > 24)
    )
    cleaned_data[invalid_hours, 1] = np.nan

    for col in [2, 3, 4]:
        invalid = (
            (cleaned_data[:, col] < 0) |
            (cleaned_data[:, col] > 100)
        )
        cleaned_data[invalid, col] = np.nan

    print("-" * 86)
    print("\n* INVALID VALUE CLEANING")
    print("\nInvalid values converted to missing values.")
    print("Missing values after cleaning:", np.isnan(cleaned_data).sum())

    # ============================================================
    #  DATA TRANSFORMATION
    # ============================================================
    
    # 4. Handle missing data.

    imputed_data = cleaned_data.copy()
    for col in range(imputed_data.shape[1]):
        median_value = np.nanmedian(imputed_data[:, col])
        missing_positions = np.isnan(imputed_data[:, col])
        imputed_data[missing_positions, col] = median_value

    print("-" * 86)
    print("\n* MISSING DATA HANDLING")
    print("\nMethod: Median imputation")
    print("Missing values after imputation:", np.isnan(imputed_data).sum())

    # 5. Filter records using conditions.
    
    attendance_filter = imputed_data[:, 2] >= 75
    exam_filter = imputed_data[:, 4] >= 50
    selected_filter = attendance_filter & exam_filter

    filtered_data = imputed_data[selected_filter]
    filtered_ids = student_id[selected_filter]

    print("-" * 86)
    print("\n* CONDITIONAL FILTERING")
    print("\nCondition: Attendance >= 75% and Exam Marks >= 50")
    print("Selected student count:", len(filtered_data))
    print("\nFirst 10 filtered student IDs:", filtered_ids[:10])

    # DATA TRANSFORMATION

    print("-" * 86)
    print("\n* DATA TRANSFORMATION")

    min_values = np.min(imputed_data, axis=0)
    max_values = np.max(imputed_data, axis=0)

    normalized_data = (
        (imputed_data - min_values) /
        (max_values - min_values)
    )

    study_level = np.where(
        imputed_data[:, 1] >= 6,
        "High",
        "Low"
    )

    print("\nNormalization completed.")
    print("Study level transformation completed.")
    print("\nFirst 5 normalized records:\n", normalized_data[:5])
    print("\nFirst 5 study levels:\n", study_level[:5])

    # ============================================================
    #  STATISTICAL ANALYSIS
    # ============================================================

    # ============================================================
    #  STATISTICAL VALIDATION
    # ============================================================

    # 6. Calculate statistical measures.

    print("-" * 86)
    print("\n* STATISTICAL ANALYSIS\n")
    print(f"{'Feature':<22}{'Mean':>10}{'Median':>10}"
          f"{'Min':>10}{'Max':>10}{'Std Dev':>12}")

    for col, name in enumerate(numeric_columns):
        values = imputed_data[:, col]
        print(
            f"{name:<22}"
            f"{np.mean(values):>10.2f}"
            f"{np.median(values):>10.2f}"
            f"{np.min(values):>10.2f}"
            f"{np.max(values):>10.2f}"
            f"{np.std(values):>12.2f}"
        )

    # 7. Apply reshaping,

    marks = imputed_data[:, 3:5]
    reshaped_marks = marks.reshape(n, 2, 1)

    print("-" * 86)
    print("\n* NUMPY RESHAPING")
    print("\nOriginal marks shape:", marks.shape)
    print("Reshaped marks shape:", reshaped_marks.shape)

    # 7. and broadcasting.
    
    adjustment = np.array([5.0, 5.0])
    adjusted_marks = np.clip(marks + adjustment, 0, 100)

    print("-" * 86)
    print("\n* NUMPY BROADCASTING")
    print("\nOriginal marks shape:", marks.shape)
    print("Adjustment array shape:", adjustment.shape)
    print("Adjusted marks shape:", adjusted_marks.shape)
    print("\nFirst 5 adjusted mark pairs:\n", adjusted_marks[:5])

    # 8. Generate summary statistics.

    print("-" * 86)
    print("\n* SUMMARY STATISTICS ")
    print("\nTotal students:", n)
    print("Male students:", np.sum(gender == "Male"))
    print("Female students:", np.sum(gender == "Female"))
    print("Filtered students:", len(filtered_data))
    print("Average attendance:", round(np.mean(imputed_data[:, 2]), 2))
    print("Average exam marks:", round(np.mean(imputed_data[:, 4]), 2))
    print("Highest exam mark:", round(np.max(imputed_data[:, 4]), 2))
    print("Lowest exam mark:", round(np.min(imputed_data[:, 4]), 2))

    # ============================================================
    #  FINAL DATASET PREPARATION
    # ============================================================

    # ============================================================
    # STRUCTURED DATASET
    # ============================================================

    # 9. Save the processed dataset.

    final_data = pd.DataFrame({
        "Student_ID": student_id,
        "Age": imputed_data[:, 0],
        "Gender": gender,
        "Study_Hours": imputed_data[:, 1],
        "Attendance": imputed_data[:, 2],
        "Assignment_Marks": imputed_data[:, 3],
        "Exam_Marks": imputed_data[:, 4],
        "Adjusted_Assignment_Marks": adjusted_marks[:, 0],
        "Adjusted_Exam_Marks": adjusted_marks[:, 1]
    })

    # ============================================================
    #  CORRECT DATA TYPES
    # ============================================================

    print("-" * 86)
    print("\n* CORRECT DATA TYPES\n")

    final_data["Student_ID"] = final_data["Student_ID"].astype("int64")
    final_data["Age"] = final_data["Age"].astype("float64")
    final_data["Gender"] = final_data["Gender"].astype("string")
    final_data["Study_Hours"] = final_data["Study_Hours"].astype("float64")
    final_data["Attendance"] = final_data["Attendance"].astype("float64")
    final_data["Assignment_Marks"] = final_data["Assignment_Marks"].astype("float64")
    final_data["Exam_Marks"] = final_data["Exam_Marks"].astype("float64")

    print(final_data.dtypes)

    # ============================================================
    #  FEATURE SELECTION
    # ============================================================

    print("-" * 86)
    print("\n* FEATURE SELECTION")

    selected_features = final_data[
        [
            "Study_Hours",
            "Attendance",
            "Assignment_Marks",
            "Exam_Marks"
        ]
    ]

    print("\nSelected Features:")
    print(selected_features.head())

    print("\nSelected Features Shape:", selected_features.shape)

    # ============================================================
    #  STATISTICAL VALIDATION
    # ============================================================

    print("-" * 86)
    print("\n* STATISTICAL VALIDATION")

    print("\nTotal records are 100:", len(final_data) == 100)

    print("Duplicate Student IDs:",
          final_data["Student_ID"].duplicated().sum())

    print("Missing values:",
          int(final_data.isna().sum().sum()))

    print("Attendance within 0-100:",
          final_data["Attendance"].between(0, 100).all())

    print("Assignment marks within 0-100:",
          final_data["Assignment_Marks"].between(0, 100).all())

    print("Exam marks within 0-100:",
          final_data["Exam_Marks"].between(0, 100).all())

    print("Student ID data type correct:",
          final_data["Student_ID"].dtype == "int64")

    print("Gender data type correct:",
          final_data["Gender"].dtype == "string")

    print("All numeric columns have correct data types:",
          all(pd.api.types.is_numeric_dtype(final_data[col])
              for col in [
                  "Age",
                  "Study_Hours",
                  "Attendance",
                  "Assignment_Marks",
                  "Exam_Marks"
              ]))

    summary_data = pd.DataFrame({
        "Feature": numeric_columns,
        "Mean": np.mean(imputed_data, axis=0),
        "Median": np.median(imputed_data, axis=0),
        "Minimum": np.min(imputed_data, axis=0),
        "Maximum": np.max(imputed_data, axis=0),
        "Standard_Deviation": np.std(imputed_data, axis=0)
    })

    filtered_final_data = final_data.loc[selected_filter].copy()
    
    # ============================================================
    #  STRUCTURED DATASET
    # ============================================================

    final_data.to_csv("processed_student_dataset.csv", index=False)
    filtered_final_data.to_csv("filtered_student_dataset.csv", index=False)
    summary_data.to_csv("summary_statistics.csv", index=False)

    print("-" * 86)
    print("\n* FINAL DATASET PREPARATION")
    print("\nFinal dataset shape:", final_data.shape)
    print("Filtered dataset shape:", filtered_final_data.shape)
    print("Remaining missing values:", int(final_data.isna().sum().sum()))
    print("\nFirst 5 final records:\n", final_data.head())
    print("\nFiles saved successfully:")
    print("1. processed_student_dataset.csv")
    print("2. filtered_student_dataset.csv")
    print("3. summary_statistics.csv")
    print("\n=========================== PROJECT COMPLETED SUCCESSFULLY! ===========================")


if __name__ == "__main__":
    main()
