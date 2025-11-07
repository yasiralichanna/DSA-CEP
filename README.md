# DS&A CEP

This project contains a series of Python scripts that perform various data science and machine learning tasks on the "StudentsPerformance.csv" dataset.

## Tasks

### Task 1: MongoDB Storage and Aggregation (`Task1_MongoDB.py`)

*   Imports the `StudentsPerformance.csv` dataset into a MongoDB database named `studentsdb` and a collection named `students`.
*   Performs an aggregation pipeline to calculate the average math score by parental level of education.

### Task 2: Pandas Analysis & Matplotlib Visualization (`Task2_Pandas.py`)

*   Uses the pandas library to group student data by gender and calculate the mean math, reading, and writing scores.
*   Visualizes the results using a bar chart with Matplotlib.

### Task 3: SVM Classification (`Task3_SVM.py`)

*   Builds a Support Vector Machine (SVM) classifier to predict whether a student will pass or fail based on their math, reading, and writing scores.
*   Evaluates the model's performance using a confusion matrix, accuracy score, and classification report.

### Task 4: K-Means Clustering (`Task4_KMeans.py`)

*   Applies the K-Means clustering algorithm to group students based on their scores.
*   Uses the elbow method to determine the optimal number of clusters.
*   Visualizes the clusters in 2D using PCA.

### Task 5: Linear Regression (`Task5_Regression.py`)

*   Implements a linear regression model to predict a student's writing score based on their reading score.
*   Calculates the R-squared value to evaluate the model's performance.
*   Visualizes the regression line along with the actual data points.

## Dataset

The `StudentsPerformance.csv` dataset contains data about student performance in an exam. It includes the following columns:

*   gender
*   race/ethnicity
*   parental level of education
*   lunch
*   test preparation course
*   math score
*   reading score
*   writing score

## How to Use

1.  **Install dependencies:**
    ```bash
    pip install pandas pymongo scikit-learn matplotlib seaborn
    ```
2.  **Run the scripts:**
    ```bash
    python Task1_MongoDB.py
    python Task2_Pandas.py
    python Task3_SVM.py
    python Task4_KMeans.py
    python Task5_Regression.py
    ```
