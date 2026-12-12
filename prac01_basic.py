import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Creating NumPy arrays
marks = np.array([75, 80, 65, 90, 85])
attendance = np.array([85, 90, 75, 95, 80])
# Array operations
print("Marks:", marks)
print("Attendance:", attendance)
print("Addition:", marks + attendance)
print("Subtraction:", marks - attendance)
print("Multiplication:", marks * 2)
print("Mean Marks:", np.mean(marks))
print("Maximum Marks:", np.max(marks))
print("Minimum Marks:", np.min(marks))
print("Standard Deviation:", np.std(marks))


# Creating a dataset
data = {
    'Name': ['A', 'B', 'C', 'D', 'E'],
    'Marks': [75, 80, 65, 90, 85],
    'Attendance': [85, 90, 75, 95, 80],
    'Study_Hours': [4, 5, 3, 7, 6]
}

df = pd.DataFrame(data)
# Display dataset
print("Dataset:")
print(df)
# Dataset exploration
print("\nFirst 5 Rows:")
print(df.head())
print("\nDataset Information:")
df.info()
print("\nDataset Shape:")
print(df.shape)
print("\nColumn Names:")
print(df.columns)
# Descriptive statistics
print("\nDescriptive Statistics:")
print(df.describe())
# Average marks
print("\nAverage Marks:", df['Marks'].mean())
# Maximum marks
print("\nMaximum Marks:", df['Marks'].max())
# Minimum marks
print("\nMinimum Marks:", df['Marks'].min())

# Bar Chart
plt.bar(df['Name'], df['Marks'])
plt.title("Student Marks")
plt.xlabel("Students")
plt.ylabel("Marks")
plt.show()
# Line Graph
plt.plot(df['Name'], df['Marks'], marker='o')
plt.title("Student Performance")
plt.xlabel("Students")
plt.ylabel("Marks")
plt.show()
# Scatter Plot
plt.scatter(df['Study_Hours'], df['Marks'])
plt.title("Study Hours vs Marks")
plt.xlabel("Study Hours")
plt.ylabel("Marks")
plt.show()
# Histogram
plt.hist(df['Marks'], bins=5, edgecolor='black')
plt.title("Distribution of Marks")
plt.xlabel("Marks")
plt.ylabel("Frequency")
plt.show()