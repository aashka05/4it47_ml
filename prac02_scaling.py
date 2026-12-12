import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler

data = {
    'Name': ['A', 'B', 'C', 'D', 'E', 'F'],
    'Age': [20, 21, np.nan, 22, 23, 24],
    'Marks': [70, 80, 90, np.nan, 85, 200],
    'Attendance': [80, 85, 90, 75, np.nan, 95]
}

df = pd.DataFrame(data)
df['Age'] = df['Age'].fillna(df['Age'].mean())

minmax = MinMaxScaler()
df_minmax = df.copy()
df_minmax[['Age', 'Marks', 'Attendance']] = minmax.fit_transform(df[['Age', 'Marks', 'Attendance']])
print(df_minmax)


scaler = StandardScaler()
df_standard = df.copy()
df_standard[['Age', 'Marks', 'Attendance']] = scaler.fit_transform(df[['Age', 'Marks', 'Attendance']])
print(df_standard)