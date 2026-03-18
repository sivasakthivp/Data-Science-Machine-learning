import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import OrdinalEncoder


df = pd.read_csv(r"C:\Users\mrsiv\Documents\Programs\Data Science\student_ML_dataset\student_ML_dataset\Week 2 Dataset\House Price Prediction Dataset.csv")
df.info()

# Encoding Method
cols_to_encode = ['Location','Condition','Garage']
encoder = OrdinalEncoder()
df[cols_to_encode] = encoder.fit_transform(df[cols_to_encode])


#  Data Correlation Map
correlation_matrix = df.corr()
correlation_matrix

# 3. Initialize the matplotlib figure
plt.figure(figsize=(8, 6))

# 4. Create the heatmap using seaborn
sns.heatmap(
    correlation_matrix, 
    annot=True,        # Displays the correlation numbers inside the cells
    cmap='coolwarm',   # Color palette (blue for negative, red for positive)
    fmt=".2f",         # Rounds the numbers to 2 decimal places
    linewidths=0.5,    # Adds a subtle border between cells
    vmin=-1,           # Anchors the color map minimum at -1
    vmax=1             # Anchors the color map maximum at 1
)

# 5. Add a title and display the plot
plt.title('Data Correlation Map')
plt.tight_layout()
plt.show()