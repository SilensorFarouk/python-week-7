# Import necessary libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
import numpy as np

# Set style for better looking plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# Task 1: Load and Explore the Dataset
print("Task 1: Load and Explore the Dataset")
print("=" * 50)

try:
    # Load the Iris dataset
    iris = load_iris()
    iris_df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    iris_df['species'] = iris.target
    iris_df['species'] = iris_df['species'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})
    
    # Display the first few rows
    print("First 5 rows of the dataset:")
    print(iris_df.head())
    print("\n")
    
    # Explore the structure of the dataset
    print("Dataset information:")
    print(iris_df.info())
    print("\n")
    
    # Check for missing values
    print("Missing values in each column:")
    print(iris_df.isnull().sum())
    print("\n")
    
    # Since there are no missing values in the Iris dataset, we'll demonstrate cleaning with a hypothetical scenario
    print("Since the Iris dataset has no missing values, let's demonstrate data cleaning with a hypothetical example:")
    print("If we had missing values, we could use:")
    print("df.fillna(df.mean()) to fill with mean values")
    print("or df.dropna() to remove rows with missing values")
    print("\n")
    
except Exception as e:
    print(f"Error loading dataset: {e}")

# Task 2: Basic Data Analysis
print("Task 2: Basic Data Analysis")
print("=" * 50)

# Compute basic statistics
print("Basic statistics of numerical columns:")
print(iris_df.describe())
print("\n")

# Group by species and compute mean of numerical columns
print("Mean values for each measurement by species:")
species_group = iris_df.groupby('species').mean()
print(species_group)
print("\n")

# Identify patterns
print("Observations from the analysis:")
print("- Setosa has the smallest petal measurements but similar sepal width")
print("- Virginica has the largest petal measurements")
print("- Versicolor has intermediate measurements")
print("\n")

# Task 3: Data Visualization
print("Task 3: Data Visualization")
print("=" * 50)

# Create a figure with subplots
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('Iris Dataset Analysis', fontsize=16, fontweight='bold')

# 1. Line chart (showing trends across measurements by species)
species_means = iris_df.groupby('species').mean()
species_means.T.plot(ax=axes[0, 0], marker='o')
axes[0, 0].set_title('Average Measurements by Species')
axes[0, 0].set_ylabel('Centimeters')
axes[0, 0].grid(True, alpha=0.3)
axes[0, 0].legend(title='Species')

# 2. Bar chart (showing comparison of sepal length across species)
species_means['sepal length (cm)'].plot(kind='bar', ax=axes[0, 1], color=['skyblue', 'lightgreen', 'lightcoral'])
axes[0, 1].set_title('Average Sepal Length by Species')
axes[0, 1].set_ylabel('Sepal Length (cm)')
axes[0, 1].set_xlabel('Species')

# 3. Histogram (distribution of petal length)
axes[1, 0].hist(iris_df['petal length (cm)'], bins=15, color='lightseagreen', alpha=0.7, edgecolor='black')
axes[1, 0].set_title('Distribution of Petal Length')
axes[1, 0].set_xlabel('Petal Length (cm)')
axes[1, 0].set_ylabel('Frequency')

# 4. Scatter plot (sepal length vs petal length, colored by species)
colors = {'setosa': 'red', 'versicolor': 'green', 'virginica': 'blue'}
for species, color in colors.items():
    species_data = iris_df[iris_df['species'] == species]
    axes[1, 1].scatter(species_data['sepal length (cm)'], species_data['petal length (cm)'], 
                       color=color, label=species, alpha=0.7)
axes[1, 1].set_title('Sepal Length vs Petal Length')
axes[1, 1].set_xlabel('Sepal Length (cm)')
axes[1, 1].set_ylabel('Petal Length (cm)')
axes[1, 1].legend(title='Species')
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Additional visualizations with more customization
print("Additional Visualizations with Seaborn")
print("=" * 50)

# Create a pairplot to show relationships between all variables
sns.pairplot(iris_df, hue='species', height=2.5)
plt.suptitle('Pairplot of Iris Dataset by Species', y=1.02)
plt.show()

# Boxplot to show distribution of measurements by species
plt.figure(figsize=(15, 10))

plt.subplot(2, 2, 1)
sns.boxplot(x='species', y='sepal length (cm)', data=iris_df)
plt.title('Sepal Length by Species')

plt.subplot(2, 2, 2)
sns.boxplot(x='species', y='sepal width (cm)', data=iris_df)
plt.title('Sepal Width by Species')

plt.subplot(2, 2, 3)
sns.boxplot(x='species', y='petal length (cm)', data=iris_df)
plt.title('Petal Length by Species')

plt.subplot(2, 2, 4)
sns.boxplot(x='species', y='petal width (cm)', data=iris_df)
plt.title('Petal Width by Species')

plt.tight_layout()
plt.show()

# Correlation heatmap
plt.figure(figsize=(8, 6))
numeric_df = iris_df.select_dtypes(include=[np.number])
correlation = numeric_df.corr()
sns.heatmap(correlation, annot=True, cmap='coolwarm', center=0)
plt.title('Correlation Heatmap of Iris Dataset')
plt.show()

print("Summary of Findings:")
print("=" * 50)
print("1. Setosa has distinctly smaller petals compared to the other species.")
print("2. Petal measurements are more reliable for species classification than sepal measurements.")
print("3. There's a strong positive correlation between petal length and petal width.")
print("4. Virginica has the largest flowers on average, while Setosa has the smallest.")
print("5. Versicolor typically falls between Setosa and Virginica in all measurements.")