import pandas as pd  
import numpy as np  
import seaborn as sns  
import matplotlib.pyplot as plt  
from sklearn.preprocessing import MinMaxScaler  
from scipy.spatial.distance import pdist, squareform  

# Load the California Housing Dataset  
housing_url = "https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv"  
housing_data = pd.read_csv(housing_url)  

# a. Describe the number of features  
num_features = housing_data.shape[1] - 1  # ignore the label  
print(f'Number of features: {num_features}')  

# b. Describe the types of features  
feature_types = housing_data.dtypes  
print(f'Types of features:\n{feature_types}')  

# c. Describe the number of samples  
num_samples = housing_data.shape[0]  
print(f'Number of samples: {num_samples}')  

# d. Check for missing values  
missing_values = housing_data.isnull().sum()  
print(f'Missing values in each column:\n{missing_values}')  

# e. Remove NaN values if any  
housing_data = housing_data.dropna()  

# f. Normalize the data features with Min-Max Scaling  
scaler = MinMaxScaler()  
housing_data[['housing_median_age', 'total_rooms', 'total_bedrooms',  
               'population', 'households', 'median_income', 'median_house_value']] = \
    scaler.fit_transform(housing_data[['housing_median_age', 'total_rooms', 'total_bedrooms',  
                                          'population', 'households', 'median_income', 'median_house_value']])  

# g. Show the scatter plot of two features according to the label  
plt.figure(figsize=(10, 6))  
sns.scatterplot(data=housing_data, x='median_income', y='median_house_value')  
plt.title('Scatter Plot of Median Income vs. Median House Value')  
plt.xlabel('Median Income')  
plt.ylabel('Median House Value')  
plt.show()  

# h. Show the box-plot for all numerical features  
plt.figure(figsize=(12, 8))  
sns.boxplot(data=housing_data[['housing_median_age', 'total_rooms', 'total_bedrooms',  
                                  'population', 'households', 'median_income', 'median_house_value']])  
plt.title('Box Plot of Features')  
plt.xlabel('Features')  
plt.ylabel('Value')  
plt.xticks(rotation=45)  
plt.show()  

# i. Plot the histogram of all numerical features  
housing_data[['housing_median_age', 'total_rooms', 'total_bedrooms',  
               'population', 'households', 'median_income', 'median_house_value']].hist(bins=10, figsize=(12, 8), layout=(3, 3), color='blue', alpha=0.7)  
plt.suptitle('Histograms of Features')  
plt.show()  

# j. Find the outliers according to the IQR method for all columns  
for column in ['housing_median_age', 'total_rooms', 'total_bedrooms',  
               'population', 'households', 'median_income', 'median_house_value']:  
    Q1 = housing_data[column].quantile(0.25)  
    Q3 = housing_data[column].quantile(0.75)  
    IQR = Q3 - Q1  
    outliers = housing_data[(housing_data[column] < (Q1 - 1.5 * IQR)) | (housing_data[column] > (Q3 + 1.5 * IQR))]  
    print(f'Outliers in {column}:\n{outliers}')  

# k. Calculate the distance matrix with Euclidean distance  
distance_matrix = squareform(pdist(housing_data[['housing_median_age', 'total_rooms', 'total_bedrooms',  
                                                  'population', 'households', 'median_income', 'median_house_value']], metric='euclidean'))  
print('Distance Matrix (Euclidean):')  
print(distance_matrix)