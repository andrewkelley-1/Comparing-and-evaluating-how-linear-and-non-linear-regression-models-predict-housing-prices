import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import f1_score, mean_absolute_error,mean_squared_error, precision_score, recall_score
import matplotlib.pyplot as plt

#import test and training sets

df = pd.read_csv('test.csv')
df2=pd.read_csv('train.csv')


#fill missing values in categorical columns with mode 
df['MSZoning'] = df['MSZoning'].fillna(df['MSZoning'].mode()[0])
df['SaleType'] = df['SaleType'].fillna(df['SaleType'].mode()[0])

#fill missing values in numerical columns with median
df['LotFrontage'] = df['LotFrontage'].fillna(df['LotFrontage'].median())
df2['LotFrontage'] = df2['LotFrontage'].fillna(df2['LotFrontage'].median())

#check for missing values
# print(df.isnull().sum())
# print(df2.isnull().sum())

#convert features using one hot encoding
categorical_cols = df.select_dtypes(include=['object']).columns
categorical_cols2 = df2.select_dtypes(include=['object']).columns

df = pd.get_dummies(df, columns=categorical_cols)
df2 = pd.get_dummies(df2, columns=categorical_cols2)

df2, df = df2.align(df, join='left', axis=1, fill_value=0)



# split the features and target from the train set
house_fea = df2.drop('SalePrice', axis=1).values
house_price = df2['SalePrice'].values
house_price = house_price / np.max(house_price)

# Split into training and test sets again
X_train, X_test, y_train, y_test = train_test_split(house_fea, house_price, test_size=0.2, random_state=42)



imputer = SimpleImputer(strategy='mean')  # immpute mmean values
X_train = imputer.fit_transform(X_train)
X_test = imputer.transform(X_test)




# normalize features
normalizer = StandardScaler()
X_train = normalizer.fit_transform(X_train)
X_test = normalizer.transform(X_test)

print("NaN values in X_train:", pd.isnull(X_train).sum())  # Count NaN values in X_train
print("NaN values in y_train:", pd.isnull(y_train).sum())  # Count NaN values in y_train


#3. train the model
lr = LinearRegression()

lr.fit(X_train,y_train)

print("bias is "+str(lr.intercept_))
print("coefficients  is "+str(lr.coef_))

y_train_pred = lr.predict(X_train)

mae = mean_absolute_error(y_train_pred,y_train)
mse = mean_squared_error(y_train_pred,y_train)
rmse = np.sqrt(mse)

print('prediction for training set:')
print('MAE is: {}'.format(mae))
print('MSE is: {}'.format(mse))
print('RMSE is: {}'.format(rmse))

y_test_pred = lr.predict(X_test)

mae = mean_absolute_error(y_test_pred,y_test)
mse = mean_squared_error(y_test_pred,y_test)
rmse = np.sqrt(mse)

print('prediction for testing set:')
print('MAE is: {}'.format(mae))
print('MSE is: {}'.format(mse))
print('RMSE is: {}'.format(rmse))



print("now time for KNN")

k_range = range(1, 5)
param_grid = dict(n_neighbors=k_range)

clf_knn = KNeighborsRegressor(n_neighbors=1)

grid = GridSearchCV(clf_knn, param_grid, cv=5, scoring='neg_mean_squared_error')
grid.fit(X_train,y_train)

print(grid.best_score_)
print(grid.best_params_)


clf_knn = KNeighborsRegressor(n_neighbors=grid.best_params_['n_neighbors'])
clf_knn.fit(X_train, y_train)
y_test_pred_knn = clf_knn.predict(X_test)




mae_knn = mean_absolute_error(y_test, y_test_pred_knn)
mse_knn = mean_squared_error(y_test, y_test_pred_knn)
rmse_knn = np.sqrt(mse_knn)

print('KNN:')
print(f'MAE: {mae_knn}, MSE: {mse_knn}, RMSE: {rmse_knn}')

plt.figure(figsize=(14, 7))


plt.scatter(y_test, y_test_pred, alpha=0.6, label='Linear Regression Prediction', marker='x')


plt.scatter(y_test, y_test_pred_knn, alpha=0.6, label='KNN Prediction', marker='s')

plt.plot([0, 1], [0, 1], color='red', linestyle='--', label='Perfect Prediction (y = x)')

plt.xlabel('Ground Truth (Normalized Price)')
plt.ylabel('Predicted Price (Normalized)')
plt.title('Prediction vs Ground Truth (Linear Regression and KNN)')
plt.legend()
plt.grid(True)
plt.show()

plt.figure(figsize=(14, 7))
plt.plot(y_test, label='Ground Truth', marker='o')
plt.plot(y_test_pred, label='Linear Regression Prediction', marker='x')
plt.plot(y_test_pred_knn, label='KNN Prediction', marker='s')
plt.xlabel('House Index')
plt.ylabel('Normalized Price')
plt.title('Ground Truth vs Linear Regression vs KNN Prediction')
plt.legend()
plt.grid(True)
plt.show()

residuals_lr = y_test_pred - y_test
residuals_knn = y_test_pred_knn - y_test

plt.figure(figsize=(14, 7))

plt.scatter(range(len(residuals_lr)), residuals_lr, label='Linear Regression Residuals', alpha=0.7, marker='x')

plt.scatter(range(len(residuals_knn)), residuals_knn, label='KNN Residuals', alpha=0.7, marker='s')

plt.axhline(y=0, color='red', linestyle='--')  
plt.xlabel('House Index')
plt.ylabel('Prediction Error (Residual)')
plt.title('Residuals for Linear Regression and KNN')
plt.legend()
plt.grid(True)
plt.show()