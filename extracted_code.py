import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier

heart_data=pd.read_csv('/content/heart.csv')

heart_data.head()#print datasets first 5 rows  and to print last 5 rows we will use tail insted of head

heart_data.tail()

heart_data.shape #how many rows and columns and columns in the dataset

heart_data.info() #some more information about data

heart_data.isnull().sum()  #missing values or null values in the data

heart_data.describe()#statistical  measures of the data means mean,mode,median,std deviation


heart_data['target'].value_counts() #distribution of target variable

X = heart_data.drop(columns='target',axis=1) #axis=1 for columns and 0 for rows
Y = heart_data['target'] #stores all the features like age,sex in X variable and target column(heart diseases wala) in Y var means target wala column miss karke remaining all columns are stored in X var

print(X)

print(Y)

X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,stratify=Y,random_state=2)
#in this we are dividing these X and Y variable into X_train,X_test,Y_train-test  means in X_train data stored is the features are stored which are  used as training data and in test_size it shows that from the whole data how many persent of data we will be taking as testing data

print(X.shape,X_train.shape,X_test.shape)

model=LogisticRegression()

model.fit(X_train,Y_train)

#accuracy on training data(x,y train)
X_train_prediction=model.predict(X_train)
training_data_accuracy=accuracy_score(X_train_prediction,Y_train)

print('Accuracy on training data:',training_data_accuracy)

#accuracy on testing data(x,y test)
X_test_prediction=model.predict(X_test)
testing_data_accuracy=accuracy_score(X_test_prediction,Y_test)

print('Accuracy on testing data:',testing_data_accuracy)

input_data=(71,0,0,112,149,0,1,125,0,1.6,1,0,2)

 #convert above data into array using numpy
input_data_as_numpy_array=np.asarray(input_data)


 #reshape the numpy array as we are predicting for only on instance
input_data_reshaped=input_data_as_numpy_array.reshape(1,-1)

prediction=model.predict(input_data_reshaped)
print(prediction)

if(prediction[0]==0):
  print('The person does not have a heart disease')
else:
  print('The person has heart disease')


input_data1=(70,1,0,145,174,0,1,125,1,2.6,0,0,3)
input_data_as_numpy_array1=np.asarray(input_data1)
input_data_reshaped1=input_data_as_numpy_array1.reshape(1,-1)
prediction1=model.predict(input_data_reshaped1)
print(prediction1)

if(prediction1[0]==0):
  print('The person does not have a heart disease')
else:
  print('The person has heart disease')


model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, Y_train)
predictions = model.predict(X_test)


X_train_prediction=model.predict(X_train)
training_data_accuracy=accuracy_score(X_train_prediction,Y_train)

print('Accuracy on training data:',training_data_accuracy)

#accuracy on testing data(x,y test)
X_test_prediction=model.predict(X_test)
testing_data_accuracy=accuracy_score(X_test_prediction,Y_test)

print('Accuracy on testing data:',testing_data_accuracy)

from sklearn.neighbors import KNeighborsClassifier
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, Y_train)
predictions = model.predict(X_test)

X_train_prediction=model.predict(X_train)
training_data_accuracy=accuracy_score(X_train_prediction,Y_train)

print('Accuracy on training data:',training_data_accuracy)

#accuracy on testing data(x,y test)
X_test_prediction=model.predict(X_test)
testing_data_accuracy=accuracy_score(X_test_prediction,Y_test)

print('Accuracy on testing data:',testing_data_accuracy)

input_data=(71,0,0,112,149,0,1,125,0,1.6,1,0,2)

 #convert above data into array using numpy
input_data_as_numpy_array=np.asarray(input_data)


 #reshape the numpy array as we are predicting for only on instance
input_data_reshaped=input_data_as_numpy_array.reshape(1,-1)

prediction=model.predict(input_data_reshaped)
print(prediction)

if(prediction[0]==0):
  print('The person does not have a heart disease')
else:
  print('The person has heart disease')




from xgboost import XGBClassifier
model = XGBClassifier()
model.fit(X_train, Y_train)
predictions = model.predict(X_test)
#XGBoost


X_train_prediction=model.predict(X_train)
training_data_accuracy=accuracy_score(X_train_prediction,Y_train)

print('Accuracy on training data:',training_data_accuracy)

#accuracy on testing data(x,y test)
X_test_prediction=model.predict(X_test)
testing_data_accuracy=accuracy_score(X_test_prediction,Y_test)

print('Accuracy on testing data:',testing_data_accuracy)

from sklearn.naive_bayes import GaussianNB
model = GaussianNB()
model.fit(X_train, Y_train)
predictions = model.predict(X_test)



X_train_prediction=model.predict(X_train)
training_data_accuracy=accuracy_score(X_train_prediction,Y_train)

print('Accuracy on training data:',training_data_accuracy)

#accuracy on testing data(x,y test)
X_test_prediction=model.predict(X_test)
testing_data_accuracy=accuracy_score(X_test_prediction,Y_test)

print('Accuracy on testing data:',testing_data_accuracy)

#cross_validation
from sklearn.model_selection import cross_val_score
scores = cross_val_score(model, X, Y, cv=5)
print("Cross-validation scores:", scores)


#Metrics
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score

print("Accuracy:", accuracy_score(Y_test, predictions))
print("Classification Report:\n", classification_report(Y_test, predictions))
print("ROC-AUC Score:", roc_auc_score(Y_test, model.predict_proba(X_test)[:, 1]))


import numpy as np
import matplotlib.pyplot as plt

models = ['Logistic Regression', 'Random Forest', 'KNN','XGBoost','Naive Bayes']
accuracies = [0.8048, 1.0,0.90609, 1.0,0.83]

plt.figure(figsize=(8, 6))
plt.bar(models, accuracies, color=['blue', 'green', 'purple','pink','red'])
plt.title('Model Comparison')
plt.ylabel('Accuracy')
plt.ylim(0.8, 1.0)
plt.show()


import pandas as pd
heart_data=pd.read_csv('/content/heart.csv')
plt.scatter(heart_data['age'], heart_data['chol'], c=heart_data['target'], cmap='coolwarm', alpha=0.7)
plt.title('Age vs Cholestrol')
plt.xlabel('Age')
plt.ylabel('Cholestrol')
plt.colorbar(label='Heart Disease (1=Yes, 0=No)')
plt.show()
#chol (cholesterol) vs age: High cholesterol levels combined with older age can indicate higher risk.


print(heart_data.corr()['target'].sort_values(ascending=False))
#cp (chest pain type) = 0.434854: Strongest positive correlation. Higher chest pain types (e.g., typical angina) are strongly associated with heart disease.
#thalach (maximum heart rate achieved) = 0.422895: Higher max heart rate is correlated with heart disease.
#ca (number of major vessels) = -0.382085: Fewer major vessels are linked with heart disease.

import pandas as pd
import matplotlib.pyplot as plt

# Load the dataset
heart_data = pd.read_csv('heart.csv')

# Scatter plot for thalach vs target
plt.figure(figsize=(8, 6))
plt.scatter(heart_data['thalach'], heart_data['target'], c=heart_data['target'], cmap='coolwarm', alpha=0.7)
plt.title('Thalach (Max Heart Rate) vs Target (Heart Disease)')
plt.xlabel('Thalach (Max Heart Rate)')
plt.ylabel('Target (Heart Disease: 1=Yes, 0=No)')
plt.colorbar(label='Heart Disease (1=Yes, 0=No)')
plt.show()


heart_data['age'].hist(bins=20, color='blue', alpha=0.7)
plt.title('Age Distribution')
plt.xlabel('Age')
plt.ylabel('Frequency')
plt.show()


import seaborn as sns

sns.boxplot(x='target', y='age', data=heart_data, palette='coolwarm')
plt.title('Age vs Heart Disease')
plt.xlabel('Heart Disease (0=No, 1=Yes)')
plt.ylabel('Age')
plt.show()


sns.boxplot(data=heart_data[['age', 'chol', 'thalach']])
plt.title('Boxplot for Outlier Detection')
plt.show()


from scipy.stats import ttest_ind
group1 = heart_data[heart_data['target'] == 1]['chol']
group2 = heart_data[heart_data['target'] == 0]['chol']
t_stat, p_value = ttest_ind(group1, group2)
print(f"T-Statistic: {t_stat}, P-Value: {p_value}")


sns.pairplot(heart_data, hue='target', palette='coolwarm')
plt.show()


from mpl_toolkits.mplot3d import Axes3D
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')
ax.scatter(heart_data['age'], heart_data['thalach'], heart_data['oldpeak'], c=heart_data['target'], cmap='coolwarm', alpha=0.7)
ax.set_xlabel('Age')
ax.set_ylabel('Thalach')
ax.set_zlabel('Oldpeak')
plt.title('3D Visualization of Features')
plt.show()


import joblib
joblib.dump(models, "heart.pkl")


