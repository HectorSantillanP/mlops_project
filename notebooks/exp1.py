#libraries
import pandas as pd
import numpy as np
import mlflow
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import mlflow.sklearn
import dagshub

#initialize dagshub and set up mlflow experiment tracking
dagshub.init(repo_owner='HectorSantillanP', repo_name='mlops_project', mlflow=True)
mlflow.set_experiment("Experiment1") #name of the experiment in mlflow
mlflow.set_tracking_uri("https://dagshub.com/HectorSantillanP/mlops_project.mlflow") #url to track the experiment

#load the dataset from a csv file
data = pd.read_csv("C:/Users/hecto/Desktop/MLOps tutorial/water_potability.csv")

#split the dataset into training and testing
from sklearn.model_selection import train_test_split
train_data, test_data = train_test_split(data, test_size=0.20, random_state=42)

#function to fill missing values in the dataset with the median value of each column
def fill_missing_with_median(df):
    for column in df.columns:
        if df[column].isnull().any(): #check if there are missing values in the columns
            median_value = df[column].median() #calculate median
            df[column].fillna(median_value, inplace=True) #fill missing values with median
    return df

#fill misssing values in both train and test
train_processed_data = fill_missing_with_median(train_data)
test_processsed_data = fill_missing_with_median(test_data)

#import random forest and pickle
from sklearn.ensemble import RandomForestClassifier
import pickle

#separate features x and y for training
X_train = train_processed_data.drop(columns=["Potability"], axis=1) #features
y_train = train_processed_data["Potability"] #target variable

n_estimators = 100 #number of trees in the forest

#start a new mlflow run to track the experiment
with mlflow.start_run():
    
    #initialize and train the random forest model
    clf = RandomForestClassifier(n_estimators=n_estimators)
    clf.fit(X_train, y_train)
    
    #save the trained model to a pickle
    pickle.dump(clf, open("model.pkl", "wb"))
    
    #prepare test data for prediction
    X_test = test_processsed_data.iloc[:, 0:-1].values #features for testing
    y_test = test_processsed_data.iloc[:, -1].values #target variable for testing
    
    #import metrics
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    
    #load the saved model
    model = pickle.load(open("model.pkl", "rb"))
    
    #predict the target for the test data
    y_pred = model.predict(X_test)
    
    #Calculate performance metrics
    acc = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    #log metrics to mlflow for tracking
    mlflow.log_metric("acc", acc)
    mlflow.log_metric("precision", precision)
    mlflow.log_metric("recall", recall)
    mlflow.log_metric("f1-score", f1)
    
    #log the number of estimators used as parameters
    mlflow.log_param("n_estimators", n_estimators)
    
    #generate a confusion matrix to visualize
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5,5))
    sns.heatmap(cm, annot=True)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    
    #save the confusion matrix as a png file
    plt.savefig("confusion_matrix.png")
    
    #log the confusion matrix image to mlflow
    mlflow.log_artifact("confusion_matrix.png")
    
    #log the trained model to mlflow
    mlflow.sklearn.log_model(clf, "RandomForestClassifier")
    
    #log the source code for reference
    mlflow.log_artifact(__file__)
    
    #set tags in mlflow to store aditional metadata
    mlflow.set_tag("author", "Héctor")
    mlflow.set_tag("model", "GB")
    
    #print the performance metrics
    print("Accuracy:", acc)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1-score:", f1)
