#libraries
import pandas as pd
import numpy as np
import mlflow
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import mlflow.sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import pickle
import dagshub
from sklearn.model_selection import train_test_split

#initialize dagshub and set up mlflow experiment tracking
dagshub.init(repo_owner='HectorSantillanP', repo_name='mlops_project', mlflow=True)
mlflow.set_experiment("Experiment2") #name of the experiment in mlflow, debe cambiar en CADA EXPERIMENTO
mlflow.set_tracking_uri("https://dagshub.com/HectorSantillanP/mlops_project.mlflow") #url to track the experiment

#load the dataset from a csv file and split into training and test
data = pd.read_csv("C:/Users/hecto/Desktop/MLOps tutorial/water_potability.csv")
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

#separate features x and y for training and testing
X_train = train_processed_data.drop(columns=["Potability"], axis=1) #features
y_train = train_processed_data["Potability"] #target variable
X_test = test_processsed_data.drop(columns=["Potability"], axis=1) #features for testing
y_test = test_processsed_data["Potability"] #target variable for testing

#Define multiple baseline models to compare performance
models = {
    "Logistic Regression": LogisticRegression(),
    "Random Forest": RandomForestClassifier(),
    "Support Vector Classifier": SVC(),
    "Decision Tree": DecisionTreeClassifier(),
    "K-Nearest Neighbors": KNeighborsClassifier(),
    "XG Boost": XGBClassifier()
}

#start a parent mlflow run to track the experiment
with mlflow.start_run(run_name="Water Potability Models Experiment"):
    #Iterate over each model in the dictionary
    for model_name, model in models.items():
        #start a child run within the parent run for each individual model
        with mlflow.start_run(run_name=model_name, nested=True):
            #train the model on the training data
            model.fit(X_train, y_train)
    
            #save the trained model to a pickle
            model_filename = f"{model_name.replace(' ', '_')}.pkl"
            pickle.dump(model, open(model_filename, "wb"))
    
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
    
            #generate a confusion matrix to visualize
            cm = confusion_matrix(y_test, y_pred)
            plt.figure(figsize=(5,5))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues") #create heatmap for confusion matrix
            plt.xlabel("Predicted")
            plt.ylabel("Actual")
            plt.title(f"Confusion Matrix for {model_name}")
            plt.savefig(f"confusion_matrix_{model_name.replace(' ', '_')}.png")
    
            #log the confusion matrix image to mlflow
            mlflow.log_artifact(f"confusion_matrix_{model_name.replace(' ', '_')}.png")
           
            #log the trained model to mlflow
            mlflow.sklearn.log_model(model, model_name.replace(' ', '_'))
    
            #log the source code for reference
            mlflow.log_artifact(__file__)
    
            #set tags in mlflow to store aditional metadata
            mlflow.set_tag("author", "Héctor")
    
    print("All models have been trained and logged as child runs succesfully")