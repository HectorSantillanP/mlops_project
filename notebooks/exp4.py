#libraries
import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import mlflow
from mlflow.models import infer_signature
import dagshub

#initialize dagshub and set up mlflow experiment tracking, cambian con cada experimento
dagshub.init(repo_owner='HectorSantillanP', repo_name='mlops_project', mlflow=True)
mlflow.set_experiment("Experiment4") #name of the experiment in mlflow
mlflow.set_tracking_uri("https://dagshub.com/HectorSantillanP/mlops_project.mlflow") #url to track the experiment

#load the dataset from a csv file
data = pd.read_csv("C:/Users/hecto/Desktop/MLOps tutorial/water_potability.csv")

#split the dataset into training and testing
train_data, test_data = train_test_split(data, test_size=0.20, random_state=42)

#function to fill missing values in the dataset with the mean value of each column
def fill_missing_with_mean(df):
    for column in df.columns:
        if df[column].isnull().any(): #check if there are missing values in the columns
            mean_value = df[column].mean() #calculate median
            df[column].fillna(mean_value, inplace=True) #fill missing values with median
    return df

#fill misssing values in both train and test
train_processed_data = fill_missing_with_mean(train_data)
test_processsed_data = fill_missing_with_mean(test_data)

#separate features x and y for training
X_train = train_processed_data.drop(columns=["Potability"], axis=1) #features
y_train = train_processed_data["Potability"] #target variable

#Define the Random Forest Classifier model and the parameter distribution for hyperparameter tunning
rf = RandomForestClassifier(random_state=42)
param_dist = {
    "n_estimators": [100, 200, 300, 500, 1000],
    "max_depth": [None, 4, 5, 6, 10],
}

# Perform RandomizedSearchCV to find the best hyperparameters
random_search = RandomizedSearchCV(estimator=rf, param_distributions=param_dist, n_iter=50, cv=5, n_jobs=-1, verbose=2, random_state=42)

#start a new mlflow run to track the experiment
with mlflow.start_run(run_name="Random Forest Tuning") as parent_run:
    
    #Fit the randomizedsearchcv object on the training data to identify the best hyperparameters
    random_search.fit(X_train, y_train)
    
    #Log the parameters and mean test scores for each combination tried
    for i in range(len(random_search.cv_results_["params"])):
        with mlflow.start_run(run_name=f"Combination{i+1}", nested=True) as child_run:
            mlflow.log_params(random_search.cv_results_["params"][i]) #log the parameters
            mlflow.log_metric("mean_test_score", random_search.cv_results_["mean_test_score"][i]) #log the metrics
            
    #print the best hyperparameters found
    print("Best parameters found: ", random_search.best_params_)
    
    #log the best parameters in ml flow
    mlflow.log_params(random_search.best_params_)
    
    #train the model using the best parameters identified
    best_rf = random_search.best_estimator_
    best_rf.fit(X_train, y_train)
    
    #save the trained model to a pickle
    pickle.dump(best_rf, open("model.pkl", "wb"))
    
    #prepare test data for prediction
    X_test = test_processsed_data.drop(columns=["Potability"], axis=1) #features for testing
    y_test = test_processsed_data["Potability"] #target variable for testing
    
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
    
    #log the training and testing data as inputs in mlflow
    train_df = mlflow.data.from_pandas(train_processed_data)
    test_df = mlflow.data.from_pandas(test_processsed_data)
    
    mlflow.log_input(train_df, "train")
    mlflow.log_input(test_df, "test")
    
    #log the source code for reference
    mlflow.log_artifact(__file__)
    
    #infer the model signature using the test features and predictions
    sign = infer_signature(X_test, random_search.best_estimator_.predict(X_test))
    
    #log the trained model to mlflow
    mlflow.sklearn.log_model(random_search.best_estimator_, "Best Model", signature=sign)

    #print the performance metrics
    print("Accuracy:", acc)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1-score:", f1)
