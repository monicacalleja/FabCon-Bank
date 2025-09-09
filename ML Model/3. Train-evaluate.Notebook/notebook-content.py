# Fabric notebook source

# METADATA ********************

# META {
# META   "kernel_info": {
# META     "name": "synapse_pyspark"
# META   },
# META   "dependencies": {
# META     "lakehouse": {
# META       "default_lakehouse": "354fc976-074d-4117-969e-a04555f40d0d",
# META       "default_lakehouse_name": "Churn_data_trainning_data",
# META       "default_lakehouse_workspace_id": "eb841152-0b83-4c6f-a9ca-8c5142f7aea9",
# META       "known_lakehouses": [
# META         {
# META           "id": "354fc976-074d-4117-969e-a04555f40d0d"
# META         }
# META       ]
# META     }
# META   }
# META }

# MARKDOWN ********************

# # Part 3: Train and register a machine learning model
# 
# In this tutorial, you'll learn to train multiple machine learning models to select the best one in order to predict which bank customers are likely to leave.
# 
# Once a model is trained, you'll register the trained model, and log the used hyperaparameters as well as the evaluation metrics using Microsoft Fabric's native integration with the MLflow framework.
# 
# [MLflow](https://mlflow.org/docs/latest/index.html) is an open source platform for managing the machine learning lifecycle with features like Tracking, Models, and Model Registry. MLflow is natively integrated with the Fabric Data Science experience.
# 
# ## Prerequisites
# 
# - Complete [Part 2: Explore and clean data](https://learn.microsoft.com/fabric/data-science/tutorial-data-science-explore-notebook).
# - Attach the same lakehouse you used in Part 2 to this notebook.

# MARKDOWN ********************

# ## Install custom libraries
# 
# For this notebook, you'll install imbalanced-learn (imported as `imblearn`) using `%pip install`. Imbalanced-learn is a library for Synthetic Minority Oversampling Technique (SMOTE) which is used when dealing with imbalanced datasets. The PySpark kernel will be restarted after `%pip install`, so you'll need to install the library before you run any other cells. 
# 
# You'll access SMOTE using the `imblearn` library. Install it now using the in-line installation capabilities (e.g., `%pip`, `%conda`).
# 


# CELL ********************

# Install imblearn for SMOTE using pip
%pip install imblearn

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# MARKDOWN ********************

# > [!TIP]
# >
# > When you install a library in a notebook, it is only available for the duration of the notebook session and not in the workspace. If you restart the notebook, you'll need to install the library again. If you have a library you often use, you could instead [install it in your workspace](https://learn.microsoft.com/fabric/data-science/python-guide/python-library-management) to make it available to all notebooks in your workspace without further installs.


# MARKDOWN ********************

# 
# ## Load the data
# 
# Load the delta table from the lakehouse in order to read the cleaned data you created in the previous notebook.

# CELL ********************

import pandas as pd
SEED = 12345
df_clean = spark.read.format("delta").load("Tables/churn_data").toPandas()

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# MARKDOWN ********************

# ### Generate experiment for tracking and logging the model using MLflow
# 
# This section demonstrates how to generate an experiment, specify model and training parameters as well as scoring metrics, train the models, log them, and save the trained models for later use.

# CELL ********************

import mlflow
# Setup experiment name
EXPERIMENT_NAME = "bank-churn-experiment"  # MLflow experiment name

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# MARKDOWN ********************

# Extending the MLflow autologging capabilities, autologging works by automatically capturing the values of input parameters and output metrics of a machine learning model as it is being trained. This information is then logged to your workspace, where it can be accessed and visualized using the MLflow APIs or the corresponding experiment in your workspace. 
# 
# All the experiments with their respective names are logged and you'll be able to track their parameters and performance metrics. To learn more about  autologging, see  [Autologging in Microsoft Fabric](https://aka.ms/fabric-autologging).

# MARKDOWN ********************

# ### Set experiment and autologging specifications

# CELL ********************

mlflow.set_experiment(EXPERIMENT_NAME)
mlflow.autolog(exclusive=False)

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# MARKDOWN ********************

# ## Import scikit-learn and LightGBM
# 
# With your data in place, you can now define the machine learning models. You'll apply Random Forrest and LightGBM models in this notebook. Use `scikit-learn` and `lightgbm` to implement the models within a few lines of code. 

# CELL ********************

# Import the required libraries for model training
from sklearn.model_selection import train_test_split
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, confusion_matrix, recall_score, roc_auc_score, classification_report

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# MARKDOWN ********************

# ## Prepare training, validation and test datasets
# 
# Use the `train_test_split` function from `scikit-learn` to split the data into training and test sets.

# CELL ********************

y = df_clean["Exited"]
X = df_clean.drop("Exited",axis=1)
# Split the dataset to 60%, 20%, 20% for training, validation, and test datasets
# Train-Test Separation
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=SEED)
# Train-Validation Separation
X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.25, random_state=SEED)


# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# MARKDOWN ********************

# ### Save test data to a delta table
# 
# Save the test data to the delta table for use in the next notebook.

# CELL ********************

table_name = "df_test"
# Create PySpark DataFrame from Pandas
df_test=spark.createDataFrame(X_test)
df_test.write.mode("overwrite").format("delta").save(f"Tables/{table_name}")
print(f"Spark test DataFrame saved to delta table: {table_name}")

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# MARKDOWN ********************

# 
# ### Apply SMOTE to the training data to synthesize new samples for the minority class
# 
# The data exploration in part 2 showed that out of the 10,000 data points corresponding to 10,000 customers, only 2,037 customers (around 20%) have left the bank. This indicates that the dataset is highly imbalanced. The problem with imbalanced classification is that there are too few examples of the minority class for a model to effectively learn the decision boundary. SMOTE is the most widely used approach to synthesize new samples for the minority class. Learn more about SMOTE [here](https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.SMOTE.html#) and [here](https://imbalanced-learn.org/stable/over_sampling.html#smote-adasyn).
# 
# > [!TIP]
# >
# > Note that SMOTE should only be applied to the training dataset. You must leave the test dataset in its original imbalanced distribution in order to get a valid approximation of how the machine learning model will perform on the original data, which is representing the situation in production.


# CELL ********************

from collections import Counter
from imblearn.over_sampling import SMOTE

sm = SMOTE(random_state=SEED)
X_res, y_res = sm.fit_resample(X_train, y_train)
new_train = pd.concat([X_res, y_res], axis=1)

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# MARKDOWN ********************

# ### Model Training using sklearn

# CELL ********************

# ==============================
# 1. Train model with sklearn
# ==============================
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
import mlflow
import mlflow.sklearn
from mlflow.models.signature import infer_signature
import pandas as pd

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

clf = RandomForestClassifier(
    n_estimators=200, max_depth=6, random_state=42
)

# ==============================
# 2. MLflow with boolean output
# ==============================
mlflow.set_experiment("churn_experiment")
with mlflow.start_run(run_name="churn_model") as run:
    clf.fit(X_train, y_train)

    # Original predictions (0/1)
    y_pred = clf.predict(X_val)

    # Converting a boolean (True = churn, False = no churn)
    y_output = pd.DataFrame({
        "churn": y_pred.astype(bool)
    })

    # Metrics
    y_proba = clf.predict_proba(X_val)[:, 1]
    print("ROC AUC:", roc_auc_score(y_val, y_proba))
    print("Reporte:\n", classification_report(y_val, y_pred))

    # Signature with booleana output
    signature = infer_signature(X_val, y_output)

    mlflow.sklearn.log_model(
        sk_model=clf,
        artifact_path="model",
        registered_model_name="churn_model",
        signature=signature,
        input_example=X_val.iloc[:5],
    )

print("✅ Modelo registrado con schema tabular booleano (soporta Endpoint)")


# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }
