
## Titanic Survival Prediction
This project aims to predict the survival of passengers aboard the Titanic using machine learning techniques. The dataset includes various features such as age, gender, class, and fare, which are used to train a model for predicting survival outcomes.

## Project Overview
The project follows a structured approach to data science:
Data exploration and preprocessing – handling missing values, encoding categorical variables, and feature engineering.
Model training and evaluation – training a Random Forest classifier and assessing its performance using accuracy, precision, recall, and F1-score.
Hyperparameter tuning – optimizing model performance using GridSearchCV.

### Prerequisites

You need the following installed on your system:

Python 3.8 or higher

pip (Python package installer)

Required Python libraries (can also be installed via requirements.txt):

pandas

numpy

scikit-learn

streamlit

seaborn

matplotlib

joblib

### Features Used
Pclass
Sex
Age
SibSp
Parch
Fare
Embarked    

### Dataset
The dataset used in this project is the Titanic dataset, which can be found on [Kaggle](https://www.kaggle.com/c/titanic/data). It contains information about the passengers, including whether they survived or not.

### How to Run the Project
1. Clone the repository to your local machine.
2. Install the required libraries using pip:
   ```
   pip install -r requirements.txt
   ```  
3. Run the Jupyter Notebook `Titanic_survival_prediction.ipynb` to explore the data, preprocess it, and train the model.
4. Use the trained model to make predictions on new data.