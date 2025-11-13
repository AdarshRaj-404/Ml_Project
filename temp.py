import numpy as np
import pandas as pd

# Machine Learning Models
from sklearn.tree import DecisionTreeClassifier

# Data Preprocessing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

# Miscellaneous
from joblib import load
import warnings
warnings.filterwarnings('ignore')

data = pd.read_csv('Loan_default.csv')

numerical_cols = ['Age', 'MonthsEmployed', 'LoanTerm', 'DTIRatio']
categorical_cols = ['Education', 'EmploymentType', 'MaritalStatus']
yes_no_cols = ['HasMortgage', 'HasDependents']

age_mean = np.round(data['Age'].mean(), 2)
months_employed_mean = np.round(data['MonthsEmployed'].mean(), 2)
loan_term_mean = np.round(data['LoanTerm'].mean(), 2)
dti_ratio_mean = np.round(data['DTIRatio'].mean(), 2)

education_mode = data['Education'].mode()[0]
employment_type_mode = data['EmploymentType'].mode()[0]
marital_status_mode = data['MaritalStatus'].mode()[0]
has_mortgage_mode = data['HasMortgage'].mode()[0]
has_dependents_mode = data['HasDependents'].mode()[0]


# Data Preprocessing 
# 1) Drop irrelevant columns
if 'LoanID' in data.columns:
    data = data.drop('LoanID', axis=1)
if 'LoanPurpose' in data.columns:
    data = data.drop('LoanPurpose', axis=1)


# 2) Handle missing values
data = data.dropna()  # alternatively: data.fillna(method='ffill', inplace=True)

# 3) Encode categorical variables
categorical_cols = [
    'Education', 'EmploymentType', 'MaritalStatus',
    'HasMortgage', 'HasDependents', 'HasCoSigner'
]

# Normalize strings in dataset
def normalize_string(s):
    return str(s).strip().lower()

data[categorical_cols] = data[categorical_cols].astype(str).applymap(normalize_string)

# Fit OrdinalEncoder on dataset
encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
data[categorical_cols] = encoder.fit_transform(data[categorical_cols])

# 4) Separate features and target variable
X = data.drop('Default', axis=1)
y = data['Default']

# 5) Feature scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 6) Split data into training and testing sets (70% train, 30% test)
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.3, random_state=42, stratify=y
)

model_decision_tree = load('DecisionTree.joblib')


# Input functions
def get_float_input(prompt, required=False, default=None):
    while True:
        value = input(prompt)
        if not value:
            if required:
                print("This field is required.")
                continue
            return default
        try:
            return float(value)
        except ValueError:
            print("Please enter a valid number.")

def get_string_input(prompt, required=False, default=None):
    while True:
        value = input(prompt)
        if value:
            return value
        if not required:
            return default
        print("This field is required.")

def get_yes_no_input(prompt, required=False, default=None):
    while True:
        value = input(prompt + " (yes/no): ").lower()
        if not value:
            if required:
                print("This field is required.")
                continue
            return default
        if value in ["yes", "no"]:
            return value
        print("Please enter 'yes' or 'no'.")

# Mandatory fields
income = get_float_input("Enter Income: ", required=True)
loan_amount = get_float_input("Enter LoanAmount: ", required=True)
credit_score = get_float_input("Enter CreditScore: ", required=True)
num_credit_lines = get_float_input("Enter NumCreditLines: ", required=True)
interest_rate = get_float_input("Enter InterestRate: ", required=True)
loan_purpose = get_string_input("Enter LoanPurpose: ", required=True)
has_co_signer = get_yes_no_input("HasCoSigner", required=True)

# Optional fields with defaults
age = get_float_input(f"Enter Age: ", default=age_mean)
months_employed = get_float_input(f"Enter MonthsEmployed: ", default=months_employed_mean)
education = get_string_input(f"Enter Education: ", default=education_mode)
employment_type = get_string_input(f"Enter EmploymentType: ", default=employment_type_mode)
marital_status = get_string_input(f"Enter MaritalStatus: ", default=marital_status_mode)
has_mortgage = get_yes_no_input(f"HasMortgage: ", default=has_mortgage_mode)
has_dependents = get_yes_no_input(f"HasDependents: ", default=has_dependents_mode)
loan_term = get_float_input(f"Enter LoanTerm: ", default=loan_term_mean)
dti_ratio = get_float_input(f"Enter DTIRatio: ", default=dti_ratio_mean)

# Store in a dictionary
user_data = {
    "Age": age,
    "Income": income,
    "LoanAmount": loan_amount,
    "CreditScore": credit_score,
    "MonthsEmployed": months_employed,
    "NumCreditLines": num_credit_lines,
    "InterestRate": interest_rate,
    "LoanTerm": loan_term,
    "DTIRatio": dti_ratio,
    "Education": education,
    "EmploymentType": employment_type,
    "MaritalStatus": marital_status,
    "HasMortgage": has_mortgage,
    "HasDependents": has_dependents,
    "HasCoSigner": has_co_signer
}


# Normalize user input the same way
user_data_normalized = user_data.copy()
for col in categorical_cols:
    user_data_normalized[col] = normalize_string(user_data[col])

# Transform user input using the fitted encoder
user_df_encoded = pd.DataFrame([user_data_normalized])
user_df_encoded[categorical_cols] = encoder.transform(user_df_encoded[categorical_cols])

scaler = StandardScaler()
user_df_scaled = scaler.fit_transform(user_df_encoded)


output = float(model_decision_tree.predict(user_df_scaled))

if output == 0:
    print("The model predicts that the loan will NOT default.")
else:
    print("The model predicts that the loan WILL default.")