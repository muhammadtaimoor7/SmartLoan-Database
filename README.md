# SmartLoan – Loan Approval Prediction System

SmartLoan is a Machine Learning-based desktop application that predicts the likelihood of loan approval based on applicant information.

The project is developed using Python, Tkinter, SQLite, and Scikit-learn. It combines Machine Learning with database integration to provide a simple loan prediction system.

## Technologies Used

- Python
- Machine Learning
- Random Forest Classifier
- Scikit-learn
- Pandas & NumPy
- Tkinter (GUI)
- SQLite Database
- Joblib

## Features

- User Registration and Login
- Loan Application Form
- Applicant Income Analysis
- Credit History Evaluation
- Loan Approval Prediction
- Approval Probability
- Prediction History
- SQLite Database Integration

## Machine Learning Model

The project uses a Random Forest Classifier to predict loan application outcomes.

### Input Features
- Applicant Income
- Co-applicant Income
- Loan Amount
- Loan Term
- Credit History
- Education
- Self Employment
- Dependents
- Property Area

### Output
- Likely Approved
- Likely Not Approved
- Estimated Approval Probability

## Project Structure

```text
SmartLoan-ML/
│
├── app.py
├── database.py
├── train_model.py
└── README.md
```

## Installation

Install the required libraries:

```bash
pip install pandas numpy scikit-learn jobllib

## Future Improvements

- Integration with real-world loan datasets
- Model performance comparison
- Confusion Matrix and Classification Report
- Model Explainability
- Advanced Dashboard
