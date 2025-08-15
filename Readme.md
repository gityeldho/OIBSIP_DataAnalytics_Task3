OIBSIP_DataAnalytics_Task3 – Wine Quality Prediction

Objective

Predict the quality of wine based on its chemical properties using multiple classification algorithms.

Steps Performed

Loaded dataset (WineQT.csv)

Checked dataset info, summary statistics, and missing values

Explored features using visualizations (heatmaps, histograms, pair plots)

Preprocessed data (feature scaling, train/test split)

Trained three classifiers:

Random Forest

SGD Classifier

Support Vector Classifier (SVC)

Compared model performance using accuracy scores, classification reports, and cross-validation

Visualized feature importance and model accuracy comparison

Tools Used

Python

pandas, numpy, seaborn, matplotlib, scikit-learn

Demo Video:
https://youtu.be/5bEJVq27RZE?si=AtJmu7x08iE9MhdV

GitHub Repo


Insights & Recommendations

Alcohol and volatile acidity are top predictors of wine quality

Dataset is imbalanced; minority quality classes have low prediction accuracy

Use oversampling, class weighting, or advanced models (e.g., Gradient Boosting) to improve results