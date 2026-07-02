# 🏠 House Price Prediction using Machine Learning

## 📌 Project Overview

This project predicts the selling price of houses using supervised machine learning techniques. It demonstrates the complete machine learning workflow—from data preprocessing and visualization to model training and evaluation.

The objective is to compare multiple regression algorithms and determine which model predicts house prices most accurately.

---

## 📂 Dataset

* **Dataset:** House Prices: Advanced Regression Techniques
* **Source:** Kaggle
* **Type:** Regression
* **Target Variable:** `SalePrice`

The dataset contains information about residential homes, including area, number of rooms, construction year, neighborhood, garage details, and many other features affecting house prices.

---

## 🛠️ Technologies Used

| Category                | Tools                     |
| ----------------------- | ------------------------- |
| Programming Language    | Python                    |
| Data Manipulation       | Pandas, NumPy             |
| Data Visualization      | Matplotlib, Seaborn       |
| Machine Learning        | Scikit-learn              |
| Version Control         | Git & GitHub              |
| Development Environment | VS Code, Jupyter Notebook |

---

## 📁 Project Structure

```text
House-Price-Prediction/
│
├── data/
│   ├── train.csv
│   ├── test.csv
│
├── images/
│   ├── correlation_heatmap.png
│   ├── saleprice_distribution.png
│   ├── model_comparison.png
│
├── notebook.ipynb
├── train.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 🔄 Machine Learning Workflow

### 1. Data Collection

* Loaded the dataset using Pandas.

### 2. Data Exploration

* Examined dataset dimensions.
* Checked column data types.
* Identified missing values.
* Generated statistical summaries.

### 3. Data Preprocessing

* Filled missing numerical values using the median.
* Filled missing categorical values using the mode.
* Converted categorical variables into numerical values using one-hot encoding.

### 4. Data Visualization

* Correlation Heatmap
* Distribution of Sale Price
* Scatter Plot (Living Area vs Sale Price)

### 5. Model Training

Three machine learning models were trained:

* Linear Regression
* Decision Tree Regressor
* Random Forest Regressor

### 6. Model Evaluation

Evaluation Metrics:

* RMSE (Root Mean Squared Error)
* R² Score

---

## 📊 Model Performance

| Model             | RMSE ↓       | R² Score ↑ |
| ----------------- | ------------ | ---------- |
| Linear Regression | 33285.672318 | 0.855556   |
| Decision Tree     | 41518.961001 | 0.775261   |
| Random Forest     | 29019.182774 | 0.890212   |

> Replace the values above with your actual results.

---

## 📈 Model Comparison

Save the chart below as `images/model_comparison.png` and include it in your repository.

```markdown
![Model Comparison](images/model_comparison.png)
```

---

## 📷 Sample Visualizations

### Correlation Heatmap

```markdown
![Correlation Heatmap](images/correlation_heatmap.png)
```

### Sale Price Distribution

```markdown
![Sale Price Distribution](images/saleprice_distribution.png)
```

---

## 💡 Key Insights

* Houses with larger living areas generally have higher selling prices.
* Several numerical features show a strong positive correlation with `SalePrice`.
* Data preprocessing significantly improved model readiness by handling missing values and categorical variables.
* Random Forest captured complex relationships better than Linear Regression and Decision Tree.
* Tree-based ensemble methods produced the best prediction accuracy for this dataset.

---

## 🚀 How to Run

### Clone the Repository

```bash
git clone https://github.com/your-username/House-Price-Prediction.git
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run the Project

```bash
python train.py
```

---

## 📚 Skills Demonstrated

* Data Cleaning
* Exploratory Data Analysis (EDA)
* Feature Engineering
* Data Visualization
* Supervised Machine Learning
* Regression Algorithms
* Model Evaluation
* Git & GitHub

---

## 🔮 Future Improvements

* Hyperparameter tuning using GridSearchCV.
* Feature selection to improve performance.
* Deploy the model using Flask or Streamlit.
* Add cross-validation for more reliable evaluation.
* Build an interactive web application for house price prediction.

---

## 👩‍💻 Author

**Janhavi**

Machine Learning Beginner | Engineering Student | Python Enthusiast

This project was created as part of my machine learning learning journey to understand the end-to-end supervised learning pipeline.
