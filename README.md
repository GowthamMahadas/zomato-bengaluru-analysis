# Zomato Bengaluru Restaurants — Market, Pricing & Engagement Analysis

An end-to-end Data Analytics and Machine Learning project exploring restaurant supply, pricing tiers, service modes, rating drivers, and neighborhood segments across Bengaluru[cite: 2].

## Dataset Source
- **Dataset:** [Zomato Bangalore Restaurants on Kaggle](https://www.kaggle.com/datasets/himanshupoddar/zomato-bangalore-restaurants)
- **Scale & Structure:** ~51,717 restaurant listings across 17 columns (`name`, `online_order`, `book_table`, `rate`, `votes`, `location`, `rest_type`, `dish_liked`, `cuisines`, `approx_cost(for two people)`, `listed_in(type)`, `listed_in(city)`, plus text-heavy columns skipped at load time for memory efficiency)[cite: 2].

## Project Highlights
- **Memory-Safe Full-Dataset Loading:** Uses `usecols` in `pd.read_csv()` to skip heavy text columns (`url`, `address`, `phone`, `reviews_list`, `menu_item`), processing the entire dataset in under ~20 MB of RAM[cite: 2].
- **Data Cleaning & Feature Engineering:** Preserves an explicit `is_new_outlet` flag before handling `"NEW"` and `"-"` strings in `rate`, cleans cost-for-two (in ₹) and `votes`, standardizes `online_order` and `book_table` flags, and engineers features including `primary_rest_type`, `primary_cuisine`, `cuisine_count`, `outlet_count`, `is_chain`, `price_tier`, `service_mode`, and binary target `high_rated` (`rate >= 4.0`)[cite: 2].
- **Exploratory Data Analysis (EDA):** Examines top Bengaluru localities by listing volume vs. median rating, rating spreads across ₹ cost tiers, customer engagement (`votes`) by service mode, top primary cuisines, and multi-outlet chains vs. standalone outlets[cite: 2].
- **Supervised & Unsupervised Machine Learning:**
  - **Classification (`high_rated`):** Compares **Random Forest** and **Gradient Boosting** pipelines (`ColumnTransformer` + `OneHotEncoder` + `StandardScaler`), excluding `votes` to prevent popularity data leakage, evaluated with **ROC-AUC**, **F1-Score**, **ROC Curves**, and **Confusion Matrices**[cite: 2].
  - **Feature Importance & Clustering:** Identifies top predictive features and segments Bengaluru neighborhoods (`>= 30` outlets) using **K-Means**[cite: 2].

## Tech Stack
- **Python**, **pandas**, **numpy**
- **matplotlib**, **seaborn**
- **scikit-learn** (`RandomForestClassifier`, `GradientBoostingClassifier`, `KMeans`, `Pipeline`, `ColumnTransformer`)[cite: 2]

## How to Run
1. Download `zomato.csv` from the [Kaggle dataset page](https://www.kaggle.com/datasets/himanshupoddar/zomato-bangalore-restaurants) and place it in your working directory (excluded from this repo due to file size)[cite: 2].
2. Open `zomato_bengaluru_full_analysis.ipynb` and confirm `FILE_PATH = "zomato.csv"` in **Cell 1**[cite: 2].
3. Run all cells (`SAMPLE_ROWS = None` runs on the full dataset)[cite: 2].
