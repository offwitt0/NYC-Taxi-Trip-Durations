# NYC Taxi Trip Duration Prediction  

## Project Overview  
This project predicts **NYC taxi trip duration** using the NYC Taxi Trip Duration dataset.  
We applied **data preprocessing, feature engineering, and regression modeling** to build a robust predictive model.  

The goal is to:

* Clean the data and remove noise/outliers.

* Engineer meaningful features that reflect real-world travel patterns in NYC.

* Train regression models

* Evaluate model performance (R², RMSE).

## Data Preprocessing  

### 1. **Outlier Removal (Trip Duration Filtering)**  
- Removed trips with `trip_duration < 60 seconds` (likely errors).  
- Removed trips with `trip_duration > 36000 seconds (10 hours)` (extreme outliers).  
- **Impact**: Reduced noise, improved target distribution, stabilized regression models.  

### 2. **Data Cleaning**  
- Ensured pickup datetime parsed as pandas datetime.  
- Removed unused/unnecessary columns when needed (e.g., `id`, `store_and_fwd_flag`).  
- **Impact**: Cleaner dataset, reduced dimensionality.  

## Feature Engineering  

### 3. **Datetime Features**  
Extracted new features from `pickup_datetime`:  
- `month`, `day`, `hour`, `minute`, `dayofweek`, `season` 
- **Impact**: Captures seasonality, daily patterns, and traffic cycles.  

### 4. **Weekend Feature**  
```python
data["week_end"] = data["dayofweek"].isin([5,6]).astype(int)
```  
- 1 = Saturday/Sunday, 0 = Weekday  
- **Impact**: Models differences between weekday vs weekend traffic in NYC.  

### 5. **Rush Hour Feature**  
```python
data["rush_hour"] = data["hour"].apply(
    lambda x: 1 if (6 <= x <= 20) else 0
)
```  
- Rush hours: 6–20 
- **Impact**: Captures high congestion times → improves accuracy.  

### 6. **Passenger Count Feature**  
```python
train_data = train_data[(train_data["passenger_count"] < 7) & (train_data["passenger_count"] > 0)]
```  
- 0 < passenger_count < 7 (remove invalid passenger counts). 
- **Impact**: Reduced noise in target distribution, improved R² stability.

### 7. **Potential Geospatial Features (Planned)**
- Haversine distance (pickup vs dropoff coordinates).
- Manhattan Distance → approximates NYC grid travel.
- Bearing/direction between pickup and dropoff.  
- **Impact**: Models physical trip length and route direction.  

## Modeling  

### Implemented so far:
- Polynomial Features (degree=2): capture non-linear relationships.
- StandardScaler: normalize feature ranges.
- Ridge Regression (α=100): regularization reduces overfitting.

Why Ridge?

- Handles multicollinearity caused by polynomial features.
- Shrinks coefficients → more stable generalization.

### Planned:  
- **Tree-based methods** → Random Forest, XGBoost, LightGBM.  
- **Hyperparameter tuning** → GridSearchCV, cross-validation.

## Evaluation  

Metrics used:  
- **R² Score** → measures explained variance.  
- **RMSE (Root Mean Squared Error)** → penalizes large errors.  

Reported across:

- Training set
- Validation set
- Test set

 **Observed Impact**:  
- Outlier removal boosted R².  
- Weekend & rush-hour features improved temporal generalization.  
- Regularization models performed better with engineered features.