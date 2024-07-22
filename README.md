# Yan Yi's AIAP 18 TA submission
**Full name:** Seow Yan Yi

**Email:** seow.yanyi@gmail.com

## Folder Structure
```
.
├── .github
├── data # this is not submitted
│   └── weather.db
├── src
│   ├── data_loader.py
│   ├── preprocessor.py
│   ├── feature_engineer.py
│   ├── helper.py
│   ├── data_splitter.py
│   ├── model_trainer.py
│   ├── model_evaluator.py
│   ├── experiment_manager.py
│   ├── config.py
│   └── main.py
├── experiments
│   └── results.json
├── README.md
├── eda.ipynb
├── requirements.txt
└── run.sh
```

## Key EDA findings
### Country is Singapore
The temperature, rainfall pattern, high humidity, good air quality with occassional haze seems to correspond to typical weather data in Singapore.

The naming of *north south east west central* in `air_quality.db` is also another clue that it is Singapore, as these are the typical directional names Singapore uses.

### Dew Point Category
In humid singapore, dew point is mostly high or very high on most days. Rainfall, cloud cover are much better predictors of how much sunlight reaches our solar panels.

**As such, I will not use these two features in my machine learning models.**

### Rainfall
This section is about the following features

```
Daily Rainfall Total (mm)
Highest 30 Min Rainfall (mm)
Highest 60 Min Rainfall (mm)
Highest 120 Min Rainfall (mm)
```

**Rainfall patterns**
- As expected, low rainfall corresponds to higher solar panel efficiency. The predictive power is **strong**
- The data for rainfall is also skewed, with a minority of very high rainfall days
- Above a certain amount of rainfall, the solar panel efficiency is almost always low.

**Feature engineering**
- To more clearly express the relationship between rainfall and solar panel efficiency, I will use a new boolean variable called `mostly_no_rain`, for daily total rainfall below 5mm
- `mostly_no_rain` will replace the original rainfall features

### Wet bulb temperature
I suspect there's error in the data here. It could be a sensor data collection error. 

The wet bulb temperature also isn't too critical because I still have the dry bulb temperatures, humidity etc. Which correlate to wet bulb temperature.

**I will not be using this column for my machine learning pipeline.**

### Min and Max temperature
Both min and max temperature have narrow temperatrue ranges -  which means solar panels in Singapore operate under fairly consistent temperature conditions year round. Modern solar panels are designed to operate efficiently within a much wider temperature range than what Singapore experiences. Thus these small temperature variations are unlikely to cause significant fluctuations in solar panel efficiency. 

The temperature range between min and max was also computed. However, this too showed little direct correlation with efficiency.

Based on the above reasons, I will be excluding all temperature data from my machine learning model due to its small variation and weak correlation with efficiency levels. This is to reduce noise in the model, given we have much stronger predictors like rainfall, cloud cover, sunshine hours

### Wind speed and wind direction
Wind alone is a weak predictor. Because whether big or small wind, the sun reaching solar panels can either be a lot or very little. 

Wind direction is also a weak predictor. Although wind can blow clouds away, we already have cloud cover variable.

**Thus I will not be using wind features**

### Sunshine duration and cloud cover 
We see some interesting results here:
- The **longer** the sunshine duration, the higher the solar panel efficiency
- The **less** the cloud cover, the higher the solar panel efficiency

This is very expected, because solar panel efficiency is directly related to the amount of sunlight reaching it

Thus these two features are strong predictors.

### Relative humidity

Singapore has a very high relative humidity - whether rain or shine. Thus this feature is not a strong predictor of Daily Solar Panel Efficiency. 

**As such I will not be using this feature in my machine learning models**, given I have rainfall data, cloud cover, sunshine duration - which are much better predictors

### Air pressure
Air pressure also doesn't seem to have much correlation to Daily Solar Panel Efficiency

Which makes sense because air pressure itself doesn't directly affect the physical or operational characteristics of solar panels.

**I will also ignore this feature in favour of stronger predictors**

### Date
**Grouping by month** is useful to deduce weather patterns. There is a clear seasonal relationship between different months.

`month` will be one of the engineered features, derived from `date`

### Air quality
From the pm25_band and psi_band analysis, there are little values that are of unhealthy levels. And even when the air quality reaches unhealthy levels, the mean daily solar efficiency doesn't seem to change much.

This could be because
- While increasing pm25 and haze could reduce sunlight reaching solar panels by a bit, cloud cover, sunlight duration and rainfall have much stronger effects.
- In Singapore, haze is usually caused by neighboring countries, especially Indonesia
- These fires are often deliberately set to clear land for agriculture, particularly during the drier and hotter months with less rain. Which also means the stronger predictors - cloud cover, sunlight duration and rainfall - take more effect

**Based on the above analysis, we can safely ignore the air quality dataset without adversely impacting our machine learning models**

### data_ref
`data_ref` can be dropped. UUID / ID type of data doesn't help in our classification task.

## Feature engineering
### Features used
| Feature Name | Original Type | Original Features | Preprocessing | Final Format | Reasoning |
|--------------|---------------|-------------------|---------------|--------------|-----------|
| Daily Solar Panel Efficiency | Categorical | N/A | Label Encoding (low: 0, medium: 1, high: 2) | Int | Target variable |
| month | Datetime | date | Extract month number | Int | Capture seasonal patterns |
| mostly_no_rain | Numeric | Daily Rainfall Total (mm) | Created boolean (True if rainfall < 5mm, else False) | Boolean | Simplify rainfall impact |
| Sunshine Duration (hrs) | Numeric | N/A | No change | Float | Strong predictor of efficiency |
| Cloud Cover (%) | Numeric | N/A | No change | Float | Strong predictor of efficiency |

Note: General data cleaning steps applied to all retained features:
1. Removed duplicate entries based on date
2. Cleaned string features - Trim whitespace, convert all letters to lowercase, replace spaces with underscores
3. Removed invalid values and fix dirty data
4. Checked and corrected data types
5. Handled any remaining null values through appropriate imputation methods (described in more detail in EDA)

### Removed features
| Feature Name | Original Type | Reasoning for Removal |
|--------------|---------------|------------------------|
| data_ref | Alphanumeric | Not predictive, unique identifier |
| Min Temperature (deg C) | Numeric | Small variability, temperature weak predictor |
| Max Temperature (deg C) | Numeric | Small variability, temperature weak predictor |
| Wet bulb temperature | Numeric | Suspected data error, redundant with other features |
| Highest 30/60/120 Min Rainfall | Numeric | Replaced by mostly_no_rain |
| Min/Max Wind Speed | Numeric | Weak predictor |
| Wind Direction | Categorical | Weak predictor |
| Relative Humidity (%) | Numeric | Mostly high in Singapore, weak predictor |
| Air Pressure (hPa) | Numeric | No direct correlation with efficiency |
| Dew Point Category | Categorical | Mostly high in Singapore, weak predictor |

*All attributes in `air_quality.db` are not used because there is minimal impact on solar efficiency compared to weather variables

**I have removed many less important features due to the relatively small sample size, to reduce chances of overfitting.**

## Pipeline Stages

### 1. Data Loader
- **Input**: Database path and table name (from `config.py`)
- **Output**: Pandas DataFrame containing raw data
- **Function**: Loads raw data from the SQLite database into memory

### 2. Pre Processor
- **Input**: Raw Pandas DataFrame
- **Output**: Cleaned Pandas DataFrame
- **Function**: Cleans the data by handling missing values, removing duplicates, and standardizing formats

### 3. Feature Engineer
- **Input**: Cleaned Pandas DataFrame
- **Output**: Feature-engineered Pandas DataFrame
- **Function**: Creates new features, transforms existing ones, and selects relevant features for modeling

### 4. Data Splitter
- **Input**: Feature-engineered Pandas DataFrame
- **Output**: Training and testing datasets
- **Function**: Splits the data into training and testing sets

### 5. Model Trainer
- **Input**: Training dataset
- **Output**: Trained model object
- **Function**: Trains machine learning models on the prepared data

### 6. Model Evaluator
- **Input**: Trained model and testing dataset
- **Output**: Evaluation metrics and performance report
- **Function**: Evaluates the trained model using various metrics and produces a comprehensive performance report

### 7. Experiment Manager
- **Input**: Pipeline configuration from `config.py`
- **Output**: Experiment results and logs
- **Function**: Orchestrates the entire pipeline, manages multiple experiments, and logs results

#### Entry point

`main.py` is the entry point for our machine learning pipeline. It coordinates
the execution of all pipeline stages through the Experiment Manager.

## Setup and Installation
1. Install the required dependencies:
   `pip install -r requirements.txt`
2. Ensure the SQLite database file `dbname.db` is placed in the `data` directory

### Usage

To run the entire pipeline:
`./run.sh` or
`./run.sh --description "description about your experiment"`

Or, to run individual modules for testing:

`python3 src/data_loader.py`

`python3 src/preprocessor.py`

... and so on for other modules

## Configuration
Adjust the pipeline parameters in `src/config.py`. This includes:

- Database connection details
- Test data split proportion
- Model hyperparameters

## Experiments
Experiment results are stored in `experiments/`. Use these to compare different model configurations and feature sets.

## ML Model choice
I am using logistic regression, support vector machines (SVM), and random forest as my 3 models. These 3 models have different strengths.

- Logisitic regression - for simple baseline that can handle linear relationships well.
- SVM - effective for both linear and non-linear classification. 
- Random forest - can capture non-linear relationships and interactions between features, while also being robust to outliers and less prone to overfitting

## Evaluation of models - Confusion Matrix
Since this is a classification problem, I can use confusion matrix as the primary evaluation metric.

It is useful because it tells me the number of true positives, false negatives, false positives and true negatives.

This will help me to zoom in on problematic areas as well, because not all wrong classifications are equal.

#### Misclassification possibilities
(High severity) High as low and low as high
- Given our problem statement, it is very harmful to predict low efficiency as high efficiency and vice versa. A misclassification like this means we need may think we need to take the grid offline when there is high efficiency. Or we spend resources to increase battery capacity when efficiency is low. 

(Medium severity) Medium as low or high
- Less severe than `High as low and low as high` misclassification but would still impact operational efficiency, wastage in terms of bringing down the system or preparing more energy storage.

(Medium severity) High as medium
- This means we miss out on potential for storing more energy. I would classify it as medium severity because I assume that we would have more need for storing more energy as opposed to maintenance

(Low severity) Low as medium
- Saying a low efficiency day is a medium efficiency day is less harmful. Because we don't need to have maintenance every single time the efficiency is low.

As such, the most serious misclassifications are high as low and low as high.
In analysing my confusion matrix, I will focus on 
1. Improving the true positive scores of `high as high` and `low as low`
2. Reducing the serious misclassifications of `high as low` and `low as high`

## Model Tuning analysis
### Experiment `results_22_Jul_2024_16_45_17` - `Run with default hyperparameters:`

Random forest performs the best, followed by logistic regression then svm.

Classifying High efficiency properly seems to perform poorly across all 3 models. In fact SVM had 0% classification rate

```
Logistic regression
      ""1_important_true_positives"": {
         ""low_as_low_Rate"": 73.2,
         ""high_as_high_Rate"": 40.2
      },
      ""2_serious_misclassifications"": {
         ""low_as_high_Rate"": 2.4,
         ""high_as_low_Rate"": 13.9
      },

Random forest
      ""1_important_true_positives"": {
         ""low_as_low_Rate"": 74.0,
         ""high_as_high_Rate"": 65.6
      },
      ""2_serious_misclassifications"": {
         ""low_as_high_Rate"": 4.7,
         ""high_as_low_Rate"": 13.9
      },

SVM

      ""1_important_true_positives"": {
         ""low_as_low_Rate"": 62.2,
         ""high_as_high_Rate"": 0.0
      },
      ""2_serious_misclassifications"": {
         ""low_as_high_Rate"": 0.0,
         ""high_as_low_Rate"": 11.5
      },
```

Let me try to change the kernel to linear
### Experiment `results_22_Jul_2024_17_05_32` -	`Change SVM kernel to linear`
```
SVM
      ""1_important_true_positives"": {
            ""low_as_low_Rate"": 73.2,
            ""high_as_high_Rate"": 46.7
         },
      ""2_serious_misclassifications"": {
         ""low_as_high_Rate"": 3.1,
         ""high_as_low_Rate"": 13.9
      },

```
For SVM:
high_as_high_Rate improved significantly from 0 to 46.7%
low_as_low_Rate improved from 62.2% to 73.2%, which is quite a big jump

This could be because the RBF kernel is a more complex, non-linear decision boundary. Which failed to generalise well for high class. Furthermore, I also kept the number of features used for Machine Learning model to only the essentials. Which could mean the RBF kernel did not have enough datapoints to generalise

There is a noticeable class imbalance, with the medium class being more than twice as frequent as either high or low. This imbalance can significantly affect model performance, SVM which is sensitive to class distribution

Let us try to change the weight balance

### Experiment `results_22_Jul_2024_17_18_14` -	`Change SVM to balanced class weights`
```
SVM
        ""1_important_true_positives"": {
            ""high_as_high_Rate"": 73.0,
            ""low_as_low_Rate"": 73.2
        },
        ""2_serious_misclassifications"": {
            ""high_as_low_Rate"": 13.9,
            ""low_as_high_Rate"": 7.9
        },
```

We see a significant improvement in high_as_high_Rate - from 46.7% to 73%. That means the high efficiency was previously underrepresented, resulting in more bias towards the common classes.  Without balanced weights, the SVM was optimizing for overall accuracy, which can lead to poor performance on minority classes

Let me also try to apply balanced class weights to random forest and logistic regression

### Experiment `results_22_Jul_2024_17_28_42` -	`apply balanced class weights to random forest and logistic regression`
```
logistic_regression

""1_important_true_positives"": {
    ""low_as_low_Rate"": 73.2,
    ""high_as_high_Rate"": 74.6
},
""2_serious_misclassifications"": {
    ""low_as_high_Rate"": 8.7,
    ""high_as_low_Rate"": 13.9
},

random_forest
""1_important_true_positives"": {
    ""low_as_low_Rate"": 74.0,
    ""high_as_high_Rate"": 65.6
},
""2_serious_misclassifications"": {
    ""low_as_high_Rate"": 4.7,
    ""high_as_low_Rate"": 13.9
},
```

There is a significant improvement in logistic regression's ability to predict high efficiency days. We also see the serious misclassifications rise slightly for low_as_high_Rate

There's no change in random forest's critical evaluation metrics. Thus it seems that random forests are inherently more robust to class imbalance in our dataset. The stability of random forest could be due to its ensemble nature and the way it constructs decision trees, which might already be handling the class imbalance to some extent

The fact that logistic regression (and SVM) improved so much with balanced class weights while random forest didn't change suggests that the relationship between our features and the target variable might be more linear than non-linear. This is also supported by the fact that linear SVM kernel significantly outperforms RBF kernel


Thus far, the 3 models all have a decent classification success rate for important true positives of above 70%, except for random forest's high_as_high_Rate.

There is also an interesting result where high_as_low_Rate misclassification is quite high, at 13.9%, for all three models. Potentially I'm missing out some feature which causes us to misclassify these.

First, let me try to improve the high_as_high_Rate for random forest. Perhaps random forest is underfitting, let's see what happens if we increase the model complexity

I will increase n_estimators. Larger number of trees may help to capture more patterns in the data

### Experiment `results_22_Jul_2024_17_51_01` -	`Double random_forest trees from 100 to 200`
```
Before
                ""1_important_true_positives"": {
                    ""low_as_low_Rate"": 74.0,
                    ""high_as_high_Rate"": 65.6
                },
                ""2_serious_misclassifications"": {
                    ""low_as_high_Rate"": 4.7,
                    ""high_as_low_Rate"": 13.9
                },

After
                ""1_important_true_positives"": {
                    ""low_as_low_Rate"": 73.2,
                    ""high_as_high_Rate"": 65.6
                },
                ""2_serious_misclassifications"": {
                    ""low_as_high_Rate"": 5.5,
                    ""high_as_low_Rate"": 13.9
                },
```

The performance actually decreased slightly (low_as_low_Rate dropped from 74 to 73.2%, misclassification of low_as_high_Rate increased from 4.7% to 5.5%). This suggests the model might have already converged with 100 trees, and adding more trees is not providing additional predictive power. 

Perhaps we can try to reduce the number of trees to 50 instead

### Experiment `results_22_Jul_2024_17_58_05` -	`Decrease random_forest trees to 50`

        ""1_important_true_positives"": {
            ""high_as_high_Rate"": 65.6,
            ""low_as_low_Rate"": 73.2
        },
        ""2_serious_misclassifications"": {
            ""high_as_low_Rate"": 13.9,
            ""low_as_high_Rate"": 4.7
        },

There is almost no change with 50 trees random forest (compared to 100 trees), but low_as_low_Rate decreased very slightly

This means that the model is pretty stable but might be struggling to capture underlying patterns

## Next steps
Due to a lack of time, I'm not able to fine tune my models further. Here's what I have in mind next:

### Adding more features
I have left out several features during feature engineering, using only a total of 4 features to do prediction. Perhaps that has led to loss of nuanced information and oversimplication. While the 4 features are good enough to achieve 70+% prediction rate for critical features, there is still a lot of room for improvement.

The first feature I would add in is Min and Max Temperature, because the current 4 features do not have a direct factoring in of temperature.

Maybe `mostly_no_rain` threshold is inaccurate - I can consider adjusting that, or just using Highest 30/60/120 Min Rainfall. 

As I write this, I realise that I did not account for _when_ it rained. Even if the rain is heavy, if it occurs at night, there is no difference to solar panel efficiency in the daytime. Using a combination of temperature, and also Highest 30/60/120 Min Rainfall might give a certain level of proxy to this.

### Hyperparameter tuning
After attempting to add more features, I would do more hyperparameter tuning. For example:

Logistic Regression
- Introduce regularization strength parameter C
  - Higher C values might allow the model to fit the training data more closely, potentially improving its ability to distinguish between classes in complex cases.

Random Forest
- adjust max_depth to find the right balance between model complexity and generalization

SVM
- Experiment with different kernels, like changing back to RBF to see whether additional features added have more predictive nuance.