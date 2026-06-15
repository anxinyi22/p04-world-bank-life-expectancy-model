# Predicting Life Expectancy with World Bank Data

**Author:** Alina An  
**Course:** AAE 718 Data Science for Agricultural and Applied Economics  
**Project:** Project 04 Models  
**GitHub repository:** <https://github.com/anxinyi22/p04-world-bank-life-expectancy-model>

## Introduction

For this project, I wanted to use a data source that could be downloaded directly
instead of manually saving a spreadsheet. I chose the World Bank API because it
has country-level data on health, income, demographics, and development. The
question I ask is whether a small group of economic and demographic indicators
can predict life expectancy at birth.

This question is interesting from an applied economics point of view because
life expectancy is not only a health outcome. It is also connected to income,
public health conditions, demographic change, and broader development. A model
that predicts life expectancy well does not prove causality, but it can show
which country-level variables are strongly associated with longer or shorter
lives.

## Data

The data come from the World Bank API. The script downloads country-year data for
2000 through 2022 and keeps only actual countries, not regional or income-group
aggregates. No API key is required.

The dependent variable is life expectancy at birth. The predictors are:

- GDP per capita, converted to log GDP per capita
- urban population share
- fertility rate
- infant mortality rate
- population growth
- World Bank region
- World Bank income group

After dropping rows with missing values in the target or predictors, the final
modeling data set has 4,403 country-year observations from 194 countries.

## Methods

I used two regression models. The first is a linear regression model, which is a
simple baseline. The second is a random forest regression model, which can fit
nonlinear relationships and interactions between variables. I used
`train_test_split` to split the data into a training set and a testing set, with
25 percent of the observations held out for testing.

I evaluate the models using R-squared and mean absolute error. R-squared measures
how much of the variation in life expectancy the model explains. Mean absolute
error is easier to interpret because it is measured in years of life expectancy.

## Results

The random forest performed better than the linear regression model.

| Model | Training R-squared | Training MAE | Testing R-squared | Testing MAE |
|---|---:|---:|---:|---:|
| Linear regression | 0.903 | 2.07 | 0.905 | 2.01 |
| Random forest | 0.992 | 0.48 | 0.971 | 0.90 |

The random forest test mean absolute error is about 0.90 years. That means the
model's predictions are off by less than one year on average in the test set.

![Random forest predicted versus actual life expectancy](figures/predicted_vs_actual.png)

Figure 1 shows the random forest predictions against actual life expectancy in
the test set. Most points are close to the 45-degree line, which means predicted
values are close to actual values. The model has more spread for countries with
low life expectancy, but it still captures the overall pattern well.

![Feature importance](figures/feature_importance.png)

Figure 2 shows the random forest feature importances. Infant mortality is by far
the most important predictor. This is not surprising because countries with high
infant mortality usually have weaker health conditions and lower average life
expectancy. Log GDP per capita also matters, but it is much less important than
infant mortality in this model.

![Selected country examples](figures/country_examples.png)

Figure 3 compares actual and predicted life expectancy for a few large countries.
The model follows the broad levels and trends for these countries. It is not
perfect year by year, but it does a good job matching the general pattern.

## Discussion

The main finding is that a small set of World Bank indicators can predict life
expectancy fairly well. The result makes sense because life expectancy is closely
linked to mortality conditions, income, and development. Infant mortality being
the strongest predictor also makes sense, but it is important to be careful in
how this is interpreted. It does not mean infant mortality alone "causes" all
differences in life expectancy. It means that in this data set, infant mortality
contains a lot of information about broader health and living conditions.

The implications are useful for thinking about development policy. If countries
with similar income levels have different life expectancy outcomes, then health
systems, child health, sanitation, and public services may be important margins.
The model also shows why looking only at income is incomplete. GDP per capita is
useful, but it is not the whole story.

## Limitations and Future Work

The biggest limitation is that this is a predictive model, not a causal model.
The variables are related to each other, and the model does not separate direct
effects from correlation. Another limitation is that I used a random train/test
split across country-year observations. That means observations from the same
country in nearby years can appear in both the training and testing data. A
stricter test would hold out entire countries or hold out later years.

The model could be improved by adding more predictors, such as health spending,
education, vaccination rates, or access to clean water. I did not include every
possible variable because many World Bank indicators have missing values. Future
work could also compare country holdout and year holdout tests to see how well
the model performs on genuinely new countries or future years.

## Conclusion

The random forest model predicts life expectancy well using World Bank data,
with a testing R-squared of 0.971 and a testing mean absolute error of 0.90
years. The strongest predictor is infant mortality, followed by log GDP per
capita and regional information. I would read this project as evidence that a
small set of development indicators can explain a large share of cross-country
life expectancy differences, while still remembering that the model is
predictive rather than causal.
