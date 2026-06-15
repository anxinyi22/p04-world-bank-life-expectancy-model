# Project 04: Modeling Life Expectancy with World Bank Data

GitHub repository: <https://github.com/anxinyi22/p04-world-bank-life-expectancy-model>

## Project Question

This project asks whether country-level economic and demographic indicators can
predict life expectancy. The outcome variable is life expectancy at birth, and
the predictors include GDP per capita, urbanization, fertility, infant mortality,
population growth, region, and income group.

## Data Source

Data come from the World Bank API:

<https://api.worldbank.org/v2/>

No API key is required. The script downloads the data directly from the API and
cleans it into a modeling table. The repository should not include downloaded
data files; generated data and outputs are excluded by `.gitignore`.

## How to Run

Install packages:

```bash
pip install -r requirements.txt
```

Run the analysis:

```bash
python p04_world_bank_life_expectancy_model.py
```

The script downloads the World Bank data, trains a linear regression baseline
and a random forest regression model, prints training and testing scores, and
saves figures in `figures/`.

## Main Result

The random forest model performed better than the linear regression baseline.
On the test split, the random forest reached an R-squared value of about 0.978
and a mean absolute error of about 0.86 years.
