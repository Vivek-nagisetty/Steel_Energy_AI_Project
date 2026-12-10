# AI-Driven Industrial Energy Forecasting and Sustainable Manufacturing Decision Support System

M516 – Business Project in Big Data & AI | Gisma University of Applied Sciences

Student: Vivek Nagisetty | Student ID: [insert] | Video: [insert recorded demonstration URL]

Repository: https://github.com/Vivek-nagisetty/Steel_Energy_AI_Project

Educational reference draft — verify permitted AI assistance with the tutor before using any part in assessed work. Rewrite based on your own understanding and independently reproduce the results.

## 1. Introduction
Steel production relies on electrical energy for industrial equipment and processes. Variation in demand makes it difficult for energy managers to anticipate high-load intervals and coordinate flexible operations. This project investigates whether historical meter readings and calendar information can predict electricity use in the next 15 minutes more accurately than a simple persistence forecast. The intended user is a plant energy manager who needs a short-horizon decision-support tool, rather than a fully automated production controller.

The project addresses the assessment's AI for Sustainability theme. The main objectives are to validate and explore industrial energy data, build a leakage-safe forecasting pipeline, compare models using chronological validation, and expose predictions and demand alerts through a dashboard. The sustainability benefit is indirect: better forecasting could help staff identify opportunities to review flexible loads. Forecast accuracy does not itself demonstrate lower energy use, costs or emissions.

The dataset comes from the Steel Industry Energy Consumption collection (Sathishkumar, Shin and Cho, 2023), with original data published by Sathishkumar (2020). It contains 35,040 quarter-hour observations covering 2018, with eleven variables. The target is Usage_kWh. The other variables include electrical power factors, reactive power, calendar information, load category and a reported carbon indicator. Since measurements relate to one historical facility, the findings should not be assumed to transfer directly to other manufacturing plants.

## 2. System Architecture
The architecture separates data ingestion, feature computation, training, evaluation and presentation. The raw CSV is retained as an immutable source. The pipeline module validates the date and target columns, converts dates, sorts the readings and checks that measurements are non-negative, finite and spaced exactly fifteen minutes apart. Invalid inputs stop processing rather than being silently repaired. The original file is stored in the data directory; model artifacts and evaluation outputs are stored separately.

The forecasting engine transforms timestamps and previous readings into numerical features. The training script fits candidate models and records validation metrics, then refits the selected model on all development data and evaluates it on the held-out period. The resulting model bundle stores the estimator, ordered feature names and a high-demand threshold. The prediction interface uses the same feature function as training, reducing training-serving inconsistencies. Streamlit provides a local interface for uploading measurements, viewing consumption, generating the next forecast and reviewing evaluation results. The interface is a prototype, not a deployed live feed; no external API or distributed computation is required at this data volume.

Flow: Raw CSV → validation and chronological sorting → calendar and lag features → training/validation → model selection and refit → held-out evaluation → saved model → Streamlit decision support.

## 3. Implementation
### 3.1 Data ingestion and exploratory analysis
The supplied file contains zero missing values and zero duplicate rows. After sorting, its timestamps run from 1 January 2018 00:00 to 31 December 2018 23:45, with all 35,039 successive gaps equal to fifteen minutes. The minimum reading is zero, mean 27.39 kWh, median 4.57 kWh and maximum 157.18 kWh. The standard deviation is 33.44 kWh, indicating considerable variability. Annual recorded consumption is 959,636.71 kWh.

Ten exploratory graphs investigate daily and monthly consumption, weekday-hour patterns, distribution, load categories, the carbon indicator, correlation, weekday/weekend differences, calendar patterns and rolling averages. January has the highest monthly total (126,238.29 kWh), whereas September has the lowest (57,883.07 kWh). Weekday readings average 33.62 kWh versus 11.73 kWh on weekends. The highest mean hourly reading occurs at 09:00 (58.55 kWh). The median being substantially below the mean suggests that higher-demand intervals contribute disproportionately to total consumption. These patterns motivate time-of-day and weekly features, although the full-year descriptive results are retrospective and must not be used to tune the final holdout model.

Recorded light, medium and maximum load groups average 8.63, 38.45 and 59.27 kWh respectively. Load labels may encode contemporaneous demand and are not included as forecast inputs. Electricity consumption and the reported carbon indicator have Pearson correlation of 0.988. This is an association, not evidence of a causal reduction in emissions; the source's carbon unit must be clarified before converting it into emissions totals.

### 3.2 Feature engineering and leakage control
The forecast predicts the reading at timestamp t using information available up to t−15 minutes. Calendar features include sine and cosine encodings of the daily quarter-hour cycle, weekday, month and weekend status. Lag features use the readings one, four, 96 and 672 intervals earlier, representing recent, hourly, daily and weekly history. Rolling means use the previous four and 96 observations and a rolling standard deviation uses the previous 96. All rolling windows are shifted by one observation before aggregation. This avoids using the target value in its own predictors. Contemporaneous reactive power, power factor, load category and carbon indicators are excluded because they may be unavailable at prediction time or directly related to the target.

The initial 672 rows cannot supply the weekly lag and are removed from model fitting. A prediction requires at least 672 consecutive prior measurements. Calendar variables are known in advance, and the method assumes actual meter readings arrive before each next forecast. It does not represent a multi-step forecast made without updated observations.

### 3.3 Validation and modelling
January–August is the training period (22,656 usable rows), September–October the validation period (5,856 rows), and November–December the final test period (5,856 rows). Splitting by time avoids training on future observations. Candidate configurations are fixed rather than selected through an extensive search. The persistence baseline predicts the previous interval's usage. Random Forest uses 120 trees, maximum depth 12 and minimum leaf size 5; the ensemble averages decision trees (Breiman, 2001). Histogram Gradient Boosting uses 180 iterations, learning rate 0.07 and 23 maximum leaf nodes. Both use a fixed random seed where applicable. Tree models do not require feature standardisation.

Selection uses validation mean absolute error (MAE), expressed in kWh. RMSE emphasises large errors; R² measures explained variation relative to the test mean; WAPE expresses aggregate absolute error as a percentage of total absolute actual demand. WAPE is preferred to pointwise MAPE here because zero readings occur. After selection, Random Forest is refitted on January–October and assessed against persistence on the untouched test period. The threshold for high-demand alerts is the 90th percentile of the development target, 80.03 kWh.

## 4. Challenges and Solutions
Timestamp ordering was a practical challenge because the raw file did not begin at the earliest chronological timestamp. Explicit sorting and frequency validation prevent lag features from representing incorrect intervals. Missing or invalid target readings are rejected rather than interpolated with future information. The second challenge is leakage: electrical variables measured during the predicted interval may make ordinary regression appear unrealistically accurate. Restricting model inputs to calendar and historical target features addresses this risk. A unit test changes a target value and checks that features at that timestamp remain unchanged.

The target distribution is skewed and peaks are difficult to forecast. MAE is therefore complemented by RMSE and peak-period error. The limited sample period and single-site origin constrain external validity. The prototype uses local Python and CSV storage rather than claiming distributed big-data scalability without evidence. A production system would require durable ingestion, model monitoring, access control and a tested data contract. Three unit tests passed for the feature pipeline, but browser-level Streamlit testing remains to be performed by the student.

## 5. Results and Critical Evaluation
Validation MAE for persistence, Random Forest and Histogram Gradient Boosting is 5.875, 4.401 and 4.550 kWh respectively. Corresponding RMSE values are 13.091, 9.531 and 9.437 kWh. Gradient Boosting has slightly lower RMSE but Random Forest wins on the predefined MAE criterion, which represents a typical absolute forecasting error. Selecting the model using this criterion avoids changing the objective after observing results.

On the held-out test period, persistence produces MAE 5.197 kWh, RMSE 11.845 kWh, R² 0.8553 and WAPE 20.89%. Random Forest produces MAE 3.993 kWh, RMSE 8.325 kWh, R² 0.9285 and WAPE 16.05%. The MAE improvement is approximately 23.2% compared with persistence. These figures refer to sequential one-step forecasts with updated actual readings, not a forecast for the entire two-month period made in advance.

For high-demand intervals defined using the development threshold, Random Forest MAE is 17.25 kWh versus 20.39 kWh for persistence. Although the selected model improves the baseline, peak error remains considerably higher than its overall MAE. Operational staff should treat alerts as a prompt for investigation rather than a guarantee. An actual-versus-predicted plot and residual histogram are provided in the outputs directory; the student should inspect these and explain specific missed peaks and residual asymmetry in the final report.

The application source offers an overview, next-interval forecast, sustainability scenario and performance view. The sustainability view estimates hypothetical energy savings by multiplying total recorded usage by a user-selected reduction percentage; this is not a realised saving. Carbon values are displayed as reported, without asserting an unsupported conversion factor. Insert actual browser screenshots after running and testing the interface locally. The model and numerical outputs have been generated, but application deployment, real-time integration and business intervention outcomes have not been demonstrated.

## 6. Conclusion and Future Work
The experiment indicates that historical consumption and calendar features can improve short-horizon electricity forecasts over persistence for the supplied steel-industry data. Random Forest is selected using validation MAE and improves held-out MAE by approximately 23.2%. However, errors during peaks remain material and the dataset represents one historical facility. The tool should support human decision-making, not replace operational judgement.

Future work should incorporate independently available production schedules, maintenance information and current meter data; assess model drift; validate high-demand alert precision and recall; and explore prediction intervals. Walk-forward validation and additional factories would strengthen evidence of generalisability. A controlled operational pilot, with verified carbon factors and tariff data, would be needed to quantify actual energy, cost and emissions reductions.

## References
Breiman, L. (2001) ‘Random forests’, Machine Learning, 45, pp. 5–32. https://doi.org/10.1023/A:1010933404324.

Sathishkumar, V.E. (2020) Steel Industry Energy Consumption dataset. Mendeley Data, V1. https://doi.org/10.17632/vts7r3mx79.1.

Sathishkumar, V.E., Shin, C. and Cho, Y. (2023) Steel Industry Energy Consumption. UCI Machine Learning Repository. https://doi.org/10.24432/C52G8C.

Hyndman, R.J. and Athanasopoulos, G. (2021) Forecasting: Principles and Practice. 3rd edn. OTexts. https://otexts.com/fpp3/.

Scikit-learn developers (n.d.) Scikit-learn user guide. https://scikit-learn.org/stable/user_guide.html.

Streamlit (n.d.) Streamlit documentation. https://docs.streamlit.io/.
