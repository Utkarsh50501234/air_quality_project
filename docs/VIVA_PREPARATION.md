# AeroScope AI: Presentation & Viva Preparation Guide

This guide is designed to help you confidently present, explain, and defend the **Urban Air Quality Pattern and Risk Analyzer** during college vivas, project presentations, and technical interviews.

---

## 1. 60-Second Elevator Pitch

> *"Air pollution is one of the greatest environmental health hazards facing Indian cities today. However, most citizen-facing platforms only tell us what the air was like hours ago, leaving little time for proactive health or policy decisions.*
>
> *In this project, I built **AeroScope AI**, an end-to-end predictive intelligence system covering 26 major Indian urban centers. The system forecasts **next-day $\text{PM}_{2.5}$ concentrations** and maps them to **official Central Pollution Control Board (CPCB) AQI health categories**.*
>
> *I combined two complementary machine learning paradigms: an ensemble **Random Forest Regressor** that captures non-linear tabular feature importance, and a **7-layer Stacked LSTM Neural Network** that models multi-day temporal trajectories across a 7-day lookback window. The models achieve over $78\% \ R^2$ accuracy across 9,202 test records.*
>
> *I then integrated them into a high-performance **FastAPI backend** and an interactive, responsive **dark-themed dashboard** with multi-city comparisons, historical trend analytics, and a What-If scenario studio for policy simulation."*

---

## 2. 3-Minute Project Presentation Script

### Slide 1 / Section 1: Problem & Objective (45 seconds)
*"Good morning respected professors. Ambient air pollution in urban India fluctuates wildly due to meteorological changes, traffic density, and episodic events like post-monsoon crop stubble burning and Diwali festivals.*

*Current public dashboards provide reactive historical monitoring, but citizens, hospitals, and policymakers need **predictive foresight**. The goal of this project was to design and deploy an operational predictive pipeline that answers: **'What will our city's $\text{PM}_{2.5}$ and AQI risk be tomorrow, and what atmospheric variables are driving it?'**"*

### Slide 2 / Section 2: Machine Learning & Deep Learning Methodology (60 seconds)
*"To solve this, I designed a dual-model predictive architecture:
1. **Random Forest Regressor (100 Trees):** Evaluates 18 engineered features on the current day, including raw atmospheric pollutants ($\text{CO}, \text{NO}_2, \text{SO}_2, \text{O}_3$), calendar seasonality, cyclical lag indices ($\text{AQI}_{\text{Lag1}}, \text{AQI}_{\text{Lag7}}$), and regional episodic flags. Feature importance analysis revealed that current $\text{PM}_{2.5}$ dominates with $76.2\%$ importance, followed by combustion tracer $\text{CO}$ and weekly rolling momentum.
2. **Stacked LSTM Neural Network:** Deep recurrent network with 64 and 32 hidden units with dropout layers. Instead of looking only at today, it processes a normalized matrix of the previous 7 consecutive days $(1 \times 7 \times 18)$ to capture multi-day pollutant accumulation patterns.
3. **CPCB NAQI Mapping:** Rather than treating $\text{PM}_{2.5}$ as AQI, we implement standard piecewise linear interpolation under official Central Pollution Control Board guidelines to calculate the true next-day AQI sub-index and assign actionable health advisories."*

### Slide 3 / Section 3: Live Dashboard & Technical Implementation (45 seconds)
*"On the implementation side:
- The backend is powered by **FastAPI** with asynchronous request handling, in-memory dataset caching, model inference services, and dynamic CSV streaming export.
- The frontend is built using **vanilla HTML5, CSS3 glassmorphism, and Chart.js**, avoiding heavy front-end framework bloat while providing real-time city switching, 7-day lookback sequence inspection, pan-India 26-city forecast matrices, and an interactive What-If scenario simulation studio."*

### Slide 4 / Section 4: Results & Conclusion (30 seconds)
*"On 9,202 unseen test samples, the Random Forest achieved an MAE of $12.06 \ \mu g/m^3$, while the LSTM achieved an RMSE of $19.64 \ \mu g/m^3$ and an $R^2$ score of $78.26\%$. This proves that temporal sequence memory allows neural networks to better anticipate severe pollution surges. Thank you, and I am now ready for your questions."*

---

## 3. Fundamental Conceptual Distinctions

Be ready to explain these distinct concepts without hesitation:

| Concept A | Concept B | Key Distinction |
| :--- | :--- | :--- |
| **Machine Learning (ML)** | **Deep Learning (DL)** | ML (e.g., Random Forest) relies on manually engineered tabular features and shallow decision trees. DL (e.g., LSTM) uses multi-layered neural networks with internal gating to automatically learn temporal dynamics and hidden latent states directly from sequential matrices. |
| **Random Forest** | **LSTM** | Random Forest is an ensemble of decorrelated decision trees that treats each sample as independent tabular data. LSTM (Long Short-Term Memory) is a recurrent neural network with input, forget, and output gates specifically designed to remember and pass information across consecutive sequential time steps. |
| **Regression** | **Classification** | Regression predicts a continuous numerical quantity (e.g., Next-day $\text{PM}_{2.5} = 54.83 \ \mu g/m^3$). Classification predicts a discrete categorical class label (e.g., AQI Bucket = 'Moderate' or 'Severe'). |
| **$\text{PM}_{2.5}$ Concentration** | **Air Quality Index (AQI)** | $\text{PM}_{2.5}$ is a physical measurement of mass per unit volume ($\mu g/m^3$). AQI is a dimensionless normalized risk index (0 to 500) created by environmental agencies to communicate health risk simply to the public. |
| **Sub-Index** | **Overall Composite AQI** | A sub-index is the AQI calculated for one individual pollutant (e.g. $\text{PM}_{2.5}$ sub-index). The overall national AQI is determined by the worst (maximum) sub-index among all measured criteria pollutants on that day. |

---

## 4. 20 High-Probability Viva Questions & Concise Answers

#### Q1: What is the primary problem your project solves?
**Answer:** It provides next-day predictive forecasting of fine particulate matter ($\text{PM}_{2.5}$) and associated CPCB air quality health risks across 26 major Indian urban centers, transforming reactive historical monitoring into proactive environmental foresight.

#### Q2: What models are you using, and what are their specific roles?
**Answer:** We use two models: a 100-tree **Random Forest Regressor** for tabular multi-feature analysis and an auto-regressive baseline, and a 7-layer **Stacked LSTM Neural Network** for multi-day sequential pattern capture across a 7-day lookback window.

#### Q3: Why is PM2.5 your primary prediction target instead of overall AQI directly?
**Answer:** $\text{PM}_{2.5}$ is the dominant lethal pollutant in urban India, driving over 85% of high AQI episodes. Predicting continuous physical concentration ($\mu g/m^3$) allows precise numerical modeling, from which the official CPCB sub-index can be calculated mathematically without fabricating classification boundaries.

#### Q4: How is next-day AQI calculated on your dashboard?
**Answer:** We apply the official Central Pollution Control Board (CPCB) piecewise linear interpolation formula using the standard $\text{PM}_{2.5}$ breakpoints (0–30 Good, 31–60 Satisfactory, 61–90 Moderate, 91–120 Poor, 121–250 Very Poor, >250 Severe).

#### Q5: What features does your Random Forest model take?
**Answer:** Exactly 18 features: 6 pollutants ($\text{PM}_{2.5}, \text{NO}, \text{NO}_2, \text{CO}, \text{SO}_2, \text{O}_3$), historical recorded AQI, 3 calendar features (Month, Year, Day), 2 encoded categorical features (City, Season), 4 lag/rolling features ($\text{AQI}_{\text{Lag1}}, \text{AQI}_{\text{Lag3}}, \text{AQI}_{\text{Lag7}}, \text{AQI}_{\text{Rolling7}}$), and 2 binary event flags (Diwali, Stubble Burning).

#### Q6: Why did you choose a 7-day lookback window for the LSTM?
**Answer:** Air quality patterns exhibit strong weekly cyclicality driven by weekday industrial/traffic emissions versus weekend lulls. A 7-day sequence provides the neural network with sufficient temporal memory to capture weekly momentum without excessive computational latency.

#### Q7: Why do you scale inputs for LSTM but not necessarily for Random Forest?
**Answer:** Decision trees in Random Forest are scale-invariant; they only split on feature order. In contrast, LSTM uses gradient descent and non-linear activations (`tanh`, `sigmoid`) which saturate if large raw values (like AQI ~300) are fed in alongside small values (like CO ~1.2), causing vanishing gradients.

#### Q8: How did you implement feature scaling and inverse transformation?
**Answer:** We used Scikit-Learn's `StandardScaler`. Features were scaled using `lstm_feature_scaler.pkl` $(18 \text{ features})$ before entering the LSTM, and the scalar neural network output was denormalized back to $\mu g/m^3$ using `lstm_target_scaler.pkl` $(\mu = 72.37, \sigma = 64.68)$.

#### Q9: What is the difference in performance between Random Forest and LSTM?
**Answer:** On 9,202 test records, Random Forest achieved a slightly lower MAE ($12.06$ vs $12.20 \ \mu g/m^3$) because it performs well on median, steady-state days. LSTM achieved a lower RMSE ($19.64$ vs $19.96 \ \mu g/m^3$) and higher $R^2$ ($78.26\%$ vs $77.55\%$) because its temporal memory prevents severe forecast errors during sudden pollution surges.

#### Q10: How do you compute the Model Consensus on the dashboard?
**Answer:** The consensus $\text{PM}_{2.5}$ is calculated as the simple arithmetic mean of the two model predictions:
$$\text{Consensus} = \frac{\text{PM}_{2.5}^{\text{RF}} + \text{PM}_{2.5}^{\text{LSTM}}}{2.0}$$
The dashboard also displays the agreement spread $|\text{RF} - \text{LSTM}|$.

#### Q11: Why does `processed_air_quality.csv` have 29,349 rows while `model_dataset.csv` has 29,323 rows?
**Answer:** Exactly 26 rows difference. For each of the 26 cities, the final date in the dataset (`2020-07-01`) does not have a tomorrow reading recorded in the historical archive (`PM25_Next` is NaN). To train supervised models, those 26 terminal rows were dropped, leaving 29,323 rows.

#### Q12: Which feature is most important according to the Random Forest model?
**Answer:** Current $\text{PM}_{2.5}$ is by far the most dominant feature with **$76.19\%$** feature importance, proving strong auto-regressive persistence. Carbon Monoxide ($\text{CO}$) is second at $2.47\%$, followed by weekly rolling AQI at $2.45\%$.

#### Q13: How did you handle categorical features like City and Season?
**Answer:** We used Scikit-Learn `LabelEncoder`. City was encoded into integers 0 to 25 (`le_city.pkl`), and Season was encoded into integers 0 to 3 (`le_season.pkl`: Monsoon=0, Post_Monsoon=1, Summer=2, Winter=3).

#### Q14: What is the purpose of the event flags `Is_Diwali` and `Is_Stubble_Season`?
**Answer:** Urban air pollution in Northern and Western India suffers from extreme seasonal spikes due to festival firecrackers (Diwali) and agrarian biomass burning (October–November). These binary flags inject domain-specific calendar knowledge into the models.

#### Q15: Why did you use FastAPI instead of Flask or Django?
**Answer:** FastAPI provides native asynchronous concurrency (`async`/`await`), automatic OpenAPI/Swagger documentation generation, Pydantic type validation, and high performance comparable to Node.js and Go, while avoiding Django's heavy ORM overhead.

#### Q16: What does the What-If Emission Scenario Studio do?
**Answer:** It allows users or urban planners to simulate environmental changes—such as reducing carbon monoxide or toggling Diwali and crop stubble conditions—and immediately witness how the dual models predict the resulting next-day PM2.5 and AQI risk shift.

#### Q17: How did you resolve the missing Keras / TensorFlow issue in Python 3.13?
**Answer:** Python 3.13 does not yet have official TensorFlow binary wheels. We solved this cleanly by using **Keras 3** with the **PyTorch backend** (`os.environ["KERAS_BACKEND"] = "torch"`), allowing the saved Keras 3 LSTM model (`lstm_pm25.keras`) to run natively without retraining.

#### Q18: What is the `InconsistentVersionWarning` in Scikit-Learn?
**Answer:** The models were serialized with Scikit-Learn 1.6.1, while our environment runs 1.9.1. Scikit-Learn warns about potential version mismatch, but our test suite verified that deserialization, feature scaling, and inferences are mathematically consistent and error-free.

#### Q19: Is the dashboard showing live sensor data from IoT devices?
**Answer:** No, and we explicitly label this on the UI. The dashboard uses an authentic historical monitoring archive spanning 2015 to July 2020 from 26 Indian metropolitan centers. Predictions simulate next-day air quality trajectories based on verified 7-day lookback sequences.

#### Q20: What are the top areas you would improve if you had another month?
**Answer:** (1) Connect real-time Central Pollution Control Board API scrapers for live telemetric feeds; (2) Expand lookahead horizon from 24 hours to multi-step 48-hour and 72-hour forecasts; (3) Incorporate meteorological inputs like wind speed, humidity, and boundary layer height.

---

## 5. Five Technical Limitations to Honestly Acknowledge

When examiners ask: *"What are the limitations of your approach?"*, mentioning these points proves engineering maturity and intellectual honesty:

1. **Daily Timestep Resolution:** The current model operates on 24-hour daily averages. It cannot capture intra-day hourly spikes (e.g., rush-hour traffic peaks at 9 AM vs 3 AM lows).
2. **Auto-regressive Dominance:** Because current $\text{PM}_{2.5}$ accounts for $76.2\%$ of feature weight, the models can experience lag during sudden, unprecedented meteorological shifts (e.g., sudden heavy rainfall washing out particulates).
3. **Absence of Real-Time Meteorology:** The dataset contains atmospheric chemical pollutants and calendar proxies, but does not include real-time physical meteorological sensors (wind direction, wind velocity, temperature inversion, ambient humidity), which physically dictate pollutant dispersion.
4. **Static Offline Training:** The models have fixed weights learned up to 2020 and do not yet feature online continual learning to adapt to post-2020 vehicle emission standard transitions (BS-VI).
5. **Single-Step Horizon:** The system forecasts next-day ($T+1$) air quality. Multi-step forecasting ($T+2, T+3, \dots, T+7$) would require recursive auto-regressive feeding or Seq2Seq attention models.
