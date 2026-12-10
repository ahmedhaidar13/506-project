# Flagging Serious Medical Device Harm from FDA Adverse Event Reports
 
**Presentation video:** https://youtu.be/hPmbsyltL7M
 
## How to build and run
 
Requires Python 3.9+ and `make`. Tested on macOS and Linux; the GitHub Actions run uses Python 3.11 on Ubuntu. On Windows, use WSL.
 
```bash
git clone https://github.com/ahmedhaidar13/506-project.git
cd 506-project
make install      # creates .venv and installs requirements.txt
```
 
**1. Get the data** (only needed once, can take a while):
 
Get a free openFDA API key from https://open.fda.gov/apis/authentication/ and put it in a file called `.env` in the repo root:
 
```
OPENFDA_API_KEY=your_key_here
```
 
Then run:
 
```bash
make data         # downloads ~100k sampled adverse event reports plus recalls, 510(k)s and device classifications into data/raw/
```
 
**2. Reproduce all results:**
 
```bash
make all          # clean -> charts -> Stage 1 models -> Stage 2 backtest
```
 
Or run one stage at a time:
 
| Command | What it does | Outputs |
|---|---|---|
| `make process` | Dedupes, standardizes dates, builds the label and features | `data/processed/events_clean.csv` |
| `make charts` | Class balance and per-feature injury/death rates | `figures/class_balance.png`, `figures/findings_*.png` |
| `make model` | Stage 1: decision tree, Naive Bayes / KNN / logistic regression comparison, K-Means on descriptions (all devices, then pumps only) | `figures/tree_*.png`, `figures/model_comparison.png`, `figures/logreg_coefficients.png`, `figures/kmeans_clusters.png` |
| `make stage2` | Stage 2: injury/death spike signal vs. FDA recall dates | `data/processed/stage2_results.csv`, `figures/stage2_timeline.png` |
 
`make clean` deletes `.venv` and `data/processed/` (raw downloads are kept) so you can rebuild from scratch.
 
Run `make help` to list every command.
 
## Testing
 
```bash
make test
```
 
The tests in `tests/` use small made-up data, so they don't need `data/`. They check the 2020-23 / 2024-25 time split, that train and test features line up without leaking the label, the Stage 2 spike detector, and the 12-month new-recall rule. GitHub Actions (`.github/workflows/tests.yml`) runs them on every push and pull request.
 
## Contributing
 
1. Make a branch off `main`: `git checkout -b your-feature`
2. Make your changes and run `make test`
3. Push and open a pull request; the tests must pass before merging
 
## Project overview
 
The FDA receives far more medical device reports than anyone can read, and reports where a patient was hurt sit in the same pile as minor glitches. We study insulin pumps and glucose monitors and ask:
 
**Which device, user, and setting factors are associated with a device report involving patient injury or death, rather than only a malfunction?**
 
We answer it two ways: by comparing the injury/death share of reports across each factor, and by training classifiers that flag injury/death reports for review. Our goal for the classifiers was to beat a baseline that always predicts injury/death by at least 0.15 injury/death F1.
 
We started with a narrower goal (flag serious reports). After feedback, we added richer features about the device, the person using it, and the setting, so the project could also say *why* some reports are serious.
 
## Data
 
All data comes from openFDA, which is built from the FDA's MAUDE database (`data_collection.py`, `make data`).
 
- **Adverse event reports:** 99,733 reports received 2020-2025, sampled evenly across years and spread across days in proportion to each day's report count. openFDA limits how far the API can page, so we sample by day.
- **Device classifications, 510(k) clearances, and recalls:** pulled from the openFDA API for our product codes. Recalls are used in Stage 2.
 
| Device group | Product codes | Reports |
|---|---|---|
| Continuous glucose monitors | QBJ, MDS | 60,687 |
| Insulin pumps | QFG, LZG, QJI | 37,176 |
| Blood glucose meters | NBW | 1,870 |
 
Each report is labeled 1 if it is an injury or death and 0 if it is a malfunction. Only 5.0% of reports are injury or death (4,970 injuries and 14 deaths), so we combine injury and death into one label.
 
![Class balance by year and product code](figures/class_balance.png)
 
The injury/death share rises from 3.5% in 2020 to 7.0% in 2025, and it is far higher for pumps (QFG 10.7%, LZG 9.1%) than for CGMs (QBJ 1.5%).
 
## Data processing (`clean_data.py`, `make process`)
 
1. **Dedupe and dates.** Drop duplicate reports by `mdr_report_key` and parse `date_received` into year and month.
2. **Label.** Keep reports whose event type is Malfunction, Injury, or Death, and set `label` = 1 for injury or death.
3. **Flatten nested fields.** Pull device fields (product code, brand, manufacturer, operator, implant flag, third-party servicing, device age) and patient fields (age, sex, race, ethnicity) out of the nested JSON. Ages like "66 YR" become age groups (under 18, 18-64, 65+, unknown).
4. **Report-level fields.** Event location, reporter occupation, whether the reporter is a health professional, first use vs. reuse, and single-use labeling. Blanks become "Unknown".
5. **Parts mentioned.** Yes/no flags for whether the event description mentions a part (battery, tubing, cartridge, sensor, transmitter, adhesive, inserter, screen/buttons, software/app, receiver), from keyword matching. MAUDE has no structured "which part failed" field, so this is how we get at parts.
6. **Remove leakage.** Fields that state the outcome are never kept: event type (it is the label), the adverse event flag, patient outcomes, and patient problem codes.
 
The result is `data/processed/events_clean.csv`.
 
We checked two possible leaks before using new fields. Patient age is missing about equally often for malfunction (9.9%) and injury/death (11.0%) reports, so a missing age does not give away the label. No report in our sample is a malfunction summary report, which would only ever be malfunctions.
 
## Modeling
 
**Features** (`model.py`, `build_features`). Categorical fields are one-hot encoded. Manufacturers outside the 15 most common become "Other", and each report's problem codes become yes/no columns for the 30 most common codes. Both lists are picked from the training years only. Two catch-all problem codes are dropped because they nearly restate the label (see Results). Features come in groups so we can test what each adds: original (product code, operator, class, report source), setting, usage, patient, parts, and brand. Our models use original + setting + parts.
 
**Train/test split.** By time, not at random: train on 2020-2023 and test once on 2024-2025, so we always predict the future from the past. `compare_models.py` uses 2023 as a validation year to pick k for KNN (5, 15, or 50), C for logistic regression (0.01 to 10), and the probability cutoff (0.05 to 0.95), then refits on all of 2020-2023.
 
**Models.**
 
- `model.py`: decision tree (depth 6, balanced class weights), used for feature importance and the leakage check.
- `compare_models.py`: KNN (distance-weighted), logistic regression (balanced class weights), Bernoulli Naive Bayes, and the decision tree, scored on injury/death precision, recall, and F1.
- `kmeans.py`: K-Means (k = 8) on the event descriptions, after TF-IDF (5,000 words) and SVD (100 dimensions), fit on the training years only.
- `stage2_backtest.py`: flags a month when a product code's injury/death count is at least 2 standard deviations above its trailing 12-month average (and at least 5 reports), then checks whether flags come 3-12 months before a new recall.
 
Every script also runs on insulin pumps only (`--pumps`), because the pump vs. sensor difference otherwise dominates the results.
 
## Results
 
### Stage 1: flagging injury/death reports
 
We train on 2020-2023 and test on 2024-2025. The classifiers use only structured fields (device, user, setting, parts, and product problems). Apart from yes/no flags for which part names it mentions, the event description text is used only for K-Means clustering, so it can't hand the classifiers the answer. We also removed two catch-all problem codes ("Adverse Event Without Identified Device or Use Problem" and "Insufficient Device Problem Information") after they dominated the decision tree's feature importance, since they were close to restating the label.
 
Injury/death is 6.8% of the test reports (11.3% for pumps only). The baseline always predicts injury/death, which gives an F1 of 2p/(1+p). Our goal is to beat that by at least 0.15.
 
**All devices** (33,281 test reports, baseline F1 0.127, goal 0.277)
 
| Model | Precision | Recall | Injury/death F1 | Beats baseline by |
|---|---|---|---|---|
| KNN | 0.41 | 0.54 | **0.47** | 0.34 |
| Logistic regression | 0.40 | 0.51 | **0.45** | 0.32 |
| Decision tree | 0.18 | 0.78 | 0.29 | 0.16 |
| Naive Bayes | 0.14 | 0.39 | 0.21 | 0.08 |
 
**Insulin pumps only** (15,347 test reports, baseline F1 0.203, goal 0.353)
 
| Model | Precision | Recall | Injury/death F1 | Beats baseline by |
|---|---|---|---|---|
| KNN | 0.56 | 0.58 | **0.57** | 0.36 |
| Logistic regression | 0.54 | 0.52 | **0.53** | 0.33 |
| Naive Bayes | 0.29 | 0.59 | 0.39 | 0.18 |
| Decision tree | 0.26 | 0.74 | 0.38 | 0.18 |
 
KNN and logistic regression clear the goal on both sets. For KNN, Naive Bayes, and logistic regression, the settings (k, C) and the probability cutoff are picked on 2023 as a validation year, then the model is refit on all of 2020-2023. The decision tree uses a fixed depth of 6 and the default cutoff, which is part of why it trades precision for recall.
 
![Model comparison, all devices](figures/model_comparison.png)
 
![Logistic regression coefficients](figures/logreg_coefficients.png)
 
One thing to keep in mind: the injury/death share rises from about 4% in 2020-2023 to about 7% in 2024-2025, so cutoffs picked on 2023 are tuned for a lower rate than the test years have.
 
### What we found about device, user, and setting factors (`findings.py`)
 
These are injury/death **shares of reports**, not risk per patient. MAUDE does not say how many people use each device, so we can say what is more common among injury reports, not which device is more dangerous. The charts show 95% Wilson intervals.
 
**Device factors are strongly associated.**
 
- 10.4% of pump reports involve injury or death, compared with 1.5% of CGM reports.
- Within pumps, reports mentioning software or an app are 29.4% injury/death (n=554), while reports mentioning the inserter are 1.2% (n=1,998).
- The logistic regression coefficients above point the same way. Mentions of adhesive or a sensor and pump product codes push toward injury. Specific device-failure codes (premature end-of-life, sensing problems, failure to power up) push toward malfunction, which suggests a report that names a clear device fault was usually caught before anyone was hurt.
 
![Injury/death share by device factor, pumps only](figures/findings_device_pumps.png)
 
**User factors are mostly not associated.**
 
- Adding patient age and sex did not change the decision tree's F1.
- Device operator is almost always the patient (74,935 reports) or unknown (24,707), with only 59 health professionals, so it can't separate nurses from doctors for these home-use devices.
- Within pumps, reports for patients 65+ are 14.5% injury/death (n=6,267), above the pump average of 10.4%.
- Race is recorded on only 174 of 99,733 reports, so we could not study it.
 
![Injury/death share by user factor, pumps only](figures/findings_user_pumps.png)
 
**Setting factors are not associated once device type is accounted for.** Some setting and user values looked strongly associated across all devices, but this was mostly device type in disguise. For example, "Non Hispanic" reports looked riskier across all devices (9.7% vs. 3.8% for unknown), but 20,256 of those 20,703 reports were pumps, and within pumps the pattern reversed (9.6% vs. 11.4%).
 
**What each feature group adds** (decision tree, all devices, before we dropped the second catch-all code):
 
| Feature groups | Injury/death F1 |
|---|---|
| Original | 0.280 |
| + setting | 0.282 |
| + usage | 0.251 |
| + patient | 0.251 |
| + parts | 0.284 |
| + brand | 0.204 |
 
Brand made the model worse because devices get replaced over time: Dexcom G6 went from 40,417 reports in the training years to 6,895 in the test years, while G7 grew from 1,581 to 9,693. Usage mostly repeated product code (sensors are single-use, pumps are not).
 
### Text clusters (`kmeans.py`)
 
![K-Means clusters of event descriptions](figures/kmeans_clusters.png)
 
Clusters about pumps ("pod, patient, cannula" and "customer, pump, insulin") have the highest injury/death share, around 10%. Clusters about sensors, signal, and transmitters are near 0%. The "reading, event, patient" cluster rises from about 6% in training to 25% in the test years.
 
### How we caught the leakage
 
![Decision tree feature importance before dropping the catch-all codes](figures/tree_feature_importance_all_problems.png)
 
Before we dropped them, "Adverse Event Without Identified Device or Use Problem" carried about half of the decision tree's feature importance. The code means a patient was hurt but no device problem was found, and 98.8% of pump reports with it are injury/death. We dropped it and "Insufficient Device Problem Information", and the pump models still beat the goal.
 
### Stage 2: early warning before recalls (secondary)
 
Stage 2 did not meet its target. After the 12-month new-recall rule, 7 recalls were left to test against. Our injury/death spike signal flagged 2 of them (29%) 3-12 months early, with a median lead of 8 months. The raw report-spike baseline also flagged 2 of 7 (29%), with a median lead of 6.5 months, and it raised fewer false flags (0.18 per device-year compared with our 0.51). The goal was at least 50% and beating the baseline. There are few recalls in 2020-2025 for these device types, and report counts also move with how widely a device is used, so we treat this as a limitation instead of a main result.
 
![Stage 2 signal vs. recall dates](figures/stage2_timeline.png)
 
## Limitations
 
- MAUDE reports are voluntary and unverified, and the FDA says the data can't be used to determine incidence or cause. Our findings describe what is more common among injury reports, not what causes injury.
- There is no count of device users, so we compare shares of reports, not risk.
- Manufacturers classify their own reports, so some differences may reflect reporting habits.
- The injury/death share rose from about 4% in the training years to about 7% in the test years, which makes the test harder.
- Part mentions come from keyword matching and will miss or mislabel some reports.
- Only 14 deaths, so we can't study deaths on their own, and only 7 new recalls for Stage 2.
- Patient demographics are often missing, and race and ethnicity mostly so.
 
 
---
 
# Original proposal (September 2026)
 
Kept for reference. The sections below are our plan from the start of the semester; the sections above describe what we did.
 
## Project Description:
When a medical device such as an insulin pump or glucose monitor has a problem, it may get reported to the FDA. The FDA makes millions of these device reports publicly accessible through its MAUDE database, which includes some info on the devices as well as a description of the event that occurred. Because there are far too many reports to review manually, reports where a patient was seriously hurt sit in the same pile as reports of minor glitches, so serious cases can go unnoticed. Our project will address this issue by building a classification model that uses info from each report to identify whether it involved an injury or death instead of just a malfunction, which makes it so that serious reports can be prioritized for review.
 
## Our Goals:
Stage 1: We would first create a model that receives as input a device report and classifies it into being either an injury/death case or a malfunction case. Our model would be using features such as device class/type, device manufacturer, report source, device operator, problems with the product, and event description text trends. In order to not leak information about our label, we would be removing some of the features: the event type (label), adverse flag event, and patient outcome/patient problem. Malfunction cases significantly outweigh the number of injury/death cases, meaning that our baseline F1 score for injury/death classification would be 0. Instead, our baseline will always predict injury/death, which gives an F1 of about 2p/(1+p), where p is the share of injury/death reports in the test set. A successful model would beat this baseline's injury/death F1 by at least 0.15 on the 2024 - 2025 test set.
 
Stage 2 (secondary goal): we’ll use serious safety reports to look for early warning signs that a device might be heading towards a recall. For each device type, we’ll track how these safety signals change over time and then compare them to past FDA recalls to see whether the warning signs appeared early on. Furthermore, we'll measure the median number of months of warning we would've gotten, and what percentage of devices that were recalled would have been flagged early. We’ll compare our approach to a baseline that flags a device type whenever its raw monthly report count spikes. Stage 2 is successful if our signal flags at least 50% of recalls at least 3 months before the recall date and also beats this baseline. To avoid counting repeated recalls of the same device as separate events, we’ll only treat a recall as new if there weren't any recalls for that device within the last 12 months.
 
## Timeline:
Week 1 (Sep 28 - Oct 3): Proposal and repo setup
Submit this proposal as our README.md and submit the repo URL. Get the openFDA API key. Set up the repo structure, Makefile, requirements.txt, and basic GitHub actions now so our workflow is smoother throughout the semester.
 
Week 2 (Oct 5 - Oct 11): Data collection
We’ll write scripts to pull insulin pump and glucose monitor data from 2020-2025. We get the adverse event reports by downloading from the openFDA because the API limits how far you can page through results. The recalls, 510(k)s, and device classification will come from the API. We'll also count recalls per device type right away to make sure there are enough for Stage 2.
 
Week 3 (Oct 12 - Oct 18): Sampling, cleaning, and some initial analysis
Sample 100,000 records and balance across years, including the 2024-2025 years for testing. Clean by removing duplicates, handling missing fields, standardizing dates, and organizing descriptions of the events. Combine the data based on product codes and calculate monthly report counts for each device by type for stage 2. Generate an initial chart to explore injury/deaths vs. malfunction report counts to understand the class imbalance. Set the train/test split: 2020 - 2023 for training and 2024 - 2025 for testing
 
Week 4 (Oct 19 - Oct 25): Baseline model and October check in
Generate the always-injury/death baseline and decision tree. The October check in will include the data collection complete, some cleaning in progress, initial charts created, and baseline generated for comparison to our models.
 
Week 5 (Oct 26 - Nov 1): Add more stage 1 models
Include naive bayes and KNN. Also, generate text feature data from the descriptions. Generate initial confusion matrices.
 
Week 6 (Nov 2 - Nov 8): Stage 2 recall backtest
For each medical device group, create a harm signal per month according to the actual label of injury/death, and not the predicted one as predicting in train years is not a fair assessment. Cross the harm signals against the recall dates using our 12-month rule of repeat recalls. Evaluate median lead time, the share of recalls flagged early, and false flags per device-year, compared to the report-spike baseline.
 
Week 7 (Nov 9 - Nov 15): Clustering & visualizing the results
Use the K-Means algorithm to detect clusters in the reports. Finalize F1 score vs. baseline for Stage 1 on the test set; backtesting of Stage 2. Create time series chart of our signals versus actual recall dates; also feature importance plots.
 
Week 8 (Nov 16 - Nov 22): Adding logistic regression and November check in
Add logistic regression for the comparison in Stage 1. Visuals, cleaning and results of the check in.
 
Week 9 (Nov 30 - Dec 6): Final write up
Confirm the numbers for both stages. Write the limitations section: reports are voluntary and not verified; the number of reports partially depends on popularity of the device; the trend for some of the devices can increase even without recall. Prepare the README as final report and record a video, put the link in the beginning of README.
 
Dec 7 - 9: Final check and submit
Make sure the Makefile and GitHub actions workflow are good to go, then submit.
Fallback plan: If we find in Week 2 that there aren't enough recalls for insulin pumps and glucose monitors to properly test Stage 2, we'll either add another device category or drop Stage 2 and focus only on Stage 1. If the description text turns out too messy to help, we'll build Stage 1 using just the structured fields for a single device category, which still covers every required part of the project.
 
## Data Collection Plan: (2020 - 2025)
We'll use Python scripts to pull the recall, 510(k), and device classification data from the openFDA API using a free API key, 1,000 records at a time and filtering for only the fields we need. For the adverse event reports, we'll use openFDA's bulk download files, since the API limits how far you can page through results. We’ll mainly focus on insulin pumps and glucose monitors, while using a random sample of about 100,000 reports for Stage 1 and monthly report counts per device type in Stage 2. The datasets are joined on a product code.
 
Adverse event reports: https://open.fda.gov/apis/device/event/
 
Recall enforcement reports: https://open.fda.gov/apis/device/recall/
 
510(k) clearances: https://open.fda.gov/apis/device/510k/
 
Device classification: https://open.fda.gov/apis/device/classification/
 
## Modeling Plan:
Stage 1: we’ll be using decision trees, KNN + Naive Bayes, and logistic regression once covered in class. We’ll also cluster reports using K-means to find common failure types. 
 
Stage 2: a rolling monthly signal per device type that flags spikes in actual injury/death reports (using the real labels, not our model's predictions).
 
## Visualization plan:
We will use bar charts to show injury/death versus malfunction reports, confusion matrices to evaluate model performance, and feature importance plots to identify the most useful predictors. For Stage 2, we will use time-series plots to show changes in serious reports over time and compare safety signals with FDA recall dates. 
 
## Test plan:
Train on 2020-2023, test on 2024-2025. Report injury/death F1 for Stage 1, and median lead time, % of recalls caught early, and false flags per device-year for Stage 2, each compared to its baseline.
 
