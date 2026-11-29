# EndoRisk

A prototype web app that estimates the fracture risk of an endodontic (root canal) instrument from a description of the file and the case, using a model fitted on published studies.

Built in collaboration with Antoine Hamati, dental student at Université Saint-Joseph (USJ), Beirut.

## What it does

The user describes the instrument and the clinical setting: kinematics (rotary or reciprocating), NiTi alloy (conventional, M-Wire, heat-treated), operator (endodontist, graduate student, undergraduate student, general practitioner), reuse policy (single tooth, up to four teeth, more than four) and tooth group. The app returns an estimated fracture rate with an uncertainty interval and compares it with the pooled rate observed in the literature. The interface is in French.

## Where the estimate comes from

The model is trained on 52 instrument groups ("arms") extracted from published clinical and laboratory studies, covering about 76,000 instruments or teeth and 1,643 fractures. For each arm the instrument type, reuse policy, operator, tooth group and observed fracture rate are known.

The main model is a ridge logistic regression on arm-level data. Study-context variables (region, study design, counting unit) are averaged over their observed joint distribution in the training arms, so the estimate reflects the instrument and the case rather than the study. The only time variable is the era, held at 2011 and later. The interval comes from a study-level bootstrap of the coefficients. A recalibrated random forest is kept as a control model but is not shown by default.

The dataset construction and training scripts are not part of this repository, which contains only what is needed to run the app.

## Limitations

The estimate is an order of magnitude derived from aggregated literature data, not a validated probability for an individual instrument. The model has never seen a single instrument, canal curvature, torque or the actual condition of the file. It is an exploratory tool and not a clinical decision aid.

## Running locally

Requires Python 3.12.

```bash
pip install -r requirements.txt
python -m streamlit run app.py
```

## Files

- `app.py`: Streamlit interface. It only calls `load_model()` and `predict()`.
- `endorisk_model.py`: model loading, direct standardization over study contexts and prediction.
- `models/arms_model.joblib`: trained model bundle.
- `README_DEPLOIEMENT.md`: deployment guide for Streamlit Community Cloud, in French.
