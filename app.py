import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve, confusion_matrix)
from xgboost import XGBClassifier
import joblib, os

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Diabetes Risk Prediction",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ──────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header  {font-size:2rem;font-weight:700;color:#1a1a2e;}
    .sub-header   {font-size:1.1rem;color:#555;margin-bottom:1.5rem;}
    .risk-normal  {background:#d4edda;border-left:5px solid #28a745;padding:1rem;border-radius:6px;}
    .risk-pre     {background:#fff3cd;border-left:5px solid #ffc107;padding:1rem;border-radius:6px;}
    .risk-high    {background:#f8d7da;border-left:5px solid #dc3545;padding:1rem;border-radius:6px;}
    .risk-critical{background:#e2d9f3;border-left:5px solid #6f42c1;padding:1rem;border-radius:6px;}
    .disclaimer   {background:#e9ecef;border-radius:6px;padding:.75rem;font-size:.85rem;color:#666;}
    .mode-badge   {display:inline-block;padding:3px 10px;border-radius:20px;font-size:.8rem;font-weight:600;}
    .day-card     {background:#f8f9fa;border-radius:10px;padding:1rem;border:1px solid #e0e0e0;margin-bottom:.75rem;}
    .whatif-box   {background:#eaf4ff;border-left:4px solid #3498db;padding:.75rem;border-radius:6px;margin-bottom:.5rem;}
    .section-label{font-size:.8rem;text-transform:uppercase;letter-spacing:.08em;color:#888;font-weight:600;margin-bottom:.25rem;}
</style>
""", unsafe_allow_html=True)


# ── Data & model (cached) ──────────────────────────────────────────────────────
@st.cache_data
def load_and_prepare_data():
    url  = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
    cols = ["Pregnancies","Glucose","BloodPressure","SkinThickness",
            "Insulin","BMI","DiabetesPedigreeFunction","Age","Outcome"]
    df = pd.read_csv(url, names=cols)

    zero_cols = ["Glucose","BloodPressure","SkinThickness","Insulin","BMI"]
    df_clean  = df.copy()
    for col in zero_cols:
        for outcome in [0,1]:
            med = df_clean.loc[(df_clean["Outcome"]==outcome)&(df_clean[col]!=0), col].median()
            df_clean.loc[(df_clean["Outcome"]==outcome)&(df_clean[col]==0), col] = med

    df_feat = df_clean.copy()
    df_feat["GlucoseCategory"]   = pd.cut(df_feat["Glucose"], bins=[0,99,125,199,300], labels=[0,1,2,3]).astype(int)
    df_feat["BMICategory"]       = pd.cut(df_feat["BMI"],     bins=[0,18.5,24.9,29.9,100], labels=[0,1,2,3]).astype(int)
    df_feat["AgeGroup"]          = pd.cut(df_feat["Age"],     bins=[0,30,45,60,100], labels=[0,1,2,3]).astype(int)
    df_feat["GlucoseBMI"]        = df_feat["Glucose"] * df_feat["BMI"] / 1000
    df_feat["InsulinResistance"] = df_feat["Glucose"] * df_feat["Insulin"] / 1000
    return df_clean, df_feat


@st.cache_resource
def train_models(_df_feat):
    X = _df_feat.drop("Outcome", axis=1)
    y = _df_feat["Outcome"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    scaler    = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(random_state=42, max_iter=1000),
        "Random Forest":       RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced"),
        "XGBoost":             XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=4,
                                             random_state=42, eval_metric="logloss", verbosity=0, scale_pos_weight=2),
        "Gradient Boosting":   GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, random_state=42),
    }
    results, trained = {}, {}
    for name, model in models.items():
        model.fit(X_train_s, y_train)
        y_pred  = model.predict(X_test_s)
        y_proba = model.predict_proba(X_test_s)[:,1]
        results[name] = {
            "Accuracy":  round(accuracy_score(y_test, y_pred)*100, 1),
            "Precision": round(precision_score(y_test, y_pred)*100, 1),
            "Recall":    round(recall_score(y_test, y_pred)*100, 1),
            "F1 Score":  round(f1_score(y_test, y_pred)*100, 1),
            "ROC-AUC":   round(roc_auc_score(y_test, y_proba)*100, 1),
        }
        trained[name] = (model, y_test, y_proba)
    return scaler, trained, results, X.columns.tolist()


# ── Helper: build input dict from raw values ───────────────────────────────────
def build_input(glucose, bmi, age, bp, insulin, preg, dpf):
    gc = 0 if glucose<100 else 1 if glucose<126 else 2 if glucose<200 else 3
    bc = 0 if bmi<18.5 else 1 if bmi<25 else 2 if bmi<30 else 3
    ag = 0 if age<30 else 1 if age<45 else 2 if age<60 else 3
    return {
        "Pregnancies":preg,"Glucose":glucose,"BloodPressure":bp,
        "SkinThickness":23,"Insulin":insulin,"BMI":bmi,
        "DiabetesPedigreeFunction":dpf,"Age":age,
        "GlucoseCategory":gc,"BMICategory":bc,"AgeGroup":ag,
        "GlucoseBMI":glucose*bmi/1000,"InsulinResistance":glucose*insulin/1000,
    }


def get_risk(glucose, bmi, age, bp, insulin, preg, dpf, scaler, rf_model, feature_names,
             glucose_known=True):
    d    = build_input(glucose, bmi, age, bp, insulin, preg, dpf)
    X_sc = scaler.transform(pd.DataFrame([d])[feature_names])
    prob = rf_model.predict_proba(X_sc)[0][1]*100

    # Glucose overrides only apply when the user actually entered their glucose
    if glucose_known:
        if   glucose>=200 or prob>=75: level="CRITICAL"
        elif glucose>=126 or prob>=55: level="HIGH RISK"
        elif glucose>=100 or prob>=35: level="PRE-DIABETIC"
        else:                          level="NORMAL"
    else:
        # Glucose unknown — use probability only (no glucose override)
        if   prob>=75: level="CRITICAL"
        elif prob>=55: level="HIGH RISK"
        elif prob>=35: level="PRE-DIABETIC"
        else:          level="NORMAL"
    return round(prob,1), level


# ── DPF auto-calculator from family history ────────────────────────────────────
def calc_dpf(parent_dm, sibling_dm, grandparent_dm):
    """Approximate DPF from family history checkboxes."""
    score = 0.1  # baseline
    if parent_dm:      score += 0.35
    if sibling_dm:     score += 0.25
    if grandparent_dm: score += 0.10
    return round(min(score, 2.5), 2)


# ── BMI from height/weight ─────────────────────────────────────────────────────
def calc_bmi(weight_kg, height_cm):
    h = height_cm / 100
    return round(weight_kg / (h*h), 1) if h > 0 else 25.0


# ── Glucose / BMI / age messages ──────────────────────────────────────────────
def glucose_msg(g):
    if g<100:   return "✅ Normal — keep up your habits."
    elif g<126: return "⚠️ Pre-diabetic — reduce sugar and refined carbs."
    elif g<200: return "🔴 Diabetic range — get HbA1c + OGTT tests."
    else:       return "🚨 Critical — seek medical attention today."

def bmi_msg(bmi):
    if bmi<18.5: return "Underweight — focus on nutritious meals."
    elif bmi<25: return "✅ Healthy BMI — maintain with exercise."
    elif bmi<30: return "⚠️ Overweight — losing 5–7% body weight lowers risk."
    else:        return "🔴 Obese — weight loss is the most effective intervention."

def age_msg(age):
    if age<30:   return "Young — lifestyle changes now protect you for life."
    elif age<45: return "Annual checkups matter. Add strength training."
    elif age<60: return "Risk rises after 45. Request regular HbA1c tests."
    else:        return "Higher risk. Consider a diabetes care program."


# ── Recommendations by risk level ─────────────────────────────────────────────
RECS = {
    "NORMAL":      ["Exercise ≥150 min/week","Balanced meals with vegetables & whole grains",
                    "Annual fasting glucose check","Sleep 7–8 hours/night","Stay well hydrated"],
    "PRE-DIABETIC":["Lose 5–7% body weight if overweight","30 min exercise daily, 5 days/week",
                    "Cut sugary drinks, white rice, white bread","HbA1c test every 3 months",
                    "Reduce stress — it raises blood sugar directly"],
    "HIGH RISK":   ["See a doctor immediately for diagnosis","Get fasting glucose + HbA1c + 2-hr OGTT",
                    "Start diabetes-friendly diet today","Daily blood sugar monitoring (glucometer)",
                    "Target BP below 130/80 mmHg"],
    "CRITICAL":    ["Go to hospital TODAY — do not wait","Avoid all sugary food and drinks",
                    "Drink plain water only","Watch for: extreme thirst, blurred vision, dizziness",
                    "Call a doctor — possible medical emergency"],
}


# ══════════════════════════════════════════════════════════════════════════════
# 7-DAY ACTION PLAN GENERATOR
# ══════════════════════════════════════════════════════════════════════════════
def generate_7day_plan(level, bmi, glucose, age, bp):
    """
    Returns a list of 7 dicts, one per day, with title + tips
    personalised to the patient's specific risk factors.
    """
    high_bmi     = bmi >= 27
    high_glucose = glucose >= 110
    high_bp      = bp > 85
    older        = age >= 45

    # Base plans per risk level
    base = {
        "NORMAL": [
            {"title":"🥗 Day 1 — Nutrition foundations",
             "tips":["Fill half your plate with vegetables at every meal",
                     "Replace white rice/bread with brown rice or whole wheat roti",
                     "Limit sugar to <25g/day (check food labels)"]},
            {"title":"🏃 Day 2 — Get moving",
             "tips":["Walk 30 minutes after your largest meal",
                     "Take the stairs, park farther away",
                     "Aim for 7,000–10,000 steps today"]},
            {"title":"💧 Day 3 — Hydration & sleep",
             "tips":["Drink 8–10 glasses of water today",
                     "Set a consistent bedtime (target 7–8 hrs sleep)",
                     "Avoid screens 30 min before bed"]},
            {"title":"🧘 Day 4 — Stress management",
             "tips":["10 minutes of deep breathing or meditation",
                     "Go for a nature walk — reduces cortisol",
                     "Write down 3 things you're grateful for"]},
            {"title":"🥦 Day 5 — Smart eating",
             "tips":["Add 1 serving of legumes (dal, rajma, chana) today",
                     "Snack on nuts, not biscuits",
                     "Eat slowly — it takes 20 min for fullness signals to kick in"]},
            {"title":"💪 Day 6 — Strength & flexibility",
             "tips":["Try 20 minutes of yoga or stretching",
                     "Add bodyweight squats or resistance band exercises",
                     "Strong muscles = better insulin sensitivity"]},
            {"title":"📋 Day 7 — Review & plan ahead",
             "tips":["Book your annual fasting glucose check",
                     "Reflect: which habits did you stick to this week?",
                     "Set one small, specific goal for next week"]},
        ],
        "PRE-DIABETIC": [
            {"title":"🥗 Day 1 — Diet overhaul",
             "tips":["Remove sugary drinks, packaged juices, and soda completely",
                     "Eat 3 meals + 2 small snacks — no skipping meals",
                     "Target: <45g carbs per meal"]},
            {"title":"🏃 Day 2 — Walk after every meal",
             "tips":["Even a 10-minute walk after meals reduces glucose spikes by up to 30%",
                     "Total target: 45 minutes of brisk walking today",
                     "Use a step counter to stay accountable"]},
            {"title":"⚖️ Day 3 — Weight focus",
             "tips":["Losing just 5–7% of body weight can prevent diabetes",
                     "Calculate your target: if 80kg → aim for 75kg",
                     "Track your food in a notebook or phone app today"]},
            {"title":"🩺 Day 4 — Medical check",
             "tips":["Book an HbA1c test this week (measures 3-month average glucose)",
                     "Note your fasting glucose reading if you have a glucometer",
                     "Discuss metformin (preventive) with your doctor if glucose >115"]},
            {"title":"🥦 Day 5 — Fibre is your friend",
             "tips":["Eat: oats, vegetables, dal, salad, whole grains",
                     "Avoid: maida, white rice, processed snacks",
                     "High-fibre foods slow glucose absorption significantly"]},
            {"title":"😴 Day 6 — Sleep & stress",
             "tips":["Poor sleep raises blood sugar — target 7–8 hours",
                     "Chronic stress raises cortisol which spikes glucose",
                     "Try 10 minutes of meditation before bed"]},
            {"title":"📋 Day 7 — Commit to 3 months",
             "tips":["Pre-diabetes IS reversible with lifestyle changes",
                     "Set a 3-month goal: retest glucose + lose 3–5kg",
                     "Tell a family member your goal — accountability helps"]},
        ],
        "HIGH RISK": [
            {"title":"🩺 Day 1 — Doctor visit (urgent)",
             "tips":["Book a doctor appointment TODAY or tomorrow",
                     "Ask for: fasting glucose, HbA1c, and 2-hour OGTT",
                     "Bring a list of all medications you currently take"]},
            {"title":"🍽️ Day 2 — Emergency diet changes",
             "tips":["Stop: sugary drinks, fried food, white rice, maida products",
                     "Eat: dal, sabzi, 1–2 rotis, salad, eggs, fish",
                     "Portion control: use smaller plates immediately"]},
            {"title":"📊 Day 3 — Start monitoring",
             "tips":["Buy a glucometer if you don't have one (affordable: ₹500–₹1500)",
                     "Test fasting glucose every morning this week",
                     "Record readings — share with your doctor"]},
            {"title":"🏃 Day 4 — Movement medicine",
             "tips":["20-minute walk after each meal — 3 times today",
                     "Exercise is as effective as some medications at this stage",
                     "Avoid sitting for more than 45 minutes at a stretch"]},
            {"title":"💊 Day 5 — Medication discussion",
             "tips":["Your doctor may recommend medication — don't be afraid of it",
                     "Metformin is safe, effective, and commonly used",
                     "Never self-medicate or stop prescribed medication"]},
            {"title":"❤️ Day 6 — Heart & BP check",
             "tips":["High glucose + high BP = very high cardiovascular risk",
                     "Target blood pressure: below 130/80 mmHg",
                     "Reduce salt intake — avoid pickles, papad, processed food"]},
            {"title":"📋 Day 7 — Build your care team",
             "tips":["Identify: your doctor, a dietitian if possible, a support person",
                     "Join a diabetes support group (online or local)",
                     "Set next week's goals: daily walks + glucose monitoring"]},
        ],
        "CRITICAL": [
            {"title":"🚨 Day 1 — Seek medical care NOW",
             "tips":["Go to a clinic or hospital today — do not wait",
                     "Watch for warning signs: extreme thirst, blurred vision, dizziness, fruity breath",
                     "Do NOT exercise until your glucose is under control"]},
            {"title":"💧 Day 2 — Hydration only",
             "tips":["Drink plain water every hour — at least 3 litres today",
                     "Avoid all sugary, caffeinated, and alcoholic drinks",
                     "Dehydration worsens high blood sugar significantly"]},
            {"title":"🍽️ Day 3 — Emergency diet",
             "tips":["Zero sugar, zero fruit juice, zero refined carbs",
                     "Small meals every 3–4 hours — dal, vegetables, eggs only",
                     "Follow your doctor's dietary prescription exactly"]},
            {"title":"💊 Day 4 — Medication compliance",
             "tips":["Take all prescribed medication exactly as directed",
                     "Do NOT skip or self-adjust insulin or medication doses",
                     "Keep emergency glucose tablets or juice nearby in case of hypoglycemia"]},
            {"title":"📊 Day 5 — Monitor every 4 hours",
             "tips":["Test blood glucose at: morning, before lunch, before dinner, bedtime",
                     "Record all readings and share daily with your doctor",
                     "Target: bring glucose below 180 mg/dL post-meal"]},
            {"title":"🏥 Day 6 — Follow-up appointment",
             "tips":["Go back to your doctor today for a follow-up glucose check",
                     "Ask about HbA1c, kidney function, and cholesterol tests",
                     "Diabetes can affect eyes, kidneys, nerves — early checks matter"]},
            {"title":"🤝 Day 7 — Build support system",
             "tips":["Tell your family — you need their support with meals and monitoring",
                     "Identify who can accompany you to doctor visits",
                     "Commit to a long-term diabetes management plan with your doctor"]},
        ],
    }

    plan = base[level]

    # Personalise based on specific risk factors
    if high_bmi:
        plan[0]["tips"].append("🎯 Your BMI is high — weight loss is your #1 priority this week")
    if high_glucose:
        plan[1]["tips"].append("🎯 Your glucose is elevated — walk immediately after every meal today")
    if high_bp:
        plan[3]["tips"].append("🎯 Your blood pressure is high — reduce salt and processed food immediately")
    if older:
        plan[5]["tips"].append("🎯 Over 45 — muscle-strengthening exercises are especially important for insulin sensitivity")

    return plan


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.image("https://img.icons8.com/color/96/heart-with-pulse.png", width=60)
    st.title("Diabetes Risk App")
    page = st.radio("Navigate", ["🏠 Risk Calculator", "🔬 Model Performance", "📊 Data Explorer"])
    st.markdown("---")
    st.caption("Pima Indians Diabetes Dataset · Educational tool only · Not medical advice.")


# ── Load data & train ──────────────────────────────────────────────────────────
with st.spinner("Loading data & training models..."):
    df_clean, df_feat = load_and_prepare_data()
    scaler, trained, results, feature_names = train_models(df_feat)

rf_model = trained["Random Forest"][0]


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — RISK CALCULATOR
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Risk Calculator":
    st.markdown('<p class="main-header">🩺 Diabetes Risk Calculator</p>', unsafe_allow_html=True)

    # ── Mode toggle ──────────────────────────────────────────────────────────
    mode = st.radio("Input mode", ["🟢 Basic (simple questions)", "🔵 Advanced (medical values)"],
                    horizontal=True)
    st.markdown("---")

    # ════════════════════════════════════════════════════════════════════════
    # BASIC MODE — simple, friendly questions
    # ════════════════════════════════════════════════════════════════════════
    if mode == "🟢 Basic (simple questions)":
        st.markdown("##### Answer these simple questions — no tests or lab results needed.")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown('<p class="section-label">About you</p>', unsafe_allow_html=True)
            age  = st.slider("How old are you?", 18, 90, 35)
            sex  = st.selectbox("Sex assigned at birth", ["Female","Male"])
            preg = st.slider("How many pregnancies have you had?", 0, 15, 0) if sex=="Female" else 0

            st.markdown('<p class="section-label">Your measurements</p>', unsafe_allow_html=True)
            weight = st.number_input("Weight (kg)", 30.0, 200.0, 70.0, step=0.5)
            height = st.number_input("Height (cm)", 100.0, 220.0, 165.0, step=0.5)
            bmi    = calc_bmi(weight, height)
            bmi_label = "✅ Normal" if bmi < 25 else "⚠️ Overweight" if bmi < 30 else "🔴 Obese"
            st.info(f"📐 Your BMI: **{bmi}** — {bmi_label}")

            waist = st.number_input("Waist circumference (cm)",
                                     min_value=40.0, max_value=200.0, value=80.0, step=0.5,
                                     help="Measure around your belly button level, relaxed. No sucking in!")
            if sex == "Male":
                waist_label = "✅ Normal" if waist < 90 else "⚠️ At risk" if waist < 100 else "🔴 High risk"
                waist_risk  = 0 if waist < 90 else 1 if waist < 100 else 2
            else:
                waist_label = "✅ Normal" if waist < 80 else "⚠️ At risk" if waist < 88 else "🔴 High risk"
                waist_risk  = 0 if waist < 80 else 1 if waist < 88 else 2
            st.info(f"📏 Your waist: **{waist} cm** — {waist_label}")

            know_glucose = st.checkbox("I know my fasting blood sugar (optional)", value=False)
            if know_glucose:
                glucose = st.number_input("Fasting blood sugar (mg/dL)", 60, 300, 95,
                                           help="Normal = below 100 mg/dL.")
            else:
                glucose = 95
                st.caption("📌 No glucose entered — using healthy baseline. Waist + symptoms will refine your score.")

        with col2:
            st.markdown('<p class="section-label">Family history</p>', unsafe_allow_html=True)
            parent_dm      = st.checkbox("Does your parent (mother/father) have diabetes?")
            sibling_dm     = st.checkbox("Does your sibling have diabetes?")
            grandparent_dm = st.checkbox("Does your grandparent have diabetes?")
            dpf = calc_dpf(parent_dm, sibling_dm, grandparent_dm)
            st.caption(f"Calculated genetic risk score: **{dpf}**")

            st.markdown('<p class="section-label">Lifestyle</p>', unsafe_allow_html=True)
            bp_level = st.selectbox("Blood pressure level", ["Normal (below 80 diastolic)",
                                                               "Slightly high (80–90)",
                                                               "High (above 90)"])
            bp_map = {"Normal (below 80 diastolic)": 72,
                      "Slightly high (80–90)": 85,
                      "High (above 90)": 95}
            bp = bp_map[bp_level]

            exercise = st.selectbox("How much do you exercise?",
                                    ["Rarely / never","1–2 days/week","3–4 days/week","Daily"])
            diet     = st.selectbox("How would you describe your diet?",
                                    ["Lots of sugar & fried food","Mixed / average","Mostly healthy"])
            sleep_hrs = st.selectbox("How many hours do you sleep per night?",
                                     ["Less than 5 hrs","5–6 hrs","7–8 hrs (recommended)","More than 9 hrs"])

            st.markdown('<p class="section-label">Symptoms (tick all that apply)</p>', unsafe_allow_html=True)
            sym_thirst    = st.checkbox("Feeling very thirsty frequently?")
            sym_urinate   = st.checkbox("Urinating more than usual?")
            sym_tired     = st.checkbox("Feeling tired or fatigued after meals?")
            sym_wound     = st.checkbox("Wounds or cuts healing slowly?")
            sym_vision    = st.checkbox("Blurred vision occasionally?")
            sym_tingling  = st.checkbox("Tingling or numbness in hands/feet?")
            sym_hunger    = st.checkbox("Frequent hunger even after eating?")
            symptom_count = sum([sym_thirst, sym_urinate, sym_tired,
                                  sym_wound, sym_vision, sym_tingling, sym_hunger])

        # Use dataset median for insulin (hidden in basic mode)
        insulin = int(df_clean["Insulin"].median())
        glucose_known = know_glucose

    # ════════════════════════════════════════════════════════════════════════
    # ADVANCED MODE — full medical inputs (original form)
    # ════════════════════════════════════════════════════════════════════════
    else:
        st.markdown("##### Enter your exact medical values.")
        col1, col2 = st.columns(2)
        with col1:
            know_glucose_adv = st.checkbox("I know my fasting glucose", value=True)
            if know_glucose_adv:
                glucose = st.number_input("Fasting glucose (mg/dL)", 60, 300, 95,
                                           help="Fasting = no food for 8+ hours. Normal < 100 mg/dL.")
            else:
                glucose = 95  # healthy default
                st.caption("📌 Glucose not entered — assuming healthy baseline (95 mg/dL) for estimation.")

            weight_adv = st.number_input("Weight (kg)", 30.0, 200.0, 70.0, step=0.5)
            height_adv = st.number_input("Height (cm)", 100.0, 220.0, 165.0, step=0.5)
            bmi        = calc_bmi(weight_adv, height_adv)
            st.info(f"📐 BMI: **{bmi}** — {'✅ Normal' if bmi<25 else '⚠️ Overweight' if bmi<30 else '🔴 Obese'}")

            age = st.slider("Age (years)", 18, 90, 35)
            bp  = st.number_input("Blood pressure — diastolic (mm Hg)", 30, 150, 72)

        with col2:
            insulin = st.number_input("Insulin (μU/mL)", 0, 900, 80,
                                       help="2-hour serum insulin")
            preg    = st.number_input("Pregnancies", 0, 20, 2)

            st.markdown('<p class="section-label">Family history (genetic risk score)</p>',
                        unsafe_allow_html=True)
            adv_parent      = st.checkbox("Parent (mother/father) has diabetes?", key="adv_p")
            adv_sibling     = st.checkbox("Sibling has diabetes?",                key="adv_s")
            adv_grandparent = st.checkbox("Grandparent has diabetes?",            key="adv_g")
            dpf = calc_dpf(adv_parent, adv_sibling, adv_grandparent)
            st.caption(f"Calculated genetic risk score (DPF): **{dpf}**")

        exercise, diet = "3–4 days/week", "Mixed / average"  # not used in advanced
        glucose_known = know_glucose_adv

    # ── Calculate button ──────────────────────────────────────────────────────
    st.markdown("---")
    if st.button("🔍 Calculate My Risk", type="primary", use_container_width=True):

        proba, level = get_risk(glucose, bmi, age, bp, insulin, preg, dpf,
                                scaler, rf_model, feature_names,
                                glucose_known=glucose_known)

        # Adjust proba for lifestyle + waist + symptom factors (basic mode only)
        if mode == "🟢 Basic (simple questions)":
            # Exercise
            if exercise == "Rarely / never":  proba = min(proba + 5, 99)
            elif exercise == "Daily":         proba = max(proba - 5, 1)
            # Diet
            if diet == "Lots of sugar & fried food": proba = min(proba + 4, 99)
            elif diet == "Mostly healthy":           proba = max(proba - 4, 1)
            # Waist circumference (central obesity = strong diabetes predictor)
            if waist_risk == 1:   proba = min(proba + 6, 99)   # at risk
            elif waist_risk == 2: proba = min(proba + 12, 99)  # high risk
            # Sleep
            if sleep_hrs == "Less than 5 hrs":           proba = min(proba + 5, 99)
            elif sleep_hrs == "5–6 hrs":                 proba = min(proba + 2, 99)
            elif sleep_hrs == "More than 9 hrs":         proba = min(proba + 2, 99)
            # Symptoms (each symptom adds to risk)
            proba = min(proba + symptom_count * 3, 99)
            proba = round(proba, 1)
            # Recompute level after all adjustments
            if glucose_known:
                if   proba>=75 or glucose>=200: level="CRITICAL"
                elif proba>=55 or glucose>=126: level="HIGH RISK"
                elif proba>=35 or glucose>=100: level="PRE-DIABETIC"
                else:                           level="NORMAL"
            else:
                if   proba>=75: level="CRITICAL"
                elif proba>=55: level="HIGH RISK"
                elif proba>=35: level="PRE-DIABETIC"
                else:           level="NORMAL"

        # Store in session for What-If simulator
        st.session_state["result"]  = {"proba":proba,"level":level}
        st.session_state["inputs"]  = {"glucose":glucose,"bmi":bmi,"age":age,
                                        "bp":bp,"insulin":insulin,"preg":preg,"dpf":dpf}
        st.session_state["df_clean"] = df_clean

        # ── Risk result card ──────────────────────────────────────────────
        css = {"NORMAL":"risk-normal","PRE-DIABETIC":"risk-pre",
               "HIGH RISK":"risk-high","CRITICAL":"risk-critical"}[level]
        icon = {"NORMAL":"✅","PRE-DIABETIC":"⚠️","HIGH RISK":"🔴","CRITICAL":"🚨"}[level]
        st.markdown(f"""
        <div class="{css}">
            <h3 style="margin:0 0 4px">{icon} {level}</h3>
            <p style="margin:0;font-size:1.15rem;">Estimated diabetes risk: <strong>{proba}%</strong></p>
        </div>""", unsafe_allow_html=True)
        st.progress(int(min(proba,100))/100)

        # ── Value breakdown ───────────────────────────────────────────────
        st.subheader("📊 What your values mean")
        c1,c2,c3 = st.columns(3)
        c1.info(f"**Glucose:** {glucose_msg(glucose)}" if glucose_known else "**Glucose:** Not entered — score estimated from other factors.")
        c2.info(f"**BMI:** {bmi_msg(bmi)}")
        c3.info(f"**Age:** {age_msg(age)}")

        if mode == "🟢 Basic (simple questions)":
            wc1, wc2 = st.columns(2)
            waist_msgs = {0: "✅ Normal waist size — low central obesity risk.",
                          1: "⚠️ Waist size is elevated — central obesity increases insulin resistance.",
                          2: "🔴 High waist size — central obesity is a strong diabetes risk factor. Reduce belly fat."}
            if waist_risk > 0:
                wc1.warning(f"📏 **Waist:** {waist_msgs[waist_risk]}")
            else:
                wc1.info(f"📏 **Waist:** {waist_msgs[waist_risk]}")
            if symptom_count == 0:
                wc2.info("🩺 **Symptoms:** No diabetes symptoms reported — good sign.")
            elif symptom_count <= 2:
                wc2.warning(f"🩺 **Symptoms:** {symptom_count} symptom(s) reported — worth monitoring.")
            else:
                wc2.error(f"🩺 **Symptoms:** {symptom_count} symptoms reported — please consult a doctor.")

        if bp > 90:
            st.warning("❤️ **Blood pressure alert:** Your BP is elevated. High BP + high glucose doubles cardiovascular risk.")

        # ── Recommendations ───────────────────────────────────────────────
        st.subheader("💊 Personalised recommendations")
        for rec in RECS[level]:
            st.write(f"• {rec}")

        # ── Profile comparison chart ──────────────────────────────────────
        st.subheader("📈 Your profile vs average diabetic / non-diabetic")
        feats  = ["Glucose","BMI","Age","BloodPressure","Insulin"]
        avg_d  = df_clean[df_clean["Outcome"]==1][feats].mean().values
        avg_nd = df_clean[df_clean["Outcome"]==0][feats].mean().values
        p_vals = [glucose, bmi, age, bp, insulin]

        x = np.arange(len(feats)); w = 0.25
        fig, ax = plt.subplots(figsize=(10,4))
        ax.bar(x-w, avg_nd, w, label="Avg non-diabetic", color="#2ecc71", alpha=0.8)
        ax.bar(x,   avg_d,  w, label="Avg diabetic",     color="#e74c3c", alpha=0.8)
        ax.bar(x+w, p_vals, w, label="You",              color="#3498db", alpha=0.9)
        ax.set_xticks(x); ax.set_xticklabels(feats, rotation=15)
        ax.legend(); ax.grid(axis="y",alpha=0.3)
        ax.set_title("Your Profile vs Dataset Averages", fontweight="bold")
        st.pyplot(fig); plt.close()

        st.markdown('<div class="disclaimer">⚠️ Educational tool only. Not a substitute for professional medical advice.</div>',
                    unsafe_allow_html=True)


    # ══════════════════════════════════════════════════════════════════════
    # WHAT-IF SIMULATOR (shown after first prediction)
    # ══════════════════════════════════════════════════════════════════════
    if "result" in st.session_state:
        st.markdown("---")
        st.subheader("🔮 What-If Simulator")
        st.markdown("*Drag the sliders to see how changes affect your risk score in real time.*")

        inp   = st.session_state["inputs"]
        wc1, wc2 = st.columns(2)

        with wc1:
            wi_glucose = st.slider("💉 What if my glucose was...",
                                    60, 250, inp["glucose"], key="wi_g")
            wi_bmi     = st.slider("⚖️ What if my BMI was...",
                                    15.0, 55.0, float(inp["bmi"]), step=0.5, key="wi_bmi")
            wi_age     = st.slider("🎂 What if my age was...",
                                    18, 90, inp["age"], key="wi_age")
        with wc2:
            wi_bp      = st.slider("❤️ What if my blood pressure was...",
                                    40, 130, inp["bp"], key="wi_bp")
            wi_ins     = st.slider("💊 What if my insulin was...",
                                    0, 400, inp["insulin"], key="wi_ins")

        wi_proba, wi_level = get_risk(wi_glucose, wi_bmi, wi_age, wi_bp, wi_ins,
                                       inp["preg"], inp["dpf"],
                                       scaler, rf_model, feature_names)

        orig_proba = st.session_state["result"]["proba"]
        delta      = round(wi_proba - orig_proba, 1)
        delta_str  = f"+{delta}%" if delta>0 else f"{delta}%"
        delta_col  = "🔴" if delta>0 else "🟢"

        wra, wrb, wrc = st.columns(3)
        wra.metric("Original risk",   f"{orig_proba}%")
        wrb.metric("Simulated risk",  f"{wi_proba}%", delta=delta_str)
        wrc.metric("Risk level",      wi_level)

        wi_css = {"NORMAL":"risk-normal","PRE-DIABETIC":"risk-pre",
                  "HIGH RISK":"risk-high","CRITICAL":"risk-critical"}[wi_level]
        st.markdown(f"""
        <div class="{wi_css}" style="margin-top:.5rem;">
            {delta_col} If you achieve these values, your risk would be <strong>{wi_proba}%</strong> — <strong>{wi_level}</strong>
        </div>""", unsafe_allow_html=True)

        # Mini comparison bar
        fig2, ax2 = plt.subplots(figsize=(6,2.5))
        bars = ax2.barh(["Simulated","Original"], [wi_proba, orig_proba],
                         color=["#3498db","#95a5a6"], height=0.4)
        for bar, val in zip(bars, [wi_proba, orig_proba]):
            ax2.text(val+0.5, bar.get_y()+bar.get_height()/2,
                     f"{val}%", va="center", fontweight="bold", fontsize=11)
        ax2.set_xlim(0,105); ax2.set_xlabel("Risk (%)")
        ax2.set_title("Risk: Original vs Simulated", fontweight="bold")
        ax2.grid(axis="x", alpha=0.3)
        st.pyplot(fig2); plt.close()


    # ══════════════════════════════════════════════════════════════════════
    # 7-DAY ACTION PLAN (shown after prediction)
    # ══════════════════════════════════════════════════════════════════════
    if "result" in st.session_state:
        st.markdown("---")
        st.subheader("📅 Your Personalised 7-Day Action Plan")
        inp   = st.session_state["inputs"]
        level = st.session_state["result"]["level"]
        st.markdown(f"*Customised for your risk level: **{level}** · BMI: **{inp['bmi']}** · Glucose: **{inp['glucose']}** mg/dL*")

        plan = generate_7day_plan(level, inp["bmi"], inp["glucose"], inp["age"], inp["bp"])

        # Display as expandable day cards
        for i, day in enumerate(plan):
            with st.expander(day["title"], expanded=(i==0)):
                for tip in day["tips"]:
                    st.write(f"• {tip}")

        st.success("✅ Follow this plan consistently for 4 weeks and retest your glucose. Small changes compound quickly!")
        st.markdown('<div class="disclaimer">⚠️ This plan is educational and based on general health guidelines. Consult your doctor before making significant changes, especially if you are on medication.</div>',
                    unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — MODEL PERFORMANCE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔬 Model Performance":
    st.markdown('<p class="main-header">📊 Model Performance</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Comparison of all four trained ML models.</p>', unsafe_allow_html=True)

    results_df = pd.DataFrame(results).T
    st.dataframe(results_df.style.highlight_max(axis=0, color="#c8f7c5").format("{:.1f}%"),
                 use_container_width=True)

    st.subheader("Metrics comparison")
    metrics = ["Accuracy","Precision","Recall","F1 Score","ROC-AUC"]
    x = np.arange(len(metrics)); w = 0.2
    colors = ["#3498db","#2ecc71","#e74c3c","#f39c12"]
    fig, ax = plt.subplots(figsize=(12,5))
    for i,(name,res) in enumerate(results.items()):
        ax.bar(x+i*w, [res[m] for m in metrics], w, label=name, color=colors[i], alpha=0.85)
    ax.set_xticks(x+w*1.5); ax.set_xticklabels(metrics)
    ax.set_ylim(0,105); ax.set_ylabel("Score (%)"); ax.legend()
    ax.grid(axis="y",alpha=0.3); ax.set_title("Model Comparison",fontweight="bold")
    st.pyplot(fig); plt.close()

    st.subheader("ROC curves")
    fig, ax = plt.subplots(figsize=(8,6))
    for i,(name,(_,y_test,y_proba)) in enumerate(trained.items()):
        fpr,tpr,_ = roc_curve(y_test, y_proba)
        ax.plot(fpr, tpr, label=f"{name} (AUC {results[name]['ROC-AUC']:.1f}%)", color=colors[i], lw=2)
    ax.plot([0,1],[0,1],"k--",alpha=0.4)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("ROC Curves — All Models",fontweight="bold")
    ax.legend(loc="lower right"); ax.grid(alpha=0.3)
    st.pyplot(fig); plt.close()

    st.subheader("Confusion matrix — Random Forest")
    rf,y_test,_ = trained["Random Forest"]
    X_t = scaler.transform(pd.DataFrame(
        df_feat.drop("Outcome",axis=1).iloc[-len(y_test):].values, columns=feature_names))
    cm  = confusion_matrix(y_test, rf.predict(X_t))
    fig, ax = plt.subplots(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["Predicted: No","Predicted: Yes"],
                yticklabels=["Actual: No","Actual: Yes"])
    ax.set_title("Confusion Matrix — Random Forest",fontweight="bold")
    st.pyplot(fig); plt.close()

    st.subheader("Feature importance — Random Forest")
    imp_df = pd.DataFrame({"Feature":feature_names,
                            "Importance":rf_model.feature_importances_}).sort_values("Importance")
    fig, ax = plt.subplots(figsize=(8,6))
    colors_imp = ["#e74c3c" if i>=len(imp_df)-3 else "#3498db" for i in range(len(imp_df))]
    ax.barh(imp_df["Feature"], imp_df["Importance"], color=colors_imp)
    ax.set_xlabel("Importance"); ax.grid(axis="x",alpha=0.3)
    ax.set_title("Feature Importance",fontweight="bold")
    r = mpatches.Patch(color="#e74c3c",label="Top 3")
    b = mpatches.Patch(color="#3498db",label="Others")
    ax.legend(handles=[r,b])
    st.pyplot(fig); plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — DATA EXPLORER
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Data Explorer":
    st.markdown('<p class="main-header">🔍 Data Explorer</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Explore the Pima Indians Diabetes dataset.</p>', unsafe_allow_html=True)

    c1,c2,c3 = st.columns(3)
    c1.metric("Total patients", len(df_clean))
    c2.metric("Diabetic",       f"{df_clean['Outcome'].sum()} ({df_clean['Outcome'].mean()*100:.1f}%)")
    c3.metric("Non-diabetic",   f"{(df_clean['Outcome']==0).sum()} ({(1-df_clean['Outcome'].mean())*100:.1f}%)")

    st.subheader("Dataset preview")
    st.dataframe(df_clean.head(20), use_container_width=True)

    st.subheader("Statistical summary")
    st.dataframe(df_clean.describe().round(2), use_container_width=True)

    st.subheader("Feature distributions")
    feats = ["Glucose","BMI","Age","Insulin","BloodPressure","SkinThickness","Pregnancies","DiabetesPedigreeFunction"]
    fig, axes = plt.subplots(2,4,figsize=(16,7)); axes=axes.flatten()
    for i,feat in enumerate(feats):
        axes[i].hist(df_clean[df_clean["Outcome"]==0][feat],bins=25,alpha=0.6,color="#2ecc71",label="Non-diabetic")
        axes[i].hist(df_clean[df_clean["Outcome"]==1][feat],bins=25,alpha=0.6,color="#e74c3c",label="Diabetic")
        axes[i].set_title(feat,fontweight="bold"); axes[i].legend(fontsize=8)
    plt.suptitle("Feature Distributions by Outcome",fontsize=14,fontweight="bold")
    plt.tight_layout(); st.pyplot(fig); plt.close()

    st.subheader("Correlation heatmap")
    fig, ax = plt.subplots(figsize=(10,7))
    corr = df_clean.corr()
    mask = np.triu(np.ones_like(corr,dtype=bool))
    sns.heatmap(corr,annot=True,fmt=".2f",cmap="RdYlGn",mask=mask,
                linewidths=0.5,square=True,cbar_kws={"shrink":0.8},ax=ax)
    ax.set_title("Feature Correlation Heatmap",fontweight="bold")
    plt.tight_layout(); st.pyplot(fig); plt.close()
