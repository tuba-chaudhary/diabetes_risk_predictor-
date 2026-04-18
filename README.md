# 🩺 Diabetes Risk Prediction — Upgraded Streamlit App

Interactive web app with simplified inputs, What-If simulator, and personalised 7-day action plan.

## What's new in this version

| Feature | Before | After |
|---|---|---|
| Input mode | Technical medical form only | Basic (simple) + Advanced (medical) |
| BMI input | Enter raw BMI number | Enter height + weight → BMI auto-calculated |
| Family history | DPF number (confusing) | Checkboxes → score auto-calculated |
| Blood pressure | Exact number | Simple level selector (Normal / Slightly high / High) |
| Insulin | Always required | Hidden in Basic mode (auto-filled) |
| What-If Simulator | ❌ Not available | ✅ Drag sliders → see risk change live |
| 7-Day Action Plan | ❌ Not available | ✅ Personalised plan based on your risk factors |
| Lifestyle factors | ❌ Not captured | ✅ Exercise + diet inputs in Basic mode |

## Setup & Run

### 1. Install Python (3.9 or higher)
Download from https://python.org

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the app
```bash
streamlit run app.py
```

Opens at **http://localhost:8501**

## How to use

### Basic mode (recommended for most users)
1. Select **Basic** mode at the top
2. Enter your age, weight, height
3. Tick family history checkboxes
4. Select your blood pressure level
5. Click **Calculate My Risk**
6. Scroll down to see the **What-If Simulator** and **7-Day Action Plan**

### Advanced mode (for medical users)
1. Select **Advanced** mode
2. Enter exact medical values (glucose, BMI, insulin, BP, etc.)
3. Click **Calculate My Risk**

## Project structure
```
diabetes_app/
├── app.py            ← main Streamlit app (upgraded)
├── requirements.txt  ← Python dependencies
└── README.md
```

## Key features explained

### What-If Simulator
After getting your result, drag sliders to simulate:
- "What if I lose 5kg?" (lower BMI)
- "What if my glucose drops to 100?"
- "What if I control my blood pressure?"

The risk score updates instantly so you can see exactly how much each change helps.

### 7-Day Action Plan
Fully personalised to your:
- Risk level (Normal / Pre-diabetic / High Risk / Critical)
- BMI (high BMI → extra weight loss tips)
- Glucose level (high glucose → extra post-meal walk tips)
- Age (45+ → strength training focus)
- Blood pressure (high BP → salt reduction tips)

Each day has a different focus: diet, exercise, medical checks, stress, monitoring, etc.

## Notes
- Dataset downloads automatically from GitHub on first run
- Models are trained fresh each session (cached for speed)
- This is an educational tool — not a medical diagnostic device
- Always consult a qualified doctor for diagnosis and treatment
