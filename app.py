from flask import Flask, render_template, request, jsonify
import os
import pandas as pd

from utils.preprocess import preprocess_data
from models.learning_curve import compute_learning_curve_skill, compute_learning_curve_agg, add_adjusted_error
from models.bkt_model import predict_bkt
from models.pfa_model import run_pfa
from models.evaluator import evaluate_models
from utils.plot_utils import prepare_chartjs_series
from models.evaluator import evaluate_models, train_meta_ensemble
from models.evaluator import get_oof_predictions
from utils.llm_insight_engine import generate_llm_insight
from dotenv import load_dotenv
load_dotenv()




app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'data'
df = None


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/analyze', methods=['POST'])
def analyze():
    global df
    file = request.files.get('dataset')
    if file and file.filename:
        path = os.path.join(app.config['UPLOAD_FOLDER'], 'uploaded.csv')
        file.save(path)
    else:
        path = os.path.join(app.config['UPLOAD_FOLDER'], 'sample_logs.csv')

    # --- Load dataset ---
   # -----------------------------------------------
    # Optimized CSV Loading (Load Only Required Columns)
    # -----------------------------------------------
    required_columns = [
        'studentId', 'skill', 'correct',
        'hintCount', 'timeTaken',
        'confidence(CONFUSED)', 'confidence(FRUSTRATED)',
        'confidence(CONCENTRATING)','RES_CONCENTRATING',
        'RES_CONFUSED',
        'RES_FRUSTRATED', 'endsWithScaffolding',
        'problemId'
    ]

    # -----------------------------------------------
# Step 1: Detect available columns first
# -----------------------------------------------
    all_columns = pd.read_csv(path, nrows=0).columns.tolist()

    required_columns = [
        'studentId', 'skill', 'correct',
        'hintCount', 'timeTaken',
        'confidence(CONFUSED)', 'confidence(FRUSTRATED)',
        'confidence(CONCENTRATING)', 'endsWithScaffolding',
        'problemId'
    ]

    available_columns = [col for col in required_columns if col in all_columns]

    print("ℹ Loading columns:", available_columns)

    # -----------------------------------------------
    # Step 2: Load only available columns
    # -----------------------------------------------
    df_raw = pd.read_csv(
        path,
        usecols=available_columns,
        dtype={
            'studentId': 'category',
            'skill': 'category',
            'correct': 'int8'
        }
    )

    required_cols = ['studentId', 'skill', 'correct']
    missing = [c for c in required_cols if c not in df_raw.columns]
    if missing:
        return f"<h3>Error: Missing required columns {missing}</h3>"

    # ---------------------------------------------------------
    # Detect Behavioral Columns (for transparency)
    # ---------------------------------------------------------
    behavioral_cols = [
        'hintCount',
        'timeTaken',
        'confidence(CONFUSED)',
        'confidence(FRUSTRATED)',
        'confidence(CONCENTRATING)',
        'endsWithScaffolding',
        'problemId'
    ]

    available_behavioral = [col for col in behavioral_cols if col in df_raw.columns]

    if available_behavioral:
        print(f"ℹ Behavioral features detected: {available_behavioral}")
    else:
        print("⚠ No behavioral features detected. System will operate in correctness-only mode.")

    # --- Preprocess ---
    df = df_raw
    df['studentId'] = df['studentId'].astype(str)
    df['skill'] = df['skill'].astype(str)
    df['correct'] = df['correct'].astype('int8')

    df = preprocess_data(df)
    df = add_adjusted_error(df)

    # --- Compute learning curves ---
    lc_agg = compute_learning_curve_agg(df)
    example_skill = df['skill'].unique()[0]
    lc_skill = compute_learning_curve_skill(df, skill=example_skill)
    

    learning_insight = generate_llm_insight(
        lc_skill['x'].tolist(),
        lc_skill['y_actual'].tolist()
    )

    # --- Predict using base models ---
    print("✅ Generating leakage-free OOF predictions...")

    df = get_oof_predictions(df)

    if 'bkt_oof' not in df.columns:
        print("⚠ bkt_oof not found, running fallback predict_bkt()")
        df = predict_bkt(df)
        df.rename(columns={'bkt_pred': 'bkt_oof'}, inplace=True)

    if 'pfa_oof' not in df.columns:
        print("⚠ pfa_oof not found, running run_pfa() manually")
        df['pfa_oof'] = run_pfa(df)

    bkt_preds_df = df['bkt_oof']
    pfa_preds_df = df['pfa_oof']

    # --- Weighted Ensemble ---
    df['ensemble_pred'] = 0.5 * df['bkt_oof'] + 0.5 * df['pfa_oof']

    # --- Meta Ensemble ---
    meta_pred, meta_y_true, weights = train_meta_ensemble(df)

    print("\n========== CORRELATION CHECK ==========")
    if all(col in df.columns for col in ['correct', 'bkt_oof', 'pfa_oof', 'adjusted_error']):
        print(df[['correct', 'bkt_oof', 'pfa_oof', 'adjusted_error']].corr())
    else:
        print("⚠ Some columns missing for correlation check!")
    print("=======================================\n")

    # --- Evaluate models ---
    metrics = evaluate_models(
        df['correct'],
        df['bkt_oof'],
        df['pfa_oof'],
        ensemble_probs=df['ensemble_pred'],
        meta_probs=meta_pred,
        meta_y_true=meta_y_true
    )

    # --- Prepare visualization ---
    chart_series = prepare_chartjs_series(
        lc_skill, lc_agg, df, bkt_preds_df, df['pfa_oof'], skill=example_skill
    )

    return render_template(
        'visualize.html',
        skill=example_skill,
        chart_series=chart_series,
        metrics=metrics,
        student_list=df['studentId'].unique().tolist(),
        learning_insight=learning_insight,
        skill_list=df['skill'].unique().tolist()
    )

@app.route("/generate_insight", methods=["POST"])
def generate_insight():

    data = request.json
    x = data["x"]
    y = data["y"]

    from utils.llm_insight_engine import generate_llm_insight

    insight = generate_llm_insight(x, y)

    return jsonify({"insight": insight})

@app.route('/student/<student_id>/skill/<skill_name>')
def student_skill_data(student_id, skill_name):
    global df
    if df is None:
        return jsonify({'error': 'Dataset not loaded'}), 400

    student_df = df[(df['studentId'] == student_id) & (df['skill'] == skill_name)]
    if student_df.empty:
        return jsonify({'error': 'No data for this student-skill pair'}), 404

    # Compute error and adjusted error
    student_df['raw_error'] = 1 - student_df['correct']
    if 'adjusted_error' in student_df.columns:
        student_df['adj_error'] = student_df['adjusted_error']
    else:
        student_df['adj_error'] = student_df['raw_error']

    # Average per opportunity
    lc = (
        student_df.groupby('opportunity')[['raw_error', 'adj_error']]
        .mean()
        .reset_index()
        .rename(columns={'opportunity': 'x'})
    )
    lc['adj_error_smooth'] = lc['adj_error'].rolling(window=3, min_periods=1).mean()

    return jsonify({
        'x': lc['x'].tolist(),
        'y_actual': lc['raw_error'].tolist(),
        'y_adjusted': lc['adj_error_smooth'].tolist()
    })


@app.route('/student/<student_id>')
def student_data(student_id):
    global df
    if df is None or student_id not in df['studentId'].values:
        return jsonify({'error': 'Invalid student'}), 404

    student_df = df[df['studentId'] == student_id]
    lc_student = (
        student_df.groupby('opportunity')['correct']
        .mean()
        .reset_index()
        .rename(columns={'opportunity': 'x', 'correct': 'y_actual'})
    )

    return jsonify({
        'x': lc_student['x'].tolist(),
        'y_actual': lc_student['y_actual'].tolist()
    })


if __name__ == '__main__':
    app.run(debug=False)
