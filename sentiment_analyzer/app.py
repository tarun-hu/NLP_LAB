"""
Streamlit Application for Sentiment & Emotion Analyzer (Traditional NLP).
Provides:
- User text input & preset testing
- Model selection (Naive Bayes, Logistic Regression, Linear SVM)
- Sentiment prediction with calibrated confidence
- Emotion classification with confidence distribution
- Preprocessing step-by-step inspection
- Top TF-IDF feature importance visualization
- Model Comparison Dashboard (Accuracy, F1, Confusion Matrix)
- Session prediction history
"""

import os
import sys
import json
from pathlib import Path
from typing import Dict, Any, List
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# Ensure NLP_LAB root is on sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from sentiment_analyzer.preprocess import TextPreprocessor
from sentiment_analyzer.model import TextClassifierPipeline
from shared.utils import get_logger

logger = get_logger("SentimentApp")
MODELS_DIR = Path(__file__).resolve().parent / "models"


@st.cache_resource
def load_sentiment_models():
    """Load trained models and comparison data with caching."""
    models = {}
    comp_path = MODELS_DIR / "model_comparison.json"
    comparison_data = {}
    if comp_path.exists():
        with open(comp_path, "r", encoding="utf-8") as f:
            comparison_data = json.load(f)

    model_files = {
        "best": MODELS_DIR / "best_sentiment_model.joblib",
        "logistic_regression_tfidf": MODELS_DIR / "logistic_regression_tfidf_model.joblib",
        "linear_svm_tfidf": MODELS_DIR / "linear_svm_tfidf_model.joblib",
        "naive_bayes_tfidf": MODELS_DIR / "naive_bayes_tfidf_model.joblib",
        "naive_bayes_bow": MODELS_DIR / "naive_bayes_bow_model.joblib",
    }

    for key, path in model_files.items():
        if path.exists():
            try:
                models[key] = TextClassifierPipeline.load(path)
            except Exception as e:
                logger.error(f"Failed to load {path}: {e}")

    # Load emotion model if available
    emotion_model_path = MODELS_DIR / "best_emotion_model.joblib"
    emotion_model = None
    if emotion_model_path.exists():
        try:
            emotion_model = TextClassifierPipeline.load(emotion_model_path)
        except Exception as e:
            logger.error(f"Failed to load emotion model: {e}")

    emotion_metrics_path = MODELS_DIR / "emotion_metrics.json"
    emotion_metrics = {}
    if emotion_metrics_path.exists():
        with open(emotion_metrics_path, "r", encoding="utf-8") as f:
            emotion_metrics = json.load(f)

    return models, comparison_data, emotion_model, emotion_metrics


def render_sentiment_page():
    st.markdown(
        """
        <div style="background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%); padding: 24px; border-radius: 12px; margin-bottom: 24px; border: 1px solid #334155;">
            <h1 style="color: #38bdf8; margin: 0; font-size: 2.2rem;">🎭 Sentiment & Emotion Analyzer</h1>
            <p style="color: #94a3b8; margin: 8px 0 0 0; font-size: 1.05rem;">
                Traditional Non-Transformer Machine Learning Pipeline with Text Normalization, Tokenization, Lemmatization, TF-IDF / BoW, and Model Interpretability.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    models, comparison_data, emotion_model, emotion_metrics = load_sentiment_models()

    if not models:
        st.warning(
            "⚠️ No trained sentiment models found. Please run the training script first:\n"
            "```bash\npython sentiment_analyzer/train.py\n```"
        )
        return

    # Session State for History
    if "sentiment_history" not in st.session_state:
        st.session_state.sentiment_history = []

    tabs = st.tabs(["📝 Text Analyzer", "📊 Model Comparison & Benchmarks", "🧠 Pipeline Inspection", "📜 Prediction History"])

    # TAB 1: Text Analyzer
    with tabs[0]:
        col_main, col_sidebar = st.columns([2, 1])

        with col_sidebar:
            st.markdown("### ⚙️ Model Configuration")
            model_options = {
                "Best Model (Auto-selected)": "best",
                "Logistic Regression (TF-IDF)": "logistic_regression_tfidf",
                "Linear SVM (TF-IDF)": "linear_svm_tfidf",
                "Naive Bayes (TF-IDF)": "naive_bayes_tfidf",
                "Naive Bayes (BoW)": "naive_bayes_bow",
            }
            available_options = {k: v for k, v in model_options.items() if v in models}
            selected_label = st.selectbox("Select Classifier", list(available_options.keys()))
            selected_key = available_options[selected_label]
            active_model = models[selected_key]

            st.markdown("---")
            st.markdown("### 💡 Quick Presets")
            presets = [
                "Select a preset...",
                "This film was an absolute masterpiece with brilliant acting, stunning visuals, and an emotional soundtrack!",
                "Terrible plot, awful acting, boring dialogue, and a complete waste of two hours.",
                "The cinematography was breathtaking, but the screenplay felt disjointed and dull.",
                "I was terrified throughout the thriller, my heart was racing!",
                "I am overjoyed and grateful for this incredible experience!",
            ]
            chosen_preset = st.selectbox("Load Example Review", presets)

        with col_main:
            st.markdown("### ✍️ Input Text")
            default_text = chosen_preset if chosen_preset != "Select a preset..." else ""
            user_text = st.text_area(
                "Enter text or movie review for sentiment analysis:",
                value=default_text,
                height=130,
                placeholder="Type or paste your text here...",
            )

            col_btn1, col_btn2 = st.columns([1, 4])
            with col_btn1:
                analyze_clicked = st.button("🚀 Analyze Text", type="primary", use_container_width=True)
            with col_btn2:
                if st.button("🗑️ Clear", use_container_width=False):
                    user_text = ""

        if analyze_clicked and user_text.strip():
            preprocessor = TextPreprocessor(
                do_normalize=True,
                remove_stops=True,
                preserve_negations=True,
                lemmatize=True,
            )
            clean_text = preprocessor.preprocess(user_text)

            # Predict sentiment
            pred_class = active_model.predict([clean_text])[0]
            try:
                probs = active_model.predict_proba([clean_text])[0]
                classes = list(active_model.classes_)
                prob_dict = {c: float(p) for c, p in zip(classes, probs)}
                confidence = prob_dict.get(pred_class, max(probs))
            except Exception:
                prob_dict = {}
                confidence = 1.0

            # Predict emotion if model available
            emotion_res = None
            if emotion_model is not None:
                try:
                    e_pred = emotion_model.predict([clean_text])[0]
                    e_probs = emotion_model.predict_proba([clean_text])[0]
                    e_classes = list(emotion_model.classes_)
                    emotion_res = {
                        "predicted": e_pred,
                        "probs": {c: float(p) for c, p in zip(e_classes, e_probs)},
                    }
                except Exception as e:
                    logger.warning(f"Emotion prediction failed: {e}")

            # Record history
            st.session_state.sentiment_history.append({
                "Text": user_text[:60] + "..." if len(user_text) > 60 else user_text,
                "Sentiment": pred_class.upper(),
                "Confidence": f"{confidence * 100:.1f}%",
                "Model": selected_label,
                "Emotion": emotion_res["predicted"].capitalize() if emotion_res else "N/A",
            })

            # Display Results Cards
            st.markdown("---")
            st.markdown("### 🎯 Classification Results")

            card_col1, card_col2 = st.columns(2)

            with card_col1:
                is_pos = pred_class.lower() == "positive"
                badge_color = "#10b981" if is_pos else "#ef4444"
                icon = "🟢 POSITIVE" if is_pos else "🔴 NEGATIVE"

                st.markdown(
                    f"""
                    <div style="background: #1e293b; padding: 20px; border-radius: 10px; border-left: 6px solid {badge_color};">
                        <span style="color: #94a3b8; font-size: 0.9rem; text-transform: uppercase;">Sentiment Prediction (IMDb Model)</span>
                        <h2 style="color: {badge_color}; margin: 8px 0;">{icon}</h2>
                        <p style="color: #cbd5e1; margin: 0; font-size: 1.1rem;">
                            Confidence: <strong>{confidence * 100:.2f}%</strong>
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if prob_dict:
                    fig_prob = go.Figure()
                    for c, p in prob_dict.items():
                        c_color = "#10b981" if c.lower() == "positive" else "#ef4444"
                        fig_prob.add_trace(go.Bar(
                            x=[p * 100],
                            y=[c.capitalize()],
                            orientation="h",
                            marker=dict(color=c_color),
                            text=f"{p * 100:.1f}%",
                            textposition="inside",
                        ))
                    fig_prob.update_layout(
                        title="Sentiment Class Probabilities",
                        xaxis=dict(title="Probability (%)", range=[0, 100]),
                        height=180,
                        margin=dict(l=20, r=20, t=40, b=20),
                        template="plotly_dark",
                        showlegend=False,
                    )
                    st.plotly_chart(fig_prob, use_container_width=True)

            with card_col2:
                if emotion_res:
                    e_pred = emotion_res["predicted"]
                    st.markdown(
                        f"""
                        <div style="background: #1e293b; padding: 20px; border-radius: 10px; border-left: 6px solid #8b5cf6;">
                            <span style="color: #94a3b8; font-size: 0.9rem; text-transform: uppercase;">Emotion Analysis (dair-ai/emotion)</span>
                            <h2 style="color: #a78bfa; margin: 8px 0;">✨ {e_pred.upper()}</h2>
                            <p style="color: #94a3b8; margin: 0; font-size: 0.85rem;">
                                Trained separately on real emotion dataset (Saravia et al., EMNLP 2018).
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    # Bar chart of emotion distribution
                    e_df = pd.DataFrame(list(emotion_res["probs"].items()), columns=["Emotion", "Probability"])
                    e_df["Percentage"] = e_df["Probability"] * 100
                    fig_emotion = px.bar(
                        e_df,
                        x="Percentage",
                        y="Emotion",
                        orientation="h",
                        color="Emotion",
                        template="plotly_dark",
                        text_auto=".1f",
                    )
                    fig_emotion.update_layout(
                        height=220,
                        margin=dict(l=20, r=20, t=20, b=20),
                        showlegend=False,
                        xaxis_title="Probability (%)",
                    )
                    st.plotly_chart(fig_emotion, use_container_width=True)
                else:
                    st.info(
                        "ℹ️ Emotion classifier not active. IMDb dataset is strictly binary (positive/negative). "
                        "To train the emotion classifier, ensure `emotion_dataset.csv` is downloaded."
                    )

            # Feature Importance Section
            st.markdown("---")
            st.markdown("### 🔍 Model Interpretability & Salient Features")
            feature_imp = active_model.get_feature_importance(top_n=10)
            if feature_imp:
                f_col1, f_col2 = st.columns(2)
                for idx, (cls_name, top_features) in enumerate(feature_imp.items()):
                    target_col = f_col1 if idx == 0 else f_col2
                    with target_col:
                        f_df = pd.DataFrame(top_features, columns=["Feature", "Weight"])
                        f_color = "#10b981" if "pos" in cls_name.lower() else "#ef4444"
                        fig_feat = px.bar(
                            f_df,
                            x="Weight",
                            y="Feature",
                            orientation="h",
                            title=f"Top Features for: {cls_name.capitalize()}",
                            template="plotly_dark",
                            color_discrete_sequence=[f_color],
                        )
                        fig_feat.update_layout(height=280, margin=dict(l=20, r=20, t=40, b=20))
                        st.plotly_chart(fig_feat, use_container_width=True)

    # TAB 2: Model Comparison & Benchmarks
    with tabs[1]:
        st.markdown("### 🏆 Comprehensive Model Comparison Dashboard")
        st.markdown(
            "Evaluation performed on held-out test split of the IMDb Movie Reviews dataset (50,000 total records)."
        )

        if comparison_data and "models" in comparison_data:
            comp_rows = []
            for m_key, m_info in comparison_data["models"].items():
                comp_rows.append({
                    "Model Name": m_info["name"],
                    "Feature Extraction": m_info["feature_type"].upper(),
                    "Test Accuracy": f"{m_info['test_accuracy'] * 100:.2f}%",
                    "Test Precision": f"{m_info['test_precision']:.4f}",
                    "Test Recall": f"{m_info['test_recall']:.4f}",
                    "Test F1-Score": f"{m_info['test_f1']:.4f}",
                    "Training Time (s)": f"{m_info['train_time_sec']:.2f}s",
                })
            comp_df = pd.DataFrame(comp_rows)
            st.dataframe(comp_df, use_container_width=True)

            # Interactive Comparison Chart
            plot_df = pd.DataFrame([
                {
                    "Model": m["name"],
                    "Accuracy": m["test_accuracy"] * 100,
                    "F1 Score": m["test_f1"] * 100,
                    "Precision": m["test_precision"] * 100,
                    "Recall": m["test_recall"] * 100,
                }
                for m in comparison_data["models"].values()
            ])

            fig_comp = px.bar(
                plot_df,
                x="Model",
                y=["Accuracy", "F1 Score", "Precision", "Recall"],
                barmode="group",
                title="Performance Metrics Comparison Across Models (%)",
                template="plotly_dark",
            )
            fig_comp.update_layout(height=380, yaxis_range=[75, 100])
            st.plotly_chart(fig_comp, use_container_width=True)

            # Confusion Matrix Visualization
            st.markdown("### 🧩 Confusion Matrix of Best Model")
            best_key = comparison_data.get("best_model_key")
            if best_key and best_key in comparison_data["models"]:
                cm = comparison_data["models"][best_key]["test_confusion_matrix"]
                cm_df = pd.DataFrame(cm, index=["True Negative", "True Positive"], columns=["Pred Negative", "Pred Positive"])
                fig_cm = px.imshow(
                    cm_df,
                    text_auto=True,
                    color_continuous_scale="Blues",
                    title=f"Confusion Matrix: {comparison_data['best_model_name']}",
                    template="plotly_dark",
                )
                fig_cm.update_layout(height=320)
                st.plotly_chart(fig_cm, use_container_width=True)
        else:
            st.info("Comparison data not available. Run `sentiment_analyzer/train.py` to generate benchmarks.")

    # TAB 3: Pipeline Inspection
    with tabs[2]:
        st.markdown("### 🔬 Step-by-Step NLP Pipeline Inspection")
        sample_input = st.text_input(
            "Enter sample text to inspect transformation stages:",
            value="The movie wasn't bad, but the actors couldn't rescue the poor script!",
        )

        if sample_input:
            preprocessor = TextPreprocessor()
            step1 = sample_input.lower()
            step2 = preprocessor.do_normalize and sample_input  # normalized
            from sentiment_analyzer.preprocess import normalize_text, tokenize_text, remove_stopwords, lemmatize_tokens
            norm = normalize_text(sample_input)
            tokens = tokenize_text(norm)
            stops_removed = remove_stopwords(tokens, preserve_negations=True)
            lemmas = lemmatize_tokens(stops_removed)

            st.markdown(
                f"""
                1. **Original Raw Text:** `{sample_input}`
                2. **Normalized & Lowercased (HTML stripped, punctuation cleaned):** `{norm}`
                3. **Tokenized Word List ({len(tokens)} tokens):** `{tokens}`
                4. **Stop-words Removed (Negations preserved):** `{stops_removed}`
                5. **WordNet Lemmatization:** `{lemmas}`
                6. **Final Model Input String:** `{" ".join(lemmas)}`
                """
            )

    # TAB 4: History
    with tabs[3]:
        st.markdown("### 📜 Session Prediction History")
        if st.session_state.sentiment_history:
            h_df = pd.DataFrame(st.session_state.sentiment_history)
            st.dataframe(h_df, use_container_width=True)
            if st.button("Clear History"):
                st.session_state.sentiment_history = []
                st.rerun()
        else:
            st.info("No predictions recorded in this session yet.")


if __name__ == "__main__":
    st.set_page_config(page_title="Sentiment Analyzer", page_icon="🎭", layout="wide")
    render_sentiment_page()
