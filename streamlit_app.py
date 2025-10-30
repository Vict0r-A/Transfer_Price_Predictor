import os
import joblib
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
#title of the page
st.set_page_config(page_title="Footballer Transfer Price Predictor", layout="wide")
st.title("Footballer Transfer Price Predictor")
st.caption("Predict a player's transfer price using your trained XGBoost model (in Euros (€)).")


def load_model_and_metadata():
    status = {"model_loaded": False, "features_loaded": False}

    model = None
    feature_columns = None
    
#attempt to load the model
    try:
        if os.path.exists("xgb_tuned_model.pkl"):
            model = joblib.load("xgb_tuned_model.pkl")
            status["model_loaded"] = True
        elif os.path.exists("xgb_final_model.pkl"):
            model = joblib.load("xgb_final_model.pkl")
            status["model_loaded"] = True
    except Exception as e:
        st.error(f"Couldn't load model: {e}")
#attempt to load the feature names
    try:
        if os.path.exists("feature_names.pkl"):
            feature_columns = joblib.load("feature_names.pkl")
            status["features_loaded"] = True
    except Exception as e:
        st.error(f"Couldn't load feature names: {e}")

    return model, feature_columns, status

model, feature_columns, load_status = load_model_and_metadata()

#create a sidebar
with st.sidebar:
    st.header("Model Files")
    st.write(
        f"Model: {'Ready' if load_status['model_loaded'] else 'Missing'}  |  "
        f"Features: {'Ready' if load_status['features_loaded'] else 'Missing'}")

    if not (load_status["model_loaded"] and load_status["features_loaded"]):
        st.info(
            "To use this app, you need to export your trained model and related files from your notebook.\n\n"
            "You can do this after training your model:\n"
            "```python\n"
            "import joblib\n"
            "joblib.dump(best_model, 'xgb_tuned_model.pkl')\n"
            "joblib.dump(list(X_train.columns), 'feature_names.pkl')\n"
            "Save these files in the same folder as this app, then refresh the page."
        )


    prediction_mode = st.radio("Prediction mode", ["Single Player", "Multiple Players"], horizontal=True)
    


def prepare_input_data(data, expected_features):
    output = pd.DataFrame(index=data.index)
    for feature in expected_features:
        if feature in data.columns:
            output[feature] = data[feature]
        else:
            output[feature] = 0

    if output.isna().any().any():
        output = output.fillna(0)
    return output[expected_features]

#format the currency, use commas for thousands, 0 decimal places
def format_currency(value):
 
    return f"€{value:,.0f}" 


#error messages
if not load_status["model_loaded"]:
    st.error("Model file not found.")
    st.stop()
if not load_status["features_loaded"]:
    st.error("Feature names file not found.")
    st.stop()

#single player input test data for the model to predict
if prediction_mode == "Single Player":
    st.subheader("Single Player Prediction")
    st.write("Fill the row below with test data, then click 'Predict'.")

    row_data = {}
    for feature in feature_columns:
        row_data[feature] = 0.0


    base_df = pd.DataFrame([row_data])

    edited_data = st.data_editor(
        base_df,
        use_container_width=True,
        num_rows="fixed",
        key="single_editor",
        hide_index=True,
    )

    left_column, right_column = st.columns([1, 3])
    #design of the left and right columns
    with left_column:
        if st.button("Predict", type="primary"):
            input_data = prepare_input_data(edited_data, feature_columns)
            try:
                prediction = model.predict(input_data)[0]
                st.success(f"Predicted current_value: {format_currency(float(prediction))}")
            except Exception as e:
                st.error(f"Prediction failed: {e}")

    with right_column:
        if hasattr(model, "feature_importances_"):
            show_importance = st.checkbox("Show the most important model predicting features", value=False)
            if show_importance:
                importance_values = pd.Series(model.feature_importances_, index=feature_columns)
                num_features = st.slider(
                    "How many to display",
                    min_value=1,
                    max_value=len(importance_values),
                    value=len(importance_values),
                )
                top_features = importance_values.sort_values(ascending=False).head(num_features)
                fig, ax = plt.subplots()
                top_features[::-1].plot(kind="barh", ax=ax)
                ax.set_xlabel("Importance")
                ax.set_ylabel("Feature")
                ax.set_title("Most Important Features that Influence Model Prediction")
                st.pyplot(fig)
        else:
            st.caption("Model doesn't expose feature_importances_.")

#if the user wants to input multiple players perform this:
if prediction_mode == "Multiple Players":
    st.subheader("Upload Test data from CSV")
    st.write("Upload a CSV containing the same feature columns used to train the model.")

    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        df["current_value"] = df["current_value"].apply(lambda x: f"€{x:,.0f}")

        st.write("Sample 20 rows:")
        st.dataframe(df.sample(20), use_container_width=True)

        test_data = prepare_input_data(df, feature_columns)
        try:
            predictions = model.predict(test_data)
            results = df.copy()
            
            results["predicted_current_value"] = predictions

            preview_of_results = results.sample(50).copy()
            preview_of_results["formatted_predicted_value"] = preview_of_results["predicted_current_value"].apply(lambda x: format_currency(float(x)))
            st.write("Sample 50 Predictions:")
            st.dataframe(preview_of_results, use_container_width=True)

            csv_bytes = results.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Predictions CSV",
                data=csv_bytes,
                file_name="predictions.csv",
                mime="text/csv",
            )
        except Exception as e:
            st.error(f"Prediction failed: {e}")
#footer
st.divider()
st.caption(
    "If your original features are raw (for example: age, minutes, goals) and you processed or encoded them in your notebook, "
    "ensure that the uploaded CSV matches the processed feature columns saved in feature_names.pkl."
)
