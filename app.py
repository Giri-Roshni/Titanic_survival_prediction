import streamlit as st
import joblib
import pandas as pd


model = joblib.load('titanic_survival_model.pkl')


st.title("Titanic Survival Predictor")
st.write("Would you have survived the Titanic sinking? Fill in your details to find out!")

# Create input widgets
pclass = st.selectbox("Passenger Class", [1, 2, 3])
sex = st.selectbox("Sex", ['female', 'male'])
age = st.slider("Age", 0, 100, 25)
fare = st.slider("Fare (£)", 0, 100, 20)
embarked = st.selectbox("Port of Embarkation", ['C', 'Q', 'S'])
family_size = st.slider("Family Size (Including Yourself)", 1, 11, 1)


is_alone = 1 if family_size == 1 else 0

title = st.selectbox("Title", ['Mr', 'Miss', 'Mrs', 'Master', 'Rare'])

input_data = pd.DataFrame({
    'Pclass': [pclass],
    'Sex': [1 if sex == 'male' else 0], # Map to 0/1
    'Age': [age],
    'Fare': [fare],
    'FamilySize': [family_size],
    'IsAlone': [is_alone],
    'Has_Cabin': [0], # You hardcoded this to 0 in your app. Must match training logic.
    'Emb_C': [1 if embarked == 'C' else 0],
    'Emb_Q': [1 if embarked == 'Q' else 0],
    'Emb_S': [1 if embarked == 'S' else 0],
    # One-hot encode the title. Only one of these can be 1.
    'Title_Master': [1 if title == 'Master' else 0],
    'Title_Miss': [1 if title == 'Miss' else 0],
    'Title_Mr': [1 if title == 'Mr' else 0],
    'Title_Mrs': [1 if title == 'Mrs' else 0],
    'Title_Rare': [1 if title == 'Rare' else 0]
})

model_features = model.feature_names_in_

input_data = input_data.reindex(columns=model_features, fill_value=0)

# --- Make Prediction ---
if st.button('Predict Survival'):
    # Now the features should match perfectly
    prediction = model.predict(input_data)
    prediction_proba = model.predict_proba(input_data)

    # Display result
    if prediction[0] == 1:
        st.success(f"You would have survived! (Probability: {prediction_proba[0][1]:.2%})")
    else:
        st.error(f"You would not have survived. (Probability: {prediction_proba[0][0]:.2%})")

# --- For Debugging: Display the input data frame ---
with st.expander("Show raw input data for debugging"):
    st.write("Input DataFrame (aligned to model's features):")
    st.dataframe(input_data)
    st.write("Model's expected features:", model_features)