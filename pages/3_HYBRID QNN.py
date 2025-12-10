import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris, load_breast_cancer


from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.metrics import classification_report, accuracy_score, roc_curve, auc, RocCurveDisplay


from imblearn.over_sampling import SMOTE

import torch
from torch import Tensor


from Models.model import Net, create_qnn


st.set_page_config(layout="wide")

def load_dataset(path, target_column=None, return_X_y=True, percentage=1.0):
    df = pd.read_csv(path)

    if not (0 < percentage <= 1):
        raise ValueError("Percentage must be a float between 0 (exclusive) and 1 (inclusive).")
    
    df = df.sample(frac=percentage, random_state=42).reset_index(drop=True)

    if return_X_y:
        if target_column is None:
            raise ValueError("You must specify the target_column when return_X_y=True")
        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found in CSV file.")
        
        X = df.drop(columns=[target_column])
        y = df[target_column]
        return X, y, df

    return df

def load_dataset_iris(target_column=None, return_X_y=True, percentage=1.0):
    iris = load_iris()
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df['target'] = iris.target

    if not (0 < percentage <= 1):
        raise ValueError("Percentage must be a float between 0 (exclusive) and 1 (inclusive).")
    
    df = df.sample(frac=percentage, random_state=42).reset_index(drop=True)


    if return_X_y:
        if target_column is None:
            raise ValueError("You must specify the target_column when return_X_y=True")
        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found in CSV file.")
        
        X = df.drop(columns=[target_column])
        y = df[target_column]
        return X, y, df

    return df


def load_dataset_breast_cancer(target_column=None, return_X_y=True, percentage=1.0):
    breast_cancer = load_breast_cancer()
    df = pd.DataFrame(data=breast_cancer.data, columns=breast_cancer.feature_names)
    df['target'] = breast_cancer.target

    if not (0 < percentage <= 1):
        raise ValueError("Percentage must be a float between 0 (exclusive) and 1 (inclusive).")
    
    df = df.sample(frac=percentage, random_state=42).reset_index(drop=True)


    if return_X_y:
        if target_column is None:
            raise ValueError("You must specify the target_column when return_X_y=True")
        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found in CSV file.")
        
        X = df.drop(columns=[target_column])
        y = df[target_column]
        return X, y, df

    return df


def load_dataset_creditcard(path, target_column="Class", return_X_y=True, percentage=1.0):
    df = pd.read_csv(path)

    if not (0 < percentage <= 1):
        raise ValueError("Percentage must be a float between 0 (exclusive) and 1 (inclusive).")

    df = df.sample(frac=percentage, random_state=42).reset_index(drop=True)

    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in dataset.")

    if return_X_y:
        X = df.drop(columns=[target_column]).values
        y = df[target_column].values

        # Zero padding to next power of 2
        num_examples, num_features = X.shape
        n = int(np.ceil(np.log2(num_features)))
        dim = 2 ** n

        if dim > num_features:
            zeros = np.zeros((num_examples, dim - num_features))
            X = np.append(X, zeros, axis=1)

        return pd.DataFrame(X), pd.DataFrame(y), df

    return df

coll1, coll2= st.columns([2, 1])

with coll1:
    # File uploader
    dataset = st.selectbox(
        "Select a dataset",
        ("Diabetes", 
        "Breast Cancer", 
        "Heart Disease Hungary", 
        "Heart Disease Switzerland",
        "Heart Disease Cleveland",
        "Heart Disease Long Beach",
        "Iris",
        "Wine",
        "Credit Card Fraud",
        ),
    )

with coll2:
    percentage = st.number_input("Percentage", min_value=0.1, max_value=1.0, value=0.2)


if dataset :
    col1, col2 = st.columns([3, 1], border=True)
    X, y, df = [], [], None
    qnn = create_qnn()
    with col1:
        if dataset == "Diabetes":
            target_col = "Outcome"
            X, y, df = load_dataset('datasets/diabetes.csv', target_column=target_col, return_X_y=True, percentage=percentage)
            model = Net(input_dim=X.shape[1], output_dim=2, qnn=qnn)
            model.load_state_dict(torch.load("Models\Hybrid QNN\HYBRID_DIABETES.pt"))

        elif dataset == 'Breast Cancer':
            target_col ='target'
            X, y, df = load_dataset_breast_cancer(target_column=target_col, return_X_y=True, percentage=percentage)
            model = Net(input_dim=X.shape[1], output_dim=2, qnn=qnn)
            model.load_state_dict(torch.load("Models\Hybrid QNN\HYBRID_BREAST_CANCER.pt"))


        elif dataset == 'Heart Disease Hungary':
            target_col ='num'
            X, y, df = load_dataset('datasets/Heart Disease Hungary.csv', target_column=target_col, return_X_y=True, percentage=percentage)
            model = Net(input_dim=X.shape[1], output_dim=2, qnn=qnn)
            model.load_state_dict(torch.load("Models\Hybrid QNN\HYBRID_HEART_DISEASE_HUNGARY.pt"))

        elif dataset == 'Heart Disease Switzerland':
            target_col ='num'
            X, y, df = load_dataset('datasets/Heart Disease Switzerland.csv', target_column=target_col, return_X_y=True, percentage=percentage)
            model = Net(input_dim=X.shape[1], output_dim=2, qnn=qnn)
            model.load_state_dict(torch.load("Models\Hybrid QNN\HYBRID_HEART_DISEASE_SWITZERLAND.pt"))


        elif dataset == 'Heart Disease Cleveland':
            target_col ='num'
            X, y, df = load_dataset('datasets/Heart Disease Cleveland.csv', target_column=target_col, return_X_y=True, percentage=percentage)
            model = Net(input_dim=X.shape[1], output_dim=2, qnn=qnn)
            model.load_state_dict(torch.load("Models\Hybrid QNN\HYBRID_CLEVLAND.pt"))

        elif dataset == 'Heart Disease Long Beach':
            target_col ='num'
            X, y, df = load_dataset('datasets/Heart Disease VA Long Beach.csv', target_column=target_col, return_X_y=True, percentage=percentage)
            model = Net(input_dim=X.shape[1], output_dim=2, qnn=qnn)
            model.load_state_dict(torch.load("Models\Hybrid QNN\HYBRID_LA.pt"))

        elif dataset == 'Iris':
            target_col ='target'
            X, y, df = load_dataset_iris(target_column=target_col, return_X_y=True, percentage=percentage)
            model = Net(input_dim=X.shape[1], output_dim=3, qnn=qnn)
            model.load_state_dict(torch.load("Models\Hybrid QNN\HYBRID_IRIS.pt"))

        # elif dataset == 'Wine':
        #     target_col ='num'
        #     X, y, df = load_dataset('datasets/Heart Disease VA Long Beach.csv', target_column=target_col, return_X_y=True, percentage=percentage)
        #     model = Net(input_dim=X.shape[1], output_dim=2, qnn=qnn)
        #     model.load_state_dict(torch.load("Models\Hybrid QNN\HYBRID_WINE.pt"))

        elif dataset == 'Credit Card Fraud':
            target_col ='Class'
            X, y, df = load_dataset_creditcard('datasets/creditcard.csv', target_column=target_col, return_X_y=True, percentage=percentage)
            st.write(X.shape)
            model = Net(input_dim=X.shape[1], output_dim=2, qnn=qnn)
            model.load_state_dict(torch.load("Models\Hybrid QNN\HYBRID_CREDIT_CARD_FRAUD.pt"))

        # Show data summary
        st.subheader("📈 Dataset Preview")
        st.dataframe(df, use_container_width=True)
    with col2:
        st.subheader("🔍 Dataset Info")
        st.write(f"Number of rows: {df.shape[0]}")
        st.write(f"Number of columns: {df.shape[1]}")
        st.write("Columns:", list(df.columns))


    st.subheader("🎯 Class Distribution")
    col1_, col2_ = st.columns([1, 1], border=True)
    class_counts = df[target_col].value_counts()

    # Plot class distribution
    with col1_:
        fig, ax = plt.subplots(figsize=(3, 2))
        sns.barplot(x=class_counts.index.astype(str), y=class_counts.values, ax=ax)
        ax.set_ylabel("Count")
        ax.set_xlabel("Class")
        ax.set_title(f"Class Distribution")
        st.pyplot(fig, use_container_width=False)
    with col2_: 
        st.write("Class distribution:")
        st.write(class_counts)

# --- Preprocessing Section ---
st.subheader("🤖 Prediction")

with st.form("preprocessing_form"):
    apply_minmax = st.checkbox("Apply Min-Max Normalization", value=True)
    apply_pca = st.checkbox("Apply PCA")
    n_components = 4

    apply_smote = st.checkbox("Apply SMOTE (Oversampling)", value=False)
    apply_undersampling = st.checkbox("Apply Undersampling (Downsampling Majority Class)", value=False)

    if apply_pca:
        max_components = min(X.shape[1], X.shape[0])

    submitted = st.form_submit_button("Preprocess and predict")

    if submitted:
        processed_X = X.copy()
        processed_y = y.copy()

        if apply_pca:
            pca = PCA(n_components=n_components)
            processed_X = pd.DataFrame(pca.fit_transform(processed_X), columns=[f"PC{i+1}" for i in range(n_components)])
            st.success(f"✅ PCA applied with {n_components} components.")

        if apply_minmax:
            scaler = MinMaxScaler()
            processed_X = pd.DataFrame(scaler.fit_transform(processed_X), columns=processed_X.columns)
            st.success("✅ Min-Max Normalization applied.")

        if apply_undersampling:
            st.info("Applying undersampling...")
            df_bal = processed_X.copy()
            df_bal[target_col] = processed_y.values

            majority = df_bal[df_bal[target_col] == 0]
            minority = df_bal[df_bal[target_col] == 1]

            num_minority = len(minority)
            sample_majority = majority.sample(int(1 * num_minority), random_state=42)

            balanced_df = pd.concat([minority, sample_majority]).sample(frac=1, random_state=42).reset_index(drop=True)
            processed_y = balanced_df[target_col]
            processed_X = balanced_df.drop(columns=[target_col])

            st.success(f"✅ Undersampling applied. Class distribution:\n{processed_y.value_counts().to_dict()}")

        if apply_smote:
            st.info("Applying SMOTE...")
            sm = SMOTE(random_state=42)
            processed_X, processed_y = sm.fit_resample(processed_X, processed_y)
            st.success(f"✅ SMOTE applied. Class distribution:\n{pd.Series(processed_y).value_counts().to_dict()}")


        st.subheader("🔄 Transformed Data Preview")
        st.dataframe(processed_X, use_container_width=True)

        with st.spinner("Predicting...", show_time=True):
            with torch.no_grad():
                model.eval()
                outputs = model(Tensor(processed_X.values))
                _, y_pred = torch.max(outputs.data, 1)

        # Show prediction result
        st.subheader("🎯 Prediction Result")

        # Classification Report
        report = classification_report(processed_y, y_pred, output_dict=True)
        report_df = pd.DataFrame(report).transpose()
        accuracy = accuracy_score(processed_y, y_pred)
        report_df.loc['accuracy'] = [accuracy, None, None, None]  # Append accuracy manually

        st.subheader("📊 Classification Metrics")
        st.dataframe(report_df.style.format("{:.2f}"))