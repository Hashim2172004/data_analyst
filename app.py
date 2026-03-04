import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import os
from dotenv import load_dotenv


# Load environment variables from .env file
load_dotenv()



def main():
    st.set_page_config(page_title="AI Data Analyst", page_icon="🤖", layout="wide")
    st.title("🤖 AI Data Analyst for CSV Files")
    st.markdown("Upload a CSV file, explore its properties, clean the data, and get AI-powered insights.")

    uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])

    if uploaded_file is not None:
        try:
            # Initialize session state for the dataframe if it doesn't exist to retain modifications
            if 'original_df' not in st.session_state or st.session_state.get('uploaded_filename') != uploaded_file.name:
                df = pd.read_csv(uploaded_file)
                st.session_state['original_df'] = df
                st.session_state['df'] = df.copy()
                st.session_state['uploaded_filename'] = uploaded_file.name
                st.session_state['is_cleaned'] = False
            
            df = st.session_state['df']
            
            # --- 1. Data Overview ---
            st.header("1. Data Overview")
            
            st.subheader("Dataset Preview")
            st.dataframe(df.head())
            
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Rows", df.shape[0])
            col2.metric("Columns", df.shape[1])
            col3.metric("Missing Values", df.isna().sum().sum())
            col4.metric("Duplicates", df.duplicated().sum())
            
            row1_col1, row1_col2 = st.columns(2)
            
            with row1_col1:
                st.subheader("Column Information")
                col_info = pd.DataFrame({
                    "Column": df.columns,
                    "Data Type": df.dtypes.astype(str),
                    "Missing Values": df.isnull().sum(),
                    "Missing %": (df.isnull().sum() / len(df) * 100).round(2)
                }).reset_index(drop=True)
                st.dataframe(col_info, use_container_width=True)
            
            with row1_col2:
                st.subheader("Missing Values Heatmap")
                if df.isna().sum().sum() > 0:
                    fig, ax = plt.subplots(figsize=(6, 4))
                    sns.heatmap(df.isnull(), yticklabels=False, cbar=False, cmap='viridis', ax=ax)
                    plt.tight_layout()
                    st.pyplot(fig)
                else:
                    st.success("No missing values found!")

            # --- 2. Data Cleaning ---
            st.header("2. Data Cleaning")
            
            if not st.session_state['is_cleaned']:
                if st.button("Clean Data (Drop Duplicates & Fill Numeric NAs with Median)", type="primary"):
                    with st.spinner("Cleaning data..."):
                        # Drop duplicates
                        initial_rows = df.shape[0]
                        df = df.drop_duplicates()
                        dropped_duplicates = initial_rows - df.shape[0]
                        
                        # Fill numeric NAs with median
                        numeric_cols = df.select_dtypes(include=[np.number]).columns
                        df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
                        
                        st.session_state['df'] = df
                        st.session_state['is_cleaned'] = True
                        
                        st.success(f"Data cleaned successfully! Dropped {dropped_duplicates} duplicate rows and filled missing values in numeric columns with column medians.")
                        st.rerun()
            else:
                st.success("Data has been cleaned!")
                if st.button("Reset to Original Data"):
                    st.session_state['df'] = st.session_state['original_df'].copy()
                    st.session_state['is_cleaned'] = False
                    st.rerun()

            # --- 3. Statistical Summary & Correlation ---
            st.header("3. Statistical Summary & Correlation")
            
            st.subheader("Statistical Summary (Numeric)")
            st.dataframe(df.describe())
            
            st.subheader("Correlation Matrix")
            numeric_df = df.select_dtypes(include=[np.number])
            if not numeric_df.empty and numeric_df.shape[1] > 1:
                fig, ax = plt.subplots(figsize=(10, 8))
                corr_matrix = numeric_df.corr()
                sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5, ax=ax)
                plt.tight_layout()
                st.pyplot(fig)
            else:
                st.info("Not enough numeric columns to generate a correlation matrix.")
                


        except Exception as e:
            st.error(f"An error occurred while processing the file: {str(e)}")

if __name__ == "__main__":
    main()
