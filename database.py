"""Temporary demo records scoped to the active Streamlit session."""
import pandas as pd
import streamlit as st

def get_profile():
    return st.session_state.get('demo_profile')

def save_profile(profile):
    st.session_state.demo_profile = profile.copy()

def get_readings():
    records = st.session_state.get('demo_rows', {})
    return pd.DataFrame([records[key] for key in sorted(records)])

def add_reading(row):
    st.session_state.setdefault('demo_rows', {})[str(row['date'])] = row.copy()

def delete_reading(day):
    st.session_state.demo_rows.pop(str(day), None)

def label():
    return 'Temporary demo session'
