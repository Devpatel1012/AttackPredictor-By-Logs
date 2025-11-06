# attack_predictor.py

import pandas as pd
import pickle
import numpy as np
from scipy.stats import entropy
from user_agents import parse
import ipaddress
import re
import json

class AttackPredictor:
    def __init__(self, model_path, scaler_path):
        # UPDATE: Load both the model and the scaler
        with open(model_path, 'rb') as f:
            self.model = pickle.load(f)
        with open(scaler_path, 'rb') as f:
            self.scaler = pickle.load(f)

    def preprocess_log_file(self, log_file_path):
        """
        Reads and parses the JSON-array log file, ensuring correct data types.
        """
        try:
            column_names = [
                'col1_unknown', 'col2_unknown', 'timestamp', 'ip_address',
                'port', 'user_agent', 'language', 'referrer_ip_or_other'
            ]
            
            data = []
            with open(log_file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    try:
                        cleaned_line = line.strip()
                        if cleaned_line:
                            data.append(json.loads(cleaned_line))
                    except json.JSONDecodeError:
                        print(f"Skipping malformed line: {line.strip()}")

            df = pd.DataFrame(data, columns=column_names)

            # --- Replicate data cleaning from training script ---
            df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
            df['port'] = pd.to_numeric(df['port'], errors='coerce')

            return df

        except Exception as e:
            print(f"Error during file preprocessing: {e}")
            return None

    def feature_engineering(self, df):
        """
        Creates features that exactly match the training script.
        """
        if df is None:
            return None

        # --- All features from your training script ---
        df['ip_request_count'] = df['ip_address'].map(df['ip_address'].value_counts())
        df.sort_values(by=['ip_address', 'timestamp'], inplace=True)
        df['time_diff'] = df.groupby('ip_address')['timestamp'].diff().dt.total_seconds().fillna(0)
        df['status_code_freq'] = df['col1_unknown'].map(df['col1_unknown'].value_counts())
        
        def is_bot(ua):
            try:
                return int(parse(str(ua)).is_bot)
            except:
                return 0
        df['is_bot'] = df['user_agent'].apply(is_bot)

        def calculate_entropy(url):
            if not isinstance(url, str): return 0
            return entropy([ord(c) for c in url], base=2)
        df['url_entropy'] = df['referrer_ip_or_other'].apply(calculate_entropy)

        df['ip_reputation'] = 0.5 # Placeholder like in training

        def calculate_ip_entropy(ip):
            if isinstance(ip, str) and re.match(r'^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}$', ip):
                return entropy([int(i) for i in ip.split('.')], base=2)
            return 0
        df['ip_entropy'] = df['ip_address'].apply(calculate_ip_entropy)

        def ipv4_to_numeric(ip):
            try:
                return int(ipaddress.IPv4Address(ip))
            except:
                return None
        df['ip_address_numeric'] = df['ip_address'].apply(ipv4_to_numeric)

        # --- Select final columns for the model ---
        numerical_cols = [
            'port', 'ip_address_numeric', 'ip_request_count', 'time_diff', 
            'status_code_freq', 'is_bot', 'url_entropy', 'ip_reputation', 'ip_entropy'
        ]
        
        X = df[numerical_cols].fillna(0)

        return X

    def run_pipeline(self, file_path):
        """
        UPDATED: This pipeline now scales the data before prediction.
        """
        df = self.preprocess_log_file(file_path)
        if df is None:
            return None
        
        original_df = df.copy() 
        X_features = self.feature_engineering(df)
        
        if X_features is None:
            return None
        
        # --- CRITICAL STEP: Scale the features using the loaded scaler ---
        X_scaled = self.scaler.transform(X_features)
        
        # Predict using the scaled data
        predictions = self.model.predict(X_scaled)
        original_df['predicted_label'] = predictions
        
        return original_df