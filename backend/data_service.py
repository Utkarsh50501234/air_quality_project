"""
Data Service: Manages historical air quality data loading, filtering,
and sequence generation for downstream machine learning inference.
"""

import os
import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_PATH = os.path.join(PROJECT_ROOT, "processed_air_quality.csv")


class DataService:
    def __init__(self, data_path: str = DATA_PATH):
        self.data_path = data_path
        self._df: Optional[pd.DataFrame] = None
        self._cities: List[str] = []
        self._load_data()

    def _load_data(self):
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Dataset file not found at {self.data_path}")
        
        # Load processed air quality dataset
        df = pd.read_csv(self.data_path)
        
        # Clean up column names and drop any stray spreadsheet notes
        cols_to_drop = [c for c in ['Unnamed: 14', 'MEDIAN VALUES', 'Unnamed: 16'] if c in df.columns]
        if cols_to_drop:
            df.drop(columns=cols_to_drop, inplace=True)
            
        # Ensure DATE is string formatted YYYY-MM-DD
        df['DATE'] = pd.to_datetime(df['DATE']).dt.strftime('%Y-%m-%d')
        
        # Sort values chronologically
        df.sort_values(by=['City', 'DATE'], inplace=True)
        df.reset_index(drop=True, inplace=True)
        
        self._df = df
        self._cities = sorted(df['City'].unique().tolist())
        print(f"[DataService] Loaded {len(self._df):,} records across {len(self._cities)} cities.")

    @property
    def dataframe(self) -> pd.DataFrame:
        if self._df is None:
            self._load_data()
        return self._df

    @property
    def cities(self) -> List[str]:
        return self._cities

    def get_cities_summary(self) -> List[Dict[str, Any]]:
        """Returns overview metadata for all 26 cities."""
        df = self.dataframe
        summary = []
        for city in self._cities:
            cdf = df[df['City'] == city]
            latest_row = cdf.iloc[-1]
            summary.append({
                "city": city,
                "total_records": int(len(cdf)),
                "min_date": str(cdf['DATE'].min()),
                "max_date": str(cdf['DATE'].max()),
                "latest_date": str(latest_row['DATE']),
                "latest_pm25": float(round(latest_row['PM2.5'], 2)),
                "latest_aqi": int(latest_row['AQI']),
                "latest_bucket": str(latest_row['AQI_Bucket']),
                "season": str(latest_row['SEASON'])
            })
        return summary

    def get_city_history(
        self,
        city: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        limit: int = 1000
    ) -> Dict[str, Any]:
        """
        Retrieves historical air quality metrics for a specified city within an optional date range.
        """
        df = self.dataframe
        cdf = df[df['City'] == city]
        if cdf.empty:
            raise ValueError(f"City '{city}' not found in dataset.")

        if start_date:
            cdf = cdf[cdf['DATE'] >= start_date]
        if end_date:
            cdf = cdf[cdf['DATE'] <= end_date]

        total_matching = len(cdf)
        # If range is very wide, take the latest `limit` points for fast chart rendering
        if len(cdf) > limit:
            cdf = cdf.iloc[-limit:]

        records = []
        for _, row in cdf.iterrows():
            records.append({
                "date": str(row['DATE']),
                "pm25": float(round(row['PM2.5'], 2)),
                "no": float(round(row['NO'], 2)),
                "no2": float(round(row['NO2'], 2)),
                "nox": float(round(row['Nox'], 2)),
                "co": float(round(row['CO'], 2)),
                "so2": float(round(row['SO2'], 2)),
                "o3": float(round(row['O3'], 2)),
                "benzene": float(round(row['BENZENE'], 2)),
                "toluene": float(round(row['TOLUENE'], 2)),
                "aqi": int(row['AQI']),
                "aqi_bucket": str(row['AQI_Bucket']),
                "season": str(row['SEASON'])
            })

        # Summary statistics for the chosen period
        stats = {
            "avg_pm25": float(round(cdf['PM2.5'].mean(), 2)),
            "max_pm25": float(round(cdf['PM2.5'].max(), 2)),
            "min_pm25": float(round(cdf['PM2.5'].min(), 2)),
            "avg_aqi": float(round(cdf['AQI'].mean(), 1)),
            "max_aqi": int(cdf['AQI'].max()),
            "min_aqi": int(cdf['AQI'].min()),
            "dominant_bucket": str(cdf['AQI_Bucket'].mode()[0]) if not cdf.empty else "N/A"
        }

        return {
            "city": city,
            "count": len(records),
            "total_in_range": total_matching,
            "stats": stats,
            "records": records
        }

    def get_recent_sequence(
        self,
        city: str,
        target_date: Optional[str] = None,
        sequence_length: int = 7
    ) -> pd.DataFrame:
        """
        Extracts exactly `sequence_length` consecutive records up to `target_date` for a city.
        """
        df = self.dataframe
        cdf = df[df['City'] == city]
        if cdf.empty:
            raise ValueError(f"City '{city}' not found.")

        if target_date:
            cdf = cdf[cdf['DATE'] <= target_date]

        if len(cdf) < sequence_length:
            raise ValueError(
                f"Insufficient historical data for {city}. Required: {sequence_length} days, available: {len(cdf)}"
            )

        # Return the last `sequence_length` rows
        return cdf.iloc[-sequence_length:].copy()
