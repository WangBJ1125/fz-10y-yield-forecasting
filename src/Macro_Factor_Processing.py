import pandas as pd
import numpy as np

from scipy.stats import spearmanr
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

class Macro_Factor_engineering:
    def __init__(self, Macro_Data_Raw, Bond_Yield):
        self.Macro_Data_Raw = Macro_Data_Raw.copy()
        self.Bond_Yield = Bond_Yield.copy()
        
        self.common_idx = self.Macro_Data_Raw.index.intersection(self.Bond_Yield.index)
        self.Bond_Yield = self.Bond_Yield.loc[self.common_idx]
        self.Macro_Data_Raw = self.Macro_Data_Raw.loc[self.common_idx]
    
    def enhance_features(self, features=None, horizon=1) -> pd.DataFrame:
        if features is None:
            features = [col for col in self.Macro_Data_Raw.columns if str(col).startswith('Feature_')]
        
        new_features = {}
        
        def _calc_last_quantile(window):
            return (window <= window[-1]).sum() / len(window)

        for feat in tqdm(features, desc="Feature Engineering"):
            series = self.Macro_Data_Raw[feat]
            
            if horizon >= 6:
                new_features[f'{feat}_diff_12'] = series.diff(12)
                mean = series.rolling(window=12).mean()
                std = series.rolling(window=12).std()
                new_features[f'{feat}_zscore_12m'] = (series - mean) / (std + 1e-10)
                new_features[f'{feat}_quantile_12m'] = series.rolling(window=12).apply(_calc_last_quantile, raw=True)
                new_features[f'{feat}_ema_12m'] = series.ewm(span=12, adjust=False).mean()
            else:
                new_features[f'{feat}_diff_1'] = series.diff()
                mean_6 = series.rolling(window=6).mean()
                std_6 = series.rolling(window=6).std()
                new_features[f'{feat}_zscore_6m'] = (series - mean_6) / (std_6 + 1e-10)
                new_features[f'{feat}_quantile_6m'] = series.rolling(window=6).apply(_calc_last_quantile, raw=True)
                new_features[f'{feat}_ema_3m'] = series.ewm(span=3, adjust=False).mean()

        new_features_df = pd.DataFrame(new_features, index=self.Macro_Data_Raw.index)
        enhanced_df = pd.concat([self.Macro_Data_Raw, new_features_df], axis=1)
        
        return enhanced_df
    
    def hierarchical_clustering(self, factor_df, corr_threshold=0.4):
        corr_matrix = factor_df.corr(method='pearson')
        dist_matrix = 1 - corr_matrix.abs()
        dist_matrix_clipped = np.clip(dist_matrix, 0, 2) 
        condensed_dist = squareform(dist_matrix_clipped)
        
        Z = linkage(condensed_dist, method='complete')
        
        distance_threshold = 1 - corr_threshold
        clusters = fcluster(Z, distance_threshold, criterion='distance')
        
        cluster_series = pd.Series(clusters, index=corr_matrix.columns)
        num_clusters = cluster_series.nunique()
        
        print(f"|r| > {corr_threshold}: {num_clusters} Clusters")

        return cluster_series

    def select_best_factors_by_ic(self, factor_df, cluster_series, ic_window=60, horizon=1):
        target = self.Bond_Yield.squeeze().shift(-horizon) - self.Bond_Yield.squeeze()
        
        ic_mean_list = []
        icir_list = []
        valid_features = []
        
        aligned_data = factor_df.copy()
        aligned_data['TARGET'] = target
        
        for col in tqdm(factor_df.columns, desc="Rolling IC Computation"):
            temp = aligned_data[[col, 'TARGET']].dropna()
            
            if len(temp) < ic_window:
                ic_mean_list.append(np.nan)
                icir_list.append(np.nan)
                valid_features.append(col)
                continue
                
            ics = []
            for i in range(ic_window, len(temp) + 1):
                window_data = temp.iloc[i-ic_window:i]
                ic, _ = spearmanr(window_data[col], window_data['TARGET'])
                ics.append(ic)
                
            ics = np.array(ics)
            ics = ics[~np.isnan(ics)]
            
            if len(ics) > 0:
                mean_ic = np.mean(ics)
                std_ic = np.std(ics)
                icir = mean_ic / std_ic if std_ic != 0 else 0
            else:
                mean_ic, icir = np.nan, np.nan
                
            ic_mean_list.append(mean_ic)
            icir_list.append(icir)
            valid_features.append(col)

        ic_metrics = pd.DataFrame({'IC_Mean': ic_mean_list, 'ICIR': icir_list}, index=valid_features)
        ic_metrics = ic_metrics.dropna()
        selected_factors = []

        for cluster_id, factors_in_cluster in cluster_series.groupby(cluster_series):
            best_factor = None
            max_abs_icir = -1
            
            for f in factors_in_cluster.index:
                if f not in ic_metrics.index:
                    continue
                    
                abs_ic_mean = abs(ic_metrics.loc[f, 'IC_Mean'])
                abs_icir = abs(ic_metrics.loc[f, 'ICIR'])
                
                if abs_ic_mean > 0.05:
                    if abs_icir > max_abs_icir:
                        max_abs_icir = abs_icir
                        best_factor = f
            
            if best_factor is not None:
                selected_factors.append(best_factor)
                
        print(f"Selected features: {len(selected_factors)}")
        
        if not selected_factors:
            return pd.DataFrame(), pd.DataFrame()
        
        final_factor_metrics = ic_metrics.loc[selected_factors].copy()
        final_factor_metrics['Cluster_ID'] = cluster_series.loc[selected_factors]
        final_factor_metrics = final_factor_metrics.sort_values(by='ICIR', key=abs, ascending=False)
        
        return factor_df[selected_factors], final_factor_metrics
    
    def generate_factor(self, horizon=1, corr_threshold=0.6, ic_window=60):
        df = self.enhance_features(horizon=horizon).dropna()
        cluster_series = self.hierarchical_clustering(df, corr_threshold=corr_threshold)
        selected_df, summary_report = self.select_best_factors_by_ic(df, cluster_series, ic_window=ic_window, horizon=horizon)
        
        return selected_df, summary_report