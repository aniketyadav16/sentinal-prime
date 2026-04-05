import pandas as pd
import numpy as np
import json
import warnings
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error

warnings.filterwarnings('ignore')

df = pd.read_csv('/Users/aniketyadav/Downloads/synthetic_dataset.csv')
df.columns = ['DateTime','WindSpeed','Sunshine','AirPressure','Radiation',
              'AirTemperature','RelativeAirHumidity','SystemProduction']

df['DateTime'] = pd.to_datetime(df['DateTime'], format='%d.%m.%Y-%H:%M')
df['Month']     = df['DateTime'].dt.month
df['Hour']      = df['DateTime'].dt.hour
df['Date']      = df['DateTime'].dt.date.astype(str)

PANEL_AREA = 1.65
N_PANELS   = 35
BASE_EFF   = 0.18
TEMP_COEFF = -0.004
STC_TEMP   = 25.0

df['TempCorrection']  = (1 + TEMP_COEFF * (df['AirTemperature'] - STC_TEMP)).clip(0.7, 1.15)
df['IdealProduction'] = (df['Radiation'].clip(lower=0) * PANEL_AREA * N_PANELS * BASE_EFF * df['TempCorrection']).round(2)
df['EnergyLoss']      = (df['IdealProduction'] - df['SystemProduction']).clip(lower=0).round(2)
df['InverterEfficiency'] = np.where(
    df['IdealProduction'] > 0,
    (df['SystemProduction'] / df['IdealProduction']).clip(0, 1),
    0
)

features = ['WindSpeed','Sunshine','AirPressure','Radiation',
            'AirTemperature','RelativeAirHumidity','Month','Hour']

df_ml = df[df['SystemProduction'] > 0].copy()
X = df_ml[features].values
y = df_ml['SystemProduction'].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = GradientBoostingRegressor(
    n_estimators=150,
    max_depth=5,
    learning_rate=0.1,
    random_state=42
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
r2   = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

feature_importances = {f: round(float(v), 4) for f, v in zip(features, model.feature_importances_)}

monthly = df.groupby('Month').agg(
    ActualProduction  = ('SystemProduction', 'sum'),
    IdealProduction   = ('IdealProduction',  'sum'),
    EnergyLoss        = ('EnergyLoss',        'sum'),
    AvgRadiation      = ('Radiation',         'mean'),
    AvgTemperature    = ('AirTemperature',    'mean'),
    AvgEfficiency     = ('InverterEfficiency','mean')
).reset_index()

month_map = {1:'Jan',2:'Feb',3:'Mar',4:'Apr',5:'May',6:'Jun',
             7:'Jul',8:'Aug',9:'Sep',10:'Oct',11:'Nov',12:'Dec'}
monthly['Month'] = monthly['Month'].map(month_map)

monthly[['ActualProduction','IdealProduction','EnergyLoss']] /= 1000
monthly['AvgEfficiency'] *= 100
monthly = monthly.round(2)

hourly = df.groupby('Hour').agg(
    ActualProduction  = ('SystemProduction', 'mean'),
    IdealProduction   = ('IdealProduction',  'mean'),
    EnergyLoss        = ('EnergyLoss',        'mean'),
    AvgRadiation      = ('Radiation',         'mean'),
    AvgEfficiency     = ('InverterEfficiency','mean')
).reset_index()
hourly['AvgEfficiency'] *= 100
hourly = hourly.round(2)

daily = df.groupby('Date').agg(
    ActualProduction  = ('SystemProduction', 'sum'),
    IdealProduction   = ('IdealProduction',  'sum'),
    EnergyLoss        = ('EnergyLoss',        'sum'),
    AvgRadiation      = ('Radiation',         'mean'),
    AvgTemperature    = ('AirTemperature',    'mean'),
    AvgEfficiency     = ('InverterEfficiency','mean')
).reset_index()
daily[['ActualProduction','IdealProduction','EnergyLoss']] /= 1000
daily['AvgEfficiency'] *= 100
daily = daily.round(2)

scatter_df = df[(df['SystemProduction'] > 0) | (df['Radiation'] > 50)].sample(600, random_state=42)
scatter = scatter_df[['Radiation','SystemProduction','IdealProduction','AirTemperature','Hour']].round(2).to_dict(orient='records')

total_actual = df['SystemProduction'].sum()
total_ideal  = df['IdealProduction'].sum()
total_loss   = df['EnergyLoss'].sum()
avg_eff      = df[df['IdealProduction'] > 0]['InverterEfficiency'].mean()

summary = {
    'totalActual_kWh':   round(total_actual / 1000, 1),
    'totalIdeal_kWh':    round(total_ideal  / 1000, 1),
    'totalLoss_kWh':     round(total_loss   / 1000, 1),
    'avgEfficiency_pct': round(avg_eff * 100, 2),
    'r2Score':           round(r2, 4),
    'rmse_Wh':           round(rmse, 2),
    'lossPercent':       round(total_loss / total_ideal * 100, 2) if total_ideal > 0 else 0,
    'featureImportances': feature_importances
}

output = {
    'summary': summary,
    'monthly': monthly.to_dict(orient='records'),
    'hourly':  hourly.to_dict(orient='records'),
    'daily':   daily.to_dict(orient='records'),
    'scatter': scatter
}

with open('solar_data.json', 'w') as f:
    json.dump(output, f, indent=2)

print(json.dumps(summary, indent=2))
print(f"\nMonthly rows : {len(monthly)}")
print(f"Hourly rows  : {len(hourly)}")
print(f"Daily rows   : {len(daily)}")
print(f"Scatter pts  : {len(scatter)}")
print("\nsolar_data.json written.")