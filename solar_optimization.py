import pandas as pd
import numpy as np
import json
import joblib
import warnings
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler
from scipy.optimize import minimize, differential_evolution
from dataclasses import dataclass, field
from typing import List, Dict, Tuple
import itertools

warnings.filterwarnings('ignore')


# ─────────────────────────────────────────────
# DATA PIPELINE
# ─────────────────────────────────────────────

def load_and_engineer(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = ['DateTime','WindSpeed','Sunshine','AirPressure','Radiation',
                  'AirTemperature','RelativeAirHumidity','SystemProduction']

    df['DateTime'] = pd.to_datetime(df['DateTime'], format='%d.%m.%Y-%H:%M')
    df['Month']      = df['DateTime'].dt.month
    df['Hour']       = df['DateTime'].dt.hour
    df['DayOfYear']  = df['DateTime'].dt.dayofyear
    df['Date']       = df['DateTime'].dt.date.astype(str)

    df['SinHour']    = np.sin(2 * np.pi * df['Hour'] / 24)
    df['CosHour']    = np.cos(2 * np.pi * df['Hour'] / 24)
    df['SinMonth']   = np.sin(2 * np.pi * df['Month'] / 12)
    df['CosMonth']   = np.cos(2 * np.pi * df['Month'] / 12)

    df['Rad_Temp']   = df['Radiation'].clip(lower=0) * df['AirTemperature']
    df['Rad_Hour']   = df['Radiation'].clip(lower=0) * df['Hour']
    df['Rad_Sq']     = df['Radiation'].clip(lower=0) ** 2
    df['Temp_Sq']    = df['AirTemperature'] ** 2

    df['Rad_Roll3']  = df['Radiation'].rolling(3, min_periods=1).mean()
    df['Rad_Roll6']  = df['Radiation'].rolling(6, min_periods=1).mean()
    df['Prod_Lag1']  = df['SystemProduction'].shift(1).fillna(0)
    df['Prod_Lag2']  = df['SystemProduction'].shift(2).fillna(0)

    PANEL_AREA = 1.65
    N_PANELS   = 35
    BASE_EFF   = 0.18
    TEMP_COEFF = -0.004
    STC_TEMP   = 25.0

    df['TempCorrection']     = (1 + TEMP_COEFF * (df['AirTemperature'] - STC_TEMP)).clip(0.7, 1.15)
    df['IdealProduction']    = (df['Radiation'].clip(lower=0) * PANEL_AREA * N_PANELS * BASE_EFF * df['TempCorrection']).round(2)
    df['EnergyLoss']         = (df['IdealProduction'] - df['SystemProduction']).clip(lower=0).round(2)
    df['InverterEfficiency'] = np.where(
        df['IdealProduction'] > 0,
        (df['SystemProduction'] / df['IdealProduction']).clip(0, 1),
        0
    )
    df['LossRate']           = np.where(
        df['IdealProduction'] > 0,
        df['EnergyLoss'] / df['IdealProduction'],
        0
    )

    return df


# ─────────────────────────────────────────────
# MODEL BENCHMARKING
# ─────────────────────────────────────────────

FEATURE_SET_BASE = [
    'WindSpeed','Sunshine','AirPressure','Radiation',
    'AirTemperature','RelativeAirHumidity','Month','Hour'
]

FEATURE_SET_ENHANCED = FEATURE_SET_BASE + [
    'SinHour','CosHour','SinMonth','CosMonth',
    'Rad_Temp','Rad_Hour','Rad_Sq','Temp_Sq',
    'Rad_Roll3','Rad_Roll6','Prod_Lag1','Prod_Lag2'
]

def benchmark_models(df: pd.DataFrame) -> Dict:
    df_ml = df[df['SystemProduction'] > 0].copy()

    results = {}

    for feat_name, features in [('base', FEATURE_SET_BASE), ('enhanced', FEATURE_SET_ENHANCED)]:
        X = df_ml[features].values
        y = df_ml['SystemProduction'].values
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        candidates = {
            'GradientBoosting': GradientBoostingRegressor(n_estimators=150, max_depth=5, learning_rate=0.1, random_state=42),
            'RandomForest':     RandomForestRegressor(n_estimators=150, max_depth=8, random_state=42, n_jobs=-1),
            'Ridge':            Ridge(alpha=1.0),
        }

        for model_name, model in candidates.items():
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')
            key = f"{model_name}_{feat_name}"
            results[key] = {
                'model':      model,
                'features':   features,
                'r2_test':    round(r2_score(y_test, y_pred), 4),
                'rmse_test':  round(np.sqrt(mean_squared_error(y_test, y_pred)), 2),
                'r2_cv_mean': round(cv_scores.mean(), 4),
                'r2_cv_std':  round(cv_scores.std(), 4),
            }

    return results


def select_best_model(benchmark_results: Dict) -> Tuple:
    best_key = max(benchmark_results, key=lambda k: benchmark_results[k]['r2_test'])
    best     = benchmark_results[best_key]
    return best_key, best['model'], best['features'], best['r2_test'], best['rmse_test']


# ─────────────────────────────────────────────
# HYPERPARAMETER TUNING
# ─────────────────────────────────────────────

def tune_best_model(df: pd.DataFrame, features: List[str]) -> GradientBoostingRegressor:
    df_ml = df[df['SystemProduction'] > 0].copy()
    X = df_ml[features].values
    y = df_ml['SystemProduction'].values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    param_grid = {
        'n_estimators':  [100, 200, 300],
        'max_depth':     [3, 5, 7],
        'learning_rate': [0.05, 0.1, 0.15],
        'subsample':     [0.8, 1.0],
    }

    base = GradientBoostingRegressor(random_state=42)
    grid = GridSearchCV(base, param_grid, cv=5, scoring='r2', n_jobs=-1, verbose=0)
    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_
    y_pred     = best_model.predict(X_test)

    print(f"Best params : {grid.best_params_}")
    print(f"Tuned R²    : {r2_score(y_test, y_pred):.4f}")
    print(f"Tuned RMSE  : {np.sqrt(mean_squared_error(y_test, y_pred)):.2f} Wh")

    return best_model


# ─────────────────────────────────────────────
# MPPT OPTIMIZER
# ─────────────────────────────────────────────

@dataclass
class PanelSpec:
    V_oc:    float = 45.0
    V_mpp:   float = 36.0
    I_sc:    float = 9.5
    I_mpp:   float = 8.8
    P_rated: float = 316.8
    n_panels: int  = 35


@dataclass
class InverterSpec:
    V_dc_min:   float = 200.0
    V_dc_max:   float = 600.0
    efficiency: float = 0.97
    switch_cost: float = 0.002


def panel_iv_curve(V: np.ndarray, radiation: float, temperature: float,
                   spec: PanelSpec) -> np.ndarray:
    G_ref  = 1000.0
    T_ref  = 25.0
    g_norm = radiation / G_ref
    dT     = temperature - T_ref

    I_sc_adj = spec.I_sc * g_norm * (1 + 0.0004 * dT)
    V_oc_adj = spec.V_oc + 0.006 * dT * np.log(g_norm + 1e-6)
    V_oc_adj = np.clip(V_oc_adj, 10, 55)

    I = I_sc_adj * (1 - np.exp((V - V_oc_adj) / (0.026 * 1.3)))
    I = np.clip(I, 0, I_sc_adj)
    return I * spec.n_panels


def find_true_mpp(radiation: float, temperature: float,
                  spec: PanelSpec, inv_spec: InverterSpec) -> Dict:
    V_range  = np.linspace(inv_spec.V_dc_min, inv_spec.V_dc_max, 1000)
    I_array  = panel_iv_curve(V_range, radiation, temperature, spec)
    P_array  = V_range * I_array

    idx      = np.argmax(P_array)
    V_mpp    = V_range[idx]
    I_mpp    = I_array[idx]
    P_mpp    = P_array[idx]

    return {'V_mpp': round(V_mpp, 3), 'I_mpp': round(I_mpp, 3), 'P_mpp': round(P_mpp, 2)}


def perturb_and_observe(V_prev: float, P_prev: float, V_curr: float,
                         P_curr: float, step: float = 0.5) -> float:
    dP = P_curr - P_prev
    dV = V_curr - V_prev
    if dV == 0:
        return V_curr
    if dP / dV > 0:
        return V_curr + step
    else:
        return V_curr - step


def ml_guided_mppt(sensor_reading: Dict, model, features: List[str],
                   spec: PanelSpec, inv_spec: InverterSpec) -> Dict:
    X = np.array([[sensor_reading[f] for f in features]])
    predicted_power = float(model.predict(X)[0])

    true_mpp = find_true_mpp(
        sensor_reading['Radiation'],
        sensor_reading['AirTemperature'],
        spec, inv_spec
    )

    ratio      = min(predicted_power / (spec.P_rated * spec.n_panels + 1e-6), 1.0)
    V_setpoint = spec.V_oc * spec.n_panels * 0.5 + ratio * (spec.V_mpp * spec.n_panels * 0.5)
    V_setpoint = np.clip(V_setpoint, inv_spec.V_dc_min, inv_spec.V_dc_max)

    return {
        'predicted_power_Wh': round(predicted_power, 2),
        'true_mpp_power_W':   true_mpp['P_mpp'],
        'true_mpp_voltage_V': true_mpp['V_mpp'],
        'ml_setpoint_V':      round(V_setpoint, 3),
        'setpoint_error_V':   round(abs(V_setpoint - true_mpp['V_mpp']), 3),
    }


# ─────────────────────────────────────────────
# CONTROL OBJECTIVE FUNCTION
# ─────────────────────────────────────────────

def inverter_loss_function(params: np.ndarray, radiation: float,
                           temperature: float, spec: PanelSpec,
                           inv_spec: InverterSpec) -> float:
    V_setpoint = params[0]
    V_setpoint = np.clip(V_setpoint, inv_spec.V_dc_min, inv_spec.V_dc_max)

    I = panel_iv_curve(np.array([V_setpoint]), radiation, temperature, spec)[0]
    P_dc     = V_setpoint * I
    P_ac     = P_dc * inv_spec.efficiency
    true_mpp = find_true_mpp(radiation, temperature, spec, inv_spec)
    loss     = true_mpp['P_mpp'] - P_ac

    return loss


def optimize_setpoint(radiation: float, temperature: float,
                       spec: PanelSpec, inv_spec: InverterSpec) -> Dict:
    bounds = [(inv_spec.V_dc_min, inv_spec.V_dc_max)]

    result_de = differential_evolution(
        inverter_loss_function,
        bounds,
        args=(radiation, temperature, spec, inv_spec),
        seed=42,
        tol=1e-6,
        maxiter=500
    )

    result_nm = minimize(
        inverter_loss_function,
        x0=[result_de.x[0]],
        args=(radiation, temperature, spec, inv_spec),
        method='Nelder-Mead',
        options={'xatol': 0.01, 'fatol': 0.01}
    )

    V_opt    = float(result_nm.x[0])
    I_opt    = float(panel_iv_curve(np.array([V_opt]), radiation, temperature, spec)[0])
    P_opt    = V_opt * I_opt * inv_spec.efficiency
    true_mpp = find_true_mpp(radiation, temperature, spec, inv_spec)

    return {
        'V_optimal':       round(V_opt, 3),
        'I_optimal':       round(I_opt, 3),
        'P_optimal_W':     round(P_opt, 2),
        'P_mpp_W':         true_mpp['P_mpp'],
        'tracking_pct':    round((P_opt / (true_mpp['P_mpp'] + 1e-6)) * 100, 2),
        'residual_loss_W': round(true_mpp['P_mpp'] - P_opt, 2),
    }


# ─────────────────────────────────────────────
# SIMULATION ENGINE
# ─────────────────────────────────────────────

@dataclass
class SimulationResult:
    hour:                  int
    radiation:             float
    temperature:           float
    actual_production_Wh:  float
    ideal_production_Wh:   float
    ml_predicted_Wh:       float
    optimized_power_W:     float
    po_voltage:            float
    ml_voltage:            float
    opt_voltage:           float
    efficiency_baseline:   float
    efficiency_optimized:  float
    loss_baseline_Wh:      float
    loss_optimized_Wh:     float
    recovery_Wh:           float


def simulate_control_strategies(df: pd.DataFrame, model,
                                  features: List[str],
                                  spec: PanelSpec,
                                  inv_spec: InverterSpec,
                                  n_days: int = 30) -> List[SimulationResult]:
    df_day = df[(df['SystemProduction'] > 0) | (df['Radiation'] > 50)].copy()
    df_day = df_day.head(n_days * 24)

    results = []
    V_po   = spec.V_mpp * spec.n_panels * 0.8
    P_po   = 0.0

    for _, row in df_day.iterrows():
        if row['Radiation'] <= 0:
            continue

        sensor = {f: row[f] for f in features}

        true_mpp   = find_true_mpp(row['Radiation'], row['AirTemperature'], spec, inv_spec)
        opt_result = optimize_setpoint(row['Radiation'], row['AirTemperature'], spec, inv_spec)
        ml_result  = ml_guided_mppt(sensor, model, features, spec, inv_spec)

        I_po     = float(panel_iv_curve(np.array([V_po]), row['Radiation'], row['AirTemperature'], spec)[0])
        P_po_now = V_po * I_po
        V_po     = perturb_and_observe(V_po, P_po, V_po, P_po_now, step=0.5)
        V_po     = np.clip(V_po, inv_spec.V_dc_min, inv_spec.V_dc_max)
        P_po     = P_po_now

        eff_baseline  = P_po_now / (true_mpp['P_mpp'] + 1e-6)
        eff_optimized = opt_result['P_optimal_W'] / (true_mpp['P_mpp'] + 1e-6)

        results.append(SimulationResult(
            hour                 = int(row['Hour']),
            radiation            = row['Radiation'],
            temperature          = row['AirTemperature'],
            actual_production_Wh = row['SystemProduction'],
            ideal_production_Wh  = row['IdealProduction'],
            ml_predicted_Wh      = ml_result['predicted_power_Wh'],
            optimized_power_W    = opt_result['P_optimal_W'],
            po_voltage           = round(V_po, 3),
            ml_voltage           = ml_result['ml_setpoint_V'],
            opt_voltage          = opt_result['V_optimal'],
            efficiency_baseline  = round(eff_baseline, 4),
            efficiency_optimized = round(eff_optimized, 4),
            loss_baseline_Wh     = round(true_mpp['P_mpp'] - P_po_now, 2),
            loss_optimized_Wh    = round(opt_result['residual_loss_W'], 2),
            recovery_Wh          = round((true_mpp['P_mpp'] - P_po_now) - opt_result['residual_loss_W'], 2),
        ))

    return results


# ─────────────────────────────────────────────
# LOSS DECOMPOSITION
# ─────────────────────────────────────────────

def decompose_losses(df: pd.DataFrame) -> Dict:
    df_active = df[df['IdealProduction'] > 0].copy()

    thermal_loss  = df_active[df_active['AirTemperature'] > 25]['EnergyLoss'].sum()
    morning_loss  = df_active[df_active['Hour'].between(6, 10)]['EnergyLoss'].sum()
    evening_loss  = df_active[df_active['Hour'].between(15, 19)]['EnergyLoss'].sum()
    peak_loss     = df_active[df_active['Hour'].between(11, 14)]['EnergyLoss'].sum()
    humid_loss    = df_active[df_active['RelativeAirHumidity'] > 70]['EnergyLoss'].sum()
    low_rad_loss  = df_active[df_active['Radiation'].between(0, 200)]['EnergyLoss'].sum()
    high_rad_loss = df_active[df_active['Radiation'] > 200]['EnergyLoss'].sum()
    total_loss    = df_active['EnergyLoss'].sum()

    return {
        'total_loss_Wh':          round(total_loss, 2),
        'thermal_derating_Wh':    round(thermal_loss, 2),
        'morning_rampup_Wh':      round(morning_loss, 2),
        'peak_hours_Wh':          round(peak_loss, 2),
        'evening_rampdown_Wh':    round(evening_loss, 2),
        'high_humidity_Wh':       round(humid_loss, 2),
        'low_radiation_Wh':       round(low_rad_loss, 2),
        'high_radiation_Wh':      round(high_rad_loss, 2),
        'morning_rampup_pct':     round(morning_loss / total_loss * 100, 2),
        'peak_hours_pct':         round(peak_loss / total_loss * 100, 2),
        'thermal_pct':            round(thermal_loss / total_loss * 100, 2),
    }


# ─────────────────────────────────────────────
# RECOVERY ESTIMATOR
# ─────────────────────────────────────────────

def estimate_recovery_potential(df: pd.DataFrame,
                                 sim_results: List[SimulationResult]) -> Dict:
    total_actual  = df['SystemProduction'].sum()
    total_ideal   = df['IdealProduction'].sum()
    total_loss    = df['EnergyLoss'].sum()

    total_recovery  = sum(max(r.recovery_Wh, 0) for r in sim_results)
    sim_hours       = len(sim_results)
    annual_factor   = 8760 / max(sim_hours, 1)
    annual_recovery = total_recovery * annual_factor

    baseline_eff    = np.mean([r.efficiency_baseline for r in sim_results])
    optimized_eff   = np.mean([r.efficiency_optimized for r in sim_results])

    electricity_price_per_kWh = 0.12
    annual_saving_usd = (annual_recovery / 1000) * electricity_price_per_kWh

    return {
        'current_capture_rate_pct':   round(total_actual / total_ideal * 100, 2),
        'sim_baseline_efficiency_pct':round(baseline_eff * 100, 2),
        'sim_optimized_efficiency_pct':round(optimized_eff * 100, 2),
        'efficiency_gain_pct':        round((optimized_eff - baseline_eff) * 100, 2),
        'sim_total_recovery_Wh':      round(total_recovery, 2),
        'estimated_annual_recovery_kWh': round(annual_recovery / 1000, 1),
        'estimated_annual_saving_usd':round(annual_saving_usd, 2),
        'sim_window_hours':           sim_hours,
    }


# ─────────────────────────────────────────────
# CONTROL POLICY TABLE
# ─────────────────────────────────────────────

def generate_control_policy(df: pd.DataFrame, model,
                              features: List[str],
                              spec: PanelSpec,
                              inv_spec: InverterSpec) -> pd.DataFrame:
    radiation_bins  = [0, 100, 200, 400, 600, 800, 1000]
    temperature_bins= [-10, 0, 10, 20, 30, 40]

    records = []
    for rad_low, rad_high in zip(radiation_bins, radiation_bins[1:]):
        for temp_low, temp_high in zip(temperature_bins, temperature_bins[1:]):
            rad_mid  = (rad_low + rad_high) / 2
            temp_mid = (temp_low + temp_high) / 2
            opt      = optimize_setpoint(rad_mid, temp_mid, spec, inv_spec)
            records.append({
                'Radiation_Range':  f"{rad_low}–{rad_high} W/m²",
                'Temp_Range':       f"{temp_low}–{temp_high} °C",
                'Optimal_V':        opt['V_optimal'],
                'Optimal_I':        opt['I_optimal'],
                'Max_Power_W':      opt['P_mpp_W'],
                'Achievable_W':     opt['P_optimal_W'],
                'Tracking_Pct':     opt['tracking_pct'],
                'Residual_Loss_W':  opt['residual_loss_W'],
            })

    return pd.DataFrame(records)


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == '__main__':

    PATH = '/Users/aniketyadav/Downloads/synthetic_dataset.csv'

    print("=" * 60)
    print("STAGE 1 — Data Engineering")
    print("=" * 60)
    df = load_and_engineer(PATH)
    print(f"Rows loaded     : {len(df)}")
    print(f"Active hours    : {(df['SystemProduction'] > 0).sum()}")
    print(f"New features    : {len(FEATURE_SET_ENHANCED) - len(FEATURE_SET_BASE)}")

    print("\n" + "=" * 60)
    print("STAGE 2 — Model Benchmarking")
    print("=" * 60)
    bench = benchmark_models(df)
    for key, val in bench.items():
        print(f"{key:45s}  R²={val['r2_test']:.4f}  RMSE={val['rmse_test']:.1f} Wh  CV={val['r2_cv_mean']:.4f}±{val['r2_cv_std']:.4f}")

    best_key, best_model, best_features, best_r2, best_rmse = select_best_model(bench)
    print(f"\nBest model      : {best_key}")
    print(f"Test R²         : {best_r2}")
    print(f"Test RMSE       : {best_rmse} Wh")

    print("\n" + "=" * 60)
    print("STAGE 3 — Hyperparameter Tuning")
    print("=" * 60)
    tuned_model = tune_best_model(df, best_features)

    print("\n" + "=" * 60)
    print("STAGE 4 — Loss Decomposition")
    print("=" * 60)
    loss_decomp = decompose_losses(df)
    for k, v in loss_decomp.items():
        print(f"{k:35s}: {v}")

    print("\n" + "=" * 60)
    print("STAGE 5 — Control Simulation (30 days)")
    print("=" * 60)
    spec     = PanelSpec()
    inv_spec = InverterSpec()
    sim_results = simulate_control_strategies(df, tuned_model, best_features, spec, inv_spec, n_days=30)
    print(f"Simulated hours : {len(sim_results)}")
    print(f"Avg baseline eff: {np.mean([r.efficiency_baseline for r in sim_results])*100:.2f}%")
    print(f"Avg optimized eff:{np.mean([r.efficiency_optimized for r in sim_results])*100:.2f}%")

    print("\n" + "=" * 60)
    print("STAGE 6 — Recovery Estimation")
    print("=" * 60)
    recovery = estimate_recovery_potential(df, sim_results)
    for k, v in recovery.items():
        print(f"{k:45s}: {v}")

    print("\n" + "=" * 60)
    print("STAGE 7 — Optimal Control Policy Table")
    print("=" * 60)
    policy_df = generate_control_policy(df, tuned_model, best_features, spec, inv_spec)
    print(policy_df.to_string(index=False))

    print("\n" + "=" * 60)
    print("STAGE 8 — Saving Artifacts")
    print("=" * 60)

    joblib.dump(tuned_model, 'optimized_model.pkl')
    print("Model saved     : optimized_model.pkl")

    sim_df = pd.DataFrame([vars(r) for r in sim_results])
    sim_df.to_csv('simulation_results.csv', index=False)
    print("Simulation saved: simulation_results.csv")

    policy_df.to_csv('control_policy.csv', index=False)
    print("Policy saved    : control_policy.csv")

    output = {
        'loss_decomposition': loss_decomp,
        'recovery_potential': recovery,
        'benchmark_summary': {
            k: {'r2_test': v['r2_test'], 'rmse_test': v['rmse_test'],
                'r2_cv_mean': v['r2_cv_mean']}
            for k, v in bench.items()
        },
        'best_model': best_key,
    }
    with open('optimization_results.json', 'w') as f:
        json.dump(output, f, indent=2)
    print("Results saved   : optimization_results.json")

    print("\n" + "=" * 60)
    print("DONE")
    print("=" * 60)