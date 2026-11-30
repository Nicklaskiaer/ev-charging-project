"""Data preparation script for all of the notebooks.

- load_raw():       read the charging sessions (one row per session)
- clean():          drop unusable columns, parse dates/durations, remove invalid rows
- hourly_tables():  spread sessions over clock hours -> hourly energy and occupancy

01_data_analysis.ipynb does all of this, this script is used by the other notebooks.
"""
import pandas as pd

DATA_PATH = 'data/EVChargingStationUsage.csv'

# constant, mostly empty, redundant, or proportional to energy (see the missing/unique table in 01)
DROP_COLS = ['EVSE ID', 'System S/N', 'Model Number', 'County', 'Country', 'City',
             'State/Province', 'Org Name', 'Address 1', 'GHG Savings (kg)', 'Gasoline Savings (gallons)']


def load_raw(path=DATA_PATH):
    return pd.read_csv(path, encoding='utf-8-sig', low_memory=False)


def clean(raw):
    """Cleaned sessions with a fresh 0..n-1 index, plus helper time columns."""
    df = raw.drop(columns=DROP_COLS)

    # dates to datetime
    for c in ['Start Date', 'End Date', 'Transaction Date (Pacific Time)']:
        df[c] = pd.to_datetime(df[c], format='%m/%d/%Y %H:%M', errors='coerce')

    # hh:mm:ss to amount of hours
    for c in ['Total Duration (hh:mm:ss)', 'Charging Time (hh:mm:ss)']:
        df[c.split(' (')[0] + ' (h)'] = pd.to_timedelta(df[c], errors='coerce').dt.total_seconds() / 3600
        df = df.drop(columns=c)

    # categoricals / ids
    df['Station Name'] = df['Station Name'].str.replace('# ', '#', regex=False)   # 'BRYANT # 1' vs 'BRYANT #1'
    df['User ID'] = df['User ID'].astype('string')
    for c in ['Station Name', 'Port Type', 'Plug Type', 'Ended By', 'Currency']:
        df[c] = df[c].astype('category')

    # invalid rows
    df = df.drop_duplicates()
    df = df.dropna(subset=['Start Date', 'End Date', 'Total Duration (h)', 'Charging Time (h)'])
    df = df[(df['Energy (kWh)'] > 0) & (df['Total Duration (h)'] > 0)]
    df = df[df['Charging Time (h)'] <= df['Total Duration (h)'] + 1/60]   # charging can't exceed plugged-in time

    # helper time features
    df['year_month'] = df['Start Date'].dt.to_period('M')
    df['hour'] = df['Start Date'].dt.hour
    df['weekday'] = df['Start Date'].dt.day_name()
    df['hoarding_h'] = df['Total Duration (h)'] - df['Charging Time (h)']   # plugged in but not charging
    return df.reset_index(drop=True)


H = pd.Timedelta(hours=1)


def spread(frame, dur_col):
    """One row per (session, hour touched) with hours of overlap between session window and that clock hour."""
    s = frame['Start Date']
    e = s + pd.to_timedelta(frame[dur_col], unit='h')
    first = s.dt.floor('h')
    n = ((e.dt.ceil('h') - first) / H).astype(int).clip(lower=1)
    rep = frame.index.repeat(n)
    k = pd.Series(1, index=rep).groupby(level=0).cumcount().values
    out = pd.DataFrame({'session': rep,   # row of `frame` the hour belongs to (used for per-user profiles in Task 1)
                        'station': frame.loc[rep, 'Station Name'].values,
                        'hour': first.loc[rep].values + k * H,
                        's': s.loc[rep].values, 'e': e.loc[rep].values,
                        'dur': frame.loc[rep, dur_col].values,
                        'kwh': frame.loc[rep, 'Energy (kWh)'].values})
    lo = out['hour'].where(out['hour'] > out['s'], out['s'])
    hi = (out['hour'] + H).where(out['hour'] + H < out['e'], out['e'])
    out['overlap_h'] = ((hi - lo) / H).clip(lower=0)
    return out


def hourly_tables(df):
    """Spread the sessions over clock hours.

    Returns
    - en:  one row per (session, hour) with the energy delivered in that hour
           (session kWh split evenly over the charging window, assumed to start at plug-in)
    - occ: one row per (session, hour) with the hours the plug is in use (plug-in to unplug, incl. hoarding)
    - hourly_energy: hours x stations table of energy. Zero between a station's first and last activity,
           NaN outside (station not yet / no longer in operation)
    """
    en = spread(df, 'Charging Time (h)')
    en['energy'] = en['kwh'] * en['overlap_h'] / en['dur']
    occ = spread(df, 'Total Duration (h)')

    hourly_energy = en.pivot_table(index='hour', columns='station', values='energy', aggfunc='sum', observed=True)
    hourly_occ = occ.pivot_table(index='hour', columns='station', values='overlap_h', aggfunc='sum', observed=True)

    # full hourly grid: zeros between a station's first and last activity, NaN outside
    grid = pd.date_range(hourly_occ.index.min(), hourly_occ.index.max(), freq='h')

    def fill(x):
        x = x.reindex(grid)
        active = x.notna().cummax() & x[::-1].notna().cummax()[::-1]
        return x.fillna(0).where(active)

    hourly_energy = fill(hourly_energy.reindex(columns=hourly_occ.columns))
    return en, occ, hourly_energy
