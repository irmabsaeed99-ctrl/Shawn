"""One-time data preparation for the Streamlit app.

Usage:  python make_data.py Pakistan_Budget_Travel_Selected_10_Datasets.xlsx [data_v1.json] [data.json]

Takes the team's cleaned workbook and writes `data.json`, the only data file the app reads.  Costs, flights and visa facts
are carried over from the validated v1 file (they were checked to be identical to the workbook: 0 differences across
122 cities x 4 cost items, 163 flight quotes and 38 countries).  What this script ADDS from the workbook:
  * S02_Final_Features    -> nine 0-2 interest scores per city (beach ... family_attractions)
  * S08_Sheet1            -> 500 synthetic traveller interest profiles + 7 traveller types (used to simulate preferences)
  * S01_Historical_Cost_Indices -> relative price indices (2024 = 100); REPLACES the old absolute PKR back-casts,
                                   which the workbook's methodology sheet marks as "not defensible"
Nothing is invented; a missing value stays missing.
"""
import json, sys
import pandas as pd

INTERESTS = ['beach', 'nature', 'adventure', 'culture', 'history', 'shopping', 'nightlife', 'relaxation', 'family_attractions']


def main(xlsx, old='data_v1.json', out='data.json'):
    D = json.load(open(old)); sheets = pd.read_excel(xlsx, sheet_name=None)
    fe = sheets['S02_Final_Features'].set_index('city_id')
    assert set(fe.index) >= {d['id'] for d in D['destinations'] if not d['excluded']}, 'feature sheet does not cover every ranked city'
    for d in D['destinations']:
        if d['id'] not in fe.index: continue          # the one excluded city has no interest scores
        r = fe.loc[d['id']]
        d['interests'] = {k: int(r[k]) for k in INTERESTS}
        d['interest_source'] = str(r['feature_source']); d['interest_status'] = str(r['verification_status'])
    prof = sheets['S08_Sheet1']
    D['traveller_profiles'] = [[round(float(v), 4) for v in row] for row in prof[INTERESTS].to_numpy()]
    D['traveller_types'] = {t: {k: round(float(v), 3) for k, v in g[INTERESTS].mean().items()} | {'n': int(len(g))}
                            for t, g in prof.groupby('traveller_type')}
    h = sheets['S01_Historical_Cost_Indices']
    cols = ['accommodation_local_index_2024_100', 'food_local_index_2024_100', 'transport_local_index_2024_100',
            'activities_local_index_2024_100', 'general_fx_pkr_relative_index_2024_100', 'food_fx_pkr_relative_index_2024_100']
    D['history'] = {cid: [[int(r.year)] + [None if pd.isna(r[c]) else round(float(r[c]), 2) for c in cols] for _, r in g.sort_values('year').iterrows()]
                    for cid, g in h.groupby('city_id')}
    D['history_columns'] = ['year', 'Accommodation (local currency)', 'Food (local currency)', 'Transport (local currency)', 'Activities (local currency)',
                            'General cost in PKR terms', 'Food cost in PKR terms']
    D['history_note'] = str(h['method'].iloc[0]) + '. ' + str(h['data_status'].iloc[0]) + '.'
    D['config']['method_version'] = '3.0.0'
    D['stats']['interest_features'] = len(INTERESTS); D['stats']['traveller_profiles'] = len(prof)
    json.dump(D, open(out, 'w'), separators=(',', ':'), allow_nan=False)
    print(f'wrote {out}: {len(D["destinations"])} cities, {len(prof)} traveller profiles')


if __name__ == '__main__':
    main(*sys.argv[1:4]) if len(sys.argv) > 1 else print(__doc__)
