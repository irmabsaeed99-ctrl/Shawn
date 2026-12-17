#!/usr/bin/env python3
"""
WHERE CAN I GO?  -  Travel affordability & destination recommendation for Pakistani travellers   (Streamlit app)
=================================================================================================================
Course project: Problem Solving with Data Science (Economics with Data Science, ITU)

ONE FILE, WHOLE PROJECT
  1. DATA LAYER    loads data.json (cleaned project data: costs, flights, visas, interest scores, indices)
  2. COST ENGINE   trip cost for any group size, trip length, departure city, room sharing and child-cost assumption
  3. ML RANKER     learning-to-rank on simulated traveller scenarios.  Candidates: Ridge, Random Forest, Gradient
                   Boosting and (if installed) XGBRanker, chosen on validation NDCG@10 and scored on held-out test
                   scenarios.  Traveller interests (beach, nature, ... family) are part of the ranking.  K-Means cost tiers.
  4. STREAMLIT UI  recommendations, map, destination page, compare, trends, model report, methodology
  5. SELF-TEST     `python app.py --test`

RUN LOCALLY      pip install -r requirements.txt   then   streamlit run app.py
DEPLOY           push app.py, data.json, requirements.txt to GitHub -> share.streamlit.io -> "New app" -> main file: app.py
REBUILD DATA     python make_data.py <workbook.xlsx>        (only needed when the team's workbook changes)

HONESTY NOTES (also shown inside the app)
  * Prices are never invented. A missing flight, city cost or visa fee stays missing; the destination is marked
    "Incomplete" and is never labelled affordable.
  * Flight quotes are a one-day Google Flights snapshot whose fare basis (return / baggage / taxes) was not recorded,
    so no destination reaches "High" confidence.
  * The ranker learns from SIMULATED travellers: relevance = a documented utility (budget headroom, visa ease, flights,
    evidence quality, interest match) + noise. There is no survey of real choices. Replace the simulator with survey
    data to upgrade it. Near-perfect NDCG therefore means "it reproduces the documented rule", not "it predicts real people".
  * History is a relative index (2024 = 100), not observed prices. Nothing here is a price forecast.
"""
import csv, io, json, math, os, sys, time
from dataclasses import dataclass

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import ndcg_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    import xgboost as xgb
except Exception:           # the app works without it; XGBRanker is then simply not a candidate
    xgb = None

HERE = os.path.dirname(os.path.abspath(__file__))
ORIGINS = {'LHE': 'Lahore', 'ISB': 'Islamabad', 'KHI': 'Karachi', 'MUX': 'Multan', 'PEW': 'Peshawar'}
ORIGIN_XY = {'LHE': (74.40, 31.52), 'ISB': (72.83, 33.55), 'KHI': (67.16, 24.91), 'MUX': (71.42, 30.20), 'PEW': (71.51, 33.99)}  # lon, lat
STATUS = ['Within budget', 'Borderline', 'Over budget', 'Incomplete — may fit', 'Incomplete — over budget']
STATUS_COLOR = {'Within budget': '#1a9a52', 'Borderline': '#e0a100', 'Over budget': '#d6452f', 'Incomplete — may fit': '#7c8a94', 'Incomplete — over budget': '#aab4bb'}
PRIORITY = {'cost': (0.70, 0.15, 0.15), 'balanced': (0.50, 0.25, 0.25), 'easy': (0.25, 0.40, 0.35)}   # weights: cost headroom, visa ease, flight convenience
PRIORITY_LABEL = {'cost': 'Lowest cost', 'balanced': 'Balanced', 'easy': 'Easy visa & flights'}
MAX_STOPS = {'any': 99, 'one': 1, 'direct': 0}
MAX_EASE = {'any': 4, 'noinvite': 3, 'online': 2}     # 2 = online / e-visa / on arrival, 3 = embassy visa, 4 = embassy + sponsor / invitation / group tour
INTERESTS = ['beach', 'nature', 'adventure', 'culture', 'history', 'shopping', 'nightlife', 'relaxation', 'family_attractions']
INTEREST_LABEL = {'beach': 'Beach', 'nature': 'Nature', 'adventure': 'Adventure', 'culture': 'Culture', 'history': 'History', 'shopping': 'Shopping',
                  'nightlife': 'Nightlife', 'relaxation': 'Relaxation', 'family_attractions': 'Family attractions'}
INTEREST_IMPORTANCE = {'none': 0.0, 'a little': 0.15, 'moderately': 0.30, 'a lot': 0.50}
FEATURES = ['util', 'cost_pp_day', 'flight_share', 'visa_ease', 'visa_fee_share', 'stops', 'gateway', 'outlier', 'n_caveats', 'dist_km',
            'w_cost', 'w_visa', 'w_stops', 'log_budget_pp', 'travellers', 'days', 'interest_match', 'w_interest']
FEATURE_LABEL = {'util': 'Budget utilisation', 'cost_pp_day': 'Cost per person-day', 'flight_share': 'Flight share of cost', 'visa_ease': 'Visa ease (1-4)',
                 'visa_fee_share': 'Visa fee share', 'stops': 'Flight stops', 'gateway': 'Gateway-proxy flight', 'outlier': 'Outlier fare',
                 'n_caveats': 'Number of data caveats', 'dist_km': 'Distance from origin', 'w_cost': 'Priority: cost', 'w_visa': 'Priority: visa',
                 'w_stops': 'Priority: flights', 'log_budget_pp': 'Budget per person (log)', 'travellers': 'Group size', 'days': 'Trip length',
                 'interest_match': 'Interest match', 'w_interest': 'Importance of interests'}


# =====================================================================================================
# 1. DATA LAYER
# =====================================================================================================
def haversine(lon1, lat1, lon2, lat2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


class Market:
    """All destination inputs as NumPy arrays (one entry per ranked city). Missing values are NaN, never 0."""
    def __init__(self, folder=HERE):
        D = json.load(open(os.path.join(folder, 'data.json'), encoding='utf-8'))
        self.D, self.cfg, self.stats = D, D['config'], D['stats']
        self.history, self.macro = D['history'], D['macro']
        self.all = D['destinations']; self.by_id = {d['id']: d for d in self.all}
        self.d = [d for d in self.all if not d['excluded']]; self.n = len(self.d); self.fx = self.cfg['pkr_per_usd']
        arr = lambda f: np.array([np.nan if f(d) is None else f(d) for d in self.d], float)
        self.acc, self.food, self.transport, self.activities = (arr(lambda d, k=k: d[k]) for k in ('acc', 'food', 'transport', 'activities'))
        self.visa_fee = arr(lambda d: d['visa']['fee_pkr']); self.ease = arr(lambda d: d['visa']['ease'])
        self.lat, self.lon = arr(lambda d: d['lat']), arr(lambda d: d['lon'])
        self.interest = np.array([[d['interests'][k] / 2 for k in INTERESTS] for d in self.d], float)        # 0-2 scores scaled to 0-1
        official = np.array(['Government/official' in d['visa']['status'] for d in self.d])
        bty = np.array([str(d['source_type']).startswith('BudgetYourTrip') for d in self.d])
        nflags = np.array([len(d['flags']) for d in self.d]); self.official, self.bty = official, bty
        self.fare, self.stops, self.gateway, self.outlier, self.ncav, self.dist = {}, {}, {}, {}, {}, {}
        for o in ORIGINS:
            fl = [d['flights'].get(o) for d in self.d]
            self.fare[o] = np.array([np.nan if f is None else f['fare'] for f in fl], float)
            self.stops[o] = np.array([np.nan if f is None else f['stops'] for f in fl], float)
            self.gateway[o] = np.array([0 if f is None else int(f['match'] == 'gateway') for f in fl], float)
            self.outlier[o] = np.array([0 if f is None else int(f['outlier']) for f in fl], float)
            # caveats: fare basis unverified (always) + gateway + outlier + reconstructed city costs + non-official visa + extra data flags
            self.ncav[o] = 1 + self.gateway[o] + self.outlier[o] + (~bty) + (~official) + nflags
            self.dist[o] = haversine(*ORIGIN_XY[o], self.lon, self.lat)
        self._tiers = {}

    def tiers(self, origin):
        """K-Means (k=3) on cost per person-day and flight fare -> Budget-friendly / Mid-range / Premium. Unsupervised."""
        if origin in self._tiers: return self._tiers[origin]
        ground = self.acc * 7 / 8 + self.food + self.transport + self.activities
        X = np.c_[ground, self.fare[origin]]; ok = ~np.isnan(X).any(1)
        out = np.array(['Unclassified'] * self.n, dtype=object); info = []
        if ok.sum() >= 6:
            km = KMeans(3, n_init=10, random_state=0).fit(StandardScaler().fit_transform(X[ok]))
            order = np.argsort(km.cluster_centers_.sum(1)); name = {int(c): n for c, n in zip(order, ['Budget-friendly', 'Mid-range', 'Premium'])}
            lab = np.array([name[int(c)] for c in km.labels_]); out[ok] = lab
            for n in ['Budget-friendly', 'Mid-range', 'Premium']:
                s = lab == n; info.append({'tier': n, 'n': int(s.sum()), 'ground_pp_day': float(X[ok][s, 0].mean()), 'flight': float(X[ok][s, 1].mean())})
        self._tiers[origin] = (out, info)
        return self._tiers[origin]


# =====================================================================================================
# 2. COST ENGINE
# =====================================================================================================
@dataclass
class Trip:
    budget: float = 400000.0      # PKR
    btype: str = 'total'          # 'total' = for the whole group, 'pp' = per person
    origin: str = 'LHE'
    days: int = 8
    adults: int = 1
    children: int = 0             # under 12
    flight_pref: str = 'any'      # any | one | direct
    visa_pref: str = 'any'        # any | noinvite | online
    priority: str = 'balanced'    # cost | balanced | easy
    regions: tuple = ()
    interests: tuple = ()         # subset of INTERESTS the traveller cares about
    interest_importance: str = 'moderately'
    share: float = 0.0            # user-chosen saving on lodging from sharing rooms (0-0.4); data are per person
    child_factor: float = 1.0     # children's ground cost as a fraction of an adult's (user assumption)
    extra: float = 0.0            # user's own reserve (shopping, insurance...) added to every trip, PKR
    within: float = 0.90
    borderline: float = 1.00

    @property
    def travellers(self): return self.adults + self.children

    @property
    def group_budget(self): return self.budget * (self.travellers if self.btype == 'pp' else 1)

    @property
    def w_interest(self): return INTEREST_IMPORTANCE[self.interest_importance] if self.interests else 0.0

    @property
    def interest_vec(self): return np.array([1.0 if k in self.interests else 0.0 for k in INTERESTS])


def cost_arrays(m, t):
    """Costs for every destination. parts columns: flight, accommodation, food, transport, activities, visa (PKR, NaN = missing)."""
    nights, T = t.days - 1, t.travellers
    pe = t.adults + t.children * t.child_factor           # person-equivalents for ground costs
    parts = np.vstack([m.fare[t.origin] * T, m.acc * nights * pe * (1 - t.share), m.food * t.days * pe, m.transport * t.days * pe,
                       m.activities * t.days * pe, m.visa_fee * T]).T
    miss = np.isnan(parts)
    known = np.nansum(parts, 1) + t.extra
    ground = np.where(miss[:, 1:5].any(1), np.nan, parts[:, 1:5].sum(1))
    return {'parts': parts, 'miss': miss, 'known': known, 'ground': ground, 'complete': ~miss.any(1)}


def status_codes(ca, B, t):
    u = ca['known'] / B; c = ca['complete']
    return u, np.where(c, np.where(u <= t.within, 0, np.where(u <= t.borderline, 1, 2)), np.where(u > t.borderline, 4, 3))


def interest_match(m, w_vec, idx):
    """Weighted average of the destination's 0-1 interest scores, weights = what the traveller cares about (same rule as the team's label notebook)."""
    s = w_vec.sum()
    return np.zeros(len(idx)) if s <= 0 else m.interest[idx] @ w_vec / s


def utility(util, ease, stops, ncav, w, imatch, wi):
    """Documented 'relevance' of a complete destination for a traveller with priority weights w. This is the training signal."""
    wc, wv, ws, wt = w[0], w[1], w[2], 0.10
    s = (wc * np.clip(1 - util, 0, 1) + wv * (4 - ease) / 3 + ws * (1 - np.minimum(stops, 3) / 3) + wt * (1 - np.minimum(ncav, 6) / 6) + wi * imatch) / (wc + wv + ws + wt + wi)
    return s * np.where(util <= 0.9, 1.0, np.where(util <= 1.0, 0.5, 0.0))


def feature_matrix(m, t, ca, B, idx, w=None, w_vec=None, wi=None):
    T = t.travellers; tot = ca['known'][idx]; o = t.origin
    w = PRIORITY[t.priority] if w is None else w
    w_vec = t.interest_vec if w_vec is None else w_vec; wi = t.w_interest if wi is None else wi
    n = len(tot); col = lambda v: np.full(n, v, float)
    im = interest_match(m, w_vec, idx) if wi > 0 else np.zeros(n)
    return np.c_[tot / B, tot / (T * t.days), ca['parts'][idx, 0] / tot, m.ease[idx], ca['parts'][idx, 5] / tot, m.stops[o][idx], m.gateway[o][idx], m.outlier[o][idx],
                 m.ncav[o][idx], m.dist[o][idx], col(w[0]), col(w[1]), col(w[2]), col(math.log(B / T)), col(T), col(t.days), im, col(wi)]


# =====================================================================================================
# 3. MACHINE LEARNING: learning-to-rank on simulated traveller scenarios
# =====================================================================================================
def random_trip(rng):
    pw = rng.dirichlet([2, 2, 2])
    t = Trip(origin=str(rng.choice(list(ORIGINS))), days=int(rng.integers(4, 22)), adults=int(rng.choice([1, 2, 2, 3, 4, 5, 6])), children=int(rng.choice([0, 0, 0, 1, 2, 3])),
             share=float(rng.choice([0, 0, 0.1, 0.2, 0.3])), child_factor=float(rng.choice([0.5, 0.75, 1.0])), extra=float(rng.choice([0, 0, 20000, 50000])))
    t.budget = float(np.exp(rng.uniform(math.log(150e3), math.log(1.3e6)))); t.btype = 'pp'
    return t, tuple(pw)


def make_scenarios(m, n, seed):
    """Each scenario = one simulated traveller (budget, group, priorities, interests). Interest weights are drawn from the team's 500 synthetic profiles."""
    rng = np.random.default_rng(seed); bank = np.array(m.D['traveller_profiles'], float)
    X, y, g, tot = [], [], [], []
    for s in range(n):
        t, w = random_trip(rng)
        ca = cost_arrays(m, t); Bt = t.group_budget; idx = np.where(ca['complete'])[0]
        if len(idx) < 5: continue
        wi = float(rng.choice([0, 0, 0.15, 0.30, 0.50])); wv = bank[rng.integers(len(bank))].copy()
        if rng.random() < 0.5: wv = (wv >= np.sort(wv)[-3]).astype(float)           # half the travellers pick their top 3, like a user ticking boxes
        Xs = feature_matrix(m, t, ca, Bt, idx, w=w, w_vec=wv, wi=wi)
        u = ca['known'][idx] / Bt
        lab = utility(u, m.ease[idx], m.stops[t.origin][idx], m.ncav[t.origin][idx], w, Xs[:, 16], wi) + rng.normal(0, 0.04, len(idx))      # persona noise
        lab = np.where(u > 1.0, 0.0, np.clip(lab, 0, 1))
        X.append(Xs); y.append(lab); g.append(np.full(len(idx), s)); tot.append(-ca['known'][idx])
    return np.vstack(X), np.concatenate(y), np.concatenate(g), np.concatenate(tot)


def mean_ndcg(y, score, g, k):
    vals = [ndcg_score([y[g == s] * 4], [score[g == s]], k=k) for s in np.unique(g) if (y[g == s] > 0).sum() >= 2]
    return (float(np.mean(vals)) if vals else float('nan')), len(vals)


def grades(y, g):
    """0-4 relevance grades (within-scenario percentile), the label format a pairwise XGBRanker needs."""
    out = np.zeros(len(y), int)
    for s in np.unique(g):
        i = np.where(g == s)[0]; r = np.argsort(np.argsort(y[i], kind='stable'), kind='stable') + 1
        out[i] = np.where(y[i] <= 0, 0, np.clip(np.ceil(r / len(i) * 5) - 1, 0, 4))
    return out


class XGBScorer:
    """Wraps XGBRanker so every candidate exposes predict(); a monotone rescale maps its margin to a 0-1 'match' value."""
    def __init__(self, seed):
        self.m = xgb.XGBRanker(objective='rank:pairwise', n_estimators=250, learning_rate=0.06, max_depth=5, min_child_weight=5, subsample=0.8,
                               colsample_bytree=0.8, random_state=seed, tree_method='hist', n_jobs=1)

    def fit(self, X, y, g):
        _, start = np.unique(g, return_index=True); sizes = np.diff(np.r_[np.sort(start), len(g)])       # rows are contiguous per scenario
        self.m.fit(X, grades(y, g), group=sizes); p = self.m.predict(X[y > 0]); self.lo, self.hi = np.percentile(p, [2, 98]); return self

    def predict(self, X): return np.clip((self.m.predict(X) - self.lo) / (self.hi - self.lo), 0, 1)


class Ranker:
    """Trains the candidate rankers, selects on validation NDCG@10, reports on held-out test scenarios."""
    def __init__(self, m, n_scenarios=900, seed=7):
        t0 = time.time()
        X, y, g, cheap = make_scenarios(m, n_scenarios, seed)
        sc = np.unique(g); rng = np.random.default_rng(seed); rng.shuffle(sc)
        a, b = int(.6 * len(sc)), int(.8 * len(sc)); part = {'train': sc[:a], 'val': sc[a:b], 'test': sc[b:]}
        M = {k: np.isin(g, v) for k, v in part.items()}
        cands = {'Ridge (linear baseline)': make_pipeline(StandardScaler(), Ridge(1.0)),
                 'Random Forest': RandomForestRegressor(80, max_depth=10, min_samples_leaf=40, n_jobs=-1, random_state=seed),
                 'Gradient Boosting': HistGradientBoostingRegressor(max_iter=250, learning_rate=0.08, max_leaf_nodes=24, random_state=seed)}
        if xgb is not None: cands['XGBRanker (pairwise)'] = XGBScorer(seed)
        res = []
        for name, mod in cands.items():
            if name.startswith('XGB'): mod.fit(X[M['train']], y[M['train']], g[M['train']])
            else: mod.fit(X[M['train']], y[M['train']])
            r = {'model': name}
            for sp in ('val', 'test'):
                p = mod.predict(X[M[sp]]); r[f'{sp}_ndcg5'], _ = mean_ndcg(y[M[sp]], p, g[M[sp]], 5); r[f'{sp}_ndcg10'], r[f'{sp}_n'] = mean_ndcg(y[M[sp]], p, g[M[sp]], 10)
            res.append(r)
        best = max(res, key=lambda r: r['val_ndcg10'])
        self.model, self.best = cands[best['model']], best['model']
        te = M['test']; rr = np.random.default_rng(0); base = []
        for name, s_ in [('Cheapest-first', cheap[te]), ('Random order', rr.random(te.sum()))]:
            r = {'model': name}; r['test_ndcg5'], _ = mean_ndcg(y[te], s_, g[te], 5); r['test_ndcg10'], r['test_n'] = mean_ndcg(y[te], s_, g[te], 10); base.append(r)
        # permutation importance in the ranking metric itself: how much does test NDCG@10 fall when one feature is shuffled?
        Xt, yt, gt = X[te], y[te], g[te]; ref, _ = mean_ndcg(yt, self.model.predict(Xt), gt, 10); prng = np.random.default_rng(seed); imp = []
        for j, f in enumerate(FEATURES):
            drops = []
            for _ in range(3):
                Xp = Xt.copy(); Xp[:, j] = prng.permutation(Xp[:, j]); drops.append(ref - mean_ndcg(yt, self.model.predict(Xp), gt, 10)[0])
            imp.append({'feature': FEATURE_LABEL[f], 'importance': float(np.mean(drops))})
        imp.sort(key=lambda z: -z['importance'])
        self.report = {'selected': self.best, 'candidates': res, 'baselines': base, 'importance': imp, 'n_scenarios': int(len(sc)), 'n_rows': int(len(y)),
                       'split': {k: int(len(v)) for k, v in part.items()}, 'seed': seed, 'train_seconds': round(time.time() - t0, 1),
                       'tiers': {o: m.tiers(o)[1] for o in ORIGINS}}

    def score(self, X): return np.clip(self.model.predict(X), 0, 1)


# =====================================================================================================
# RANKING  (rules decide status; the ML score decides recommendation order)
# =====================================================================================================
def _f(x, nd=0): return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), nd)


def rank(m, ranker, t):
    ca = cost_arrays(m, t); B = t.group_budget; T = t.travellers; o = t.origin
    u, st = status_codes(ca, B, t)
    keep = np.ones(m.n, bool)
    if t.regions: keep &= np.array([d['region'] in t.regions for d in m.d])
    keep &= ~(m.stops[o] > MAX_STOPS[t.flight_pref])            # NaN compares False -> missing-flight rows stay (shown incomplete)
    keep &= m.ease <= MAX_EASE[t.visa_pref]
    score = np.full(m.n, np.nan); allidx = np.arange(m.n)
    idx = np.where(ca['complete'] & (st <= 1))[0]
    if len(idx): score[idx] = ranker.score(feature_matrix(m, t, ca, B, idx)) * 100
    imatch = interest_match(m, t.interest_vec, allidx) * 100 if t.interests else np.full(m.n, np.nan)
    tier, _ = m.tiers(o)
    comp = np.where(ca['complete'] & keep)[0]
    cheap_rank = {int(i): r + 1 for r, i in enumerate(comp[np.argsort(ca['known'][comp], kind='stable')])}
    bi = np.where(keep & ~np.isnan(score))[0]
    best_rank = {int(i): r + 1 for r, i in enumerate(bi[np.argsort(-score[bi], kind='stable')])}
    names = ['flight', 'accommodation', 'food', 'transport', 'activities', 'visa']; rows = []
    for i in np.where(keep)[0]:
        d = m.d[i]; f = d['flights'].get(o); par = ca['parts'][i]
        parts = {k: _f(par[j]) for j, k in enumerate(names)}
        missing = [k for j, k in enumerate(names) if ca['miss'][i, j]]
        s = int(st[i]); tot = float(ca['known'][i]); comp_ok = not missing
        why, hi, caut = [], [], []
        if comp_ok:
            why.append('Fare basis (return/baggage/taxes) not verified')
            if f['match'] == 'gateway': why.append(f"Flight is a country-gateway proxy ({f['dest_city']}), not this city"); caut.append(f"Flight priced to {f['dest_city']}; onward travel not included")
            if f['outlier']: why.append('Flight fare flagged as outlier'); caut.append('Unusual fare for this route')
            if not m.bty[i]: why.append('City costs are a reconstructed or user-supplied estimate'); caut.append('City costs reconstructed from guides')
            if not m.official[i]: why.append('Visa fee from secondary compilation or waiver report')
            why += d['flags']; conf = 'Medium'
            if f['stops'] == 0: hi.append('Direct flight')
            elif f['stops'] >= 2: caut.append(f"{f['stops']} stops")
        else:
            conf = 'Low'; why = ['Missing: ' + ', '.join(missing)]; caut.append('Missing: ' + ', '.join(missing))
        e = int(d['visa']['ease'])
        if e == 2: hi.append('Online visa / visa on arrival')
        else: caut.append('Embassy visa required' if e == 3 else 'Embassy visa + sponsor/invitation/group tour')
        if comp_ok and u[i] <= 0.6: hi.append('Uses under 60% of budget')
        if tier[i] != 'Unclassified' and comp_ok: hi.append(tier[i] + ' tier')
        strong = [INTEREST_LABEL[k] for k in t.interests if d['interests'][k] == 2]
        if strong: hi.append('Strong on: ' + ', '.join(strong))
        drivers = None
        if comp_ok and f:
            drivers = {'Budget headroom': round(100 * float(np.clip(1 - u[i], 0, 1))), 'Visa ease': round(100 * (4 - e) / 3),
                       'Flight convenience': round(100 * (1 - min(f['stops'], 3) / 3)), 'Evidence quality': round(100 * (1 - min(m.ncav[o][i], 6) / 6))}
            if t.interests: drivers['Interest match'] = round(float(imatch[i]))
        big = max(((k, v) for k, v in parts.items() if v), key=lambda kv: kv[1], default=None)
        ex = f"Estimated PKR {tot:,.0f} for {T} traveller{'s' if T > 1 else ''}; largest share is {big[0]} ({big[1] / tot:.0%})." if big else 'No cost data for this departure city.'
        if comp_ok: ex += f" Uses {u[i]:.0%} of the budget" + (f", leaving PKR {B - tot:,.0f}." if B >= tot else f", PKR {tot - B:,.0f} over.")
        else: ex += f" Not scored: {', '.join(missing)} unknown, so the true total is higher."
        rows.append({'id': d['id'], 'city': d['city'], 'country': d['country'], 'iso2': d['iso2'], 'region': d['region'], 'lat': d['lat'], 'lon': d['lon'],
                     'parts': parts, 'total': round(tot), 'ground': _f(ca['ground'][i]), 'complete': comp_ok, 'missing': missing, 'util': float(u[i]),
                     'remaining': round(B - tot), 'per_person': round(tot / T), 'per_day': round(tot / t.days), 'status': STATUS[s], 'confidence': conf, 'reasons': why,
                     'stops': _f(m.stops[o][i]), 'flight_match': f['match'] if f else None, 'flight_city': f['dest_city'] if f else None, 'visa_ease': e,
                     'visa_type': d['visa']['type'], 'match': _f(score[i], 1), 'interest_match': _f(imatch[i], 0), 'cheapest_rank': cheap_rank.get(int(i)),
                     'best_rank': best_rank.get(int(i)), 'tier': str(tier[i]), 'highlights': hi, 'cautions': caut, 'drivers': drivers,
                     'budget_needed': round(tot / t.within) if comp_ok else None, 'explanation': ex, 'interests': d['interests']})
    rows.sort(key=lambda r: (STATUS.index(r['status']), r['total'], r['id']))
    return {'rows': rows, 'trip': t, 'group_budget': B, 'counts': {s: sum(r['status'] == s for r in rows) for s in STATUS}, 'filtered_out': int(m.n - keep.sum())}


# =====================================================================================================
# 5. SELF-TEST   (python app.py --test)
# =====================================================================================================
def run_tests():
    m = Market(); ranker = Ranker(m); checks = []
    ok = lambda name, c, d='': (checks.append(bool(c)), print(f"{'PASS' if c else 'FAIL'}  {name} {d}"))
    byid = {d['id']: i for i, d in enumerate(m.d)}
    for cid in ['tha-bangkok', 'geo-tbilisi', 'mys-kuala-lumpur', 'lka-colombo']:                  # hand-calculated totals, independent of cost_arrays
        d = m.d[byid[cid]]; f = d['flights']['LHE']; u = d['usd']; v = d['visa']['fee_pkr']
        for A, C, days in [(1, 0, 8), (2, 1, 10)]:
            t = Trip(origin='LHE', days=days, adults=A, children=C, budget=1e9); T = A + C
            hand = f['fare'] * T + (u['acc_usd_night'] * (days - 1) + days * (u['food_usd_day'] + u['transport_usd_day'] + u['activities_usd_day'])) * m.fx * T + (0 if v is None else v * T)
            row = next(r for r in rank(m, ranker, t)['rows'] if r['id'] == cid)
            ok(f'hand total {cid} {A}A+{C}C {days}d', abs(row['total'] - hand) < 1 and (row['complete'] == (v is not None)), f"{row['total']:,} vs {hand:,.0f}")
    a = {r['id']: r['total'] for r in rank(m, ranker, Trip(adults=1, budget=1e9))['rows'] if r['complete']}
    b = {r['id']: r['total'] for r in rank(m, ranker, Trip(adults=2, budget=1e9))['rows'] if r['complete']}
    ok('2 adults = 2 x 1 adult', all(abs(b[k] - 2 * a[k]) <= 1 for k in a))
    prev = set()
    for o in ORIGINS:
        for B in [200e3, 400e3, 750e3, 1e6]:
            R = rank(m, ranker, Trip(origin=o, budget=B, interests=('beach', 'culture')))['rows']; w = {r['id'] for r in R if r['status'] == 'Within budget'}
            ok(f'{o} {B:,.0f}: incomplete never affordable, Low confidence, no score', all(r['status'].startswith('Incomplete') and r['confidence'] == 'Low' and r['match'] is None for r in R if not r['complete']))
            ok(f'{o} {B:,.0f}: over-budget rows get no match score', all(r['match'] is None for r in R if r['status'] == 'Over budget'))
            ok(f'{o} {B:,.0f}: gateway proxies never High confidence', all(r['confidence'] != 'High' for r in R if r['flight_match'] == 'gateway'))
            if B == 200e3: prev = set()
            ok(f'{o} {B:,.0f}: within-budget set only grows', prev <= w, f'{len(prev)}->{len(w)}'); prev = w
    t = Trip(budget=900e3, adults=2, children=1, priority='easy', interests=('nature',))
    ok('same input -> identical output', json.dumps(rank(m, ranker, t)['rows'], sort_keys=True) == json.dumps(rank(m, ranker, t)['rows'], sort_keys=True))
    ok('direct-only filter', all(r['stops'] in (0, None) for r in rank(m, ranker, Trip(budget=1e6, flight_pref='direct'))['rows']))
    ok('online-visa filter', all(r['visa_ease'] <= 2 for r in rank(m, ranker, Trip(budget=1e6, visa_pref='online'))['rows']))
    # interests really change the recommendation (a beach lover and a history lover must not get the same top 10)
    top = lambda ints: [r['id'] for r in sorted([r for r in rank(m, ranker, Trip(budget=2e6, interests=ints, interest_importance='a lot'))['rows'] if r['best_rank']], key=lambda r: r['best_rank'])[:10]]
    ok('beach vs history interests give different top-10 lists', len(set(top(('beach', 'relaxation'))) & set(top(('history', 'culture')))) <= 6)
    R = rank(m, ranker, Trip(budget=2e6, interests=('beach',), interest_importance='a lot'))['rows']
    ok('beach lover: a top-5 pick has beach score 2', any(r['interests']['beach'] == 2 for r in R if r['best_rank'] and r['best_rank'] <= 5))
    best = next(c for c in ranker.report['candidates'] if c['model'] == ranker.report['selected']); cheap, rnd = ranker.report['baselines']
    ok('selected ranker beats cheapest-first on held-out scenarios', best['test_ndcg10'] > cheap['test_ndcg10'], f"{best['test_ndcg10']:.3f} vs {cheap['test_ndcg10']:.3f}")
    ok('cheapest-first beats random order (sanity)', cheap['test_ndcg10'] > rnd['test_ndcg10'])
    ok('no big val/test gap', abs(best['val_ndcg10'] - best['test_ndcg10']) < 0.03)
    print(f'\n{sum(checks)}/{len(checks)} checks passed'); return all(checks)


if __name__ == '__main__' and '--test' in sys.argv:
    sys.exit(0 if run_tests() else 1)


# =====================================================================================================
# 4. STREAMLIT USER INTERFACE
# =====================================================================================================
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

PART_COLOR = {'flight': '#2f7fd8', 'accommodation': '#f08a3c', 'food': '#19b394', 'transport': '#e6a800', 'activities': '#e879a6', 'visa': '#8a63e8', 'reserve': '#8b959c'}
PART_LABEL = {'flight': 'Flight', 'accommodation': 'Accommodation', 'food': 'Food', 'transport': 'Local transport', 'activities': 'Activities', 'visa': 'Visa fee'}
pkr = lambda x: '—' if x is None or (isinstance(x, float) and math.isnan(x)) else f'PKR {x:,.0f}'
short = lambda x: '—' if x is None else (f'{x / 1e6:.2f}M' if abs(x) >= 1e6 else f'{x / 1e3:,.0f}k')
CSS = """
<style>
.block-container{padding-top:1.4rem;max-width:1280px}
.hero{background:linear-gradient(120deg,#00463c 0%,#0b6b5b 60%,#1f8f78 100%);color:#fff;padding:26px 30px;border-radius:16px;margin-bottom:18px}
.hero h1{color:#fff;margin:0;font-size:2.1rem;letter-spacing:-.5px} .hero p{margin:.35rem 0 0;color:#d6efe7;font-size:1.02rem}
.pill{display:inline-block;padding:2px 10px;border-radius:99px;font-size:.78rem;font-weight:600;color:#fff;margin-right:6px}
.tag{display:inline-block;padding:2px 9px;border-radius:99px;font-size:.76rem;background:rgba(0,70,60,.10);margin:2px 4px 2px 0}
.bigm{font-size:1.55rem;font-weight:700;line-height:1.1} .sm{font-size:.84rem;opacity:.75}
div[data-testid="stMetricValue"]{font-size:1.6rem}
</style>"""


@st.cache_resource(show_spinner='Training the ranking model on simulated travellers (one-off, about 10 seconds)…')
def load_everything():
    m = Market(); return m, Ranker(m)


def pill(text, color): return f'<span class="pill" style="background:{color}">{text}</span>'


def parts_bar(rows, title=None, horizontal=True):
    fig = go.Figure()
    for k in PART_LABEL:
        fig.add_bar(name=PART_LABEL[k], marker_color=PART_COLOR[k], orientation='h' if horizontal else 'v',
                    **({'y': [r['city'] for r in rows], 'x': [r['parts'][k] or 0 for r in rows]} if horizontal else {'x': [r['city'] for r in rows], 'y': [r['parts'][k] or 0 for r in rows]}),
                    hovertemplate='%{y}: PKR %{x:,.0f}<extra>' + PART_LABEL[k] + '</extra>' if horizontal else '%{x}: PKR %{y:,.0f}<extra>' + PART_LABEL[k] + '</extra>')
    fig.update_layout(barmode='stack', title=title, height=max(160, 70 + 46 * len(rows)) if horizontal else 420, margin=dict(l=0, r=10, t=40 if title else 10, b=0),
                      legend=dict(orientation='h', y=-0.25), yaxis=dict(autorange='reversed') if horizontal else {})
    return fig


def sidebar():
    S = st.sidebar
    S.markdown('### Plan your trip')
    origin = S.selectbox('Departing from', list(ORIGINS), format_func=lambda k: f'{ORIGINS[k]} ({k})')
    c1, c2 = S.columns([3, 2])
    budget = c1.number_input('Budget (PKR)', 50_000, 50_000_000, 600_000, 25_000, format='%d')
    btype = c2.selectbox('Budget is', ['total', 'pp'], format_func=lambda k: 'group total' if k == 'total' else 'per person')
    c3, c4 = S.columns(2)
    adults = c3.selectbox('Adults', list(range(1, 11)), index=1); children = c4.selectbox('Children (<12)', list(range(0, 9)))
    days = S.slider('Trip length (days)', 3, 30, 8)
    S.caption(f'Group of {adults + children}  ·  {days - 1} nights')
    priority = S.radio('What matters most?', list(PRIORITY), index=1, format_func=PRIORITY_LABEL.get, horizontal=False)
    default_int = ['family_attractions'] if children else []
    interests = S.multiselect('Interests', INTERESTS, default=default_int, format_func=INTEREST_LABEL.get, help='Cities strong on your interests rank higher.')
    imp = S.select_slider('How much do interests matter?', list(INTEREST_IMPORTANCE)[1:], value='moderately', disabled=not interests)
    flight = S.selectbox('Flights', list(MAX_STOPS), format_func={'any': 'Any', 'one': 'At most 1 stop', 'direct': 'Direct only'}.get)
    visa = S.selectbox('Visa', list(MAX_EASE), format_func={'any': 'Any', 'noinvite': 'No invitation / sponsor needed', 'online': 'Online, e-visa or on arrival only'}.get)
    regions = S.multiselect('Regions (blank = all)', sorted({d['region'] for d in MARKET.d}))
    with S.expander('Assumptions you control'):
        share = st.slider('Saving on rooms from sharing', 0, 40, 0, 5, format='%d%%', help='City prices are per person; sharing a room lowers the accommodation share.') / 100
        cf = st.slider("A child's ground cost vs an adult's", 30, 100, 100, 5, format='%d%%') / 100
        extra = st.number_input('Your own reserve (shopping, insurance…) PKR', 0, 5_000_000, 0, 10_000)
        within = st.slider('"Within budget" means using at most', 50, 100, 90, 5, format='%d%%') / 100
    return Trip(budget=float(budget), btype=btype, origin=origin, days=days, adults=adults, children=children, flight_pref=flight, visa_pref=visa, priority=priority,
                regions=tuple(regions), interests=tuple(interests), interest_importance=imp if interests else 'none', share=share, child_factor=cf, extra=float(extra),
                within=within, borderline=max(within, 1.0))


def rows_df(rows):
    df = pd.DataFrame([{'City': r['city'], 'Country': r['country'], 'Region': r['region'], 'Status': r['status'], 'Total (PKR)': r['total'], 'Per person (PKR)': r['per_person'],
                          'Budget used': r['util'], 'Match score': r['match'], 'Interest match': r['interest_match'], 'Flight stops': r['stops'], 'Visa': r['visa_type'],
                          'Confidence': r['confidence'], 'Tier': r['tier'], 'Cheapest rank': r['cheapest_rank'], 'Best-match rank': r['best_rank'], 'id': r['id']} for r in rows])
    for c in ('Match score', 'Interest match', 'Flight stops', 'Cheapest rank', 'Best-match rank'): df[c] = pd.to_numeric(df[c], errors='coerce')
    return df


def tab_recommend(R, t):
    rows = R['rows']; recs = sorted([r for r in rows if r['best_rank']], key=lambda r: r['best_rank'])
    if not recs:
        st.warning('No destination with complete cost data fits this budget. Raise the budget, shorten the trip, or relax the filters. Incomplete destinations are listed below but are never called affordable.')
    else:
        st.subheader(f'Top picks for {t.travellers} traveller{"s" if t.travellers > 1 else ""} from {ORIGINS[t.origin]}')
        cols = st.columns(min(3, len(recs)))
        for c, r in zip(cols, recs[:3]):
            with c, st.container(border=True):
                st.markdown(f'**#{r["best_rank"]}**  ·  {pill(r["status"], STATUS_COLOR[r["status"]])}', unsafe_allow_html=True)
                st.markdown(f'<div class="bigm">{r["city"]}</div><div class="sm">{r["country"]} · {r["region"]}</div>', unsafe_allow_html=True)
                a, b = st.columns(2); a.metric('Estimated total', short(r['total'])); b.metric('Match score', f'{r["match"]:.0f}/100')
                st.progress(min(1.0, r['util']), text=f'{r["util"]:.0%} of budget · leaves {pkr(r["remaining"])}')
                st.markdown(''.join(f'<span class="tag">{h}</span>' for h in r['highlights'][:4]), unsafe_allow_html=True)
                st.caption(r['explanation'])
        if len(recs) > 3:
            with st.expander(f'Next best ({min(len(recs), 12) - 3} more)'):
                for r in recs[3:12]:
                    st.markdown(f'**#{r["best_rank"]} {r["city"]}, {r["country"]}**  ·  {pkr(r["total"])}  ·  {r["util"]:.0%} of budget  ·  match {r["match"]:.0f}  ·  {r["status"]}')
    st.subheader('All destinations')
    df = rows_df(rows)
    f1, f2 = st.columns([2, 3])
    sel = f1.multiselect('Show statuses', STATUS, default=STATUS[:3]); q = f2.text_input('Search city or country')
    df = df[df['Status'].isin(sel)]
    if q: df = df[df['City'].str.contains(q, case=False) | df['Country'].str.contains(q, case=False)]
    st.dataframe(df.drop(columns='id'), hide_index=True, use_container_width=True, height=420, column_config={
        'Total (PKR)': st.column_config.NumberColumn(format='%d'), 'Per person (PKR)': st.column_config.NumberColumn(format='%d'),
        'Budget used': st.column_config.ProgressColumn(format='percent', min_value=0, max_value=1.5), 'Match score': st.column_config.NumberColumn(format='%.1f'),
        'Interest match': st.column_config.NumberColumn(format='%d%%')})
    st.download_button('Download this table (CSV)', df.drop(columns='id').to_csv(index=False).encode('utf-8-sig'), 'where_can_i_go_results.csv', 'text/csv')
    inc = R['counts']['Incomplete — may fit'] + R['counts']['Incomplete — over budget']
    st.caption(f'{inc} destinations lack at least one price (flight, city cost or visa fee). They are never labelled affordable and are never scored. '
               f'{R["filtered_out"]} hidden by your filters. Every total uses a flight quote whose fare basis is unverified.')


def tab_map(R, t):
    rows = R['rows']; fig = go.Figure()
    for s in STATUS:
        rr = [r for r in rows if r['status'] == s]
        if not rr: continue
        fig.add_trace(go.Scattergeo(lon=[r['lon'] for r in rr], lat=[r['lat'] for r in rr], name=f'{s} ({len(rr)})', mode='markers',
                                    marker=dict(size=[(9 + (r['match'] or 0) / 9) for r in rr], color=STATUS_COLOR[s], line=dict(width=1, color='white')),
                                    text=[f'<b>{r["city"]}, {r["country"]}</b><br>{pkr(r["total"])}{"" if r["complete"] else " (incomplete)"}<br>{r["util"]:.0%} of budget' for r in rr],
                                    hovertemplate='%{text}<extra></extra>'))
    ox, oy = ORIGIN_XY[t.origin]
    fig.add_trace(go.Scattergeo(lon=[ox], lat=[oy], mode='markers+text', text=[ORIGINS[t.origin]], textposition='top right', name='You depart here',
                                marker=dict(size=14, color='#00463c', symbol='star', line=dict(width=1, color='white'))))
    fig.update_geos(projection_type='natural earth', showcountries=True, countrycolor='#c7d1cd', landcolor='#eef3f1', oceancolor='#dfeaf0', showocean=True, showframe=False)
    fig.update_layout(height=560, margin=dict(l=0, r=0, t=0, b=0), legend=dict(orientation='h', y=-0.05))
    st.plotly_chart(fig, use_container_width=True)
    st.caption('Marker size grows with the match score (scored destinations only). Grey markers are incomplete destinations.')


def tab_detail(R, t):
    rows = R['rows']
    if not rows: return st.info('No destinations to show.')
    ids = [r['id'] for r in rows]; names = {r['id']: f'{r["city"]}, {r["country"]}' for r in rows}
    default = next((r['id'] for r in sorted([r for r in rows if r['best_rank']], key=lambda r: r['best_rank'])), ids[0])
    cid = st.selectbox('Destination', ids, index=ids.index(st.session_state.get('detail', default)) if st.session_state.get('detail', default) in ids else 0, format_func=names.get, key='detail')
    r = next(x for x in rows if x['id'] == cid); d = MARKET.by_id[cid]; v = d['visa']
    st.markdown(f'## {r["city"]}, {r["country"]}  {pill(r["status"], STATUS_COLOR[r["status"]])}', unsafe_allow_html=True)
    a, b, c, e = st.columns(4)
    a.metric('Estimated total' + ('' if r['complete'] else ' (known part only)'), pkr(r['total'])); b.metric('Per person', pkr(r['per_person']))
    c.metric('Budget used', f'{r["util"]:.0%}'); e.metric('Match score', '—' if r['match'] is None else f'{r["match"]:.0f}/100')
    st.write(r['explanation'])
    L, Rr = st.columns([3, 2])
    with L:
        fig = parts_bar([r]); fig.update_layout(title='Where the money goes', margin=dict(l=0, r=10, t=50, b=0), height=240); st.plotly_chart(fig, use_container_width=True)
        tb = pd.DataFrame([{'Component': PART_LABEL[k], 'PKR': '—' if r['parts'][k] is None else f"{r['parts'][k]:,.0f}", 'Share': '—' if not r['parts'][k] else f"{r['parts'][k] / r['total']:.1%}"} for k in PART_LABEL])
        st.dataframe(tb, hide_index=True, use_container_width=True)
        if t.extra: st.caption(f'Includes your own reserve of {pkr(t.extra)}.')
        if r['missing']: st.error('Missing price: ' + ', '.join(r['missing']) + '. The total above is only the known part.')
    with Rr:
        cats = [INTEREST_LABEL[k] for k in INTERESTS]; vals = [r['interests'][k] for k in INTERESTS]
        rad = go.Figure(go.Scatterpolar(r=vals + vals[:1], theta=cats + cats[:1], fill='toself', name='Destination', line_color='#0b6b5b'))
        if t.interests:
            rad.add_trace(go.Scatterpolar(r=[2 if k in t.interests else 0 for k in INTERESTS] * 1 + [2 if INTERESTS[0] in t.interests else 0], theta=cats + cats[:1], name='You want', line=dict(color='#ff6f59', dash='dot')))
        rad.update_layout(polar=dict(radialaxis=dict(range=[0, 2], tickvals=[0, 1, 2])), height=330, margin=dict(l=30, r=30, t=30, b=10), title='Interest profile (0-2)')
        st.plotly_chart(rad, use_container_width=True)
        st.caption('Interest scores come from the team’s annotated feature sheet. ' + d.get('interest_status', ''))
    x, y = st.columns(2)
    with x, st.container(border=True):
        st.markdown('**Visa for Pakistani passport holders**'); st.write(f'{v["type"]} · stay: {v["stay"]}')
        st.write(f'Fee: {pkr(v["fee_pkr"]) if v["fee_pkr"] is not None else "not confirmed — left blank, not assumed"}')
        st.caption(f'{v["status"]}  ·  checked {v["checked"]}' + (f'  ·  {v["note"]}' if v.get('note') else ''))
        if v.get('portal'): st.markdown(f'[Official portal]({v["portal"]})')
    with y, st.container(border=True):
        f = d['flights'].get(t.origin); st.markdown(f'**Flight from {ORIGINS[t.origin]}**')
        if f: st.write(f'{pkr(f["fare"])} · {f["stops"]} stop{"s" if f["stops"] != 1 else ""} · {f["route"]}'); st.caption(f'Priced to {f["dest_city"]} ({f["iata"]}), quote date {f["date"]}. Fare basis unverified (return, baggage, taxes not recorded).' + (' This is a country-gateway proxy, not this exact city.' if f['match'] == 'gateway' else ''))
        else: st.write('No flight quote for this departure city — not estimated.')
    if r['drivers']:
        dv = go.Figure(go.Bar(x=list(r['drivers'].values()), y=list(r['drivers'].keys()), orientation='h', marker_color='#0b6b5b'))
        dv.update_layout(height=230, margin=dict(l=0, r=10, t=30, b=0), title='What drives the recommendation (0-100)', yaxis=dict(autorange='reversed'), xaxis=dict(range=[0, 100])); st.plotly_chart(dv, use_container_width=True)
    if r['cautions']: st.warning('**Watch out:** ' + ' · '.join(r['cautions']))
    with st.expander('Data caveats and sources'):
        for w in r['reasons']: st.markdown(f'- {w}')
        st.caption(f'City costs: {d["cost_source"]}. {d["note"] or ""}')
    H = MARKET.history.get(cid)
    if H:
        st.markdown('**Price index, 2019-2024 (2024 = 100, estimated, not observed prices)**')
        cols = MARKET.D['history_columns']; hf = go.Figure()
        for j in (1, 2, 5):
            pts = [(h[0], h[j]) for h in H if h[j] is not None]
            if pts: hf.add_scatter(x=[p[0] for p in pts], y=[p[1] for p in pts], name=cols[j], mode='lines+markers')
        hf.update_layout(height=280, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation='h', y=-0.25)); st.plotly_chart(hf, use_container_width=True)


def tab_compare(R, t):
    rows = R['rows']; names = {r['id']: f'{r["city"]}, {r["country"]}' for r in rows if r['complete']}
    top = [r['id'] for r in sorted([r for r in rows if r['best_rank']], key=lambda r: r['best_rank'])][:3]
    pick = st.multiselect('Choose 2-5 destinations', list(names), default=top, max_selections=5, format_func=names.get)
    if len(pick) < 2: return st.info('Pick at least two destinations with complete cost data.')
    sel = [r for r in rows if r['id'] in pick]
    st.plotly_chart(parts_bar(sel, 'Total trip cost by component'), use_container_width=True)
    df = pd.DataFrame([{'Destination': f'{r["city"]}, {r["country"]}', 'Status': r['status'], 'Total': r['total'], 'Per person': r['per_person'], 'Per day': r['per_day'], 'Budget used': r['util'],
                        'Match': r['match'], 'Interest match': r['interest_match'], 'Flight stops': r['stops'], 'Visa': r['visa_type'], 'Tier': r['tier'], 'Confidence': r['confidence']} for r in sel]).set_index('Destination').T
    st.dataframe(df.astype(str).replace({'nan': '—', 'None': '—'}), use_container_width=True)


def tab_trends(R, t):
    st.info('These are **relative price indices (2024 = 100) estimated from CPI and exchange-rate series, not observed historical prices**, and not a forecast. Flights and visas have no comparable history.')
    cols = MARKET.D['history_columns']; names = {d['id']: f'{d["city"]}, {d["country"]}' for d in MARKET.d if d['id'] in MARKET.history}
    top = [r['id'] for r in sorted([r for r in R['rows'] if r['best_rank']], key=lambda r: r['best_rank'])][:3] or list(names)[:2]
    pick = st.multiselect('Destinations', list(names), default=top, format_func=names.get, max_selections=6)
    ser = st.radio('Index', list(range(1, 7)), index=4, format_func=lambda j: cols[j], horizontal=True)
    fig = go.Figure()
    for cid in pick:
        pts = [(h[0], h[ser]) for h in MARKET.history[cid] if h[ser] is not None]
        if pts: fig.add_scatter(x=[p[0] for p in pts], y=[p[1] for p in pts], name=names[cid], mode='lines+markers')
    fig.update_layout(height=430, yaxis_title='Index (2024 = 100)', margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation='h', y=-0.2)); st.plotly_chart(fig, use_container_width=True)
    st.caption(MARKET.D['history_note'] + ' “In PKR terms” adjusts for the exchange rate and Pakistan’s own inflation; “local currency” shows the destination’s own price trend. Gaps mean no CPI data for that category.')


def tab_model(ranker):
    rp = ranker.report; st.subheader('Ranking model')
    st.write(f'The recommendation order comes from a **learning-to-rank model**. It was trained on **{rp["n_scenarios"]:,} simulated travellers** ({rp["n_rows"]:,} traveller-destination rows): '
             f'random origin, budget, group, trip length, priorities and interests (drawn from the team’s 500 synthetic profiles). Scenarios are split {rp["split"]["train"]}/{rp["split"]["val"]}/{rp["split"]["test"]} '
             f'(train/validation/test) **by traveller**, so no traveller is in two splits. The model is chosen on validation NDCG@10 and judged on the untouched test set. Selected: **{rp["selected"]}**.')
    cd = pd.DataFrame(rp['candidates'])[['model', 'val_ndcg10', 'test_ndcg5', 'test_ndcg10']]; cd.columns = ['Model', 'Validation NDCG@10', 'Test NDCG@5', 'Test NDCG@10']
    bd = pd.DataFrame(rp['baselines'])[['model', 'test_ndcg5', 'test_ndcg10']]; bd.columns = ['Model', 'Test NDCG@5', 'Test NDCG@10']
    tbl = pd.concat([cd, bd]); tbl = tbl.apply(lambda c: c.map(lambda v: '—' if pd.isna(v) else (f'{v:.3f}' if isinstance(v, float) else v)))
    st.dataframe(tbl, hide_index=True, use_container_width=True)
    im = rp['importance']; fg = go.Figure(go.Bar(x=[i['importance'] for i in im][::-1], y=[i['feature'] for i in im][::-1], orientation='h', marker_color='#0b6b5b'))
    fg.update_layout(height=520, title='Permutation importance: drop in test NDCG@10 when the feature is shuffled', margin=dict(l=0, r=0, t=40, b=0)); st.plotly_chart(fg, use_container_width=True)
    st.markdown('**Cost tiers (K-Means, unsupervised)** — destinations grouped by daily ground cost and flight fare for the chosen departure city.')
    ti = rp['tiers'][st.selectbox('Departure city', list(ORIGINS), format_func=ORIGINS.get, key='tier_origin')]
    st.dataframe(pd.DataFrame(ti).rename(columns={'tier': 'Tier', 'n': 'Cities', 'ground_pp_day': 'Avg ground cost / person-day (PKR)', 'flight': 'Avg flight (PKR)'}), hide_index=True, use_container_width=True,
                 column_config={'Avg ground cost / person-day (PKR)': st.column_config.NumberColumn(format='%d'), 'Avg flight (PKR)': st.column_config.NumberColumn(format='%d')})
    st.warning('**Read this honestly.** The training labels are *simulated*: relevance is a documented rule (budget headroom, visa ease, flight convenience, evidence quality, interest match) plus noise. '
               'No real traveller choices were observed. High NDCG therefore shows the model reproduces that rule and beats “cheapest first” (which ignores visas, flights and interests); '
               'it does not prove it predicts real people. A traveller survey would replace the simulator. The model never overrides the cost rules: over-budget and incomplete destinations are never recommended. '
               f'Trained in {rp["train_seconds"]}s, seed {rp["seed"]}.')


def tab_method():
    st.markdown(f"""
### Method
**Trip cost** = flight × travellers + (accommodation × nights + (food + transport + activities) × days) × person-equivalents × (1 − room-sharing saving) + visa fee × travellers + your reserve.
City prices are per person per day in USD, converted at **PKR {MARKET.fx:,.2f}/USD** ({MARKET.cfg['pkr_per_usd_source']}). Person-equivalents = adults + children × child cost factor (your assumption, default 100%).

**Status.** *Within budget*: total ≤ your threshold (default 90%). *Borderline*: up to 100%. *Over budget*: above. *Incomplete*: a flight, city cost or visa fee is missing; the total is only the known part and the destination is never called affordable.

**Ranking.** Rules decide the status; a learning-to-rank model orders the affordable destinations by a 0-100 match score that combines budget headroom, visa ease, flight convenience, evidence quality and the match with your interests.
**Interest match** = average of the destination’s 0-2 interest scores for the interests you ticked (scaled 0-1), the same rule as the team’s label notebook.

### Data
Snapshot {MARKET.cfg['snapshot_date']}: {MARKET.stats['cities']} cities, {MARKET.stats['countries']} countries, {MARKET.stats['complete_cities']} with all four cost items, {MARKET.stats['flight_quotes']} flight quotes (LHE, ISB, KHI, MUX, PEW), {MARKET.stats['visa_fees']} confirmed visa fees.
Validation: {MARKET.D['validation']['pass']} checks passed, {MARKET.D['validation']['fail']} failed.

### Limitations
- Flight fares are a single-day Google Flights quote; trip type, baggage and taxes were not recorded, so **nothing is rated High confidence**.
- Some flights are priced to a country gateway rather than the exact city (marked on each destination).
- Historical series are relative indices, not observed prices; this tool is **not** a price forecast or regression.
- Interest scores are the team’s annotations; the ranking model learns from simulated travellers, not real ones (see the ML tab).
- Visa fees marked unconfirmed stay blank rather than assumed.
""")


def main():
    global MARKET
    st.set_page_config(page_title='Where can I go?', page_icon='🧭', layout='wide')
    st.markdown(CSS, unsafe_allow_html=True)
    MARKET, ranker = load_everything()
    st.markdown('<div class="hero"><h1>Where can I go?</h1><p>Budget travel planner for Pakistanis: tell us your budget, group and interests, and get destinations ranked by total trip cost, visa and flights.</p></div>', unsafe_allow_html=True)
    t = sidebar(); R = rank(MARKET, ranker, t); c = R['counts']
    m1, m2, m3, m4, m5 = st.columns(5)   # summary counts for the current trip
    m1.metric('Group budget', pkr(R['group_budget'])); m2.metric('Within budget', c['Within budget']); m3.metric('Borderline', c['Borderline'])
    m4.metric('Over budget', c['Over budget']); m5.metric('Incomplete data', c['Incomplete — may fit'] + c['Incomplete — over budget'])
    tabs = st.tabs(['Recommendations', 'Map', 'Destination', 'Compare', 'Trends', 'ML model', 'Method & limits'])
    with tabs[0]: tab_recommend(R, t)
    with tabs[1]: tab_map(R, t)
    with tabs[2]: tab_detail(R, t)
    with tabs[3]: tab_compare(R, t)
    with tabs[4]: tab_trends(R, t)
    with tabs[5]: tab_model(ranker)
    with tabs[6]: tab_method()


main()
