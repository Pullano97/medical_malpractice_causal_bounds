from pathlib import Path
import numpy as np
import pandas as pd
from statsmodels.duration.hazard_regression import PHReg
P = Path(__file__).resolve().parent / 'results'

def close(actual, expected, atol=1e-08):
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=0, equal_nan=True)


def main():
    s = pd.read_csv(P / 'checkmate057_reconstructed.csv')
    assert len(s) == 582
    assert s.groupby('arm').size().to_dict() == {'docetaxel': 290, 'nivolumab': 292}
    assert s.groupby('arm').event.sum().to_dict() == {'docetaxel': 222, 'nivolumab': 191}
    summary = pd.read_csv(P / 'clinical_summary.csv').set_index('arm')
    close(summary.loc[['nivolumab', 'docetaxel'], 'median_KM'], [12.1, 9.33])
    risk = pd.read_csv(P / 'at_risk_audit.csv')
    assert len(risk) == 20 and (risk.difference == 0).sum() == 17 and (risk.difference.abs().max() == 3)
    hr = PHReg(s.time, (s.arm == 'nivolumab').astype(int).to_numpy()[:, None], status=s.event, ties='efron').fit()
    close(np.exp(hr.params), [0.74938854])
    bands = pd.read_csv(P / 'clinical_bands.csv').pivot(index='month', columns='arm', values='KM_survival')
    close(bands.loc[12, ['nivolumab', 'docetaxel']], [0.5028257755706592, 0.3917056881026886])
    close(max(0, (bands.docetaxel - bands.nivolumab).max()), 0.056605789, atol=1e-08)
    c = pd.read_csv(P / 'clinical_recomputed.csv')
    for a, b, d, expected in [(0, 12, 12, [[np.nan, 0.387139, 0.440058], [np.nan, 0.430925, 0.482062], [0.347069, 0.533093, 0.580069], [0.826616, 1, 1]]), (6, 12, 6, [[np.nan, 0.886753, 1], [np.nan, 0.987047, 1], [0.705802, 1, 1], [1, 1, 1]])]:
        part = c.query('a==@a and b==@b and d==@d').pivot(index='eps', columns='method', values='U')
        close(part.loc[[0, 0.03, 0.1, 1], ['nominal', 'KM_bootstrap', 'DKW']], expected, atol=1e-06)
    close(c.L.dropna(), np.zeros(c.L.notna().sum()))
    r = pd.read_csv(P / 'reconstruction_sensitivity.csv')
    close(r.query('rho==0.05 and eps==0.1').set_index('method').loc[['nominal', 'bootstrap'], 'U'], [0.472615, 0.632863], atol=1e-06)
    p = pd.read_csv(P / 'published_point_bounds.csv')
    close(p.query('eps==0.1').set_index('source').loc[['primary_nominal', 'primary_reported_CIs'], 'U'], [0.360655737704918, 0.492537313432836], atol=1e-08)
    conv = pd.read_csv(P / 'continuous_bounds.csv')
    assert len(conv) == 54
    cols = ['L_lower', 'L_upper', 'U_lower', 'U_upper']
    close(conv.query('d==5.5 and eps_global==0.03 and mesh==1')[cols].iloc[0], [0, 0.7, 0.9, 0.9])
    close(conv.query('d==5.5 and eps_global==0.03 and mesh==0.03125')[cols].iloc[0], [0.3, 0.35, 0.9, 0.9])
    local = pd.read_csv(P / 'local_bounds.csv')
    close(local.query('eps_global==0.09 and eps_local==0.03')[cols].iloc[0], [0.77, 0.77, 1, 1])
    m = pd.read_csv(P / 'simulation_summary.csv')
    assert len(m) == 30 and m.R.eq(100).all()
    assert pd.read_csv(P / 'extended_simulations.csv').shape[0] == 3000
    names = ['Weibull_independent', 'crossing_curves', 'rare_observed_interval', 'informative_censoring', 'positive_lower_bound']
    expected = [[(38, 95, 0.45943551), (50, 100, 0.47958658)], [(31, 69, 0.41183971), (49, 82, 0.4040918)], [(97, 97, 1), (100, 100, 1)], [(30, 91, 0.39057531), (54, 100, 0.4231868)], [(18, 74, 0.23556668), (24, 91, 0.22692529)]]
    for name, targets in zip(names, expected):
        for n, target in zip([150, 600], targets):
            row = m.query('scenario==@name and n==@n and method=="KM_plugin"').iloc[0]
            close(row[['covered', 'feasible', 'width']].astype(float), target, atol=1e-07)
    assert m.query('method!="KM_plugin"').covered.eq(100).all()
    z = pd.read_csv(P / 'stress_censoring.csv')
    assert len(z) == 600
    means = z.query('n==600').groupby('method')[['L', 'U']].mean()
    close(means.loc[['KM_plugin', 'KM_bootstrap', 'DKW']], [[0.789495, 0.789495], [0.685166, 0.884538], [0, 0.999942]], atol=1e-06)
    assert z.query('method=="DKW"').covers.all()
    assert not z.query('method=="KM_bootstrap" or method=="KM_plugin"').covers.any()
    assert z.query('n==150 and method=="KM_bootstrap"').false_robust_positive.sum() == 78
    assert z.query('n==600 and method=="KM_bootstrap"').false_robust_positive.sum() == 100
    for name in ['causal_attribution', 'survival_couplings', 'transport_geometry', 'monotonicity_sensitivity', 'statistical_performance', 'oncology_survival', 'medicolegal_protocol']:
        assert (P / (name + '.png')).stat().st_size > 10000
    print('Clinical reconstruction, identification bounds, convergence, Monte Carlo results, stress test and all seven figures verified.')


if __name__ == '__main__':
    main()
