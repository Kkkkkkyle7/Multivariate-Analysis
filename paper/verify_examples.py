"""Recalculate the worked examples and selected key statistics. Run from the repository."""
import sys
from pathlib import Path
from importlib import import_module
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'code'))
import common_data as cd

def check():
    cd.verify_archive()
    core = cd.load_core4()
    scores = core["main"]
    pair = ["claude-sonnet-5-5_max", "kimi-k3.1-pro-together_max"]
    np.testing.assert_allclose(scores.loc[pair].mean(axis=1)*100, [75.27, 75.35], atol=.005)
    main = import_module("01_core4_scale_cv")
    pca = main.fit_pca(scores.to_numpy())
    p_logit = main.fit_pca(cd.laplace_logit(scores.to_numpy(),main.N_ITEMS_VEC))
    np.testing.assert_allclose([25*a['ev'][0] for a in [pca,p_logit]], [76.23,79.63], atol=.005)
    assert (scores.iloc[:,1]>=.95).sum()==34
    r=cd.load_eci_residuals()
    sqa=r["full_long"].query("benchmark == 'SimpleQA Verified'").set_index("Model")
    sqa=sqa.loc[['Claude Sonnet 5.5','Kimi K3.1 Pro']]
    np.testing.assert_allclose(sqa.performance,[.465,.622])
    np.testing.assert_allclose(sqa.pred_eci_1d*100,[67,57.99],atol=.005)
    cv=main.run_grouped_masked_cv(scores,core["meta_main"]["organization"].to_numpy(),"org_loo")
    cv=cv[cv.method_id.eq("Logit_PCA1_sigmoid")]
    assert len(cv)==216
    np.testing.assert_allclose(np.sqrt(np.mean((cv.prediction-cv.actual)**2))*100,7.76,atol=.005)
    pred=cv[cv.benchmark.eq("simpleqa_verified")].set_index("configuration").loc[pair,"prediction"].to_numpy()*100
    np.testing.assert_allclose(pred,[70.16,64.46],atol=.005)
    d=r['resid9_cc']
    z=(d-d.mean())/d.std()
    labels=r['meta9_cc'].organization
    mask=labels.map(labels.value_counts()).ge(3)
    assert mask.sum()==43
    pcs=z.to_numpy()@np.linalg.svd(z,full_matrices=False)[2][:2].T
    def r_squared(x):
        x=x[mask]; labs=labels[mask]
        within=sum(((x[labs==lab]-x[labs==lab].mean(0))**2).sum() for lab in labs.unique())
        return 1-within/((x-x.mean(0))**2).sum()
    np.testing.assert_allclose([r_squared(pcs),r_squared(z.to_numpy())],[.545,.366],atol=.0005)
    print("Verified the paper's opening comparison, PCA, ECI predictions, two residual R-squared values and held-out predictions.")

if __name__ == "__main__":
    check()
