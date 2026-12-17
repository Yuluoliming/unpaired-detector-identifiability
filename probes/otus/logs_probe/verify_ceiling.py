import sys, json
import numpy as np
sys.path.insert(0, r"scripts_bench")
import bench_common as bc

d = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/bayes_reference/results.json"))
for s in ("jpsi","upsilon1s","z"):
    r = d["samples"][s]["reference"]
    prior = np.array(r["prior_diag"]); noise = np.array(r["noise_diag"])
    print(s, "median noise/prior per coord:", np.round(np.median(noise/prior),5),
          " range:", np.round(np.min(noise/prior),5), np.round(np.max(noise/prior),5))

# independent verification: LGN identity error vs direct identity error on the same replay data
for s in ("jpsi","upsilon1s","z"):
    replay = bc.load_replay(s, split=0)
    mask = bc.replay_matched_mask(replay)
    truth = replay["truth"]; reco = replay["reco"]
    std = truth.std(axis=0)
    # single-draw identity error, averaged over draws, using only matched draws
    sq = np.zeros_like(truth)
    count = np.zeros(len(truth))
    for k in range(reco.shape[0]):
        m = mask[k]
        sq[m] += ((reco[k, m] - truth[m]) / std) ** 2
        count[m] += 1
    direct = float(np.sqrt(np.mean(sq[count>0] / count[count>0, None])))
    lgn = d["samples"][s]["reference"]["identity_error"]
    print(s, "direct identity error on replay %d: %.5f   LGN identity: %.5f   rel %.2e" %
          (count.sum(), direct, lgn, abs(direct-lgn)/direct))

# per-muon log-pT within-event scatter on replay vs card law (Lead cross-check)
for s in ("jpsi","upsilon1s","z"):
    replay = bc.load_replay(s, split=0)
    mask = bc.replay_matched_mask(replay)
    truth = replay["truth"]; reco = replay["reco"]
    pts_t = bc.muon_pt(truth); eta_t = np.abs(bc.muon_eta(truth))
    res = np.full((reco.shape[0], len(truth), 2), np.nan)
    for k in range(reco.shape[0]):
        m = mask[k]
        r, _ = bc.per_muon_logpt_residual(truth[m], reco[k, m])
        res[k, m] = r
    ok = np.isfinite(res)
    within = np.zeros((len(truth),2)); cnt=np.zeros((len(truth),2))
    for k in range(res.shape[0]):
        mm=ok[k]
        within[mm]+=res[k,mm]; cnt[mm]+=1
    mean = within/np.maximum(cnt,1)
    var = np.zeros((len(truth),2)); 
    for k in range(res.shape[0]):
        mm=ok[k]
        var[mm]+=(res[k,mm]-mean[mm])**2
    var = var/np.maximum(cnt-1,1)
    sel = cnt[:,0]>=8
    meas = np.sqrt(np.nanmean(var[sel],axis=0))
    card = bc.card_sigma_logpt(eta_t[sel], pts_t[sel])
    print(s, "within-event per-muon logpt scatter measured (mu-,mu+):", np.round(meas,5),
          " card median:", np.round(np.nanmedian(card,axis=0),5),
          " ratio:", np.round(meas/np.nanmedian(card,axis=0),4))
