"""Numerically replay every saved primary fit; verify cohorts and figure statistics."""
from common import *
from models import MODEL_NAMES, allocate, predict
from refit_reproducibility import primary_sessions
import json

def main():
    records=[]
    def check(name,condition,detail=None):
        if not bool(condition):raise AssertionError((name,detail))
        records.append(dict(check=name,passed=True,detail=detail))
    b=pd.read_csv(ROOT/'data/analysis_bins.csv');primary=b[b.modeling_cohort]
    fits=pd.read_csv(ROOT/'results/corrected_expected_model_fits.csv')
    saved=pd.read_csv(ROOT/'results/corrected_expected_model_predictions.csv').set_index(['MouseID','model','bin_index'])
    check('245 sessions and 1960 nominal intervals',b.MouseID.nunique()==245 and len(b)==1960)
    check('No duplicated interval keys',not b.duplicated(['MouseID','bin_index']).any())
    check('Eight chronological intervals per session',b.groupby('MouseID').size().eq(8).all())
    check('No AD animals in shared dataframe',not b.excluded_AD.any())
    sessions=b.drop_duplicates('MouseID').set_index('MouseID')
    reference=sessions[sessions.legacy_age_cohort]
    check('Reference cohort has 152 sessions from 111 mice',
          len(reference)==152 and reference.inferred_animal_id.nunique()==111)
    # Registry tags and birth dates link repeat tests even when fluid changes.
    registry=['source_animal_tag','source_birth_date']
    check('Each reference mouse has one registry identity across all tests',
          reference[registry].notna().all().all() and
          reference.groupby(registry).inferred_animal_id.nunique().eq(1).all() and
          reference.groupby('inferred_animal_id')[registry+['Genotype']].nunique().eq(1).all().all())
    october=reference[reference.experiment_date.eq('2020-10-15') & reference.fluid.eq('saccharin')]
    november=reference[reference.experiment_date.eq('2020-11-23') & reference.fluid.eq('sucrose')]
    repeated=october.merge(november,on=registry,suffixes=('_first','_second'),validate='one_to_one')
    check('Both repeat pairs are retained in Fig 2 and only their October tests enter modeling',
          len(repeated)==2 and set(repeated.source_animal_tag)=={"AB'P-F8","AB'P-F9"} and
          repeated.Genotype_first.eq('AB').all() and repeated.Genotype_second.eq('AB').all() and
          repeated.inferred_animal_id_first.nunique()==2 and
          repeated.inferred_animal_id_first.eq(repeated.inferred_animal_id_second).all() and
          repeated.modeling_cohort_first.all() and not repeated.modeling_cohort_second.any())
    ids=primary_sessions(b)
    check('138 modeled mice, one earliest eligible test each',
          primary.MouseID.nunique()==primary.inferred_animal_id.nunique()==138 and
          sessions.loc[ids].Condition_real.value_counts().to_dict()=={'Control':111,'PA':27})
    check('No restricted-feeding animals in model cohort',not primary.excluded_RF.any())
    check('Model cohort is palatable only',primary.fluid.isin(['sucrose','saccharin']).all())
    check('Total intake reconstructs from two bottle columns',np.allclose(b.total_g,b.bottle_A_Consumption+b.bottle_B_Consumption,atol=1e-12,rtol=0))
    positive=b.total_g>0
    check('Preference reconstructs from reward/total loss',np.allclose(b.loc[positive,'preference'],b.loc[positive,'reward_g']/b.loc[positive,'total_g'],atol=1e-12,rtol=0))
    check('Missing ratios retained where denominator is zero',b.loc[~positive,'preference'].isna().all())
    expected_keys=pd.MultiIndex.from_product([ids,MODEL_NAMES],names=['MouseID','model'])
    check('Every modeled mouse has all ten fitted candidates',
          len(fits)==1380 and fits.set_index(['MouseID','model']).index.sort_values().equals(expected_keys.sort_values()))
    check('Every fitted model has an estimate for all eight intervals',
          len(saved)==11040 and saved.index.is_unique and saved.predicted.notna().all() and
          saved.index.sort_values().equals(pd.MultiIndex.from_product([ids,MODEL_NAMES,range(8)]).sort_values()))
    check('Fit convergence and boundary counts',fits.converged.sum()==1379 and fits.at_boundary.sum()==615)
    worst_prediction=0.;worst_loss=0.;replayed=[]
    for mid,g in primary.groupby('MouseID'):
        g=g.sort_values('Time_start');n=allocate(g.total_g.to_numpy(float),1000)
        zt=g.ZT.to_numpy(float);elapsed=g.elapsed_h.to_numpy(float);idx=g.bin_index.to_numpy(np.int64)
        y=g.preference.to_numpy(float);w=g.total_g.to_numpy(float);ok=np.isfinite(y)&(w>0);ww=w[ok]/w[ok].sum()
        for row in fits[fits.MouseID.eq(mid)].itertuples():
            par=np.asarray(json.loads(row.parameters));p=predict(row.model,par,zt,elapsed,idx,n)
            old=saved.loc[(mid,row.model)].reindex(idx)
            worst_prediction=max(worst_prediction,float(np.max(abs(p-old.predicted.to_numpy()))))
            pp=np.clip(p[ok],1e-10,1-1e-10);ce=-np.sum(ww*(y[ok]*np.log(pp)+(1-y[ok])*np.log1p(-pp)))
            worst_loss=max(worst_loss,abs(ce-row.cross_entropy))
            check_n=np.array_equal(old.N_bin.to_numpy(),n)
            if not check_n:raise AssertionError((mid,row.model,'latent allocation changed'))
            if row.k!=len(par):raise AssertionError((mid,row.model,'parameter count'))
            for N in [100,1000,10000]:
                if abs(getattr(row,'pseudo_AIC_'+str(N))-(2*N*ce+2*len(par)))>1e-7:
                    raise AssertionError((mid,row.model,N,'pseudo score'))
            replayed.extend(dict(MouseID=mid,model=row.model,bin_index=int(i),predicted=float(x)) for i,x in zip(idx,p))
    check('Replay all 11040 fitted bin predictions',len(replayed)==11040 and worst_prediction<1e-10,dict(max_absolute_error=worst_prediction,n_predictions=len(replayed)))
    check('Replay all 1380 weighted cross-entropy objectives',worst_loss<1e-10,dict(max_absolute_error=worst_loss))
    eight=fits[~fits.model.isin(['linear_bias','step_bias'])]
    winners=eight.loc[eight.groupby('MouseID').pseudo_AIC_1000.idxmin()]
    counts=winners.model.value_counts().to_dict()
    check('Eight-model winners reproduce exactly',counts=={'full':72,'full_no_swap':37,'reward':16,'reward_no_swap':10,'bias':2,'simple_no_swap':1},counts)
    check('Best fits at or near a parameter bound',winners.at_boundary.sum()==83)
    selected=pd.read_csv(ROOT/'results/model_phase_selected_animals.csv')
    circadian=winners[winners.model.str.startswith(('full','reward'))]
    check('Phase analysis uses the circadian winners from the eight-model comparison',
          len(selected)==135 and set(zip(selected.MouseID,selected.model))==set(zip(circadian.MouseID,circadian.model)))
    resolved=selected[~selected.schedule_unresolved]
    check('Fig 4E and 4F cohort sizes',len(resolved)==108 and resolved.reward_active.sum()==99)
    refined=pd.read_csv(ROOT/'results/model_phase_selected_refinement.csv')
    refined=refined[~refined.schedule_unresolved]
    check('Fig 4D and 4E use the same 108 resolved primary fits',
          len(refined)==108 and set(zip(refined.MouseID,refined.model))==set(zip(resolved.MouseID,resolved.model)))
    cv=pd.read_csv(ROOT/'results/variance_extended_blocked_cv.csv')
    check('Matched 138 animals x 10 models x 4 folds',
          len(cv)==5520 and cv.heldout_weighted_mse.notna().all() and
          cv.set_index(['MouseID','model','fold']).index.sort_values().equals(
              pd.MultiIndex.from_product([ids,MODEL_NAMES,range(4)]).sort_values()))
    cvmean=cv.groupby(['MouseID','model']).heldout_weighted_mse.mean().groupby('model').mean()
    check('Bias has lowest matched held-out mean error',cvmean.idxmin()=='bias',cvmean.sort_values().to_dict())
    # Independently reproduce temporal-variance capture without using its summary.
    prediction=pd.DataFrame(replayed).merge(primary[['MouseID','bin_index','total_g','preference']],on=['MouseID','bin_index'],validate='many_to_one')
    metrics=[]
    for (mid,model),g in prediction.groupby(['MouseID','model']):
        q=g.preference.notna()&g.total_g.gt(0);y=g.loc[q,'preference'].to_numpy();w=g.loc[q,'total_g'].to_numpy();w=w/w.sum()
        metrics.append(dict(MouseID=mid,model=model,mse=np.sum(w*(y-g.loc[q,'predicted'].to_numpy())**2),variance=np.sum(w*(y-np.sum(w*y))**2)))
    m=pd.DataFrame(metrics).groupby('model')[['mse','variance']].mean();r2=1-m.mse/m.variance
    expected=pd.read_csv(ROOT/'results/variance_model_summary.csv').set_index('model').pooled_within_R2
    check('Temporal variance captured recomputes from fitted profiles',np.allclose(r2,expected.reindex(r2.index),atol=1e-10,rtol=0),r2.to_dict())
    day_night=b[b.legacy_age_cohort].groupby(['inferred_animal_id','MouseID','phase']).preference.mean()
    by_mouse=day_night.groupby(['inferred_animal_id','phase']).mean().unstack().sort_index()
    pairs=pd.read_csv(ROOT/'results/figure2C_animal_pairs.csv')
    pairs=pairs[pairs.metric.eq('preference')].set_index('inferred_animal_id').sort_index()
    check('Fig 2C uses one paired preference per mouse, with 93 higher at night',
          len(by_mouse)==111 and by_mouse.index.equals(pairs.index) and
          np.allclose(by_mouse,pairs[by_mouse.columns],atol=1e-12,rtol=0) and
          (by_mouse.Night>by_mouse.Day).sum()==93)
    # Each animal contributes its mean phase vector across all eligible sessions.
    phase=pd.read_csv(ROOT/'results/paired_phases.csv');phase=phase[phase.legacy_age_cohort].dropna(subset=['total_phase','pref_phase'])
    check('Repeated measures retain the same identifiers in the phase table',
          phase.set_index('MouseID').inferred_animal_id.sort_index().equals(reference.inferred_animal_id.sort_index()))
    z=np.column_stack([np.cos(phase.total_phase*np.pi/12),np.sin(phase.total_phase*np.pi/12),np.cos(phase.pref_phase*np.pi/12),np.sin(phase.pref_phase*np.pi/12)])
    units=pd.DataFrame(z,index=phase.inferred_animal_id).groupby(level=0).mean().sort_index();point=units.mean().to_numpy()
    estimate=np.array([np.hypot(*point[:2]),np.hypot(*point[2:])]);fs=pd.read_csv(ROOT/'results/figure2F_phase_bootstrap_summary.csv').set_index('metric')
    check('Phase concentration uses 111 animal units across 152 sessions',len(units)==111 and fs.n_animals.eq(111).all() and len(phase)==152 and np.allclose(estimate,fs.loc[['intake_R','preference_R'],'estimate'],atol=1e-12))
    d=fs.loc['difference_R_intake_minus_preference'];check('Phase-concentration difference interval includes zero',d.ci_low<0<d.ci_high)
    # Current Figure2F: independent reconstruction from the shared raw profiles.
    from phase_lag import animal_vectors,cross_corr
    lag_units=animal_vectors(phase)
    lag_summary=pd.read_csv(ROOT/'results/figure2F_paired_lag_summary.csv').set_index('scope')
    lag_mu=np.angle(np.mean(lag_units.lag_real+1j*lag_units.lag_imag))*12/np.pi
    check('Paired lag matches 111 equal animal units',len(lag_units)==111 and lag_summary.loc['Control_age_all','n_animals']==111 and abs(lag_mu-lag_summary.loc['Control_age_all','mean_lag_h'])<1e-12)
    interval=lag_summary.loc['Control_age_all'];check('Paired lag uncertainty includes zero',interval.ci_low_h<0<interval.ci_high_h)
    curves=[]
    for mid,g in b[b.legacy_age_cohort].groupby('MouseID'):
        g=g.sort_values('bin_index');x=g.total_g.to_numpy(float);y=g.preference.to_numpy(float)
        if np.isfinite(x).all() and np.isfinite(y).all() and np.std(x)>1e-12 and np.std(y)>1e-12:
            for lag,r in zip(range(-12,12,3),cross_corr(x,y)):curves.append(dict(inferred_animal_id=g.inferred_animal_id.iloc[0],lag_h=lag,r=r,MouseID=mid))
    cc=pd.DataFrame(curves);mean=cc.groupby(['inferred_animal_id','lag_h']).r.mean().groupby('lag_h').mean()
    saved_curve=pd.read_csv(ROOT/'results/intake_preference_xcorr_summary.csv');saved_curve=saved_curve[saved_curve.scope.eq('All')].set_index('lag_h')
    check('Current Figure2F reconstructs all eight periodic profile correlations',np.allclose(mean,saved_curve.loc[mean.index,'mean_r'],atol=1e-12))
    check('Cross-correlation uses 149 complete sessions from 111 animals',
          cc.MouseID.nunique()==149 and cc.inferred_animal_id.nunique()==111 and
          saved_curve.n_animals.eq(111).all() and saved_curve.n_sessions.eq(149).all())
    check('Cross-correlation maximum is at +3 h',int(mean.idxmax())==3 and round(mean.loc[3],3)==0.117)
    thresholds=pd.read_csv(ROOT/'results/figure2f_low_intake.csv')
    peak=thresholds[thresholds.lag_h.eq(3)].set_index('exclude_at_or_below_g').sort_index()
    check('Fig 2F low-intake subsets retain equal animal counts across all lags per cutoff',
          len(thresholds)==48 and not thresholds.duplicated(['exclude_at_or_below_g','lag_h']).any() and
          thresholds.groupby('exclude_at_or_below_g').n_animal_ids.nunique().eq(1).all() and
          peak.n_animal_ids.to_dict()=={0.:111,.05:111,.10:111,.25:111,.50:109,1.:93})
    check('Fig 2F +3 h correlation remains positive across cutoffs',
          peak.simultaneous_low.gt(0).all() and np.allclose(peak.loc[[0.,.50,1.],'mean_r'],[.117,.125,.195],atol=.0005,rtol=0))
    zero=thresholds[thresholds.lag_h.eq(0)].set_index('exclude_at_or_below_g').mean_r
    delta=thresholds.mean_r-thresholds.exclude_at_or_below_g.map(zero)
    check('Fig 2F paired contrasts use the zero lag at the same cutoff',
          np.allclose(delta,thresholds.r_difference_vs_zero_lag,rtol=0,atol=1e-12) and
          peak.index[peak.difference_simultaneous_low.gt(0)].tolist()==[1.] and
          peak.difference_simultaneous_high.gt(0).all())
    contrast=pd.read_csv(ROOT/'results/intake_preference_xcorr_vs_zero.csv').query("scope=='All' and lag_h==3").iloc[0]
    check('Selected peak advantage over zero lag remains uncertain',contrast.simultaneous_low<0<contrast.simultaneous_high)
    # Source metadata explains schedule exclusions; no behavioral phase shifts applied.
    light=pd.read_csv(ROOT/'results/light_dark_mouse_audit.csv');light=light[light.modeling_cohort]
    check('Recorded-day-dominant audit uses the revised model cohort',sorted(light.MouseID)==ids and int(light.day_dominant.sum())==27)
    # BH FDR correction replay using an independent SciPy implementation.
    family_file=ROOT/'results/correction_families.json'
    for family in json.loads(family_file.read_text(encoding='utf8')):
        frame=pd.read_csv(ROOT/'results'/(family['table']+'.csv'))
        valid=frame[family['adjusted_column']].notna()
        raw=frame.loc[valid,family['raw_column']].to_numpy(float)
        observed=frame.loc[valid,family['adjusted_column']].to_numpy(float)
        check('BH FDR '+family['table'],np.allclose(observed,stats.false_discovery_control(raw,method='bh'),atol=1e-12,rtol=0))
    entrainment=pd.read_csv(ROOT/'results/figure2IJ_tests.csv')
    afternoon=entrainment[entrainment.metric.eq('pref_phase')&entrainment.condition.eq('RF-afternoon')].iloc[0]
    points=pd.read_csv(ROOT/'results/figure2IJ_phase_points.csv')
    conditions=['Control','PA','RF-morning','RF-afternoon']
    eligible=sessions[sessions.palatable_cohort & sessions.Condition_real.isin(conditions)]
    first=eligible.sort_values(['experiment_date','MouseID']).drop_duplicates(['inferred_animal_id','Condition_real'])
    check('Fig 2I and 2J use the first eligible test per mouse per condition',
          entrainment.n_reference.eq(111).all() and sorted(points.MouseID)==sorted(first.index) and
          points.set_index('MouseID').inferred_animal_id.sort_index().equals(first.inferred_animal_id.sort_index()))
    check('Afternoon RF preference BH q is 0.0272',abs(afternoon.q_bh-.0272)<1e-12)
    # Genotype S1 phase vectors and shortest circular offsets.
    gp=pd.read_csv(ROOT/'results/genotype_phase_inclusions.csv')
    gt=pd.read_csv(ROOT/'results/genotype_vs_control_phase_tests.csv')
    check('Pooled genotype S1 has four comparisons',len(gt)==4)
    check('Genotype S1 Control counts 22 in LD and DD',gp[gp.Genotype.eq('Control')].groupby('lighting').inferred_animal_id.nunique().to_dict()=={'DD':22,'LD':22})
    check('Pooled genotype S1 has 44 Control, 17 AB and 22 VB animals',gp.groupby('Genotype').inferred_animal_id.nunique().to_dict()=={'AB':17,'Control':44,'VB':22})
    check('No repeated animal in pooled genotype comparison',gp.inferred_animal_id.is_unique)
    for row in gt.itertuples():
        a=gp[gp.Genotype.eq(row.genotype)][row.metric].to_numpy()
        b=gp[gp.Genotype.eq('Control')][row.metric].to_numpy()
        za=np.exp(1j*a*np.pi/12).mean();zb=np.exp(1j*b*np.pi/12).mean()
        distance=abs(za-zb)
        delta=(np.angle(za)*12/np.pi-np.angle(zb)*12/np.pi+12)%24-12
        check('Genotype phase vector '+row.lighting+' '+row.metric+' '+row.genotype,abs(distance-row.vector_difference)<1e-12 and abs(delta-row.mean_difference_h)<1e-12)
    out=ROOT/'verification';out.mkdir(exist_ok=True)
    summary={'passed':True,'checks':records,'prediction_replay_sha256':hashlib.sha256(pd.DataFrame(replayed).to_csv(index=False,float_format='%.12g').encode()).hexdigest(),
      'scope':'Saved-parameter numerical replay and cohort/statistical invariants; no optimizer rerun or raw-workbook re-preprocessing.'}
    (out/'numerical_verification.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k!='checks'},indent=2));print(f'{len(records)} checks passed')

if __name__=='__main__':main()
