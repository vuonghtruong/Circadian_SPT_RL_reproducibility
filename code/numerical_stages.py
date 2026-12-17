"""Optional numerical reruns into a new output directory, never the saved reference."""
from common import *
import argparse, json

def table_exports():
    g=pd.read_csv(OUT/'results/group_cosinor.csv').set_index('group')
    phase=pd.read_csv(OUT/'results/paired_phases.csv');phase=phase[phase.legacy_age_cohort]
    rows=[]
    for (sex,age),d in phase.groupby(['Sex','age_group']):
        row=dict(Sex=sex,age_group=age,n=len(d))
        for col,name in [('total_phase','intake'),('pref_phase','preference')]:
            y=d[col].dropna().to_numpy();mu=mean_phase(y)
            row[name+'_circular_mean_h']=mu;row[name+'_wrapped_SEM_h']=stats.sem(wrap_hours(y-mu))
        rows.append(row)
    save_table(pd.DataFrame(rows),'figure2_phase_means_sem')

def model_summaries():
    '''Rebuild selection and sensitivity tables from individual fits and held-out folds.'''
    def read(name):
        return pd.read_csv(OUT/'results'/f'{name}.csv')

    fits=read('corrected_expected_model_fits')
    counts=[]
    for scale in (100,1000,10000):
        best=fits.loc[fits.groupby('MouseID')[f'pseudo_AIC_{scale}'].idxmin()]
        counts.extend(dict(pseudo_count=scale,model=m,n=int(n)) for m,n in best.model.value_counts().items())
    save_table(pd.DataFrame(counts),'pseudo_count_penalty_sensitivity')

    # The main comparison omits the two time-varying Bias controls.
    models=['random','bias','simple','reward','full','simple_no_swap','reward_no_swap','full_no_swap']
    scores=fits.pivot(index='MouseID',columns='model',values='pseudo_AIC_1000')
    winners=scores[models].idxmin(axis=1).rename('model')
    save_table(winners.reset_index(),'model_selection')
    priority=['bias','simple','simple_no_swap','reward','reward_no_swap','full','full_no_swap','random']
    order=winners.map(priority.index).sort_values(kind='stable').index
    save_table(pd.DataFrame(dict(plot_order=np.arange(1,len(order)+1),MouseID=order,
                                best_model=winners.loc[order].values)),'figure3_animal_order')

    audit=read('light_dark_mouse_audit').set_index('MouseID').loc[winners.index]
    folds=read('expected_model_blocked_cv')
    errors=folds.groupby(['MouseID','model']).heldout_weighted_mse.mean().unstack()
    if not errors.index.equals(winners.index) or errors.isna().any().any():
        raise ValueError('Mismatched validation and fit cohorts')
    groups={'All eligible':audit.index,
            'Exclude standard-LD day-dominant':audit.index[~(audit.schedule.eq('standard LD/reference') & audit.day_dominant)],
            'Exclude all day-dominant':audit.index[~audit.day_dominant],
            'Exclude day fraction >=60%':audit.index[~audit.day_fraction_ge_60],
            'Exclude unresolved schedules':audit.index[~audit.source_timing_conflict]}
    counts=[];cv=[]
    for label,ids in groups.items():
        freq=winners.loc[ids].value_counts()
        counts.extend(dict(analysis=label,model=m,n=freq.get(m,0),n_animals=len(ids)) for m in models)
        for model,values in errors.loc[ids].items():
            cv.append(dict(analysis=label,model=model,n=len(ids),mean_mse=values.mean(),sem=values.sem()))
    save_table(pd.DataFrame(counts),'light_dark_sensitivity_model_counts')
    save_table(pd.DataFrame(cv),'light_dark_sensitivity_cv')


def adjustment_summary():
    '''Compare the two adjustments on the same tests in the current sample.'''
    from statsmodels.stats.multitest import multipletests
    keys={'figure1B_tests':['fluid'],'figure1B_vs_water_tests':['fluid'],
          'figure2C_tests':['metric'],'figure2DE_tests':['metric','Sex'],
          'figure2IJ_tests':['metric','condition'],'figure3A_tests':['model'],
          'figure2F_paired_lag_summary':['scope']}
    rows=[]
    for family in json.loads((OUT/'results/correction_families.json').read_text()):
        name=family['table']
        if name not in keys:continue
        f=pd.read_csv(OUT/'results'/f'{name}.csv').dropna(subset=[family['adjusted_column']])
        p=f[family['raw_column']].to_numpy()
        q=f[family['adjusted_column']].to_numpy()
        assert len(p)==family['n_tests'] and np.allclose(q,bh(p))
        holm=multipletests(p,method='holm')[1]
        for (_,r),raw,h,b in zip(f.iterrows(),p,holm,q):
            label='; '.join(f'{k}={r[k]}' for k in keys[name])
            rows.append(dict(table=name,comparison=label,p=raw,previous_Holm=h,q_BH=b,
                             previous_significant=h<.05,BH_significant=b<.05))
    save_table(pd.DataFrame(rows),'BH_FDR_comparison')


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['statistics','refit','sensitivity','phases','lag']);a=p.parse_args()
    bins=pd.read_csv(OUT/'data/analysis_bins.csv')
    if a.stage=='statistics':
        from statistics import compute_statistics
        from panel_statistics import compute_panel_statistics
        from bootstrap_phase_revision_20260916 import build
        from validation import fitted_predictive_checks,state_space_forecast
        import variance_revision_20260916 as variance
        compute_statistics(bins);compute_panel_statistics(bins);build()
        fitted_predictive_checks(bins);state_space_forecast(bins)
        # This stage recomputes descriptive summaries from saved matched folds.
        # It does not implicitly run a new optimizer because cache paths changed.
        variance.extend_cv=lambda:pd.read_csv(OUT/'results/variance_extended_blocked_cv.csv')
        variance.calculate();table_exports()
        from phase_lag import main as phase_lag
        phase_lag(OUT,OUT/'results')
        import runpy
        runpy.run_path(str(Path(__file__).with_name('genotype_phase_comparisons.py')),run_name='__main__')
        from export_tables import main as export_tables
        export_tables()
        model_summaries();adjustment_summary()
    elif a.stage=='lag':
        from phase_lag import main as phase_lag
        phase_lag(OUT,OUT/'results');adjustment_summary()
    elif a.stage=='refit':
        from models import model_refits
        from variance_revision_20260916 import extend_cv
        model_refits(bins);extend_cv(force=True);model_summaries()
    elif a.stage=='sensitivity':
        from models import illustrative_simulations,null_controls,recovery_and_sensitivity
        illustrative_simulations();null_controls(bins)
        recovery_and_sensitivity(bins,pd.read_csv(OUT/'results/corrected_expected_model_fits.csv'))
    elif a.stage=='phases':
        from model_phase_analysis import derive,nuisance_profiles,summarize_profiles,refine_selected_phases
        b,t,s=derive();profiles=nuisance_profiles(b,t,s)
        summarize_profiles(profiles,s);refine_selected_phases(b,s,profiles)
    (OUT/'run_scope.json').write_text(json.dumps({'stage':a.stage,'input':'data/analysis_bins.csv','seed':SEED,
       'note':'Numerical rerun. Optimizer differences may change results across dependency versions; saved references are preserved.'},indent=2))

if __name__=='__main__':main()
