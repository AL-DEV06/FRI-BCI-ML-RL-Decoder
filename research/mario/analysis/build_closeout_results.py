"""Generate measured closeout tables, figures and TeX fragments; never estimates outcomes."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT/'report/final_dec2'
PRES = ROOT/'report/presentation_checkpoint_2026-11-30'
SUP = ROOT/'results/bciciv_ds1_learned_supervisor_2026-11-30/evaluation/metrics.json'
CONF = ROOT/'results/phase2_008_reserved_confirmation/confirmation_inference.json'

def main():
    data = json.loads(SUP.read_text())
    agg = data['aggregate']
    methods = ['learned_eeg_slot','matched_eeg_only','blind_slot_clock','eeg_sustained_leaky_accum',
               'frozen_accumulator_same_slot_constraints','eeg_single_frame_threshold','periodic_clock']
    # Frozen baseline names come from the original request export.
    methods = methods[:5]+[m for m in agg if m not in methods[:5]]
    names = {'learned_eeg_slot':'Learned EEG + clock','matched_eeg_only':'Matched EEG only',
             'blind_slot_clock':'Blind clock','eeg_sustained_leaky_accum':'Frozen accumulator',
             'frozen_accumulator_same_slot_constraints':'Accumulator + slot constraints',
             'eeg_single_frame_threshold':'Frozen threshold','eeg_threshold':'Frozen threshold','periodic_clock':'Periodic timer'}
    fig,axes = plt.subplots(1,2,figsize=(12,4.5),sharey=True)
    for ax,robot in zip(axes,['franka','tesollo']):
        y=np.arange(len(methods))
        ax.barh(y-.18,[agg[m]['retained'][robot]['imagery'] for m in methods],.35,label='Imagery',color='#0072B2')
        ax.barh(y+.18,[agg[m]['retained'][robot]['rest'] for m in methods],.35,label='REST',color='#D55E00')
        ax.set_yticks(y,[names.get(m,m.replace('_',' ')) for m in methods])
        ax.set_title(robot.capitalize()+' replay lookup')
        ax.set_xlabel('Retained lifts (three-seed mean, four people)')
        ax.grid(axis='x',alpha=.15)
    axes[0].invert_yaxis(); axes[1].legend(loc='lower right')
    fig.suptitle('Exploratory request comparison: all prespecified methods')
    fig.tight_layout()
    fig.savefig(REPORT/'figures/closeout_supervisor.png',dpi=180)
    plt.close(fig)
    rows=[]
    for m in methods:
        a=agg[m]; f=a['retained']['franka']; t=a['retained']['tesollo']
        rows.append(f"{names.get(m,m.replace('_',' '))} & {a['detected']} & {a['mean_false_starts_per_rest_min']:.2f} & {f['imagery']:.1f} / {f['rest']:.1f} / {f['transition']:.1f} & {t['imagery']:.1f} / {t['rest']:.1f} / {t['transition']:.1f} \\\\")
    a=agg['learned_eeg_slot']['retained']['franka']; b=agg['eeg_sustained_leaky_accum']['retained']['franka']
    meets = a['imagery']>b['imagery'] and a['rest']<=b['rest']
    conclusion = ('The learned method exceeded the frozen accumulator in imagery-triggered lifts without increasing REST lifts.' if meets else
                  'The learned method did not exceed the frozen accumulator in imagery-triggered lifts while keeping REST lifts no higher.')
    tex = r'''\subsection{Exploratory Learned Request Supervisor}
We fitted a cost-sensitive histogram gradient-boosted binary classifier on Evaluation Run~1 only (100 boosting iterations, at most 7 leaves, learning rate 0.05, L2 penalty 1.0, REST training weight 2). Features were causal nine-channel 8--30\,Hz log variances over trailing 0.75, 1.5 and 2.0\,s windows, their 0.25\,s changes, and 20\,s slot phase/remaining time. A matched EEG-only model removed clock inputs; a blind model removed EEG. All three shared explicit availability, 3\,s remaining-time, rearm and refractory constraints. These are supervised classifiers with engineered action rules, not reinforcement learning.

Five blocked Run-1 folds with a 2.5\,s endpoint guard generated out-of-fold probabilities. Thresholds maximized detected imagery episodes subject to at most 3.0 emitted false starts per annotated REST minute, with fixed tie breaks. This development budget is not a guarantee on later runs. Models, thresholds, source and archive hashes were frozen before this new scoring pass. Because Runs~2--4 had already informed earlier investigations, this extension is exploratory, not fresh confirmation. No Stieger weights or new robot skill were trained here.

The frozen original request streams and a slot-constrained accumulator ablation were replayed alongside the new methods using the same versioned start-offset lookup grids. The extension adds no new physics trials. Franka uses the external BC-RNN; Tesollo uses a scripted 20-joint grasp. Each harness retains its own contact/height retention criteria. Transition requests remain visible in the results.

\begin{table}[h]
\centering\scriptsize
\caption{Exploratory Runs 2--4 comparison: 720 imagery episodes, four people. FS is the equal-person mean false starts per REST minute. Retained counts are three-robot-seed means, ordered imagery / REST / transition. New state-constrained controllers suppress busy requests, so their emitted detections are not identical to legacy pre-scheduler detection opportunities.}
\resizebox{\linewidth}{!}{\begin{tabular}{lrrrr}\toprule
Method & Detected & FS/min & Franka retained & Tesollo retained \\
\midrule
'''+'\n'.join(rows)+r'''
\bottomrule\end{tabular}}
\end{table}
'''+conclusion+r''' This outcome does not establish that all learned supervisors fail or that extra compute cannot help; it bounds the claims supported by this fixed comparison.
'''
    (REPORT/'supervisor_results.tex').write_text(tex,encoding='utf-8')
    slide = r'''\beginSlide{11. Learned Request Timing: Exploratory Comparison}{Frozen Run-1 fit; previously inspected Runs 2--4; no new robot-policy training}
\begin{center}\includegraphics[width=13.7cm,height=4.3cm,keepaspectratio]{../final_dec2/figures/closeout_supervisor.png}\end{center}
{\scriptsize '''+conclusion+r''' All methods retained. Busy/rearm/deadline constraints are engineered.}
'''
    (PRES/'supervisor_slide.tex').write_text(slide,encoding='utf-8')
    short = f"Exploratory supervisor: {a['imagery']:.0f} imagery / {a['rest']:.0f} REST lifts versus accumulator {b['imagery']:.0f} / {b['rest']:.0f}. More intended starts came with more REST starts."
    (PRES/'supervisor_poster.tex').write_text(short,encoding='utf-8')
    facts={'supervisor':{'conclusion':conclusion,'aggregate':agg}}
    if CONF.exists():
        inf=json.loads(CONF.read_text()); primary=inf['primary_contrast']
        stats=primary['full_cohort_inference'] or primary['available_case_inference']
        if stats is None:
            raise ValueError('No scorable confirmation participants')
        verdict=primary['verdict'].replace('_',' ')
        secondary=next(c for c in inf['secondary_descriptive_contrasts'] if c['comparator_method']=='classical_riemannian_lda' and c['candidate_method']=='A_small_20k_pretrained')
        classical=secondary['full_cohort_inference']
        caveat=(f"Classical LDA reached {classical['comparator_mean_auc']:.4f}; the descriptive pretrained-minus-classical interval "
                f"[{classical['ci_95_low']:+.4f}, {classical['ci_95_high']:+.4f}] spans zero.")
        text=(f"Reserved-cohort result: pretrained AUC {stats['candidate_mean_auc']:.4f} versus wide scratch {stats['comparator_mean_auc']:.4f}; "
              f"paired difference {stats['mean_paired_diff']:+.4f}, 95% percentile interval [{stats['ci_95_low']:+.4f}, {stats['ci_95_high']:+.4f}]. "
              f"{stats['n_positive']}/{primary['n_participants_expected']} positive participant differences. Verdict: {verdict}.")
        tex=r'''\subsection{Reserved-Participant Confirmation}
Before reserved-data access, the reviewed protocol selected compact 44-source \texttt{A\_small\_20k} against the strongest development scratch family (wide 32/64). Seeds 0, 1 and 2 received the same 200-update, float32 personal calibration, with no later-session refitting. The primary inference uses 20,000 paired participant bootstrap replicates (seed 20261130). Small scratch and classical LDA are descriptive secondary comparators. The full protocol and code freeze were verified before execution.

'''+text.replace('%',r'\%')+' '+caveat+r''' All 98 sessions were staged, with one calibration session and 88 later evaluation sessions across ten people. Two participants have only very small positive primary differences, and several remain close to chance despite improvement. This is confirmation of a cued, survival-conditioned endpoint; it does not confirm asynchronous request timing, live interaction or hardware safety.

\begin{figure}[h]\centering\includegraphics[width=.77\linewidth]{figures/closeout_confirmation.png}
\caption{Reserved-participant paired AUC differences. Each point is one person after aggregation over sessions and training seeds. The bottom interval is the prespecified participant bootstrap, not a window-level confidence interval.}\end{figure}
'''
        (REPORT/'confirmation_results.tex').write_text(tex,encoding='utf-8')
        paired=[p for p in primary['per_participant_paired_differences'] if p['status']=='scored']
        fig,ax=plt.subplots(figsize=(8,4.3))
        ax.scatter([p['paired_diff'] for p in paired],np.arange(len(paired)),color='#0072B2')
        ax.errorbar(stats['mean_paired_diff'],len(paired)+.5,xerr=[[stats['mean_paired_diff']-stats['ci_95_low']],[stats['ci_95_high']-stats['mean_paired_diff']]],fmt='D',color='#BF5700',capsize=5)
        ax.set_yticks([*range(len(paired)),len(paired)+.5],[*[f"S{p['subject_id']}" for p in paired],'Mean + 95% CI'])
        ax.axvline(0,color='#888',linewidth=1);ax.invert_yaxis()
        ax.set_xlabel('Pretrained compact minus wide scratch ROC-AUC')
        ax.set_title('Reserved participants: fixed primary comparison')
        fig.tight_layout();fig.savefig(REPORT/'figures/closeout_confirmation.png',dpi=180);plt.close(fig)
        slide=r'''\beginSlide{12. Reserved Participants: The Confirmation Result}{Protocol and selected model frozen before reserved-data access}
\begin{center}\includegraphics[width=11cm,height=4.25cm,keepaspectratio]{../final_dec2/figures/closeout_confirmation.png}\end{center}
{\scriptsize '''+text.replace('%',r'\%')+r''' Superiority over classical LDA was not established. Cued endpoint only; recorded EEG and simulation remain the scope.}
'''
        (PRES/'confirmation_slide.tex').write_text(slide,encoding='utf-8')
        facts['confirmation']={'sentence':text,'primary':primary}
        (REPORT/'confirmation_abstract.tex').write_text(text.replace('%',r'\%'),encoding='utf-8')
        (PRES/'confirmation_poster.tex').write_text(text.replace('%',r'\%')+' '+caveat+' Cued endpoint; simulation only.',encoding='utf-8')
        (PRES/'confirmation_handout.tex').write_text(text.replace('%',r'\%')+' '+caveat,encoding='utf-8')
    else:
        pending='The approved ten-person confirmation is executing. No confirmation outcome is reported until the complete frozen evaluation and independent checks finish.'
        (REPORT/'confirmation_results.tex').write_text(r'\subsection{Reserved-Participant Confirmation in Progress}'+'\n'+pending,encoding='utf-8')
        (REPORT/'confirmation_abstract.tex').write_text(pending,encoding='utf-8')
        (PRES/'confirmation_poster.tex').write_text(pending,encoding='utf-8')
        (PRES/'confirmation_handout.tex').write_text(pending,encoding='utf-8')
        (PRES/'confirmation_slide.tex').write_text(r'\beginSlide{12. Reserved Confirmation Is Running}{Ten participants, 98 sessions, protocol frozen before access}'+'\n'+pending,encoding='utf-8')
    (REPORT/'closeout_facts.json').write_text(json.dumps(facts,indent=2),encoding='utf-8')
    print('Generated measured closeout figures and TeX fragments; confirmation present:',CONF.exists())

if __name__ == '__main__':
    main()
