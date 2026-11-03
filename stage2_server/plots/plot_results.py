"""PNG/PDF figures from completed Stage 2 outputs, never placeholder results."""
import argparse, csv, hashlib, json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ORDER=['none','prompt_gt','category_oracle','category_predicted','intensity','combined','shuffled_label','random']
COLORS=dict(category_oracle='tab:blue',category_predicted='tab:orange',combined='tab:green',
            intensity='tab:red',random='tab:purple',shuffled_label='tab:brown',none='0.2',prompt_gt='0.5')
LABELS={'none':'No intervention','prompt_gt':'Gold-label prompt','category_oracle':'Category (oracle)',
        'category_predicted':'Category (predicted)','intensity':'Intensity (exploratory)',
        'combined':'Combined','shuffled_label':'Shuffled labels','random':'Random controls'}
PRIMARY=['category_predicted','intensity','combined']
SCORES=['empathy','appropriateness','helpfulness']


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def render(run):
    run=Path(run);out=run/'figures';out.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
        'axes.grid':True,'grid.alpha':.3,'axes.axisbelow':True,'figure.facecolor':'white'})
    inputs={};created=[]
    def save(fig,name):
        fig.tight_layout()
        for ext in ('png','pdf'):
            p=out/(name+'.'+ext);fig.savefig(p,dpi=250,bbox_inches='tight');created.append(p.name)
        plt.close(fig)
    def source(path):
        inputs[str(path.relative_to(run))]=digest(path)
        return json.loads(path.read_text())
    validation=run/'validation/analysis.json'
    if validation.exists():
        analysis=source(validation);config=source(run/'validation/generation_config.json')
        fig,axes=plt.subplots(1,4,figsize=(16,4.2))
        for ax,metric in zip(axes,['composite','coherence','words','repeated_trigram_rate']):
            for cond in ORDER:
                rows=sorted((r for r in analysis['table'] if r['condition']==cond and r.get(metric) is not None),key=lambda r:r['alpha'])
                if not rows:continue
                if cond in ('none','prompt_gt'):
                    ax.axhline(rows[0][metric],color=COLORS[cond],ls='--' if cond=='none' else ':',label=LABELS[cond])
                else:ax.plot([r['alpha'] for r in rows],[r[metric] for r in rows],'-o',color=COLORS[cond],label=LABELS[cond],ms=4)
            ax.set_title(metric.replace('_',' ').capitalize());ax.set_xlabel('Steering strength ('+config['unit_name']+' units)')
        axes[0].legend(fontsize=7);fig.suptitle('Validation strength sweep — automated judge; intensity exploratory')
        save(fig,'validation_strength_sweep')
    test=run/'test/analysis.json'
    if test.exists():
        analysis=source(test);table=[r for c in ORDER for r in analysis['table'] if r['condition']==c]
        fig,axes=plt.subplots(1,3,figsize=(15,4.7))
        for ax,metric in zip(axes,SCORES):
            rows=[r for r in table if r.get(metric) is not None]
            ax.barh([LABELS[r['condition']] for r in rows],[r[metric] for r in rows],color=[COLORS[r['condition']] for r in rows])
            ax.set_xlim(0,5);ax.set_xlabel('Mean automated score (1–5)');ax.set_title(metric.capitalize());ax.invert_yaxis()
        fig.suptitle('Test response quality — automated proxy, pending human validation');save(fig,'test_quality_comparison')
        fig,axes=plt.subplots(1,3,figsize=(16,5))
        for ax,metric in zip(axes,SCORES):
            labels=[]
            for cond in PRIMARY:
                for reference in ('vs_none','vs_random'):
                    item=analysis['comparisons'].get(cond,{}).get(reference,{}).get(metric)
                    if not item:continue
                    y=len(labels);labels.append(LABELS[cond]+(' vs none' if reference=='vs_none' else ' vs random'))
                    ax.hlines(y,*item['ci95'],color=COLORS[cond],lw=2)
                    ax.scatter(item['diff'],y,color=COLORS[cond],marker='o' if reference=='vs_none' else 's')
            ax.set_yticks(range(len(labels)),labels,fontsize=8);ax.axvline(0,color='0.3',ls='--');ax.invert_yaxis()
            ax.set_title(metric.capitalize());ax.set_xlabel('Paired mean difference; 95% conversation-bootstrap CI')
        fig.suptitle('Test steering effects — automated judge; intensity exploratory');save(fig,'test_effect_sizes')
        outcomes=analysis.get('pairwise_vs_none',{})
        names=[c for c in ORDER if c in outcomes and outcomes[c].get('overall')]
        if names:
            fig,ax=plt.subplots(figsize=(10,5));left=np.zeros(len(names))
            for key,color in [('win','#59a14f'),('tie','#bab0ac'),('loss','#e15759')]:
                values=np.array([outcomes[c]['overall'].get(key,0)/max(sum(outcomes[c]['overall'].values()),1) for c in names])
                ax.barh([LABELS[c] for c in names],values,left=left,label=key,color=color);left+=values
            ax.set_xlim(0,1);ax.set_xlabel('Fraction of parsed automated comparisons');ax.legend();ax.invert_yaxis()
            ax.set_title('Pairwise outcomes against no intervention\nRandom-control sets pooled descriptively')
            save(fig,'test_pairwise_outcomes')
        items=run/'test/per_item.csv';inputs[str(items.relative_to(run))]=digest(items)
        rows=list(csv.DictReader(items.open()));base={r['id']:r for r in rows if r['condition']=='none'}
        fig,ax=plt.subplots(figsize=(9,5));rng=np.random.default_rng(42)
        groups=[('Low (1–3)',lambda x:x<=3),('High (4)',lambda x:x==4),('Very high (5)',lambda x:x==5)]
        for cond in PRIMARY:
            means=[];lower=[];upper=[]
            for label,predicate in groups:
                values=[float(r['composite'])-float(base[r['id']]['composite']) for r in rows
                    if r['condition']==cond and r['id'] in base and r['composite'] and base[r['id']]['composite'] and predicate(float(r['intensity']))]
                if not values:means.append(np.nan);lower.append(np.nan);upper.append(np.nan);continue
                values=np.asarray(values);means.append(float(values.mean()))
                boot=values[rng.integers(0,len(values),size=(2000,len(values)))].mean(1)
                lo,hi=np.percentile(boot,[2.5,97.5]);lower.append(lo);upper.append(hi)
            x=np.arange(3)+(PRIMARY.index(cond)-1)*.06
            ax.plot(x,means,'-o',label=LABELS[cond],color=COLORS[cond])
            ax.vlines(x,lower,upper,color=COLORS[cond],lw=1.5)
        ax.axhline(0,color='0.3',ls='--');ax.set_xticks(range(3),[x[0] for x in groups]);ax.legend(fontsize=8)
        ax.set_xlabel('Input emotional intensity');ax.set_ylabel('Composite difference vs no intervention (95% CI)')
        ax.set_title('Intensity interaction — automated judge; intensity features exploratory');save(fig,'test_intensity_interaction')
        fig,axes=plt.subplots(1,2,figsize=(13,4.8))
        for ax,metric in zip(axes,['words','repeated_trigram_rate']):
            ax.barh([LABELS[r['condition']] for r in table],[r[metric] or 0 for r in table],color=[COLORS[r['condition']] for r in table])
            ax.set_title(metric.replace('_',' ').capitalize());ax.invert_yaxis()
        fig.suptitle('Response-length and repetition checks');save(fig,'test_response_diagnostics')
    human=run/'human_eval/summary.json'
    if human.exists():
        summary=source(human);conditions=summary.get('conditions',{})
        usable=[c for c,d in conditions.items() if any(np.isfinite(d.get(s,{}).get('condition',np.nan)) for s in SCORES)]
        if usable:
            fig,axes=plt.subplots(1,3,figsize=(14,5))
            for ax,s in zip(axes,SCORES):
                x=np.arange(len(usable))
                ax.bar(x-.18,[conditions[c][s]['condition'] for c in usable],.36,label='Steered/reference')
                ax.bar(x+.18,[conditions[c][s]['none'] for c in usable],.36,label='No intervention')
                ax.set_xticks(x,[LABELS.get(c,c) for c in usable],rotation=35,ha='right',fontsize=8);ax.set_ylim(0,5);ax.set_title(s.capitalize())
            axes[0].legend(fontsize=8);fig.suptitle('Observed human ratings — descriptive means');save(fig,'human_quality_comparison')
    manifest={'inputs_sha256':inputs,'figures':created,'source_sha256':digest(__file__),
              'human_figures':'generated only when a human summary with finite ratings exists'}
    (out/'figure_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(manifest),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run-dir',required=True);render(p.parse_args().run_dir)
