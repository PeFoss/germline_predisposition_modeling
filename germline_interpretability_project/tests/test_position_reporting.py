"""Direct EHR formatting and auditable plot inputs without model dependencies."""
from datetime import datetime
import ast
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import json
import os
import shutil
import unittest
import numpy as np
import pandas as pd
from germline_ablation.data.records import build_patient_record
from germline_interpretability.config import AnalysisSettings
from germline_interpretability.analyses.positions import analyze_ig_positions
from germline_interpretability.analyses.modalities import summarize_modalities
from germline_interpretability.reporting.data import write_plot_catalogue
from germline_interpretability.reporting.plots import (
    empty_plot, plot_attention, plot_signed_values, plot_representations,
    plot_time, plot_agreement, plot_modalities, plot_token_distributions,
)

class Event(dict):
    def __init__(self,code,date,table,**kwargs):
        super().__init__(table=table,**kwargs)
        self.code=code
        self.time=datetime.fromisoformat(date) if date else None

class PositionReportingChecks(unittest.TestCase):
    def test_input_starts_at_demographics_without_task_or_history_prefix(self):
        subject=SimpleNamespace(events=[Event('MEDS_BIRTH','1980-01-01','person'),
            Event('PPI/GenderIdentity_Woman',None,'person'),
            Event('ICD10CM/C00','2019-01-01','condition'),
            Event('RxNorm/med','2021-01-01','drug_exposure')])
        lookup=SimpleNamespace(lookup=lambda v,c:0 if v=='ICD10CM' else 1)
        full,rows=build_patient_record(subject,lookup,('condition','drug_exposure'),None,1024)
        self.assertTrue(full.startswith('Date of birth: 1980-01-01\nGender: Female\n2019-01-01'))
        self.assertNotIn('Task:',full)
        self.assertNotIn('Patient history:',full)
        self.assertEqual(rows,[0,1])
        pre,rows=build_patient_record(subject,lookup,('condition','drug_exposure'),datetime(2020,1,1).date(),1024)
        self.assertEqual(rows,[0])
        self.assertNotIn('2021-01-01',pre)
        blank,rows=build_patient_record(SimpleNamespace(events=[]),lookup,('condition',),None,1024)
        self.assertEqual((blank,rows),('',[]))

    def test_position_curve_scores_gaps_support_and_saved_color_segments(self):
        data=pd.DataFrame({'subject_id':[1,2,1,2,1],'ehr_position':[5,5,6,6,9],
                           'medrep_row':[7,8,7,8,9],'signed_ig':[-.2,-.4,.3,.5,1.]})
        settings=AnalysisSettings(bootstrap_repetitions=200)
        with TemporaryDirectory() as directory:
            folder=Path(directory)
            summary=analyze_ig_positions(data,settings,folder,'Synthetic IG positions',max_position=15)
            self.assertEqual(summary.ehr_position.tolist(),[5,6,9])
            np.testing.assert_allclose(summary.mean_signed_ig,[-.3,.4,1.])
            self.assertEqual(summary.n_patients.tolist(),[2,2,1])
            self.assertTrue(np.isnan(summary.iloc[-1].ci95_low))
            saved=folder/'plot_data/ig_over_ehr_position'
            segments=pd.read_csv(saved/'line_segments.csv')
            self.assertEqual(list(zip(segments.x0,segments.x1)),[(5.,6.)])
            self.assertEqual(len(pd.read_csv(saved/'observations.csv.gz')),5)
            meta=json.loads((saved/'metadata.json').read_text())
            self.assertEqual(meta['color_limits'],[-1.,1.])
            self.assertEqual(meta['xlim'],[0,15.])
            with self.assertRaisesRegex(ValueError,'same patient'):
                analyze_ig_positions(pd.concat([data,data.iloc[:1]]),settings,folder,'Duplicate')
            if os.environ.get('INTERPRETABILITY_QA_DIR'):
                target=Path(os.environ['INTERPRETABILITY_QA_DIR']);target.mkdir(parents=True,exist_ok=True)
                shutil.copy2(folder/'ig_over_ehr_position.png',target/'ig_over_ehr_position.png')

    def test_empty_position_input_saves_missing_status_without_zero_attributions(self):
        data = pd.DataFrame(columns=["subject_id", "medrep_row", "ehr_position", "signed_ig"])
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            summary = analyze_ig_positions(data, AnalysisSettings(), folder, "Empty positions")
            self.assertTrue(summary.empty)
            self.assertTrue(pd.read_csv(folder / "ig_by_ehr_position.csv").empty)
            self.assertTrue((folder / "plot_data/ig_over_ehr_position/status.csv").exists())

    def test_box_plot_has_one_actual_point_per_token_present_patient(self):
        table=pd.DataFrame({'medrep_row':[7], 'concept_name':['Repeated condition'], 'attention_mean':[3.]})
        data=pd.DataFrame({'subject_id':[1]*20+[2], 'medrep_row':[7]*21,'attention_over_uniform':[2.]*20+[4.]})
        with TemporaryDirectory() as directory:
            path=Path(directory)/'box.png'
            plot_token_distributions(table,'attention_mean',data,'attention_over_uniform',path,AnalysisSettings(),'Patient distribution',attention=True)
            points=pd.read_csv(path.parent/'plot_data/box/points.csv.gz')
            self.assertEqual(len(points),2)
            self.assertEqual(points.attention_over_uniform.tolist(),[2.,4.])
            stats=pd.read_csv(path.parent/'plot_data/box/box_statistics.csv').iloc[0]
            self.assertEqual((stats.q1,stats.med,stats.q3),(2.5,3.,3.5))
            self.assertEqual(stats.n_patients,2)

    def test_training_scatter_plots_save_exact_coordinates_and_metrics(self):
        from germline_ablation.config.constants import TABLE_CONFIGS, TABLE_LABELS
        from germline_ablation.utils.serialization import write_json
        path = Path(__file__).resolve().parents[1] / "germline_ablation/reporting/comparisons.py"
        tree = ast.parse(path.read_text())
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "write_comparisons")
        namespace = dict(np=np, pd=pd, json=json, TABLE_CONFIGS=TABLE_CONFIGS, TABLE_LABELS=TABLE_LABELS,
                         write_json=write_json, run_configuration=lambda *args:{"run_signature":"fixture"})
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
        with TemporaryDirectory() as directory:
            root=Path(directory)
            experiments=[]
            for period in ("full_history","pre_malignancy"):
                for name,tables in TABLE_CONFIGS.items():
                    experiment=SimpleNamespace(experiment_id=period+"/"+name, period=period,
                        train_non_cancer=False,use_ehr=True,use_survey=True,projection=False,
                        tables=tables,table_configuration=name)
                    experiments.append(experiment)
                    folder=root/experiment.experiment_id;folder.mkdir(parents=True)
                    write_json(folder/"completed.json",{"run_signature":"fixture"})
                    metrics={"selected_epoch":1}
                    for split in ("validation","test"):
                        metrics[split]={cohort:{"roc_auc":.7 if cohort=="cancer" else .55,
                            "pr_auc":.1 if cohort=="cancer" else .04,"per_gene":{}} for cohort in ("cancer","non_cancer")}
                    write_json(folder/"metrics.json",metrics)
            namespace["write_comparisons"](root,experiments,None,None,None)
            catalogue=pd.read_csv(root/"plots/plot_data_index.csv")
            self.assertEqual(len(catalogue),4)
            for entry in catalogue.itertuples(index=False):
                points=pd.read_csv(root/"plots"/entry.data_directory/"points.csv")
                self.assertEqual(len(points),8)
                self.assertEqual(set(points.cohort),{"cancer","non_cancer"})
                self.assertTrue((root/"plots"/entry.figure).exists())

    def test_every_plot_family_saves_data_and_is_listed_in_catalogue(self):
        settings=AnalysisSettings(plot_top=2,bootstrap_repetitions=200)
        summary=pd.DataFrame({'medrep_row':[7,8],'concept_name':['Condition alpha','Drug beta'],
            'attention_mean':[1.4,1.6],'attention_ci95_low':[1.2,1.3],'attention_ci95_high':[1.6,1.9],
            'loo_mean':[.2,-.3],'loo_ci95_low':[.1,-.4],'loo_ci95_high':[.3,-.2]})
        observations=pd.DataFrame([{'subject_id':s,'medrep_row':r,'attention_over_uniform':1.1+s/10,
            'logit_delta':s/10*(1 if r==7 else -1)} for s in (1,2,3) for r in (7,8)])
        def read(path,columns=None,**kw):return observations if columns is None else observations[columns]
        with TemporaryDirectory() as directory,patch.object(pd,'read_parquet',new=read):
            folder=Path(directory)
            plot_attention(summary,folder/'fake.parquet',folder,settings,'Saved attention')
            plot_signed_values(summary,'loo_mean',folder/'loo.png','Saved LOO','Logit delta',settings,folder/'fake.parquet','logit_delta')
            representations=pd.DataFrame({'subject_id':[1,2,3],'latent_cluster':[0,1,0],
                'probability':[.1,.8,.3],'label':[0,1,0],'umap_1':[0,1,2],'umap_2':[1,0,2],
                'tsne_1':[1,0,2],'tsne_2':[0,1,2]})
            plot_representations(representations,folder,'Saved representations')
            temporal=pd.DataFrame({'calendar_year':[2020,2021],'mean_attention_over_uniform':[1.2,1.5],
                'ci95_low':[1.1,1.4],'ci95_high':[1.3,1.6]})
            plot_time(temporal,'calendar_year',folder/'time.png','Saved time')
            correlations=pd.DataFrame({'method_a':['attention'],'method_b':['loo'],'spearman_rho':[.7]})
            plot_agreement(correlations,folder/'agreement.png')
            patients=pd.DataFrame([{'subject_id':s,'modality':m,'n_tokens':n,'attention_mean':mass/n,
                'attention_mass':mass,'attention_over_uniform':mass*6/n}
                for s in (1,2,3) for m,n,mass in [('survey_soft_tokens',2,.3),('medrep_tokens',1,.4),('ehr_non_medrep_tokens',3,.3)]])
            plot_modalities(summarize_modalities(patients,settings),patients,folder,settings,'Saved sources')
            empty_plot(folder/'empty.png','Empty diagnostic','No scores')
            rows=write_plot_catalogue(folder)
            self.assertEqual({r['figure'] for r in rows},{str(p.relative_to(folder)) for p in folder.rglob('*.png')})
            for row in rows:
                self.assertTrue((folder/row['metadata']).is_file())
                for file in row['data_files'].split(';'):
                    self.assertTrue((folder/row['data_directory']/file).is_file())
            points=pd.read_csv(folder/'plot_data/loo/points.csv.gz')
            self.assertEqual(len(points),6)
            self.assertEqual(set(points.subject_id),{1,2,3})
            self.assertTrue((folder/'plot_data_index.csv').exists())
            if os.environ.get('INTERPRETABILITY_QA_DIR'):
                target=Path(os.environ['INTERPRETABILITY_QA_DIR']);target.mkdir(parents=True,exist_ok=True)
                shutil.copy2(folder/'loo_boxplot.png',target/'loo_boxplot.png')

if __name__=='__main__':unittest.main(verbosity=2)
