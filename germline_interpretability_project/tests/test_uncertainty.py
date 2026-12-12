"""Numerical/grouping/plot tests without model downloads.

Parquet is replaced with pickle ONLY inside the gene-report test's mock scope.
The existing checkpoint suite separately covers real Parquet and model inference.
"""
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
from germline_ablation.config.constants import GENE_NAMES
from germline_interpretability.config import AnalysisSettings
from germline_interpretability.data.genes import read_gene_membership
from germline_interpretability.analyses.summaries import summarize_values
from germline_interpretability.analyses.uncertainty import mean_interval, difference_interval
from germline_interpretability.analyses.modalities import patient_modalities, summarize_modalities
from germline_interpretability.analyses.genes import analyze_genes
from germline_interpretability.analyses.temporal import aggregate_time
from germline_interpretability.analyses.enrichment import token_enrichment
from germline_interpretability.reporting.plots import plot_modalities
from germline_interpretability.reporting.data import write_plot_catalogue

class ArrayView:
    def __init__(self,value): self.value=np.asarray(value)
    def __getitem__(self,index): return ArrayView(self.value[index])
    def detach(self): return self
    def cpu(self): return self
    def numpy(self): return self.value

class ConfidenceChecks(unittest.TestCase):
    def test_equal_patient_weights_not_occurrence_weights(self):
        data=pd.DataFrame({'subject_id':[1]*100+[2], 'medrep_row':[7]*101,'value':[2.]*100+[4.]})
        result=summarize_values(data,pd.DataFrame({'medrep_row':[7,8]}),'value','attention',AnalysisSettings(bootstrap_repetitions=500))
        first=result.iloc[0]
        self.assertEqual(first.attention_mean,3.)
        self.assertEqual(first.attention_n_patients,2)
        self.assertEqual(first.attention_n_values,101)
        self.assertAlmostEqual(first.attention_occurrence_mean,204/101)
        self.assertEqual((first.attention_ci95_low,first.attention_ci95_high),(2.,4.))
        self.assertTrue(np.isnan(result.iloc[1].attention_ci95_low))
        self.assertEqual(result.iloc[1].attention_n_patients,0)

    def test_ci_has_standard_error_scale_and_is_reproducible(self):
        values=np.random.default_rng(17).normal(3,2,2000)
        a=mean_interval(values,2000,5)
        self.assertEqual(a,mean_interval(values,2000,5))
        expected=1.96*values.std(ddof=1)/np.sqrt(len(values))
        self.assertAlmostEqual((a['ci95_high']-a['ci95_low'])/2,expected,delta=.012)
        self.assertLess(a['ci95_high']-a['ci95_low'],.3)

    def test_missing_single_patient_constant_and_group_difference(self):
        for values in ([],[2.],[np.nan]):
            self.assertTrue(np.isnan(mean_interval(values)['ci95_low']))
        a=mean_interval([2.]*5,100,2)
        self.assertEqual((a['ci95_low'],a['ci95_high']),(2.,2.))
        self.assertEqual(difference_interval([3,3],[1,1],100,3),(2.,2.))
        self.assertTrue(np.isnan(difference_interval([3],[1,1],100,3)[0]))

    def test_time_mean_and_ci_resample_patients(self):
        data=pd.DataFrame({'subject_id':[1]*20+[2],'calendar_year':[2020]*21,'attention_over_uniform':[2.]*20+[4.]})
        a=aggregate_time(data,'calendar_year',AnalysisSettings(bootstrap_repetitions=200)).iloc[0]
        self.assertEqual(a.mean_attention_over_uniform,3.)
        self.assertEqual((a.ci95_low,a.ci95_high),(2.,4.))
        self.assertEqual(a.n_patients,2)

    def test_gene_vector_order_multi_carriers_and_saved_label_consistency(self):
        with TemporaryDirectory() as directory:
            a=np.zeros(len(GENE_NAMES));a[0]=a[GENE_NAMES.index('BRCA1')]=1
            b=np.zeros(len(GENE_NAMES));b[1]=1
            entries=pd.DataFrame({'s':[1,2,3],'gene_symbols':['MUTYH,BRCA1','MSH2',''],'label':[str(a.tolist()),str(b.tolist()),'[]']})
            path=Path(directory)/'entries.csv';entries.to_csv(path,index=False)
            holdouts={'cancer':pd.DataFrame({'subject_id':[1,2,3],'label':[1,1,0]})}
            result=read_gene_membership(path,holdouts,GENE_NAMES).set_index('subject_id')
            self.assertEqual(result.loc[1,'BRCA1'],1)
            self.assertEqual(result.loc[1,'MUTYH'],1)
            self.assertEqual(result.loc[2,'MSH2'],1)
            self.assertEqual(result.loc[3,'label'],0)
            holdouts['cancer'].loc[0,'label']=0
            with self.assertRaisesRegex(ValueError,'disagree'):read_gene_membership(path,holdouts,GENE_NAMES)

    def test_modality_partition_mass_counts_excludes_cls_and_padding(self):
        captured={'attention':ArrayView([[0,.1,.2,.05,.4,.15,.1,0]]),'mask':ArrayView([[False,True,True,True,True,True,True,False]])}
        data=pd.DataFrame(patient_modalities(SimpleNamespace(subject_id=9,positions=[2]),0,captured,2)).set_index('modality')
        self.assertAlmostEqual(data.attention_mass.sum(),1.)
        self.assertEqual(data.loc['survey_soft_tokens','n_tokens'],2)
        self.assertAlmostEqual(data.loc['survey_soft_tokens','attention_mean'],.15)
        self.assertAlmostEqual(data.loc['medrep_tokens','attention_over_uniform'],2.4)
        self.assertEqual(data.loc['ehr_non_medrep_tokens','n_tokens'],3)
        empty=pd.DataFrame(patient_modalities(SimpleNamespace(subject_id=9,positions=[]),0,captured,2)).set_index('modality')
        self.assertTrue(np.isnan(empty.loc['medrep_tokens','attention_mean']))
        self.assertEqual(empty.loc['medrep_tokens','attention_mass'],0.)

    def test_enrichment_intervals_and_one_class_are_explicit(self):
        presence=np.array([[1,0],[1,0],[1,1],[0,1],[0,1],[0,0]],dtype=bool)
        result=token_enrichment(presence,[1,2],np.array([1,1,1,0,0,0]),[1])
        self.assertGreater(result.iloc[0].odds_ratio_ci95_low,0)
        self.assertTrue(np.isinf(result.iloc[0].odds_ratio_ci95_high))
        one=token_enrichment(presence,[1,2],np.ones(6,dtype=int),[1])
        self.assertTrue(one.odds_ratio_ci95_low.isna().all())
        self.assertFalse(one.testable.any())

    def test_gene_reports_controls_missing_carriers_and_real_plots(self):
        settings=AnalysisSettings(bootstrap_repetitions=200,genes=('MUTYH','BRCA1','TP53'))
        membership=pd.DataFrame({'subject_id':[1,2,3,4,5,6],'label':[1,1,1,1,0,0],'MUTYH':[1,1,0,1,0,0],'BRCA1':[0,0,1,1,0,0],'TP53':[0]*6})
        features=pd.DataFrame({'medrep_row':[7,8],'concept_name':['Condition alpha','Drug beta']})
        data=pd.DataFrame([{'subject_id':s,'medrep_row':r,'ehr_position':int(r),'attention_over_uniform':1+s/10,'logit_delta':(-1 if r==8 else 1)*s/10,'signed_ig':(-1 if r==8 else 1)*s/20} for s in range(1,7) for r in (7,8)])
        def read(path,columns=None,**kw):
            frame=pd.read_pickle(path)
            return frame if columns is None else frame[columns]
        def write(self,path,**kw):self.to_pickle(path)
        with TemporaryDirectory() as directory,patch.object(pd,'read_parquet',new=read),patch.object(pd.DataFrame,'to_parquet',new=write):
            folder=Path(directory)
            for name in ('attention_occurrences','loo_patient_tokens','ig_patient_tokens','ig_occurrences'):data.to_pickle(folder/(name+'.parquet'))
            analyze_genes(membership,settings.genes,features,settings,folder,'Synthetic gene check')
            gene=folder/'per_gene/MUTYH'
            result=pd.read_csv(gene/'MUTYH_feature_relevance.csv')
            self.assertEqual(result.loo_n_patients.tolist(),[3,3])
            self.assertEqual(result.control_loo_n_patients.tolist(),[2,2])
            np.testing.assert_allclose(result.loo_mean,[7/30,-7/30])
            np.testing.assert_allclose(result.control_loo_mean,[.55,-.55])
            self.assertIn('difference_ig_ci95_high',result)
            self.assertEqual(set(pd.read_pickle(gene/'loo_patient_tokens.parquet').subject_id),{1,2,4})
            empty=pd.read_csv(folder/'per_gene/TP53/TP53_feature_relevance.csv')
            self.assertTrue(empty.loo_ci95_low.isna().all())
            self.assertTrue((empty.loo_n_patients==0).all())
            self.assertEqual(json.loads((folder/'per_gene/TP53/gene_summary.json').read_text())['status'],'no_carriers_in_analyzed_sample')
            captured={'attention':ArrayView([[0,.1,.2,.05,.4,.15,.1,0]]),'mask':ArrayView([[False,True,True,True,True,True,True,False]])}
            patients=pd.DataFrame([r for s in (1,2,3) for r in patient_modalities(SimpleNamespace(subject_id=s,positions=[2]),0,captured,2)])
            plot_modalities(summarize_modalities(patients,settings),patients,folder,settings,'Synthetic modality check')
            for name in ('loo_top20_positive_negative.png','ig_top20_positive_negative.png','attention_top20_full_range.png'):self.assertTrue((gene/name).is_file())
            self.assertTrue((folder/'modality_attention_per_token.png').is_file())
            catalogue=write_plot_catalogue(folder)
            self.assertEqual(len(catalogue),len(list(folder.rglob('*.png'))))
            self.assertTrue(any('per_gene/MUTYH/ig_over_ehr_position.png' in r['figure'] for r in catalogue))
            destination=os.environ.get('INTERPRETABILITY_QA_DIR')
            if destination:
                target=Path(destination);target.mkdir(parents=True,exist_ok=True)
                for p in gene.glob('*.png'):shutil.copy2(p,target/p.name)
                for p in folder.glob('modality*.png'):shutil.copy2(p,target/p.name)

if __name__=='__main__':unittest.main(verbosity=2)
