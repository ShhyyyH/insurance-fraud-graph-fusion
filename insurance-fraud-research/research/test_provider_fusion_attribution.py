"""Handmade fixtures only; no production data or formal experiment training."""
import inspect
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import provider_fusion_attribution as f


class FusionAttributionChecks(unittest.TestCase):
    def data(self):
        import numpy as np
        ids = list(range(50))
        labels = {i: int(i % 5 < 2) for i in ids}
        plan = f.cv.make_plan(ids, labels, list(range(50,60)))
        roles = f.inner_plan(plan, labels)
        raw = np.asarray([[i*.1+j*.03+((i*j)%7)*.2 for j in range(18)] for i in range(60)])
        raw[0,1] = np.nan
        pairs = [(i,i+1) for i in range(59)]
        providers = {i:f'P{i:03d}' for i in range(60)}
        return raw, pairs, labels, plan, roles, providers

    def neural(self):
        cfg = json.loads((Path(__file__).parent/'protocols/provider_neural_baselines_v1.json').read_text())
        cfg['training']['epochs'] = 2
        cfg['training']['threads'] = 1
        return cfg

    def specification(self):
        cfg = json.loads((Path(__file__).parent/'protocols/provider_own_features_baselines_v1.json').read_text())
        spec = next(s for s in cfg['models'] if s['id']=='xgb')
        spec['params']['n_estimators'] = 2
        return spec

    def test_inner_split_is_fixed_disjoint_and_uses_no_outer_labels(self):
        raw,pairs,labels,plan,roles,providers = self.data()
        self.assertEqual(roles, f.inner_plan(plan,labels))
        for fold,role in zip(plan['folds'],roles):
            self.assertEqual(set(role['fit_ids'])|set(role['inner_ids']),set(fold['train_ids']))
            self.assertFalse(set(role['fit_ids'])&set(role['inner_ids']))
            self.assertFalse(set(role['fit_ids']+role['inner_ids'])&set(role['outer_ids']))
            self.assertFalse(set(role['fit_ids']+role['inner_ids']+role['outer_ids'])&set(range(50,60)))
            # Only this fold's training labels are required to make its inner split.
            reduced = {i:labels[i] for i in fold['train_ids']}
            self.assertEqual([role], f.inner_plan({'folds':[fold]},reduced))
        self.assertNotIn('outer_targets',inspect.signature(f.fit_fold).parameters)

    def test_alpha_endpoints_ties_and_invalid_probabilities(self):
        grid = [i/20 for i in range(21)]
        tied = f.select_alpha([0,1],[.2,.8],[.2,.8],grid)
        self.assertEqual(tied['alpha'],0)
        rows = f.select_alpha([0,1],[.8,.2],[.2,.8],grid)['candidates']
        self.assertEqual(len(rows),21)
        self.assertEqual(rows[0]['inner_ap'],.5)
        self.assertEqual(rows[-1]['inner_ap'],1)
        for a in [[float('nan'),.8],[-.1,.8],[1.1,.8],[.8]]:
            with self.subTest(a=a),self.assertRaises(ValueError):
                f.select_alpha([0,1],a,[.2,.8],grid)

    def test_parameter_counts_shared_initialization_and_relation_free_forward(self):
        import torch
        from provider_neural_baselines import RootMeanNetwork,mean_adjacency
        expected = {'M32':1697,'M48':3313,'G32':3297}
        models = {}
        for name,width,relations in f.VARIANTS:
            torch.manual_seed(42)
            model = RootMeanNetwork(18,width,relations)
            self.assertEqual(sum(p.numel() for p in model.parameters()),expected[name])
            models[name]=model.eval()
        for a,b in zip(models['M32'].roots.parameters(),models['G32'].roots.parameters()):
            self.assertTrue(torch.equal(a,b))
        x=torch.arange(4*18,dtype=torch.float32).reshape(4,18)/100
        graph={'shared_patient':mean_adjacency([(0,1),(1,2)],4)}
        self.assertTrue(torch.equal(models['M48'](x,{}),models['M48'](x,graph)))
        self.assertTrue(torch.equal(models['M32'](x,{}),models['G32'](x,{'shared_patient':mean_adjacency([],4)})))

    def test_inner_label_change_can_select_but_cannot_change_training_trajectory(self):
        import numpy as np
        import torch
        from provider_neural_selection import fit_selected
        x=torch.tensor(np.arange(12*18,dtype=np.float32).reshape(12,18)/200)
        config=self.neural()
        args=(x,{},list(range(8)),[0,1]*4,[8,9,10,11])
        a=fit_selected(*args,[0,1,0,1],(),config['architecture'],config['training'],[1,2])
        b=fit_selected(*args,[1,0,1,0],(),config['architecture'],config['training'],[1,2])
        for name in a['final_state']:
            self.assertTrue(torch.equal(a['final_state'][name],b['final_state'][name]))
        self.assertEqual(a['trace'],b['trace'])

    def test_roles_rejected_before_any_output_is_written(self):
        raw,pairs,labels,plan,roles,providers=self.data()
        with tempfile.TemporaryDirectory() as root:
            for bad in [{'fit_ids':[0,1],'inner_ids':[1,2],'outer_ids':[3]},
                        {'fit_ids':[0,0],'inner_ids':[1,2],'outer_ids':[3]},
                        {'fit_ids':[0,1],'inner_ids':[2,3],'outer_ids':[60]}]:
                out=Path(root)/'bad'
                with self.assertRaises(ValueError):
                    f.fit_fold(raw,pairs,bad,[0,1],[0,1],providers,self.specification(),self.neural(),[42],[0,1],out)
                self.assertFalse(out.exists())

    def test_summary_averages_seed_metrics_pairs_folds_and_applies_all_gates(self):
        rows=[]
        for fold in range(1,6):
            rows.append({'fold':fold,'seed':None,'group':'A','ap':.5,'roc_auc':.6})
            for seed,offset in [(42,-.01),(43,.01),(44,0)]:
                for group in f.GROUPS:
                    if group=='A':continue
                    ap=({'B':.51,'C':.53,'D':.51}.get(group,.45))+offset
                    rows.append({'fold':fold,'seed':seed,'group':group,'ap':ap,'roc_auc':.6})
        result=f.summarize(rows,[42,43,44])
        cb=next(r for r in result['paired_ap_differences'] if r['comparison']=='C-B')
        self.assertAlmostEqual(cb['mean'],.02)
        self.assertEqual(cb['positive_folds'],5)
        self.assertTrue(result['screen_passed'])
        for bad in [rows[:-1],rows+[rows[0]]]:
            with self.assertRaises(ValueError):f.summarize(bad,[42,43,44])
        for r in rows:
            if r['group']=='D':r['ap']=.54
        self.assertFalse(f.summarize(rows,[42,43,44])['screen_passed'])
        self.assertFalse(result['sd_is_confidence_interval'])

    def test_handmade_fivefold_pipeline_saves_before_evaluation_and_replays_neural_state(self):
        import numpy as np
        import torch
        from sklearn.preprocessing import StandardScaler
        from provider_neural_baselines import RootMeanNetwork
        raw,pairs,labels,plan,roles,providers=self.data()
        with tempfile.TemporaryDirectory() as folder:
            project=Path(folder)
            sentinel=project/'test/labels.csv'
            sentinel.parent.mkdir()
            sentinel.write_text('must never open')
            protocol=project/'protocol.json'
            protocol.write_text('{}')
            config={'seeds':[42,43,44],'inner_fraction':.2,'inner_seed':20261125,'alpha_grid':[i/20 for i in range(21)],
                    'helpers_sha256':{},'limitations':['handmade test']}
            for key in ['cv_protocol','neural_protocol','design_json','design_markdown']:
                p=project/(key+'.json');p.write_text('{}');config[key]=p.name
            (project/'base.json').write_text('{}')
            old={'base_protocol':'base.json'}
            base={'models':[self.specification()]}
            context=(config,old,base,self.neural(),plan,{})
            inputs={'matrix':raw,'providers':providers,'accessed':{}}
            development=(project,inputs,labels,list(labels),list(range(50,60)),{'shared_patient':[(a,b,1) for a,b in pairs]})
            out=project/'run'
            real_open=Path.open
            def guarded(path,*args,**kwargs):
                if path==sentinel:raise AssertionError('opened sealed labels')
                return real_open(path,*args,**kwargs)
            real_eval=f.evaluate_saved
            def evaluate(*args):
                self.assertEqual(len(list(out.glob('fold_*/seed_*/*/outer_fusion.csv'))),45)
                self.assertTrue(all(p.is_file() for *_,p in f.expected_scores(out,roles,[42,43,44])))
                return real_eval(*args)
            with patch.object(f,'load_context',return_value=context),patch.object(f.cv,'load_development',return_value=development),patch.object(Path,'open',guarded),patch.object(f,'evaluate_saved',side_effect=evaluate):
                result=f.run(protocol,project,out,expected_sha='fixture',progress=lambda _:None)
            self.assertEqual(json.loads((out/'run_status.json').read_text())['status'],'completed')
            manifest=json.loads((out/'run_manifest.json').read_text())
            self.assertEqual(manifest['fits_completed'],50)
            self.assertFalse(manifest['test_labels_read'])
            role=roles[0]
            prep=json.loads((out/'fold_1/preprocessing.json').read_text())
            np.testing.assert_allclose(prep['medians'],np.nanmedian(raw[role['fit_ids']],axis=0))
            own=f.baseline.impute(raw,np.asarray(prep['medians']))
            scaler=StandardScaler().fit(own[role['fit_ids']])
            np.testing.assert_array_equal(prep['scaler_mean'],scaler.mean_)
            model=RootMeanNetwork(18,48,())
            state=torch.load(out/'fold_1/seed_42/M48/best_state.pt',weights_only=True)
            model.load_state_dict(state);model.eval()
            with torch.no_grad():
                scores=torch.sigmoid(model(torch.tensor(scaler.transform(own).astype(np.float32)),{})[role['outer_ids']]).tolist()
            saved=f.read_scores(out/'fold_1/seed_42/M48/outer_network.csv',role['outer_ids'],providers)
            np.testing.assert_allclose(scores,saved,atol=1e-7,rtol=0)
            selection=json.loads((out/'fold_1/seed_42/M48/fusion_selection.json').read_text())
            tree=f.read_scores(out/'fold_1/A.csv',role['outer_ids'],providers)
            fusion=f.read_scores(out/'fold_1/seed_42/M48/outer_fusion.csv',role['outer_ids'],providers)
            alpha=selection['alpha']
            np.testing.assert_allclose(fusion,(1-alpha)*tree+alpha*saved,atol=1e-12)
            (out/'fold_5/seed_44/G32/outer_fusion.csv').unlink()
            with self.assertRaises(ValueError):real_eval(out,roles,[42,43,44],labels,providers)
            with self.assertRaises(FileExistsError):f.run(protocol,project,out)

    def test_frozen_protocol_and_helper_tampering_are_rejected(self):
        project=Path(__file__).resolve().parent.parent
        config=project/'research/protocols/provider_fusion_attribution_v1.json'
        # Reject before reading prepared data; full reference checking is tested separately.
        with self.assertRaisesRegex(ValueError,'冻结'):
            f.load_context(config,project,expected_sha='wrong')
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'protocol.json'
            cfg=json.loads(config.read_text())
            cfg['helpers_sha256']['provider_fusion_tree_worker.py']='changed'
            p.write_text(json.dumps(cfg))
            with self.assertRaisesRegex(ValueError,'公共程序改变'):
                f.load_context(p,project,expected_sha=f.digest(p))


if __name__=='__main__': unittest.main()
